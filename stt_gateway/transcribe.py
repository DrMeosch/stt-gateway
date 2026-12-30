"""Transcribing decoded audio piece by piece."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import audio, cleanup, language, pieces
from .audio import RATE
from .config import Model, Settings
from .language import Vad
from .pieces import Word
from .server import (
    RESEND_SHIFT,
    Engine,
    Engines,
    Heard,
    NoAnswer,
    ServerError,
    StartFailed,
    context,
    longest_request,
)

log = logging.getLogger("stt_gateway.transcribe")


class TranscriptionFailed(Exception):
    """A piece could not be transcribed; no transcript is returned."""


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Transcript:
    duration: float
    words: list[Word]
    segments: list[Segment]

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


def seconds(samples: int) -> float:
    return samples / RATE


class Transcriber:
    def __init__(self, settings: Settings, engines: Engines, vad: Vad) -> None:
        self._settings = settings
        self._engines = engines
        self._vad = vad
        self._cuts = pieces.Cuts(
            target=round(settings.piece_target * RATE),
            max=round(settings.piece_max * RATE),
            min=round(settings.piece_min * RATE),
        )

    async def language(self, samples: np.ndarray) -> str | None:
        """The language spoken in 16 kHz `samples` (the language model's code), or None when no speech is found."""
        began = time.monotonic()
        found = await asyncio.to_thread(language.places, samples, self._vad)
        if not found:
            log.info("no speech found to hear the language in, after %.1f s", time.monotonic() - began)
            return None
        heard = np.concatenate([samples[start : start + language.PLACE] for start, _ in found])
        if len(heard) < RATE:  # the language model takes no less than half a second
            heard = np.pad(heard, (0, RATE - len(heard)))
        wav = audio.wav(heard)
        try:
            places = await self._engines.identify(wav, language.PLACE)
        except ServerError as first:
            log.warning("naming the language failed, trying once more: %s", first)
            try:
                places = await self._engines.identify(wav, language.PLACE)
            except ServerError as second:
                raise TranscriptionFailed(f"the language could not be heard, twice; last error: {second}") from None
        code, share = language.decide(places, [speech for _, speech in found], self._settings.languages)
        log.info(
            "heard the language %s (%.0f%%) at %d places in %.1f s",
            code,
            100 * share,
            len(found),
            time.monotonic() - began,
        )
        return code

    async def __call__(
        self, samples: np.ndarray, model: Model, language: str | None, beside: Callable[[], bool] = lambda: False
    ) -> Transcript:
        """The transcript of 16 kHz `samples` heard by `model`, which is told `language` unless it is None. `beside`:
        see Engines.use."""
        total = len(samples)
        began = time.monotonic()
        found = pieces.pauses(await asyncio.to_thread(self._vad, samples)) if total > self._cuts.target else []
        # Planning and cleaning hours of audio take seconds; in a thread, other requests get their answer meanwhile.
        planned = await asyncio.to_thread(pieces.plan, total, found, self._cuts)
        log.info("%.1f s of audio; pieces: %d; pauses found: %d", seconds(total), len(planned), len(found))
        async with self._engines.use(model, beside) as engine:
            owned = await self._pieces(samples, planned, model, engine, language)
        log.info("transcribed %.1f s of audio in %.1f s", seconds(total), time.monotonic() - began)
        words, segments = await asyncio.to_thread(self._clean, owned, model)
        return Transcript(duration=round(seconds(total), 3), words=words, segments=segments)

    async def _pieces(
        self,
        samples: np.ndarray,
        planned: list[tuple[int, int]],
        model: Model,
        engine: Engine,
        language: str | None,
    ) -> list[tuple[tuple[int, int], list[Word]]]:
        """The words of each piece."""
        total = len(samples)
        around = context(self._settings, model)
        longest = longest_request(self._settings, model)
        owned: list[tuple[tuple[int, int], list[Word]]] = []
        for number, piece in enumerate(planned, 1):
            start, end = pieces.window(piece, total, around)
            if end - start > longest:  # never: plan() keeps every piece within the maximum
                raise RuntimeError(f"piece {piece} with its context is longer than the longest request")
            sent = time.monotonic()
            name = f"piece {number} of {len(planned)} ({seconds(piece[0]):.1f}-{seconds(piece[1]):.1f} s)"
            if model.word_times:
                kept = await self._timed(samples, start, end, piece, engine, language, name)
            else:
                # All the words of a piece span the whole of it: the model does not time them.
                times = round(seconds(piece[0]), 3), round(seconds(piece[1]), 3)
                try:
                    texts = await self._untimed(samples[start:end], engine, language, name)
                except ServerError as e:
                    raise TranscriptionFailed(
                        f"transcription failed: {name} could not be transcribed; last error: {e}"
                    ) from None
                kept = [Word(text, *times) for text in texts]
            log.info("%s: %d words in %.1f s", name, len(kept), time.monotonic() - sent)
            owned.append((piece, kept))
        return owned

    def _clean(self, owned: list[tuple[tuple[int, int], list[Word]]], model: Model) -> tuple[list[Word], list[Segment]]:
        """The pieces' words joined, without fillers and repeats for a model with the English cleanup, and a segment
        per piece with words left. The cleanup sees the whole transcript, so it also works across cuts; a kept word
        keeps its times and its piece."""
        raw = [(piece, w) for piece, kept in owned for w in kept]
        s = self._settings
        texts = [w.text for _, w in raw]
        if model.english_cleanup:
            left = cleanup.clean(texts, s.fillers, s.repeat_min, s.keep_doubles)
        else:
            left = list(enumerate(texts))
        words: list[Word] = []
        by_piece: dict[tuple[int, int], list[str]] = {}
        for i, text in left:
            piece, w = raw[i]
            words.append(Word(text, w.start, w.end))
            by_piece.setdefault(piece, []).append(text)
        segments = [
            Segment(round(seconds(piece[0]), 3), round(seconds(piece[1]), 3), " ".join(texts))
            for piece, texts in by_piece.items()
        ]
        return words, segments

    async def _timed(
        self,
        samples: np.ndarray,
        start: int,
        end: int,
        piece: tuple[int, int],
        engine: Engine,
        language: str | None,
        name: str,
    ) -> list[Word]:
        """The words of a piece, sent with its context (`start` to `end`) to a model that times its words."""
        heard = await self._piece(samples[start:end], engine, language, name)
        kept = pieces.own_words([w for w in heard.words if w.text], start, piece, len(samples))
        if not kept and await asyncio.to_thread(self._vad, samples[piece[0] : piece[1]]):
            log.warning("%s holds speech but came back without words; sending it once more", name)
            heard = await self._piece(resend(samples, start, end, piece), engine, language, name)
            kept = pieces.own_words([w for w in heard.words if w.text], start, piece, len(samples))
        return kept

    async def _piece(self, request: np.ndarray, engine: Engine, language: str | None, name: str) -> Heard:
        """What the engine hears in a piece's `request`; after a failure it is sent to a fresh engine again."""
        try:
            return await engine.transcribe(audio.wav(request), language)
        except ServerError as first:
            log.warning("%s failed, restarting the engine and redoing it: %s", name, first)
        try:
            return await engine.transcribe(audio.wav(request), language)
        except ServerError as second:
            raise TranscriptionFailed(f"transcription failed: {name} failed twice; last error: {second}") from None

    async def _untimed(self, part: np.ndarray, engine: Engine, language: str | None, name: str) -> list[str]:
        """The words of a piece, or of a part of one, sent alone to a model that does not time its words. Canary takes
        a word said several times in a row for a decoder that repeats itself and gives an error, or hears nothing at
        all in some speech, each time for the same audio. So what gives no words in two tries is cut in two, again and
        again until a part is shorter than the shortest piece; the error of such a part is raised. An engine that does
        not start or does not answer is not helped by cutting: that error is raised at once."""
        try:
            words = await self._alone(part, engine, language, name)
            if words or len(part) < self._cuts.min or not await asyncio.to_thread(self._vad, part):
                return words
        except (StartFailed, NoAnswer):
            raise
        except ServerError:
            if len(part) < self._cuts.min:
                raise
        log.warning("%s gave no words; cutting it in two", name)
        middle = quietest(part)
        first = await self._untimed(part[:middle], engine, language, f"the first half of {name}")
        return first + await self._untimed(part[middle:], engine, language, f"the second half of {name}")

    async def _alone(self, part: np.ndarray, engine: Engine, language: str | None, name: str) -> list[str]:
        """The words heard in `part`. After a failure (the engine is then restarted), or without words although it
        holds speech, it is sent once more with silence before it; the second failure is raised."""
        try:
            words = text_words((await engine.transcribe(audio.wav(part), language)).text)
            if words or not await asyncio.to_thread(self._vad, part):
                return words
            log.warning("%s holds speech but came back without words; sending it once more", name)
        except ServerError as e:
            log.warning("%s failed, restarting the engine and redoing it: %s", name, e)
        heard = await engine.transcribe(audio.wav(after_silence(part)), language)
        return text_words(heard.text)


def text_words(text: str) -> list[str]:
    """The words of a text, split at white space; punctuation standing alone (some models write "word , word")
    joins the word before it."""
    found: list[str] = []
    for token in text.split():
        if found and not any(c.isalnum() for c in token):
            found[-1] += token
        else:
            found.append(token)
    return found


def resend(samples: np.ndarray, start: int, end: int, piece: tuple[int, int]) -> np.ndarray:
    """The request for a piece sent once more, because it came back without words: the audio from `start`
    to `end` without the last RESEND_SHIFT samples of its context after the piece, or, when it has less context than
    that after it (it ends with the audio), with RESEND_SHIFT samples of silence added.
    It starts where it did, so the word times stay the same."""
    if end - piece[1] >= RESEND_SHIFT:
        return samples[start : end - RESEND_SHIFT]
    return np.concatenate([samples[start:end], np.zeros(RESEND_SHIFT, dtype=samples.dtype)])


def after_silence(samples: np.ndarray) -> np.ndarray:
    """`samples` with RESEND_SHIFT samples of silence before them."""
    return np.concatenate([np.zeros(RESEND_SHIFT, dtype=samples.dtype), samples])


def quietest(samples: np.ndarray) -> int:
    """The middle of the quietest tenth of a second in the middle third of `samples`: where to cut it in two."""
    frame = RATE // 10
    third = len(samples) // 3
    loudness = [np.abs(samples[at : at + frame].astype(np.int32)).sum() for at in range(third, 2 * third, frame)]
    return third + int(np.argmin(loudness)) * frame + frame // 2
