"""Transcribing decoded audio piece by piece."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass

import numpy as np

from . import audio, cleanup, language, pieces
from .audio import RATE
from .config import Model, Settings
from .language import Vad
from .pieces import Word
from .server import RESEND_SHIFT, EngineServer, Heard, ServerError, context, longest_request

log = logging.getLogger("stt_gateway.transcribe")


class TranscriptionFailed(Exception):
    """A piece failed twice; no transcript is returned."""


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
    def __init__(self, settings: Settings, server: EngineServer, vad: Vad) -> None:
        self._settings = settings
        self._server = server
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
            places = await self._server.identify(wav, language.PLACE)
        except ServerError as first:
            log.warning("naming the language failed, trying once more: %s", first)
            try:
                places = await self._server.identify(wav, language.PLACE)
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

    async def __call__(self, samples: np.ndarray, model: Model, language: str | None) -> Transcript:
        """The transcript of 16 kHz `samples` heard by `model`, which is told `language` unless it is None."""
        total = len(samples)
        began = time.monotonic()
        found = pieces.pauses(await asyncio.to_thread(self._vad, samples)) if total > self._cuts.target else []
        # Planning and cleaning hours of audio take seconds; in a thread, other requests get their answer meanwhile.
        planned = await asyncio.to_thread(pieces.plan, total, found, self._cuts)
        log.info("%.1f s of audio; pieces: %d; pauses found: %d", seconds(total), len(planned), len(found))
        around = context(self._settings, model)
        longest = longest_request(self._settings, model)
        owned: list[tuple[tuple[int, int], list[Word]]] = []
        for number, piece in enumerate(planned, 1):
            start, end = pieces.window(piece, total, around)
            if end - start > longest:  # never: plan() keeps every piece within the maximum
                raise RuntimeError(f"piece {piece} with its context is longer than the longest request")
            sent = time.monotonic()
            changed = resend(samples, start, end, piece)
            heard = await self._piece(samples[start:end], changed, model, language, number, len(planned), piece)
            kept = pieces.own_words(piece_words(heard, model, piece), start, piece, total)
            if not kept and await asyncio.to_thread(self._vad, samples[piece[0] : piece[1]]):
                log.warning(
                    "piece %d of %d (%.1f-%.1f s) holds speech but came back without words; sending it once more, "
                    "%.1f s instead of %.1f s long",
                    number,
                    len(planned),
                    seconds(piece[0]),
                    seconds(piece[1]),
                    seconds(len(changed)),
                    seconds(end - start),
                )
                heard = await self._piece(changed, changed, model, language, number, len(planned), piece)
                kept = pieces.own_words(piece_words(heard, model, piece), start, piece, total)
            log.info(
                "piece %d of %d (%.1f-%.1f s): %d words in %.1f s",
                number,
                len(planned),
                seconds(piece[0]),
                seconds(piece[1]),
                len(kept),
                time.monotonic() - sent,
            )
            owned.append((piece, kept))
        log.info("transcribed %.1f s of audio in %.1f s", seconds(total), time.monotonic() - began)
        words, segments = await asyncio.to_thread(self._clean, owned, model)
        return Transcript(duration=round(seconds(total), 3), words=words, segments=segments)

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

    async def _piece(
        self,
        request: np.ndarray,
        again: np.ndarray,
        model: Model,
        language: str | None,
        number: int,
        count: int,
        piece: tuple[int, int],
    ) -> Heard:
        """What the engine hears in a piece's `request`; after a failure, the engine is restarted and sent `again`.
        That is best not the same audio: Canary takes a word said several times in a row for a decoder that repeats
        itself and gives an error, each time for the same audio, but seldom for audio of another length."""
        try:
            return await self._server.transcribe(audio.wav(request), model, language)
        except ServerError as first:
            log.warning("piece %d of %d failed, restarting the engine and redoing it: %s", number, count, first)
        await self._server.stop()
        try:
            return await self._server.transcribe(audio.wav(again), model, language)
        except ServerError as second:
            where = f"{seconds(piece[0]):.1f}-{seconds(piece[1]):.1f} s"
            raise TranscriptionFailed(
                f"transcription failed: piece {number} of {count} ({where}) failed twice; last error: {second}"
            ) from None


def piece_words(heard: Heard, model: Model, piece: tuple[int, int]) -> list[Word]:
    """The words heard in a piece's request, with times from the request's start. The words of a model that does not
    time them are those of its text, each spanning the whole piece (sent without context, so it starts with it)."""
    if model.word_times:
        return [w for w in heard.words if w.text]
    return [Word(text, 0.0, seconds(piece[1] - piece[0])) for text in text_words(heard.text)]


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
    """The request for a piece sent once more, because it failed or came back without words: the audio from `start`
    to `end` without the last RESEND_SHIFT samples of its context after the piece, or, when it has less context than
    that after it (it ends with the audio, or the model hears it alone), with RESEND_SHIFT samples of silence added.
    It starts where it did, so the word times stay the same."""
    if end - piece[1] >= RESEND_SHIFT:
        return samples[start : end - RESEND_SHIFT]
    return np.concatenate([samples[start:end], np.zeros(RESEND_SHIFT, dtype=samples.dtype)])
