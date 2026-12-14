"""Transcribing decoded audio piece by piece."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import audio, cleanup, pieces
from .audio import RATE
from .config import Settings
from .pieces import Word
from .server import ParakeetServer, ServerError, longest_request

log = logging.getLogger("stt_gateway.transcribe")

Vad = Callable[[np.ndarray], list[tuple[int, int]]]

# parakeet-server now and then hears nothing at all in a request of speech, depending on the request's exact length
# to a hundredth of a second; a piece that came back without words although it holds speech is sent once more, this
# much shorter or longer.
RESEND_SHIFT = round(0.5 * RATE)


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
    def __init__(self, settings: Settings, server: ParakeetServer, vad: Vad) -> None:
        self._settings = settings
        self._server = server
        self._vad = vad
        self._cuts = pieces.Cuts(
            target=round(settings.piece_target * RATE),
            max=round(settings.piece_max * RATE),
            min=round(settings.piece_min * RATE),
        )
        self._context = round(settings.piece_context * RATE)
        self._longest_request = longest_request(settings)

    async def __call__(self, samples: np.ndarray) -> Transcript:
        total = len(samples)
        began = time.monotonic()
        found = pieces.pauses(await asyncio.to_thread(self._vad, samples)) if total > self._cuts.target else []
        planned = pieces.plan(total, found, self._cuts)
        log.info("%.1f s of audio; pieces: %d; pauses found: %d", seconds(total), len(planned), len(found))
        owned: list[tuple[tuple[int, int], list[Word]]] = []
        for number, piece in enumerate(planned, 1):
            start, end = pieces.window(piece, total, self._context)
            if end - start > self._longest_request:  # never: plan() keeps every piece within the maximum
                raise RuntimeError(f"piece {piece} with its context is longer than the longest request")
            sent = time.monotonic()
            heard = await self._piece(audio.wav(samples[start:end]), number, len(planned), piece)
            kept = pieces.own_words(heard, start, piece, total)
            if not kept and await asyncio.to_thread(self._vad, samples[piece[0] : piece[1]]):
                request = resend(samples, start, end, piece)
                log.warning(
                    "piece %d of %d (%.1f-%.1f s) holds speech but came back without words; sending it once more, "
                    "%.1f s instead of %.1f s long",
                    number,
                    len(planned),
                    seconds(piece[0]),
                    seconds(piece[1]),
                    seconds(len(request)),
                    seconds(end - start),
                )
                heard = await self._piece(audio.wav(request), number, len(planned), piece)
                kept = pieces.own_words(heard, start, piece, total)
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
        words, segments = self._clean(owned)
        return Transcript(duration=round(seconds(total), 3), words=words, segments=segments)

    def _clean(self, owned: list[tuple[tuple[int, int], list[Word]]]) -> tuple[list[Word], list[Segment]]:
        """The pieces' words joined, without fillers and repeats, and a segment per piece with words left. The
        cleanup sees the whole transcript, so it also works across cuts; a kept word keeps its times and its piece."""
        raw = [(piece, w) for piece, kept in owned for w in kept]
        s = self._settings
        left = cleanup.clean([w.text for _, w in raw], s.fillers, s.repeat_min, s.keep_doubles)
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

    async def _piece(self, wav: bytes, number: int, count: int, piece: tuple[int, int]) -> list[Word]:
        """A piece's words; after a failure, the server is restarted and the piece sent once more."""
        try:
            return [w for w in await self._server.transcribe(wav) if w.text]
        except ServerError as first:
            log.warning("piece %d of %d failed, restarting parakeet-server and redoing it: %s", number, count, first)
        await self._server.stop()
        try:
            return [w for w in await self._server.transcribe(wav) if w.text]
        except ServerError as second:
            where = f"{seconds(piece[0]):.1f}-{seconds(piece[1]):.1f} s"
            raise TranscriptionFailed(
                f"transcription failed: piece {number} of {count} ({where}) failed twice; last error: {second}"
            ) from None


def resend(samples: np.ndarray, start: int, end: int, piece: tuple[int, int]) -> np.ndarray:
    """The request for a piece sent once more: the audio from `start` to `end` without the last RESEND_SHIFT samples
    of its context after the piece, or, when it has less context than that after it (it ends with the audio), with
    RESEND_SHIFT samples of silence added. It starts where it did, so the word times stay the same."""
    if end - piece[1] >= RESEND_SHIFT:
        return samples[start : end - RESEND_SHIFT]
    return np.concatenate([samples[start:end], np.zeros(RESEND_SHIFT, dtype=samples.dtype)])
