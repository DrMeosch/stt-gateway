"""Cutting audio into pieces at pauses, and keeping each word of the pieces' transcripts once.

This is diktat's method (https://github.com/DrMeosch/diktat). All positions are in samples of the decoded audio.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

from .audio import RATE


@dataclass(frozen=True)
class Pause:
    at: int  # where a cut would go: the middle of the silence
    length: int  # samples of silence


@dataclass(frozen=True)
class Cuts:
    target: int  # preferred piece length
    max: int  # longest piece: where no pause fits, the cut goes inside speech
    min: int  # shortest piece


@dataclass(frozen=True)
class Word:
    text: str
    start: float  # seconds
    end: float


def pauses(segments: list[tuple[int, int]]) -> list[Pause]:
    """The silences between consecutive speech segments."""
    return [
        Pause(at=(a_end + b_start) // 2, length=b_start - a_end)
        for (_, a_end), (b_start, _) in pairwise(segments)
        if b_start > a_end
    ]


def _score(pause: Pause, start: int, target: int) -> float:
    """How well a pause suits the cut ending a piece that starts at `start`: a longer pause is better (up to a
    second), and so is one near the target. Running over the target costs twice as much as stopping short."""
    goal = start + target
    distance = 0.1 * (pause.at - goal) / RATE if pause.at > goal else 0.05 * (goal - pause.at) / RATE
    return min(pause.length / RATE, 1.0) - distance


def plan(total: int, found: list[Pause], cuts: Cuts) -> list[tuple[int, int]]:
    """Pieces (start, end) covering `total` samples, cut at pauses near the target length and each between the
    minimum and the maximum. Where no pause fits, the cut goes at the maximum, or halfway through the rest when
    a cut at the maximum would leave less than the minimum. Audio no longer than the target is one piece."""
    if total == 0:
        return []
    pieces = []
    start = 0
    while total - start > cuts.target:
        earliest = start + cuts.min
        latest = min(start + cuts.max, total - cuts.min)
        fitting = [p for p in found if earliest <= p.at <= latest]
        if fitting:
            end = max(fitting, key=lambda p: (_score(p, start, cuts.target), p.at)).at
        elif start + cuts.max + cuts.min <= total:
            end = start + cuts.max
        else:
            end = start + (total - start) // 2
        pieces.append((start, end))
        start = end
    pieces.append((start, total))
    return pieces


def window(piece: tuple[int, int], total: int, context: int) -> tuple[int, int]:
    """The piece widened by up to `context` samples of the audio around it."""
    return max(0, piece[0] - context), min(total, piece[1] + context)


def own_words(words: list[Word], window_start: int, piece: tuple[int, int], total: int) -> list[Word]:
    """The words a piece keeps, with times from the start of the whole audio: those whose midpoint lies in the
    piece's own interval. A word in the context belongs to the neighbouring piece, which keeps it, so every
    word is kept exactly once; the first and the last piece also keep words sticking out at the outer edges."""
    offset = window_start / RATE
    kept = []
    for w in words:
        mid = window_start + round((w.start + w.end) / 2 * RATE)
        if (piece[0] == 0 or mid >= piece[0]) and (piece[1] >= total or mid < piece[1]):
            kept.append(Word(w.text, round(w.start + offset, 3), round(w.end + offset, 3)))
    return kept
