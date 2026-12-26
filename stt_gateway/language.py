"""Finding the language of a recording: where to listen, and what the places heard say together.

One place is not enough: music, a short opening in another language or a single misheard place would decide. So the
gateway listens at several places spread over the recording, and only where there is speech, because the language
model names a language for music and silence too. The time this takes has a bound that does not grow with the length.
"""

from __future__ import annotations

from collections.abc import Callable, Collection

import numpy as np

from .audio import RATE

Vad = Callable[[np.ndarray], list[tuple[int, int]]]

PLACES = 8  # places listened to, one in each of as many equal sections of the recording
PLACE = 10 * RATE  # samples heard at each place
WINDOW = 30 * RATE  # samples searched for speech at a time
# shortcut: at most this many windows are searched per section, so speech that is rare in a recording of over
# PLACES * TRIES * WINDOW (20 minutes) can be missed; search on while nothing is found if that ever matters.
TRIES = 5
ENOUGH = 5 * RATE  # samples of speech in a place that end the search in its section

# Languages the model takes a neighbour's speech for: each counts as that neighbour.
RELATIVES = {"be": "ru", "lb": "de", "yi": "de", "sco": "en"}
# British English scores partly as Welsh, and the Spanish of Spain partly as Catalan and Galician, at a single place now
# and then almost wholly. Each counts as that neighbour too, unless the recording is clearly in it: over this share,
# averaged over at least this many places.
LOOKALIKES = {"cy": "en", "ca": "es", "gl": "es"}
CLEAR = 0.8
CLEAR_PLACES = 4
# In a recording with fewer places a wrong guess is common, but then the model is unsure: a language that is not served
# needs more than this share there, or else the likeliest served one is taken.
SURE = 0.7


def places(samples: np.ndarray, vad: Vad) -> list[tuple[int, int]]:
    """Where to listen: (start, samples of speech) of places of PLACE samples with speech in them, at most one per
    section; the only place of a recording shorter than that is all of it. Empty when no speech is found."""
    total = len(samples)
    count = min(max(total // PLACE, 1), PLACES)
    edges = [total * i // count for i in range(count + 1)]
    found = [_place(samples, edges[i], edges[i + 1], vad) for i in range(count)]
    return [place for place in found if place[1]]


def _place(samples: np.ndarray, begin: int, end: int, vad: Vad) -> tuple[int, int]:
    """The place with the most speech in the first window of the section that has enough, from its middle outwards."""
    windows = range(begin, end, WINDOW)
    middle = (len(windows) - 1) / 2
    best = (begin, 0)
    for at in sorted(windows, key=lambda w: abs((w - begin) / WINDOW - middle))[:TRIES]:
        speech = [(at + a, at + b) for a, b in vad(samples[at : min(at + WINDOW, end)])]
        for start, _ in speech:
            start = max(begin, min(start, end - PLACE))
            heard = sum(max(0, min(b, start + PLACE) - max(a, start)) for a, b in speech)
            best = max(best, (start, heard), key=lambda place: place[1])
        if best[1] >= ENOUGH:
            break
    return best


def decide(heard: list[dict[str, float]], speech: list[int], served: Collection[str]) -> tuple[str, float]:
    """The language of the recording and its share, from the probability of each language at each place, a place
    counting by its samples of speech. `served` are the languages the gateway transcribes."""
    shares: dict[str, float] = {}
    for languages, weight in zip(heard, speech, strict=True):
        for language, p in languages.items():
            language = RELATIVES.get(language, language)
            shares[language] = shares.get(language, 0.0) + p * weight / sum(speech)
    for lookalike, language in LOOKALIKES.items():
        if len(heard) < CLEAR_PLACES or shares.get(lookalike, 0.0) <= CLEAR:
            shares[language] = shares.get(language, 0.0) + shares.pop(lookalike, 0.0)
    language = max(shares, key=shares.__getitem__)
    if language not in served and len(heard) < CLEAR_PLACES and shares[language] <= SURE:
        language = max(served, key=lambda code: shares.get(code, 0.0))
    return language, shares.get(language, 0.0)
