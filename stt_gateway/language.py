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
# Voice detection hears a moment of speech in some music. Less speech than this in all places together, and than a
# tenth of the recording (a short one may be a single word), is no speech.
LEAST = RATE

# Languages the model takes a neighbour's speech for: each counts as that neighbour.
RELATIVES = {"be": "ru", "lb": "de", "yi": "de", "sco": "en"}
# Languages the model takes a neighbour's speech for, though they are languages of their own: the neighbour, and the
# share of its own it needs beside them. British English scores partly as Welsh, at one place almost wholly, so English
# needs none. The Spanish of Spain scores partly as Catalan and Galician, and Swiss German partly as Afrikaans.
LOOKALIKES = {"cy": ("en", 0.0), "ca": ("es", 0.005), "gl": ("es", 0.005), "af": ("de", 0.1)}
# Over this share the model is sure: a lookalike is then itself, unless there are too few places to tell, and a
# language that is not served is then refused even there.
CLEAR = 0.7
CLEAR_PLACES = 4  # with speech at fewer places than this, a wrong guess is common
GUESS = 0.1  # the share of its own a served language needs to be taken instead of an unsure one
# Close to Russian and Spanish, but other languages: never guessed to be something else.
OTHERS = ("uk", "pt")


def places(samples: np.ndarray, vad: Vad) -> list[tuple[int, int]]:
    """Where to listen: (start, samples of speech) of places of PLACE samples with speech in them, at most one per
    section; the only place of a recording shorter than that is all of it. Empty when no speech is found, or only a
    moment of it (LEAST)."""
    total = len(samples)
    count = min(max(total // PLACE, 1), PLACES)
    edges = [total * i // count for i in range(count + 1)]
    found = [_place(samples, edges[i], edges[i + 1], vad) for i in range(count)]
    if sum(speech for _, speech in found) < min(LEAST, total // 10):
        return []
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
    """The language of the recording and that language's own share, from the probability of each language at each place,
    a place counting by its samples of speech. `served` are the languages the gateway transcribes. Only the language
    in front can count as another one; shares are never added together to beat it."""
    shares: dict[str, float] = {}
    for languages, weight in zip(heard, speech, strict=True):
        for language, p in languages.items():
            shares[language] = shares.get(language, 0.0) + p * weight / sum(speech)
    lead = max(shares, key=shares.__getitem__)
    few = len(heard) < CLEAR_PLACES
    language = RELATIVES.get(lead, lead)
    if lead in LOOKALIKES:
        neighbour, needed = LOOKALIKES[lead]
        if (few or shares[lead] <= CLEAR) and shares.get(neighbour, 0.0) >= needed:
            language = neighbour
    if language not in served and few and shares[lead] <= CLEAR and lead not in OTHERS:
        guess = max(served, key=lambda code: shares.get(code, 0.0))
        if shares.get(guess, 0.0) >= GUESS:
            language = guess
    return language, shares.get(language, 0.0)
