import os

import numpy as np
import pytest

from stt_gateway import config
from stt_gateway.vad import MIN_SILENCE, PAD, WINDOW, SileroVad, speech_segments


def probs(pattern: str) -> np.ndarray:
    """One window per character: '#' speech, '.' silence, '-' in between."""
    return np.array([{"#": 0.9, ".": 0.0, "-": 0.2}[c] for c in pattern], dtype=np.float32)


def test_speech_is_found_and_padded():
    p = probs("." * 20 + "#" * 30 + "." * 40)
    total = len(p) * WINDOW
    assert speech_segments(p, total) == [(20 * WINDOW - PAD, 50 * WINDOW + PAD)]


def test_short_dips_stay_inside_speech_and_long_ones_split_it():
    short = MIN_SILENCE // WINDOW - 1
    long = MIN_SILENCE // WINDOW + 30
    p = probs("#" * 30 + "." * short + "#" * 30 + "." * long + "#" * 30)
    total = len(p) * WINDOW
    segments = speech_segments(p, total)
    assert len(segments) == 2
    assert segments[0][0] == 0 and segments[-1][1] == total
    assert segments[0][1] < segments[1][0]  # a pause between them


def test_in_between_values_neither_start_nor_end_speech():
    assert speech_segments(probs("-" * 100), 100 * WINDOW) == []
    p = probs("#" * 30 + "-" * 100 + "#" * 30)
    assert len(speech_segments(p, len(p) * WINDOW)) == 1


def test_blips_shorter_than_the_minimum_are_not_speech():
    p = probs("." * 20 + "#" + "." * 60)
    assert speech_segments(p, len(p) * WINDOW) == []


def test_close_segments_meet_halfway_without_overlap():
    gap = MIN_SILENCE // WINDOW + 2  # silence long enough to split, shorter than twice the padding
    assert gap * WINDOW < 2 * PAD
    p = probs("#" * 30 + "." * gap + "#" * 30)
    (a_start, a_end), (b_start, b_end) = speech_segments(p, len(p) * WINDOW)
    assert a_end <= b_start
    assert b_start - a_end <= 1


def test_silero_hears_no_speech_in_silence():
    vad = SileroVad(os.environ.get("VAD_MODEL_PATH") or config.Settings().vad_model_path)
    samples = np.zeros(16000 * 3, dtype=np.int16)
    assert len(vad.probabilities(samples)) == -(-len(samples) // WINDOW)
    assert vad(samples) == []


@pytest.mark.parametrize("length", [0, 1, WINDOW, WINDOW + 1])
def test_silero_takes_any_length(length):
    vad = SileroVad(os.environ.get("VAD_MODEL_PATH") or config.Settings().vad_model_path)
    assert len(vad.probabilities(np.zeros(length, dtype=np.int16))) == -(-length // WINDOW)
