"""Speech detection with the Silero VAD model (ONNX), with diktat's settings."""

from __future__ import annotations

import numpy as np
import onnxruntime

from .audio import RATE

WINDOW = 512  # samples the model takes at 16 kHz
CONTEXT = 64  # samples of the previous window the model also sees

# diktat's VAD settings.
THRESHOLD = 0.3
NEG_THRESHOLD = THRESHOLD - 0.15
MIN_SPEECH = RATE * 150 // 1000
MIN_SILENCE = RATE * 300 // 1000
PAD = RATE * 200 // 1000


class SileroVad:
    def __init__(self, model_path: str) -> None:
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])

    def probabilities(self, samples: np.ndarray) -> np.ndarray:
        """Speech probability of each 512-sample window of 16 kHz samples (the last one padded with zeros)."""
        count = -(-len(samples) // WINDOW)
        state = np.zeros((2, 1, 128), np.float32)
        rate = np.array(RATE, dtype=np.int64)
        probs = np.empty(count, np.float32)
        x = np.zeros((1, CONTEXT + WINDOW), np.float32)
        for i in range(count):
            chunk = samples[i * WINDOW : (i + 1) * WINDOW]
            x[0, :CONTEXT] = x[0, -CONTEXT:] if i else 0.0
            x[0, CONTEXT:] = 0.0
            x[0, CONTEXT : CONTEXT + len(chunk)] = chunk / np.float32(32768.0)
            out, state = self._session.run(None, {"input": x, "state": state, "sr": rate})
            probs[i] = out[0, 0]
        return probs

    def __call__(self, samples: np.ndarray) -> list[tuple[int, int]]:
        return speech_segments(self.probabilities(samples), len(samples))


def speech_segments(probs: np.ndarray, total: int) -> list[tuple[int, int]]:
    """Speech segments (start, end) in samples from the window probabilities, as Silero's
    get_speech_timestamps finds them (no length limit), padded and never overlapping."""
    speeches: list[list[int]] = []
    triggered = False
    start = temp_end = 0
    for i, p in enumerate(probs):
        at = i * WINDOW
        if p >= THRESHOLD:
            temp_end = 0
            if not triggered:
                triggered, start = True, at
            continue
        if triggered and p < NEG_THRESHOLD:
            if not temp_end:
                temp_end = at
            if at - temp_end >= MIN_SILENCE:
                if temp_end - start > MIN_SPEECH:
                    speeches.append([start, temp_end])
                triggered, temp_end = False, 0
    if triggered and total - start > MIN_SPEECH:
        speeches.append([start, total])

    # Padding; where two segments are closer than twice the padding, they meet halfway.
    for i, s in enumerate(speeches):
        if i == 0:
            s[0] = max(0, s[0] - PAD)
        if i + 1 < len(speeches):
            gap = speeches[i + 1][0] - s[1]
            grow = gap // 2 if gap < 2 * PAD else PAD
            s[1] += grow
            speeches[i + 1][0] -= grow
        else:
            s[1] = min(total, s[1] + PAD)
    return [(a, b) for a, b in speeches]
