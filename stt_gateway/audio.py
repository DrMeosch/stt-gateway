"""Decoding uploads with ffmpeg and encoding pieces as WAV."""

from __future__ import annotations

import io
import subprocess
import tempfile
import wave

import numpy as np

RATE = 16000


class DecodeError(Exception):
    """The upload is not audio ffmpeg can decode."""


def decode(file: tempfile.SpooledTemporaryFile[bytes], ffmpeg: str, limit: float) -> np.ndarray:
    """The audio of the upload `file` as 16 kHz mono 16-bit samples, at most `limit` seconds of it plus one
    second, so a caller can tell an upload over the limit without decoding all of it."""
    file.rollover()  # a small one is still in memory
    fd = file.fileno()
    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        # The upload is read from its local file only: no network, and no other file named by a playlist in it.
        "-protocol_whitelist",
        "file",
        "-i",
        # The file has no name, so it never outlives the gateway.
        f"/dev/fd/{fd}",
        "-vn",
        "-t",
        f"{limit + 1:.3f}",
        "-ac",
        "1",
        "-ar",
        str(RATE),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "-",
    ]
    buffer = np.empty(int((limit + 1) * RATE) + RATE, dtype="<i2")
    view = memoryview(buffer).cast("B")
    with (
        tempfile.TemporaryFile() as err,
        subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, pass_fds=(fd,)) as proc,
    ):
        filled = 0
        while filled < len(view) and (n := proc.stdout.readinto(view[filled:])):
            filled += n
        proc.stdout.close()
        code = proc.wait()
        err.seek(0)
        stderr = err.read()
    if code != 0:
        reason = stderr.decode(errors="replace").strip().splitlines()
        raise DecodeError(reason[-1] if reason else f"ffmpeg exited with code {code}")
    return buffer[: filled // 2]


def wav(samples: np.ndarray) -> bytes:
    """16 kHz mono 16-bit samples as a WAV file."""
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(samples.astype("<i2", copy=False).tobytes())
    return out.getvalue()
