"""Settings. The decided values are fixed; only the deployment settings are read from environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # Address the gateway listens on.
    host: str = "0.0.0.0"
    port: int = 8000
    # parakeet-server: the program the gateway starts, the model it loads, the local port it listens on
    # (127.0.0.1 only) and its CPU threads (0 = its own default).
    parakeet_server: str = "parakeet-server"
    model_path: str = "/opt/models/parakeet-tdt-0.6b-v2.gguf"
    parakeet_port: int = 8081
    parakeet_threads: int = 0
    # Silero VAD model (ONNX) used to find the pauses.
    vad_model_path: str = "/opt/models/silero_vad.onnx"
    # ffmpeg, which decodes every upload.
    ffmpeg: str = "ffmpeg"
    # parakeet-server is stopped after this many seconds without a request.
    idle_timeout: float = 600.0
    # Pieces, in seconds: preferred length, longest, shortest; real audio sent on each side of a piece.
    # parakeet-server's memory grows with the longest request (piece_max + 2 x piece_context).
    piece_target: float = 12.0
    piece_max: float = 15.0
    piece_min: float = 5.0
    piece_context: float = 2.0
    # Transcript cleanup, diktat's English lists: filler sounds removed from the transcript (also when held
    # longer, "ummm" for "um"); a word said this many times in a row is written once, except that a double of a
    # word in keep_doubles is correct speech ("he had had enough") and needs three.
    fillers: tuple[str, ...] = (
        # sounds that are a word in no language
        *("uh", "uhm", "umm", "ehh", "ehm", "erm", "ahm", "ähm", "öhm", "hm", "mhm", "mmm", "хм", "ммм"),
        # fillers in English
        *("um", "ah", "eh", "er"),
    )
    repeat_min: int = 2
    keep_doubles: tuple[str, ...] = ("had", "that", "is", "on", "in")
    # Longest upload accepted, in seconds of audio.
    max_audio: float = 7200.0
    # Retry-After of the 429 answer sent while another request is being transcribed, in seconds.
    retry_after: int = 5
    # Longest wait for parakeet-server to start, and for one piece to be transcribed, in seconds.
    start_timeout: float = 120.0
    piece_timeout: float = 120.0


ENVIRONMENT = (
    "host",
    "port",
    "parakeet_server",
    "model_path",
    "parakeet_port",
    "parakeet_threads",
    "vad_model_path",
    "ffmpeg",
)


def load(env: Mapping[str, str] = os.environ) -> Settings:
    """Settings with the deployment values from `env`; a variable that is unset or empty keeps its default."""
    values = {}
    for name in ENVIRONMENT:
        raw = env.get(name.upper(), "").strip()
        if not raw:
            continue
        kind = type(getattr(Settings, name))
        try:
            values[name] = kind(raw)
        except ValueError:
            raise ValueError(f"{name.upper()} must be a {kind.__name__}, not {raw!r}") from None
    return Settings(**values)
