"""Settings. The decided values are fixed; only the deployment settings are read from environment variables."""

from __future__ import annotations

import os
import re
import string
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    """A speech model the gateway serves."""

    # The name in a request's `model` field and in the model list.
    id: str
    # Its GGUF file in the model directory.
    file: str
    # The languages it transcribes (ISO 639-1 codes, as in a request's `language` field); the first is the one
    # used when a request names none.
    languages: tuple[str, ...]
    # Whether the engine is told the language: the model takes it as a prompt and writes that language. A model
    # without one hears the language itself, and a request may only name one of `languages`.
    language_hint: bool
    # Whether the transcript is cleaned with the English lists of fillers and doubles below.
    english_cleanup: bool
    # Whether the model times its words. The pieces for one that does not are sent without context and its words
    # take the times of their piece: a request cannot ask it for word timestamps.
    word_times: bool = True
    # The characters it can write in a custom word; none for a model that takes no custom words.
    word_characters: frozenset[str] = frozenset()
    # GPU memory of its engine in MiB, measured on a 2 GB Maxwell card: the most it takes, and what it keeps between
    # requests. The difference is what a loaded engine may take back at any time.
    gpu_memory: int = 0
    gpu_memory_idle: int = 0


# The characters Parakeet v2 can write: those of its tokens, and the space.
PARAKEET_CHARACTERS = frozenset(
    string.ascii_letters + string.digits + " "
    "!$%',-./:?^¡£¿ÀÁÅÆÇÉÍÎÖØÜßàáâãäåæçèéêëìíîïñòóôõöøùúûüĀāćČčđēėęěħīŁłńőœŚśŠšūźżŽžșțΓΔΚΦΨΩάέί"
    "αβγδεζηθικλμνξοπρστυφχψωόПабвгдезиклмнопрстуфхчыьэя€"
)

# The models in the image; the first is used when a request names none.
MODELS = (
    Model(
        "parakeet-tdt-0.6b-v2",
        "parakeet-tdt-0.6b-v2.gguf",
        ("en",),
        language_hint=False,
        english_cleanup=True,
        word_characters=PARAKEET_CHARACTERS,
        gpu_memory=848,
        gpu_memory_idle=770,
    ),
    Model(
        "canary-1b-flash",
        "canary-1b-flash.gguf",
        ("de", "en", "es", "fr"),
        language_hint=True,
        english_cleanup=False,
        word_times=False,
        gpu_memory=936,
        gpu_memory_idle=758,
    ),
    Model(
        "gigaam-v3-e2e-rnnt",
        "gigaam-v3-e2e-rnnt.gguf",
        ("ru",),
        language_hint=False,
        english_cleanup=False,
        gpu_memory=327,
        gpu_memory_idle=313,
    ),
)

# The model name that has the gateway listen for the language and use the first model above that transcribes it.
AUTO = "auto"

# The names of the languages, as OpenAI's verbose_json gives them.
LANGUAGE_NAMES = {"de": "german", "en": "english", "es": "spanish", "fr": "french", "ru": "russian"}


@dataclass(frozen=True)
class Settings:
    # Address the gateway listens on.
    host: str = "0.0.0.0"
    port: int = 8000
    # The speech engine: the program the gateway starts for the model in use, the directory of the model files,
    # the first of the local ports the engines listen on (127.0.0.1 only; one port per model, in the order of
    # `models`) and the CPU threads of an engine (0 = its own default).
    engine: str = "stt-engine"
    model_dir: str = "/opt/models"
    engine_port: int = 8081
    engine_threads: int = 0
    # GPU memory in MiB left free for other programs when a second engine is started beside a working one.
    gpu_reserve: int = 0
    # Words the English model prefers when it hears something similar, such as names it does not know (CUSTOM_WORDS).
    custom_words: tuple[str, ...] = ()
    # The speech models served; the first is the default.
    models: tuple[Model, ...] = MODELS
    # The language model of AUTO, in the directory of the model files.
    language_model: str = "lang-id-voxlingua107-ecapa.gguf"
    # Silero VAD model (ONNX) used to find the pauses, and the speech to hear the language in.
    vad_model_path: str = "/opt/models/silero_vad.onnx"
    # ffmpeg, which decodes every upload.
    ffmpeg: str = "ffmpeg"
    # The engine is stopped after this many seconds without a request.
    idle_timeout: float = 600.0
    # Pieces, in seconds: preferred length, longest, shortest; real audio sent on each side of a piece.
    # The engine's memory grows with the longest request (piece_max + 2 x piece_context; see server.longest_request).
    piece_target: float = 12.0
    piece_max: float = 15.0
    piece_min: float = 5.0
    piece_context: float = 2.0
    # Transcript cleanup of the models with english_cleanup, diktat's English lists: filler sounds removed from the
    # transcript (also when held longer, "ummm" for "um"); a word said this many times in a row is written once,
    # except that a double of a word in keep_doubles is correct speech ("he had had enough") and needs three.
    fillers: tuple[str, ...] = (
        # sounds that are a word in no language
        *("uh", "uhm", "umm", "ehh", "ehm", "erm", "ahm", "ähm", "öhm", "hm", "mhm", "mmm", "хм", "ммм"),
        # fillers in English
        *("um", "ah", "eh", "er"),
    )
    repeat_min: int = 2
    keep_doubles: tuple[str, ...] = ("had", "that", "is", "on", "in")
    # Longest upload accepted, in seconds of audio.
    max_audio: float = 28800.0
    # Largest upload accepted, in bytes of the request's body (MAX_UPLOAD): 8 hours at up to 555 kbit/s, such as MP3 at
    # 320 kbit/s (1.15 GB) or 16 kHz 16-bit mono WAV (0.92 GB). All uploads on the disk at once take at most twice this.
    max_upload: int = 2_000_000_000
    # Longest time an upload may take to arrive, in seconds.
    upload_timeout: float = 1800.0
    # A second request is taken while one is being transcribed if it is at most this long, in seconds of audio, and
    # its upload at most this large, in bytes (10 minutes of 16 kHz 16-bit WAV are 19.2 MB).
    beside_max_audio: float = 600.0
    beside_max_upload: int = 20_000_000
    # Retry-After of the 429 answer to a request that cannot be taken now, in seconds.
    retry_after: int = 5
    # Longest wait for the engine to start (and load its model), and for one piece to be transcribed or the language
    # to be heard, in seconds.
    start_timeout: float = 120.0
    piece_timeout: float = 120.0

    def model(self, name: str) -> Model | None:
        """The served model of that name; the default for an empty name."""
        if not name:
            return self.models[0]
        return next((m for m in self.models if m.id == name), None)

    def words_for(self, model: Model) -> list[str]:
        """The custom words the model can write."""
        return [word for word in self.custom_words if model.word_characters.issuperset(word)]

    @property
    def languages(self) -> list[str]:
        """The languages of all served models."""
        return sorted({code for m in self.models for code in m.languages})

    def model_for(self, language: str) -> Model | None:
        """The first served model that transcribes the language."""
        return next((m for m in self.models if language in m.languages), None)


ENVIRONMENT = (
    "host",
    "port",
    "engine",
    "model_dir",
    "engine_port",
    "engine_threads",
    "gpu_reserve",
    "max_upload",
    "vad_model_path",
    "ffmpeg",
)

# Variables of earlier versions, refused so that a deployment setting them does not silently lose them.
REPLACED = {
    "MODEL_PATH": "MODEL_DIR (the directory of all model files)",
    "PARAKEET_SERVER": "ENGINE",
    "PARAKEET_PORT": "ENGINE_PORT",
    "PARAKEET_THREADS": "ENGINE_THREADS",
}


def load(env: Mapping[str, str] = os.environ) -> Settings:
    """Settings with the deployment values from `env`; a variable that is unset or empty keeps its default."""
    for old, new in REPLACED.items():
        if env.get(old, "").strip():
            raise ValueError(f"{old} is no longer read; use {new}")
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
    if values.get("max_upload", 1) <= 0:
        raise ValueError("MAX_UPLOAD must be more than 0 bytes")
    # A list copied with its bullets ("- word") counts too.
    words = (" ".join(word.split()).removeprefix("- ") for word in re.split(r"[,\n]", env.get("CUSTOM_WORDS", "")))
    values["custom_words"] = tuple(dict.fromkeys(word for word in words if word))
    return Settings(**values)
