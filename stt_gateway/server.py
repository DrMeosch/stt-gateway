"""The speech engine process (stt_gateway.engine): started on demand for the model a request asks for, stopped
when idle or when another model is asked for, restarted after a failure. One model is loaded at a time."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import time
from typing import NamedTuple

import httpx
import numpy as np

from . import audio
from .audio import RATE
from .config import Model, Settings
from .pieces import Word

log = logging.getLogger("stt_gateway.server")

STOP_GRACE = 10.0  # seconds between SIGTERM and SIGKILL
WARM_UP_NOISE = 30.0  # loudness of the warm-up's noise: standard deviation in 16-bit sample values, about -60 dBFS
EXIT_GRACE = 1.0  # seconds to see whether the engine exited after a failed warm-up
# The engine now and then hears nothing at all in a request of speech, depending on the request's exact length
# to a hundredth of a second; a piece that came back without words although it holds speech is sent once more, this
# much shorter or longer (see transcribe.resend). A model that does not time its words gets this much silence before
# a piece that failed or came back without words (see transcribe.after_silence).
RESEND_SHIFT = round(0.5 * RATE)


def context(settings: Settings, model: Model) -> int:
    """The samples of real audio sent with a piece on each side. A model that does not time its words hears each
    piece alone: no word of the context could be told apart from the piece's own."""
    return round(settings.piece_context * RATE) if model.word_times else 0


def longest_request(settings: Settings, model: Model) -> int:
    """The most samples ever sent to the engine at once for `model`: the longest piece with its context, or, without
    context, with the silence before a piece sent once more."""
    piece = round(settings.piece_max * RATE)
    return piece + (2 * context(settings, model) if model.word_times else RESEND_SHIFT)


class Heard(NamedTuple):
    """What the engine heard in one request: the text, and its words with times from the start of the request
    (none from a model that does not time its words)."""

    text: str
    words: list[Word]


class ServerError(Exception):
    """The engine did not start or did not transcribe a piece."""


class StartFailed(ServerError):
    """The engine did not start."""


class NoAnswer(ServerError):
    """The engine did not answer a request in time: it may be stuck."""


class EngineServer:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._url = f"http://127.0.0.1:{settings.engine_port}"
        self._process: asyncio.subprocess.Process | None = None
        self._model: Model | None = None
        self._client = httpx.AsyncClient(base_url=self._url, timeout=settings.piece_timeout)
        self._idle_stop: asyncio.Task[None] | None = None
        self._stopping_idle = False

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    @property
    def model(self) -> Model | None:
        """The model of the running engine."""
        return self._model if self.running else None

    async def start(self, model: Model) -> None:
        """Start the engine for `model` unless it runs with it, wait until it answers, and warm it up. An engine
        running another model is stopped first, so only one model is ever loaded."""
        if self.model == model:
            return
        await self._launch(model)
        if not await self._warm_up(model):
            await self._launch(model)  # stops the stuck or exited engine first

    async def _launch(self, model: Model) -> None:
        """Start the engine for `model` and wait until it answers (its model is loaded)."""
        await self.stop()
        s = self._settings
        path = os.path.join(s.model_dir, model.file)
        args = [s.engine, "--model", path, "--host", "127.0.0.1", "--port", str(s.engine_port)]
        if s.engine_threads:
            args += ["--threads", str(s.engine_threads)]
        log.info("starting the engine for %s", model.id)
        began = time.monotonic()
        env = {**os.environ, "CUSTOM_WORDS": "\n".join(s.words_for(model))}
        try:
            self._process = await asyncio.create_subprocess_exec(*args, env=env)
        except OSError as e:
            raise StartFailed(f"the engine could not be started: {e}") from None
        self._model = model
        deadline = began + s.start_timeout
        while True:
            if self._process.returncode is not None:
                code = self._process.returncode
                self._process = None
                raise StartFailed(f"the engine exited with code {code} while starting (see the gateway log)")
            try:
                if (await self._client.get("/health", timeout=2.0)).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() > deadline:
                await self.stop()
                raise StartFailed(f"the engine did not answer within {s.start_timeout:g} s of its start")
            await asyncio.sleep(0.2)
        log.info("the engine is ready with %s after %.1f s", model.id, time.monotonic() - began)

    async def _warm_up(self, model: Model) -> bool:
        """Has the engine transcribe one longest request of `model` of quiet noise; whether the engine can be used
        now. Its memory grows to what the longest request it has heard needs and is never given back, so it takes all
        of it now, at the start, and never more later. A failed warm-up is logged and the engine used as it is, unless
        it did not answer or exited: then it must be started again (without a warm-up)."""
        began = time.monotonic()
        language = model.languages[0] if model.language_hint else None
        noise = np.random.default_rng(0).normal(0.0, WARM_UP_NOISE, longest_request(self._settings, model))
        try:
            await self._request(audio.wav(noise.round().astype(np.int16)), "warm-up.wav", language)
        except NoAnswer as e:
            log.warning("the engine's warm-up failed: %s; stopping it and starting it again without one", e)
            return False
        except ServerError as e:
            log.warning("the engine's warm-up failed: %s", e)
            if not await self._exited():
                return True
            log.warning("the engine exited during its warm-up; starting it again without one")
            return False
        log.info("the engine warmed up in %.1f s", time.monotonic() - began)
        return True

    async def _exited(self) -> bool:
        """Whether the engine has exited, or does within a moment."""
        process = self._process
        if process is None:
            return True
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(process.wait(), EXIT_GRACE)
        return process.returncode is not None

    async def stop(self) -> None:
        """Stop the engine and wait until its process has exited, so its memory is free."""
        process, self._process = self._process, None
        self._model = None
        if process is None or process.returncode is not None:
            return
        log.info("stopping the engine")
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), STOP_GRACE)
        except TimeoutError:
            process.kill()
            await process.wait()

    async def transcribe(self, wav: bytes, model: Model, language: str | None) -> Heard:
        """What `model` hears in one WAV piece (told `language` unless None). Starts the engine for the model if
        needed."""
        await self.start(model)
        return await self._request(wav, "piece.wav", language)

    async def _request(self, wav: bytes, name: str, language: str | None) -> Heard:
        """What the engine hears in the WAV file `wav`, uploaded under the file name `name`."""
        fields = {"response_format": "verbose_json", "timestamp_granularities[]": "word"}
        if language:
            fields["language"] = language
        try:
            response = await self._client.post(
                "/v1/audio/transcriptions", files={"file": (name, wav, "audio/wav")}, data=fields
            )
        except httpx.TimeoutException:
            raise NoAnswer(f"the engine did not answer within {self._settings.piece_timeout:g} s") from None
        except httpx.HTTPError as e:
            reason = "it exited" if not self.running else f"{type(e).__name__}: {e}"
            raise ServerError(f"the engine failed ({reason})") from None
        if response.status_code != 200:
            raise ServerError(f"the engine answered HTTP {response.status_code}: {response.text[:300]}")
        try:
            body = response.json()
            words = [Word(str(w["word"]).strip(), float(w["start"]), float(w["end"])) for w in body["words"]]
            return Heard(str(body["text"]), words)
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            raise ServerError(f"the engine answered without text and words: {response.text[:300]}") from None

    async def identify(self, wav: bytes, length: int) -> list[dict[str, float]]:
        """The probability of each language in each `length` samples of the WAV file `wav`, heard by the language
        model in an engine process of its own. It runs on the CPU and exits when done, so the speech model stays
        loaded beside it and the GPU has room for that one alone."""
        s = self._settings
        args = [s.engine, "--model", os.path.join(s.model_dir, s.language_model), "--identify", str(length)]
        if s.engine_threads:
            args += ["--threads", str(s.engine_threads)]
        try:
            process = await asyncio.create_subprocess_exec(
                *args,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "CUSTOM_WORDS": ""},
            )
        except OSError as e:
            raise ServerError(f"the engine could not be started: {e}") from None
        try:
            out, _ = await asyncio.wait_for(process.communicate(wav), s.piece_timeout)
        except TimeoutError:
            raise NoAnswer(f"the engine did not name the language within {s.piece_timeout:g} s") from None
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()
        if process.returncode != 0:
            raise ServerError(f"the engine exited with code {process.returncode} while naming the language")
        try:
            return [{str(code): float(p) for code, p in place.items()} for place in json.loads(out)]
        except (ValueError, TypeError, AttributeError):
            raise ServerError(f"the engine named no languages: {out[:300]!r}") from None

    async def busy(self) -> None:
        """A request began: the engine must not be stopped for being idle. Waits for a stop already under way."""
        task, self._idle_stop = self._idle_stop, None
        if task is None:
            return
        if not self._stopping_idle:
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def idle(self) -> None:
        """A request ended: stop the engine once it has been idle for the idle timeout."""
        await self.busy()
        if self.running:
            self._idle_stop = asyncio.get_running_loop().create_task(self._stop_when_idle())

    async def _stop_when_idle(self) -> None:
        await asyncio.sleep(self._settings.idle_timeout)
        log.info("the engine was idle for %g s", self._settings.idle_timeout)
        self._stopping_idle = True
        try:
            await self.stop()
        finally:
            self._stopping_idle = False
            self._idle_stop = None

    async def close(self) -> None:
        await self.busy()
        await self.stop()
        await self._client.aclose()
