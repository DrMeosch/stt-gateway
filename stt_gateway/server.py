"""The speech engine processes (stt_gateway.engine), one per loaded model: started on demand for the model a request
asks for, stopped when idle or when another model is asked for, restarted after a failure. A second one is loaded only
beside one that is in use, and only if the GPU has room for both."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Callable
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


class NoRoom(Exception):
    """A second engine cannot be loaded beside the one in use. Not a ServerError: trying again at once is no help."""


class EngineServer:
    """The engine process of one model."""

    def __init__(self, settings: Settings, model: Model, port: int) -> None:
        self._settings = settings
        self.model = model
        self._port = port
        self._process: asyncio.subprocess.Process | None = None
        self._client = httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=settings.piece_timeout)
        # Held to start or stop the engine and for each piece, so two requests take turns piece by piece and neither
        # sees the engine restarted under it.
        self.lock = asyncio.Lock()
        # The requests transcribing with it, and whether there are none.
        self.users = 0
        self.unused = asyncio.Event()
        self.unused.set()
        self.idle_stop: asyncio.Task[None] | None = None

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    async def start(self, needs: int = 0) -> None:
        """Start the engine, wait until it answers, and warm it up. It does not start on a GPU with less than `needs`
        MiB free."""
        await self._launch(needs)
        if not await self._warm_up():
            await self._launch(needs)  # stops the stuck or exited engine first

    async def _launch(self, needs: int) -> None:
        """Start the engine and wait until it answers (its model is loaded)."""
        await self.stop()
        s, model = self._settings, self.model
        path = os.path.join(s.model_dir, model.file)
        args = [s.engine, "--model", path, "--host", "127.0.0.1", "--port", str(self._port)]
        if s.engine_threads:
            args += ["--threads", str(s.engine_threads)]
        if needs:
            args += ["--needs", str(needs)]
        log.info("starting the engine for %s", model.id)
        began = time.monotonic()
        env = {**os.environ, "CUSTOM_WORDS": "\n".join(s.words_for(model))}
        try:
            self._process = await asyncio.create_subprocess_exec(*args, env=env)
        except OSError as e:
            raise StartFailed(f"the engine could not be started: {e}") from None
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

    async def _warm_up(self) -> bool:
        """Has the engine transcribe one longest request of its model of quiet noise; whether the engine can be used
        now. Its memory grows to what the longest request it has heard needs, so a GPU too full for that shows now, at
        the start, and not in the middle of a recording. A failed warm-up is logged and the engine used as it is, unless
        it did not answer or exited: then it must be started again (without a warm-up)."""
        began = time.monotonic()
        model = self.model
        language = model.languages[0] if model.language_hint else None
        noise = np.random.default_rng(0).normal(0.0, WARM_UP_NOISE, longest_request(self._settings, model))
        try:
            await self.request(audio.wav(noise.round().astype(np.int16)), "warm-up.wav", language)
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
        if process is None or process.returncode is not None:
            return
        log.info("stopping the engine of %s", self.model.id)
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), STOP_GRACE)
        except TimeoutError:
            process.kill()
            await process.wait()

    async def request(self, wav: bytes, name: str, language: str | None) -> Heard:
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

    async def close(self) -> None:
        if self.idle_stop is not None:
            self.idle_stop.cancel()
        async with self.lock:
            await self.stop()
        await self._client.aclose()


class Engine:
    """The use one request makes of the engine of its model."""

    def __init__(self, engines: Engines, server: EngineServer, beside: Callable[[], bool]) -> None:
        self._engines = engines
        self._server = server
        self._beside = beside

    async def transcribe(self, wav: bytes, language: str | None) -> Heard:
        """What the model hears in one WAV piece (told `language` unless None). Starts the engine if needed, and stops
        it after a failure, so the next piece goes to a fresh one."""
        async with self._server.lock:
            if not self._server.running:
                await self._engines.start(self._server, self._beside)
            try:
                return await self._server.request(wav, "piece.wav", language)
            except ServerError:
                await self._server.stop()
                raise


class Engines:
    """The engines of all served models."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._servers = {
            m.id: EngineServer(settings, m, settings.engine_port + i) for i, m in enumerate(settings.models)
        }
        # Held while an engine starts, so the next one sees the GPU memory this one took.
        self._starting = asyncio.Lock()

    @property
    def running(self) -> bool:
        return any(server.running for server in self._servers.values())

    @contextlib.asynccontextmanager
    async def use(self, model: Model, beside: Callable[[], bool]) -> AsyncIterator[Engine]:
        """The engine of `model` for one request; it is not stopped for another model or for being idle meanwhile.
        `beside` says, whenever an engine is started, whether the request then gets NoRoom where the one it runs
        beside would wait."""
        server = self._servers[model.id]
        server.users += 1
        server.unused.clear()
        try:
            yield Engine(self, server, beside)
        finally:
            server.users -= 1
            if not server.users:
                server.unused.set()
                if server.idle_stop is not None:
                    server.idle_stop.cancel()
                server.idle_stop = asyncio.create_task(self._stop_when_idle(server))

    async def start(self, server: EngineServer, beside: Callable[[], bool]) -> None:
        """Start an engine. When it cannot be loaded beside the one another request uses, a request that is `beside`
        that one gets NoRoom; the other one waits until that one, which is short, is done."""
        while not await self._start(server):
            if beside():
                raise NoRoom(f"no room for {server.model.id} beside the model in use")
            log.info("%s waits until the other request is done", server.model.id)
            for other in self._others(server):
                await other.unused.wait()

    def _others(self, server: EngineServer) -> list[EngineServer]:
        """The engines other requests use or are about to start."""
        return [s for s in self._servers.values() if s is not server and s.users]

    async def _start(self, server: EngineServer) -> bool:
        """Start an engine after stopping those not in use; False if that fails beside another one in use."""
        async with self._starting:
            for other in self._servers.values():
                if other is not server and not other.users:
                    async with other.lock:
                        await other.stop()
            others = self._others(server)
            if not others:
                await server.start()
                return True
            needs = server.model.gpu_memory + self._settings.gpu_reserve
            for other in others:
                # What the other engine may still take: all of its memory when it is not loaded (it is being
                # restarted), otherwise what it gave back between two pieces.
                needs += other.model.gpu_memory - (other.model.gpu_memory_idle if other.running else 0)
            try:
                await server.start(needs)
                return True
            except StartFailed as e:
                log.warning("%s could not be loaded beside another model: %s", server.model.id, e)
                return False

    async def identify(self, wav: bytes, length: int) -> list[dict[str, float]]:
        """The probability of each language in each `length` samples of the WAV file `wav`, heard by the language
        model in an engine process of its own. It runs on the CPU and exits when done, so it takes no GPU memory
        from the speech models."""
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

    async def _stop_when_idle(self, server: EngineServer) -> None:
        await asyncio.sleep(self._settings.idle_timeout)
        server.idle_stop = None  # from here on it is not cancelled: a stop is never left half done
        async with server.lock:
            if not server.users and server.running:
                log.info("the engine of %s was idle for %g s", server.model.id, self._settings.idle_timeout)
                await server.stop()

    async def close(self) -> None:
        for server in self._servers.values():
            await server.close()
