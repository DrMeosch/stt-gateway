"""The parakeet-server process: started on demand, stopped when idle, restarted after a failure."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time

import httpx
import numpy as np

from . import audio
from .audio import RATE
from .config import Settings
from .pieces import Word

log = logging.getLogger("stt_gateway.server")

STOP_GRACE = 10.0  # seconds between SIGTERM and SIGKILL
WARM_UP_NOISE = 30.0  # loudness of the warm-up's noise: standard deviation in 16-bit sample values, about -60 dBFS
EXIT_GRACE = 1.0  # seconds to see whether parakeet-server exited after a failed warm-up


def longest_request(settings: Settings) -> int:
    """The most samples ever sent to parakeet-server at once: the longest piece with its context."""
    return round(settings.piece_max * RATE) + 2 * round(settings.piece_context * RATE)


class ServerError(Exception):
    """parakeet-server did not start or did not transcribe a piece."""


class ParakeetServer:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._url = f"http://127.0.0.1:{settings.parakeet_port}"
        self._process: asyncio.subprocess.Process | None = None
        self._client = httpx.AsyncClient(base_url=self._url, timeout=settings.piece_timeout)
        self._idle_stop: asyncio.Task[None] | None = None
        self._stopping_idle = False
        noise = np.random.default_rng(0).normal(0.0, WARM_UP_NOISE, longest_request(settings))
        self._warm_up_wav = audio.wav(noise.round().astype(np.int16))

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.returncode is None

    async def start(self) -> None:
        """Start parakeet-server unless it runs, wait until it answers, and warm it up."""
        if self.running:
            return
        await self._launch()
        if await self._warm_up() or not await self._exited():
            return
        log.warning("parakeet-server exited during its warm-up; starting it again without one")
        await self._launch()

    async def _launch(self) -> None:
        """Start parakeet-server and wait until it answers."""
        await self.stop()
        s = self._settings
        args = [s.parakeet_server, "--model", s.model_path, "--host", "127.0.0.1", "--port", str(s.parakeet_port)]
        if s.parakeet_threads:
            args += ["--threads", str(s.parakeet_threads)]
        log.info("starting parakeet-server")
        began = time.monotonic()
        try:
            self._process = await asyncio.create_subprocess_exec(*args)
        except OSError as e:
            raise ServerError(f"parakeet-server could not be started: {e}") from None
        deadline = began + s.start_timeout
        while True:
            if self._process.returncode is not None:
                code = self._process.returncode
                self._process = None
                raise ServerError(f"parakeet-server exited with code {code} while starting (see the gateway log)")
            try:
                if (await self._client.get("/health", timeout=2.0)).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.monotonic() > deadline:
                await self.stop()
                raise ServerError(f"parakeet-server did not answer within {s.start_timeout:g} s of its start")
            await asyncio.sleep(0.2)
        log.info("parakeet-server is ready after %.1f s", time.monotonic() - began)

    async def _warm_up(self) -> bool:
        """Has the server transcribe one longest request of quiet noise; whether it did. Its memory grows to what the
        longest request it has heard needs and is never given back, so it takes all of it now, at the start, and
        never more later. A failure is logged and the server is used as it is."""
        began = time.monotonic()
        try:
            await self._request(self._warm_up_wav, "warm-up.wav")
        except ServerError as e:
            log.warning("parakeet-server warm-up failed: %s", e)
            return False
        log.info("parakeet-server warmed up in %.1f s", time.monotonic() - began)
        return True

    async def _exited(self) -> bool:
        """Whether parakeet-server has exited, or does within a moment."""
        process = self._process
        if process is None:
            return True
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(process.wait(), EXIT_GRACE)
        return process.returncode is not None

    async def stop(self) -> None:
        process, self._process = self._process, None
        if process is None or process.returncode is not None:
            return
        log.info("stopping parakeet-server")
        process.terminate()
        try:
            await asyncio.wait_for(process.wait(), STOP_GRACE)
        except TimeoutError:
            process.kill()
            await process.wait()

    async def transcribe(self, wav: bytes) -> list[Word]:
        """The words of one WAV piece, with times from its start. Starts the server if needed."""
        await self.start()
        return await self._request(wav, "piece.wav")

    async def _request(self, wav: bytes, name: str) -> list[Word]:
        """The words parakeet-server hears in the WAV file `wav`, uploaded under the file name `name`."""
        try:
            response = await self._client.post(
                "/v1/audio/transcriptions",
                files={"file": (name, wav, "audio/wav")},
                data={"response_format": "verbose_json", "timestamp_granularities[]": "word"},
            )
        except httpx.TimeoutException:
            raise ServerError(f"parakeet-server did not answer within {self._settings.piece_timeout:g} s") from None
        except httpx.HTTPError as e:
            reason = "it exited" if not self.running else f"{type(e).__name__}: {e}"
            raise ServerError(f"parakeet-server failed ({reason})") from None
        if response.status_code != 200:
            raise ServerError(f"parakeet-server answered HTTP {response.status_code}: {response.text[:300]}")
        try:
            words = response.json()["words"]
            return [Word(str(w["word"]).strip(), float(w["start"]), float(w["end"])) for w in words]
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            raise ServerError(f"parakeet-server answered without word timestamps: {response.text[:300]}") from None

    async def busy(self) -> None:
        """A request began: the server must not be stopped for being idle. Waits for a stop already under way."""
        task, self._idle_stop = self._idle_stop, None
        if task is None:
            return
        if not self._stopping_idle:
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    async def idle(self) -> None:
        """A request ended: stop the server once it has been idle for the idle timeout."""
        await self.busy()
        if self.running:
            self._idle_stop = asyncio.get_running_loop().create_task(self._stop_when_idle())

    async def _stop_when_idle(self) -> None:
        await asyncio.sleep(self._settings.idle_timeout)
        log.info("parakeet-server idle for %g s", self._settings.idle_timeout)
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
