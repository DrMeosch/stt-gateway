"""How an upload is taken in, over a real connection: the limits on its size and time, and what it holds meanwhile."""

import asyncio
import contextlib
import errno
import os
import shutil
import socket
import tempfile
from pathlib import Path

import httpx
import numpy as np
import pytest
import uvicorn

from stt_gateway.audio import wav

from .conftest import free_ports, s, speech

pytestmark = pytest.mark.anyio

PATH = "/v1/audio/transcriptions"
SAMPLES, NAMES = speech([(0.5, 0.9), (1.5, 1.9)], 3.0)
HEAD = b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'
TAIL = b"\r\n--b--\r\n"
FORM = {"Content-Type": "multipart/form-data; boundary=b"}
BODY = HEAD + wav(SAMPLES) + TAIL
LARGE = HEAD + wav(np.zeros(s(60), dtype=np.int16)) + TAIL  # 1.9 MB, more than is kept in memory


@pytest.fixture(autouse=True)
def tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "uploads"
    path.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(path))
    return path


def on_disk(tmp: Path) -> list[str]:
    """The files in the temporary directory, also those without a name that are still open."""
    links = []
    for fd in os.listdir("/proc/self/fd"):
        with contextlib.suppress(OSError):
            links.append(os.readlink(f"/proc/self/fd/{fd}"))
    return [*os.listdir(tmp), *(link for link in links if link.startswith(str(tmp)))]


@contextlib.asynccontextmanager
async def served(g):
    """A client of the gateway `g` listening on a port."""
    port = free_ports(1)
    server = uvicorn.Server(uvicorn.Config(g.app, host="127.0.0.1", port=port, log_config=None))
    task = asyncio.create_task(server.serve())
    async with asyncio.timeout(20):
        while not server.started:
            await asyncio.sleep(0.02)
    try:
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=60.0) as client:
            yield client
    finally:
        server.should_exit = True
        await task


class Slow:
    """An upload that stops after its first part until it is finished."""

    def __init__(self, client: httpx.AsyncClient, body: bytes = BODY, sent: int = 1000, **headers: str) -> None:
        self.waiting, self._go_on = asyncio.Event(), asyncio.Event()

        async def parts():
            yield body[:sent]
            self.waiting.set()
            await self._go_on.wait()
            yield body[sent:]

        headers = {**FORM, "Content-Length": str(len(body)), **headers}
        self.response = asyncio.create_task(client.post(PATH, content=parts(), headers=headers))

    async def finish(self) -> httpx.Response:
        self._go_on.set()
        return await self.response


async def slow(client: httpx.AsyncClient, *args, **headers) -> Slow:
    upload = Slow(client, *args, **headers)
    await asyncio.wait_for(upload.waiting.wait(), 20)
    await asyncio.sleep(0.2)  # until the gateway has read it
    return upload


def lines(headers: dict[str, str]) -> str:
    return "".join(f"{name}: {value}\r\n" for name, value in headers.items())


def refused(r: httpx.Response) -> tuple[int, str]:
    return r.status_code, r.json()["error"]["code"]


async def test_slow_uploads_do_not_keep_others_out(gateway_factory):
    g = gateway_factory()
    async with served(g) as client:
        uploads = [await slow(client) for _ in range(3)]
        r = await client.post(PATH, content=BODY, headers=FORM)
        assert (r.status_code, r.json()) == (200, {"text": " ".join(NAMES)})
        for upload in uploads:
            assert (await upload.finish()).status_code == 200


@pytest.mark.parametrize("small_upload", [False, True], ids=["large upload", "long audio"])
@pytest.mark.parametrize("other_is_long", [False, True], ids=["beside a short one", "beside a long one"])
async def test_a_long_upload_that_ends_while_another_is_transcribed(gateway_factory, small_upload, other_is_long):
    limits = {"beside_max_upload": len(LARGE)} if small_upload else {"beside_max_upload": len(BODY)}
    g = gateway_factory(beside_max_audio=10.0, **limits)
    g.steer(delay=1.0)
    long = HEAD + wav(np.concatenate([SAMPLES, np.zeros(s(20), dtype=np.int16)])) + TAIL
    async with served(g) as client:
        late = await slow(client, long)
        other = asyncio.create_task(client.post(PATH, content=long if other_is_long else BODY, headers=FORM))
        while not g.events("request"):
            await asyncio.sleep(0.02)
        r = await late.finish()
        if other_is_long:
            assert refused(r) == (429, "busy")
        else:
            assert (r.status_code, r.json()) == (200, {"text": " ".join(NAMES)})
        assert (await other).status_code == 200


@pytest.mark.parametrize("announced", [True, False])
async def test_an_upload_the_disk_has_no_room_for_is_refused_and_leaves_nothing(
    gateway_factory, tmp, monkeypatch, announced
):
    def full(*_):
        raise OSError(errno.ENOSPC, "No space left on device")

    async def parts():
        yield LARGE

    g = gateway_factory(max_upload=len(LARGE))
    async with served(g) as client:
        with monkeypatch.context() as patched:
            if announced:
                patched.setattr(shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(len(LARGE), 0, len(LARGE) - 1))
            else:
                patched.setattr(tempfile.SpooledTemporaryFile, "write", full)
            for _ in range(3):  # more than may be stored at once: each gives its space back
                r = await client.post(PATH, content=LARGE if announced else parts(), headers=FORM)
                assert refused(r) == (429, "no_disk_space")
                assert on_disk(tmp) == []
        assert (await client.post(PATH, content=LARGE, headers=FORM)).status_code == 200


@pytest.mark.parametrize("broken_off", [False, True], ids=["finished", "broken off"])
async def test_announced_uploads_together_do_not_overfill_the_disk(gateway_factory, tmp, monkeypatch, broken_off):
    free = len(LARGE) * 3 // 2  # room for one of them
    monkeypatch.setattr(shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(free, 0, free))
    g = gateway_factory(beside_max_upload=len(BODY))
    async with served(g) as client:
        first = await slow(client, LARGE)
        with socket.create_connection((client.base_url.host, client.base_url.port), timeout=10) as raw:
            headers = lines({**FORM, "Content-Length": str(len(LARGE))})
            raw.sendall(f"POST {PATH} HTTP/1.1\r\nHost: x\r\n{headers}\r\n".encode())  # and nothing of it
            answer = await asyncio.to_thread(raw.recv, 1000)
        assert answer.startswith(b"HTTP/1.1 429 ")
        assert (await client.post(PATH, content=BODY, headers=FORM)).status_code == 200
        if broken_off:
            first.response.cancel()
            async with asyncio.timeout(5):
                while on_disk(tmp):
                    await asyncio.sleep(0.02)
            await asyncio.sleep(0.2)
        else:
            assert (await first.finish()).status_code == 200
        assert (await client.post(PATH, content=LARGE, headers=FORM)).status_code == 200


async def test_an_upload_read_while_another_began_transcribing_is_refused_as_busy(gateway_factory, tmp):
    g = gateway_factory(beside_max_upload=1000)
    g.steer(delay=1.5)
    async with served(g) as client:
        late = await slow(client)
        first = asyncio.create_task(client.post(PATH, content=BODY, headers=FORM))
        while not g.events("request"):
            await asyncio.sleep(0.02)
        r = await late.finish()
        assert refused(r) == (429, "busy")
        assert r.headers["Retry-After"] == str(g.settings.retry_after)
        assert on_disk(tmp) == []  # neither the refused upload nor the one being transcribed
        assert (await first).status_code == 200


async def test_a_busy_gateway_refuses_a_large_upload_before_reading_it(gateway_factory):
    g = gateway_factory(beside_max_upload=1000)
    g.steer(delay=1.5)
    async with served(g) as client:
        first = asyncio.create_task(client.post(PATH, content=BODY, headers=FORM))
        while not g.events("request"):
            await asyncio.sleep(0.02)
        upload = Slow(client)
        async with asyncio.timeout(1):
            await upload.waiting.wait()
            await asyncio.sleep(0.2)
        assert not first.done()
        assert refused(await upload.finish()) == (429, "busy")
        # One that is never taken gets the answer that says so, also now.
        huge = {**FORM, "Content-Length": str(g.settings.max_upload + 1)}
        with socket.create_connection((client.base_url.host, client.base_url.port), timeout=10) as raw:
            raw.sendall(f"POST {PATH} HTTP/1.1\r\nHost: x\r\n{lines(huge)}\r\n".encode())
            answer = await asyncio.to_thread(raw.recv, 100)
        assert answer.startswith(b"HTTP/1.1 413 ")
        assert (await first).status_code == 200


@pytest.mark.parametrize("announced", [True, False])
async def test_an_upload_over_the_limit_is_refused_and_leaves_nothing(gateway_factory, tmp, announced):
    g = gateway_factory(max_upload=len(LARGE) - 1)

    async def parts():
        for i in range(0, len(LARGE), 100_000):
            yield LARGE[i : i + 100_000]

    async with served(g) as client:
        r = await client.post(PATH, content=LARGE if announced else parts(), headers=FORM)
        assert refused(r) == (413, "upload_too_large")
        assert on_disk(tmp) == []
        assert g.events() == []
    # The same size is taken once the limit allows it.
    g = gateway_factory(max_upload=len(LARGE))
    async with served(g) as client:
        assert (await client.post(PATH, content=LARGE, headers=FORM)).status_code == 200


async def test_an_upload_that_takes_too_long_is_ended(gateway_factory, tmp):
    g = gateway_factory(upload_timeout=1.0)
    async with served(g) as client:
        reader, writer = await asyncio.open_connection(client.base_url.host, client.base_url.port)
        headers = lines({**FORM, "Content-Length": str(len(LARGE))})
        writer.write(f"POST {PATH} HTTP/1.1\r\nHost: x\r\n{headers}\r\n".encode() + LARGE[:1_500_000])
        await writer.drain()
        await asyncio.sleep(0.4)
        assert on_disk(tmp)
        answer = await asyncio.wait_for(reader.read(), 10)  # to the end: the connection is closed
        assert answer.startswith(b"HTTP/1.1 408 ")
        assert b'"code":"upload_timeout"' in answer
        assert on_disk(tmp) == []
        writer.close()


async def test_an_upload_broken_off_leaves_nothing_and_is_logged(gateway_factory, tmp, caplog):
    g = gateway_factory(max_upload=len(LARGE))
    async with served(g) as client:
        for _ in range(3):  # more than may be stored at once: each gives its space back
            upload = await slow(client, LARGE, 1_500_000)
            assert on_disk(tmp)
            upload.response.cancel()
            async with asyncio.timeout(5):
                while on_disk(tmp):
                    await asyncio.sleep(0.02)
        assert (await client.post(PATH, content=LARGE, headers=FORM)).status_code == 200
    assert [r.getMessage() for r in caplog.records if "upload_incomplete" in r.getMessage()]
    assert not [r for r in caplog.records if r.levelname == "ERROR"]


async def test_the_uploads_together_take_no_more_than_twice_the_limit(gateway_factory):
    g = gateway_factory(max_upload=len(LARGE))
    async with served(g) as client:
        held = [await slow(client, LARGE, 1_500_000) for _ in range(2)]
        assert refused(await client.post(PATH, content=LARGE, headers=FORM)) == (429, "busy")
        # A short one still fits beside them.
        assert (await client.post(PATH, content=BODY, headers=FORM)).status_code == 200
        for upload in held:
            assert (await upload.finish()).status_code == 200
