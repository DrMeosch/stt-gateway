"""A short request beside another one: it is transcribed too when there is room, and never harms the other."""

import asyncio
import os

import numpy as np
import pytest

from stt_gateway.config import AUTO, Model

from .conftest import s, speech

pytestmark = pytest.mark.anyio

BIG = Model("big", "big.gguf", ("en",), False, False, gpu_memory=800, gpu_memory_idle=700)
SMALL = Model("small", "small.gguf", ("ru",), False, False, gpu_memory=300, gpu_memory_idle=290)
MODELS = (BIG, SMALL)


def talk(total: float) -> tuple[np.ndarray, str]:
    samples, names = speech([(t + 0.2, t + 0.6) for t in range(int(total))], total)
    return samples, " ".join(names)


LONG, LONG_TEXT = talk(100)
SHORT, SHORT_TEXT = talk(5)


def make(gateway_factory, **overrides):
    return gateway_factory(**{"models": MODELS, "beside_max_audio": 10.0, **overrides})


async def until(g, kind: str, count: int = 1) -> None:
    async with asyncio.timeout(20):
        while len(g.events(kind)) < count:
            await asyncio.sleep(0.02)


async def begin(g, model: Model = SMALL) -> asyncio.Task:
    """A long request that is at its second piece."""
    task = asyncio.create_task(g.transcribe(LONG, model=model.id))
    await until(g, "request", 2)
    return task


def loaded(g, kind: str = "start") -> list[str]:
    return [os.path.basename(e["model"]) for e in g.events(kind)]


def ok(r, text: str) -> bool:
    return (r.status_code, r.json().get("text")) == (200, text)


async def test_a_short_request_for_another_model_is_transcribed_beside_a_long_one(gateway_factory):
    g = make(gateway_factory)
    g.steer(delay=0.3, gpu_free=810)  # what it takes, and what the other may take back
    first = await begin(g)
    assert ok(await g.transcribe(SHORT, model=BIG.id), SHORT_TEXT)
    assert not first.done()
    assert ok(await first, LONG_TEXT)
    assert loaded(g) == [SMALL.file, BIG.file]


async def test_a_short_request_for_the_same_model_takes_turns_on_the_loaded_engine(gateway_factory):
    g = make(gateway_factory)
    g.steer(delay=0.3, gpu_free=0)
    first = await begin(g)
    assert ok(await g.transcribe(SHORT, model=SMALL.id), SHORT_TEXT)
    assert not first.done()
    assert ok(await first, LONG_TEXT)
    assert loaded(g) == [SMALL.file]


async def test_without_room_the_short_request_is_refused_and_the_long_one_goes_on(gateway_factory):
    g = make(gateway_factory, gpu_reserve=1)
    g.steer(delay=0.3, gpu_free=810)
    first = await begin(g)
    refused = await g.transcribe(SHORT, model=BIG.id)
    assert (refused.status_code, refused.json()["error"]["code"]) == (429, "busy")
    assert refused.headers["Retry-After"] == str(g.settings.retry_after)
    assert ok(await first, LONG_TEXT)
    assert (loaded(g), loaded(g, "no_room")) == ([SMALL.file], [BIG.file])


async def test_only_one_request_and_only_a_short_one_is_taken_beside_another(gateway_factory):
    g = make(gateway_factory)
    g.steer(delay=0.5)
    first = await begin(g)
    too_long = await g.transcribe(talk(12)[0], model=SMALL.id)
    assert (too_long.status_code, too_long.json()["error"]["code"]) == (429, "busy")
    # Callers take these words, those of audio_too_long, for a refusal for good.
    assert "longer than" not in too_long.text
    second = asyncio.create_task(g.transcribe(SHORT, model=SMALL.id))
    await asyncio.sleep(0.2)
    assert (await g.transcribe(SHORT, model=SMALL.id)).status_code == 429
    assert ok(await second, SHORT_TEXT)
    assert ok(await first, LONG_TEXT)


async def test_an_upload_of_unknown_size_is_not_taken_beside_another(gateway_factory):
    g = make(gateway_factory)
    g.steer(delay=0.3)
    first = await begin(g)

    async def chunks():
        yield b"--b\r\n"

    headers = {"Content-Type": "multipart/form-data; boundary=b"}
    r = await g.client.post("/v1/audio/transcriptions", content=chunks(), headers=headers)
    assert r.status_code == 429
    assert ok(await first, LONG_TEXT)


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.id)
async def test_a_failure_of_the_short_request_leaves_the_long_one_alone(gateway_factory, model):
    g = make(gateway_factory)
    g.steer(delay=0.3)
    first = await begin(g)
    g.steer(delay=0.3, fail={"3": "crash", "4": "crash"})
    second = await g.transcribe(SHORT, model=model.id)
    # Whichever pieces the crashes hit, none is hit twice for the long one.
    assert second.status_code in (200, 502)
    assert ok(await first, LONG_TEXT)


async def test_the_long_request_waits_for_the_short_one_when_its_model_finds_no_room(gateway_factory):
    g = make(gateway_factory)
    g.steer(fail_identify={"1": "crash"}, languages={"w2050": {"ru": 1.0}}, gpu_free=0, delay=1.0)
    # The long one still listens for its language when the short one loads its model.
    first = asyncio.create_task(g.transcribe(np.full(s(30), 2050, dtype=np.int16), model=AUTO))
    await until(g, "identify")
    second = await g.transcribe(SHORT, model=BIG.id)
    assert ok(second, SHORT_TEXT)
    assert (await first).status_code == 200
    # Refused beside the short one's model, and loaded once that one was done and stopped.
    assert loaded(g, "no_room") == [SMALL.file]
    assert loaded(g) == [BIG.file, SMALL.file]


async def test_a_second_model_stays_loaded_until_it_is_idle(gateway_factory):
    g = make(gateway_factory, idle_timeout=1.0)
    g.steer(delay=0.3)
    first = await begin(g)
    for _ in range(2):
        assert ok(await g.transcribe(SHORT, model=BIG.id), SHORT_TEXT)
    assert loaded(g) == [SMALL.file, BIG.file]
    assert ok(await first, LONG_TEXT)
    await asyncio.sleep(1.8)
    assert not g.running
    assert sorted(loaded(g, "exit")) == [BIG.file, SMALL.file]


async def test_a_model_loads_only_after_an_idle_stop_under_way_is_done(gateway_factory):
    g = make(gateway_factory, idle_timeout=0.2)
    g.steer(exit_delay=1.0)
    assert ok(await g.transcribe(SHORT, model=SMALL.id), SHORT_TEXT)
    async with asyncio.timeout(20):
        while g.running:  # until the idle stop has begun
            await asyncio.sleep(0.02)
    assert ok(await g.transcribe(SHORT, model=BIG.id), SHORT_TEXT)
    order = [(e["event"], os.path.basename(e["model"])) for e in g.events() if e["event"] in ("start", "exit")]
    assert order[:3] == [("start", SMALL.file), ("exit", SMALL.file), ("start", BIG.file)]
