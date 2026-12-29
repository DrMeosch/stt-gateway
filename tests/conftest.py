from __future__ import annotations

import contextlib
import json
import os
import socket
import sys
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, replace
from pathlib import Path

import httpx
import numpy as np
import pytest

from stt_gateway import config
from stt_gateway.app import create_app
from stt_gateway.audio import RATE, wav

STUB = Path(__file__).with_name("fake_engine.py")
LOUD = 1000


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def free_ports(count: int) -> int:
    """The first of `count` free ports in a row."""
    while True:
        with contextlib.ExitStack() as stack, contextlib.suppress(OSError, OverflowError):
            first = stack.enter_context(socket.socket())
            first.bind(("127.0.0.1", 0))
            port = first.getsockname()[1]
            for i in range(1, count):
                stack.enter_context(socket.socket()).bind(("127.0.0.1", port + i))
            return port


def s(seconds: float) -> int:
    """Samples in `seconds`."""
    return round(seconds * RATE)


def speech(words: list[tuple[float, float]], total: float) -> tuple[np.ndarray, list[str]]:
    """Audio of `total` seconds that the fake server hears as one word per (start, end), and those words.
    Each word is a square wave of its own amplitude, which names it."""
    samples = np.zeros(s(total), dtype=np.int16)
    names = []
    for i, (start, end) in enumerate(words):
        amplitude = 2000 + 50 * i
        n = s(end) - s(start)
        wave = np.where((np.arange(n) // 40) % 2 == 0, amplitude, -amplitude).astype(np.int16)
        samples[s(start) : s(end)] = wave
        names.append(f"w{amplitude}")
    return samples, names


def energy_vad(samples: np.ndarray) -> list[tuple[int, int]]:
    """Speech segments wherever the audio is loud (stands in for Silero VAD, which hears no speech in tones)."""
    loud = np.abs(samples.astype(np.int32)) >= LOUD
    edges = np.flatnonzero(np.diff(np.concatenate([[0], loud.astype(np.int8), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


@dataclass
class Gateway:
    client: httpx.AsyncClient
    app: object
    settings: config.Settings
    state: Path

    def events(self, kind: str | None = None) -> list[dict]:
        path = self.state / "events.jsonl"
        if not path.exists():
            return []
        found = [json.loads(line) for line in path.read_text().splitlines()]
        return [e for e in found if kind is None or e["event"] == kind]

    def kinds(self) -> list[str]:
        """The kinds of the events in order, without the engines' exits."""
        return [e["event"] for e in self.events() if e["event"] != "exit"]

    def steer(self, **control: object) -> None:
        (self.state / "control.json").write_text(json.dumps(control))

    @property
    def running(self) -> bool:
        return self.app.state.engines.running

    async def transcribe(self, samples: np.ndarray, **fields: str | list[str]) -> httpx.Response:
        return await self.client.post("/v1/audio/transcriptions", files={"file": ("a.wav", wav(samples))}, data=fields)


@pytest.fixture
async def gateway_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Callable[..., Gateway]]:
    """Makes gateways with the fake engine and the given setting overrides."""
    state = tmp_path / "fake"
    state.mkdir()
    monkeypatch.setenv("FAKE_ENGINE_DIR", str(state))
    launcher = tmp_path / "stt-engine"
    launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{STUB}" "$@"\n')
    launcher.chmod(0o755)
    made: list[Gateway] = []

    def make(vad: Callable[[np.ndarray], list[tuple[int, int]]] = energy_vad, **overrides: object) -> Gateway:
        fake = {
            "engine": str(launcher),
            "model_dir": "/models",
            "engine_port": free_ports(len(overrides.get("models", config.MODELS))),
            "start_timeout": 20.0,
            "piece_timeout": 10.0,
            # Piece sizes of the tests' own, not the configured ones.
            "piece_target": 20.0,
            "piece_max": 30.0,
            "piece_min": 5.0,
            "piece_context": 2.0,
        }
        settings = replace(config.load({"FFMPEG": os.environ.get("FFMPEG", "")}), **{**fake, **overrides})
        app = create_app(settings, vad=vad)
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway", timeout=120.0)
        gateway = Gateway(client, app, settings, state)
        made.append(gateway)
        return gateway

    yield make
    for gateway in made:
        await gateway.client.aclose()
        await gateway.app.state.engines.close()
