"""The engine process's own code, without a model: the words it makes and its HTTP protocol."""

import io
import json
import sys
import threading
import wave
from http.server import HTTPServer
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from stt_gateway import engine
from stt_gateway.audio import wav


def timed(*items: tuple[str, int, int]) -> list[SimpleNamespace]:
    return [SimpleNamespace(text=text, t0_ms=t0, t1_ms=t1) for text, t0, t1 in items]


def test_words_are_taken_as_they_are_when_the_model_times_words():
    result = SimpleNamespace(words=timed((" Hello", 80, 400), ("world.", 480, 920)), tokens=timed(("▁x", 0, 40)))
    assert engine.words_of(result) == [
        {"word": "Hello", "start": 0.08, "end": 0.4},
        {"word": "world.", "start": 0.48, "end": 0.92},
    ]


def test_words_are_made_of_tokens_when_the_model_times_only_tokens():
    tokens = timed(
        ("▁При", 0, 40), ("вет", 80, 120), (",", 120, 160), ("▁мир", 400, 440), ("▁", 500, 540), ("!", 560, 600)
    )
    result = SimpleNamespace(words=[], tokens=tokens)
    assert engine.words_of(result) == [
        {"word": "Привет,", "start": 0.0, "end": 0.16},
        {"word": "мир!", "start": 0.4, "end": 0.6},
    ]


def test_a_lone_word_mark_starts_the_word_of_the_next_token():
    tokens = [("▁мо", 1040, 1080), ("ей", 1200, 1240), ("▁", 1360, 1400), ("ца", 1400, 1440), ("ри", 1520, 1560)]
    assert engine.join_tokens(tokens) == [("моей", 1040, 1240), ("цари", 1360, 1560)]
    tokens = [("▁я", 0, 40), ("▁", 80, 120), ("▁", 120, 160), ("пи", 160, 200), ("сал", 240, 280)]
    assert engine.join_tokens(tokens) == [("я", 0, 40), ("писал", 80, 280)]


def test_tokens_before_the_first_word_mark_start_a_word():
    assert engine.join_tokens([("a", 0, 40), ("b", 40, 80), (" c", 120, 160)]) == [("ab", 0, 80), ("c", 120, 160)]
    assert engine.join_tokens([]) == []


def test_the_language_is_named_for_each_stretch_on_the_cpu(monkeypatch, capsys):
    heard = []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def run(self, pcm):
            heard.append(len(pcm))
            return SimpleNamespace(candidates=(SimpleNamespace(code="de", p=0.75), SimpleNamespace(code="en", p=0.25)))

    class Model(Session):
        def __init__(self, path, backend):
            assert (path, backend) == ("lang.gguf", "cpu")

        def langid_session(self, n_threads):
            assert n_threads == 2
            return Session()

    monkeypatch.setitem(sys.modules, "transcribe_cpp", SimpleNamespace(Model=Model))
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(wav(np.zeros(2500, dtype=np.int16)))))
    monkeypatch.setattr(sys, "argv", ["engine", "--model", "lang.gguf", "--threads", "2", "--identify", "1000"])
    engine.main()
    assert json.loads(capsys.readouterr().out) == [{"de": 0.75, "en": 0.25}] * 3
    assert heard == [1000, 1000, 500]


def test_every_request_gives_the_model_the_custom_words(monkeypatch):
    runs, engines = [], []

    class Session:
        def run(self, pcm, **options):
            runs.append(options)
            return SimpleNamespace(text="", words=[], tokens=[])

    class Model:
        backend, device = "cpu", SimpleNamespace(name="CPU", description="")

        def __init__(self, path):
            pass

        def session(self, n_threads):
            return Session()

    monkeypatch.setitem(sys.modules, "transcribe_cpp", SimpleNamespace(Model=Model))
    monkeypatch.setattr(engine, "handler", engines.append)
    monkeypatch.setattr(engine, "HTTPServer", lambda *_: SimpleNamespace(serve_forever=lambda: None))
    monkeypatch.setenv("CUSTOM_WORDS", "-a b\ncab")
    monkeypatch.setattr(sys, "argv", ["engine", "--model", "model.gguf"])
    engine.main()
    (loaded,) = engines
    for _ in range(2):
        loaded.transcribe(np.zeros(160, dtype=np.float32), None)
    assert [run["vocabulary"] for run in runs] == [["-a b", "cab"]] * 2


def stereo_wav(frames: int) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(bytes(4 * frames))
    return out.getvalue()


class StubEngine:
    def __init__(self) -> None:
        self.heard: list[tuple[int, str | None]] = []

    def transcribe(self, pcm: np.ndarray, language: str | None) -> dict:
        self.heard.append((len(pcm), language))
        if language == "xx":
            raise RuntimeError("the native engine failed")
        return {"text": "hi", "words": [{"word": "hi", "start": 0.0, "end": 0.5}]}


@pytest.fixture
def served():
    stub = StubEngine()
    server = HTTPServer(("127.0.0.1", 0), engine.handler(stub))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    with httpx.Client(base_url=f"http://127.0.0.1:{server.server_port}") as client:
        yield client, stub
    server.shutdown()
    server.server_close()


def test_the_engine_answers_health_and_transcriptions(served):
    client, stub = served
    assert client.get("/health").status_code == 200
    samples = np.zeros(1600, dtype=np.int16)
    r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", wav(samples))}, data={"language": "de"})
    assert r.status_code == 200
    assert r.json() == {"text": "hi", "words": [{"word": "hi", "start": 0.0, "end": 0.5}]}
    r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", wav(samples))})
    assert r.status_code == 200
    assert stub.heard == [(1600, "de"), (1600, None)]


def test_the_engine_refuses_what_is_not_a_16_khz_mono_wav_and_reports_its_failures(served):
    client, stub = served
    r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"not a wav")})
    assert r.status_code == 400
    r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", stereo_wav(1600))})
    assert r.status_code == 400
    short = wav(np.zeros(160, dtype=np.int16))
    r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", short)}, data={"language": "xx"})
    assert r.status_code == 500
    assert "the native engine failed" in r.json()["error"]["message"]
    assert client.get("/nowhere").status_code == 404
    assert stub.heard == [(160, "xx")]


@pytest.mark.parametrize(
    ("devices", "lacks"),
    [
        ([("cpu", 100, 0), ("gpu", 2048, 999)], True),
        ([("cpu", 100, 0), ("gpu", 2048, 1000)], False),
        ([("cpu", 100, 0)], False),
        ([("gpu", 0, 0)], False),  # does not report its memory
    ],
)
def test_a_model_is_not_loaded_on_a_gpu_without_room_for_it(monkeypatch, devices, lacks):
    found = [
        SimpleNamespace(name=kind, device_type=kind, memory_total=total << 20, memory_free=free << 20)
        for kind, total, free in devices
    ]
    monkeypatch.setitem(sys.modules, "transcribe_cpp", SimpleNamespace(backends=lambda: found))
    assert engine.lacks_memory(1000) is lacks
