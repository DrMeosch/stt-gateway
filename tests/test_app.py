import asyncio
import io
import os
import subprocess
import threading
import time
import wave

import numpy as np
import pytest

from stt_gateway import audio, cleanup, pieces
from stt_gateway.config import AUTO
from stt_gateway.server import RESEND_SHIFT

from .conftest import s, speech

pytestmark = pytest.mark.anyio


def talk(total: float, long_pauses: tuple[float, ...] = ()) -> tuple[np.ndarray, list[str], list[tuple[float, float]]]:
    """Words of 0.4 s every 0.7 s over `total` seconds, with a 1.2 s pause starting at each of `long_pauses`."""
    spans, t = [], 0.5
    while t + 0.4 < total - 0.3:
        if any(p <= t < p + 1.2 for p in long_pauses):
            t += 0.1
            continue
        spans.append((round(t, 2), round(t + 0.4, 2)))
        t += 0.7
    samples, names = speech(spans, total)
    return samples, names, spans


def requests(g) -> list[int]:
    return [e["samples"] for e in g.events("request")]


async def test_short_audio_goes_in_one_request(gateway_factory):
    g = gateway_factory()
    samples, names, _ = talk(20.0)
    r = await g.transcribe(samples)
    assert r.status_code == 200
    assert r.json() == {"text": " ".join(names)}
    assert requests(g) == [len(samples)]
    fields = g.events("request")[0]["fields"]
    assert fields["response_format"] == "verbose_json"
    assert fields["timestamp_granularities[]"] == "word"


async def test_long_audio_is_cut_at_pauses_with_context_and_keeps_every_word_once(gateway_factory):
    g = gateway_factory()
    pauses = (18.0, 39.0, 57.0)
    samples, names, spans = talk(75.0, pauses)
    r = await g.transcribe(samples, response_format="verbose_json", **{"timestamp_granularities[]": "word"})
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == " ".join(names)
    assert body["duration"] == pytest.approx(75.0)

    # Every cut lies in one of the long pauses.
    segments = body["segments"]
    assert len(segments) == len(pauses) + 1
    cuts = [seg["end"] for seg in segments[:-1]]
    assert all(any(p < cut < p + 1.2 for p in pauses) for cut in cuts)
    assert [seg["start"] for seg in segments[1:]] == cuts
    assert " ".join(seg["text"] for seg in segments) == body["text"]

    # Each request is its piece plus the context on each side, within the audio.
    context, total = s(2), len(samples)
    expected = [min(total, s(seg["end"]) + context) - max(0, s(seg["start"]) - context) for seg in segments]
    assert requests(g) == pytest.approx(expected, abs=2)

    # Word times are shifted back to the whole audio.
    assert [w["word"] for w in body["words"]] == names
    for word, (start, end) in zip(body["words"], spans, strict=True):
        assert word["start"] == pytest.approx(start, abs=0.011)
        assert word["end"] == pytest.approx(end, abs=0.011)


async def test_without_pauses_cuts_at_the_maximum_and_keeps_words_on_a_cut_once(gateway_factory):
    g = gateway_factory(vad=lambda x: [(0, len(x))])
    # A word every 0.5 s, so words lie across the cuts at 30 s and 60 s, centred on them.
    spans = [(round(0.3 + 0.5 * k, 2), round(0.7 + 0.5 * k, 2)) for k in range(159)]
    assert (29.8, 30.2) in spans and (59.8, 60.2) in spans
    samples, names = speech(spans, 80.0)
    r = await g.transcribe(samples)
    assert r.status_code == 200
    assert r.json()["text"] == " ".join(names)
    piece, context = s(30), s(2)
    assert requests(g) == [piece + context, piece + 2 * context, s(20) + context]


async def test_no_request_is_longer_than_a_piece_with_its_context(gateway_factory):
    g = gateway_factory(vad=lambda x: [])
    samples, names, _ = talk(200.0)
    r = await g.transcribe(samples)
    assert r.status_code == 200
    assert r.json()["text"] == " ".join(names)
    longest = s(34)
    assert len(requests(g)) > 5
    assert max(requests(g)) <= longest


async def test_the_server_starts_on_the_first_request_and_stops_when_idle(gateway_factory):
    g = gateway_factory(idle_timeout=0.5)
    assert not g.running
    assert g.events("start") == []
    samples, _, _ = talk(5.0)
    assert (await g.transcribe(samples)).status_code == 200
    assert len(g.events("start")) == 1
    assert g.events("start")[0]["model"] == os.path.join(g.settings.model_dir, g.settings.models[0].file)
    assert g.running
    # A request within the idle time uses the running server.
    assert (await g.transcribe(samples)).status_code == 200
    assert len(g.events("start")) == 1
    await asyncio.sleep(1.5)
    assert not g.running
    assert (await g.transcribe(samples)).status_code == 200
    assert len(g.events("start")) == 2


async def test_each_start_warms_the_server_up_once_with_the_longest_request(gateway_factory):
    g = gateway_factory(idle_timeout=0.5)
    samples, _, _ = talk(5.0)
    assert (await g.transcribe(samples)).status_code == 200
    assert (await g.transcribe(samples)).status_code == 200
    await asyncio.sleep(1.5)
    assert not g.running
    assert (await g.transcribe(samples)).status_code == 200
    kinds = g.kinds()
    assert kinds == ["start", "warm_up", "request", "request", "start", "warm_up", "request"]
    longest = s(g.settings.piece_max) + 2 * s(g.settings.piece_context)
    for warm_up in g.events("warm_up"):
        assert warm_up["samples"] == longest
        assert (warm_up["rate"], warm_up["channels"]) == (16000, 1)
        assert warm_up["fields"] == g.events("request")[0]["fields"]


@pytest.mark.parametrize("how", ["error", "no_words"])
async def test_a_failed_warm_up_leaves_the_server_in_use(gateway_factory, how):
    g = gateway_factory(piece_timeout=1.0)
    g.steer(fail_warm_up={"1": how})
    samples, names, _ = talk(5.0)
    r = await g.transcribe(samples)
    assert r.status_code == 200
    assert r.json() == {"text": " ".join(names)}
    assert len(g.events("start")) == 1
    assert len(g.events("warm_up")) == 1
    assert requests(g) == [len(samples)]


async def test_a_warm_up_that_kills_the_server_starts_it_again_without_one(gateway_factory):
    g = gateway_factory()
    g.steer(fail_warm_up={"1": "crash"})
    samples, names, _ = talk(5.0)
    r = await g.transcribe(samples)
    assert r.status_code == 200
    assert r.json() == {"text": " ".join(names)}
    assert g.kinds() == ["start", "warm_up", "start", "request"]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def test_a_warm_up_that_hangs_stops_the_server_and_starts_it_again_without_one(gateway_factory):
    g = gateway_factory(piece_timeout=3.0, idle_timeout=0.5)
    g.steer(fail_warm_up={"1": "hang", "2": "hang"})
    samples, names, _ = talk(5.0)
    for start in range(2):  # the first start, and a later one after an idle stop
        r = await g.transcribe(samples)
        assert r.status_code == 200
        assert r.json() == {"text": " ".join(names)}
        # The piece went only to the fresh server, never to the stuck one first (the fake records a request
        # even when it then never answers), so the request waited for one timeout, not two.
        kinds = g.kinds()
        assert kinds == ["start", "warm_up", "start", "request"] * (start + 1)
        hung, fresh = (e["pid"] for e in g.events("start")[-2:])
        assert not alive(hung)
        assert alive(fresh) and g.running
        await asyncio.sleep(1.5)
        assert not g.running


async def test_a_large_request_while_busy_is_refused_at_once_with_retry_after(gateway_factory):
    g = gateway_factory(beside_max_upload=1000)
    g.steer(delay=1.5)
    samples, names, _ = talk(5.0)
    first = asyncio.create_task(g.transcribe(samples))
    while not g.events("request"):
        await asyncio.sleep(0.05)
    began = time.monotonic()
    refused = await g.transcribe(samples)
    assert time.monotonic() - began < 1.0
    assert refused.status_code == 429
    assert refused.headers["Retry-After"] == str(g.settings.retry_after)
    assert refused.json()["error"]["code"] == "busy"
    assert (await first).json() == {"text": " ".join(names)}
    assert len(g.events("request")) == 1
    g.steer()
    assert (await g.transcribe(samples)).status_code == 200


@pytest.mark.parametrize("how", ["crash", "error", "hang", "no_words"])
async def test_a_failed_piece_is_redone_once_after_a_restart(gateway_factory, how):
    g = gateway_factory(piece_timeout=1.0)
    g.steer(fail={"2": how})
    samples, names, _ = talk(75.0, (18.0, 39.0, 57.0))
    r = await g.transcribe(samples)
    assert r.status_code == 200
    assert r.json() == {"text": " ".join(names)}
    sent = requests(g)
    assert len(sent) == 5
    assert sent[1] == sent[2]  # the failed piece, again
    assert len(g.events("start")) == 2
    assert len(g.events("warm_up")) == 2


async def test_a_piece_of_speech_heard_as_nothing_is_sent_once_more_a_little_shorter(gateway_factory):
    g = gateway_factory()
    g.steer(fail={"2": "silent"})
    samples, names, _ = talk(75.0, (18.0, 39.0, 57.0))
    r = await g.transcribe(samples)
    assert r.status_code == 200
    assert r.json() == {"text": " ".join(names)}
    sent = requests(g)
    assert len(sent) == 5
    assert sent[2] == sent[1] - RESEND_SHIFT  # the same start, a little less of the context after the piece
    assert len(g.events("start")) == 1


async def test_a_last_piece_heard_as_nothing_is_sent_once_more_with_silence_added(gateway_factory):
    g = gateway_factory()
    g.steer(fail={"1": "silent"})
    samples, names, _ = talk(8.0)
    r = await g.transcribe(samples)
    assert r.json() == {"text": " ".join(names)}
    assert requests(g) == [len(samples), len(samples) + RESEND_SHIFT]


async def test_a_piece_heard_as_nothing_twice_gives_no_words_and_no_error(gateway_factory):
    g = gateway_factory()
    g.steer(fail={"1": "silent", "2": "silent"})
    samples, _, _ = talk(8.0)
    r = await g.transcribe(samples)
    assert r.status_code == 200
    assert r.json() == {"text": ""}
    assert len(requests(g)) == 2


async def test_a_piece_without_speech_heard_as_nothing_is_not_sent_again(gateway_factory):
    g = gateway_factory()
    r = await g.transcribe(np.zeros(s(8.0), dtype=np.int16))
    assert r.json() == {"text": ""}
    assert len(requests(g)) == 1


async def test_a_piece_failing_twice_fails_the_whole_request_clearly(gateway_factory):
    g = gateway_factory()
    g.steer(fail={"2": "error", "3": "error"})
    samples, _, _ = talk(75.0, (18.0, 39.0, 57.0))
    r = await g.transcribe(samples, response_format="verbose_json")
    assert r.status_code == 502
    body = r.json()
    assert list(body) == ["error"]  # no partial transcript
    assert body["error"]["code"] == "transcription_failed"
    assert "piece 2 of 4" in body["error"]["message"]
    assert "failed twice" in body["error"]["message"]
    assert len(requests(g)) == 3
    # The next request starts afresh.
    g.steer()
    assert (await g.transcribe(samples)).status_code == 200


async def test_a_server_that_cannot_start_fails_the_request_clearly(gateway_factory):
    g = gateway_factory()
    g.steer(fail_start=True)
    samples, _, _ = talk(5.0)
    r = await g.transcribe(samples)
    assert r.status_code == 502
    assert "exited with code" in r.json()["error"]["message"]
    assert len(g.events("start")) == 2
    assert not g.running


async def test_audio_over_the_cap_is_refused_without_transcribing(gateway_factory):
    g = gateway_factory(max_audio=3.0)
    assert (await g.transcribe(np.zeros(s(3.0), dtype=np.int16))).status_code == 200
    r = await g.transcribe(np.zeros(s(3.5), dtype=np.int16))
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "audio_too_long"
    assert len(requests(g)) == 1


async def test_audio_over_the_default_cap_is_refused(gateway_factory, tmp_path):
    g = gateway_factory()
    path = tmp_path / "long.flac"
    subprocess.run(
        [
            g.settings.ffmpeg,
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=8000:cl=mono",
            "-t",
            str(g.settings.max_audio + 5),
            "-c:a",
            "flac",
            str(path),
        ],
        check=True,
    )
    r = await g.client.post("/v1/audio/transcriptions", files={"file": ("long.flac", path.read_bytes())})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "audio_too_long"
    assert f"{g.settings.max_audio / 60:g} minutes" in r.json()["error"]["message"]
    assert g.events() == []


async def test_any_format_is_decoded_to_16_khz_mono(gateway_factory):
    g = gateway_factory()
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(np.zeros(44100 * 3 * 2, dtype="<i2").tobytes())
    r = await g.client.post("/v1/audio/transcriptions", files={"file": ("a.wav", out.getvalue())})
    assert r.status_code == 200
    (request,) = g.events("request")
    assert (request["rate"], request["channels"]) == (16000, 1)
    assert request["samples"] == pytest.approx(s(3.0), abs=16)


async def test_bad_requests_are_refused(gateway_factory):
    g = gateway_factory()
    r = await g.client.post("/v1/audio/transcriptions", files={"file": ("a.mp3", b"not audio at all")})
    assert (r.status_code, r.json()["error"]["code"]) == (400, "invalid_audio")
    r = await g.client.post("/v1/audio/transcriptions", data={"model": "x"})
    assert (r.status_code, r.json()["error"]["code"]) == (400, "missing_file")
    r = await g.transcribe(np.zeros(s(1.0), dtype=np.int16), response_format="srt")
    assert (r.status_code, r.json()["error"]["code"]) == (400, "unsupported_response_format")
    r = await g.client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"")})
    assert r.status_code == 400
    assert g.events() == []


async def test_a_refusal_logs_its_reason_on_one_short_line(gateway_factory, caplog, monkeypatch):
    def decode(*_):
        raise audio.DecodeError("bad\n\x1bERROR forged" + "y" * 5000)

    monkeypatch.setattr(audio, "decode", decode)
    g = gateway_factory()
    assert (await g.transcribe(np.zeros(s(1.0), dtype=np.int16))).status_code == 400
    (line,) = [record.getMessage() for record in caplog.records if record.name == "stt_gateway.app"]
    assert line.startswith("refused with 400 invalid_audio: 'could not decode the audio: bad")
    assert line.isprintable()
    assert len(line) < 1100


async def test_response_formats(gateway_factory):
    g = gateway_factory()
    samples, names, _ = talk(8.0)
    r = await g.transcribe(samples, response_format="text")
    assert r.headers["content-type"].startswith("text/plain")
    assert r.text == " ".join(names)
    r = await g.transcribe(samples, response_format="verbose_json")
    body = r.json()
    assert body["text"] == " ".join(names)
    assert "words" not in body
    assert body["segments"] == [{"id": 0, "start": 0.0, "end": 8.0, "text": body["text"]}]


SAID = "Yes, we we only had uh breakfast. Uh then we uh um painted uh the fence.".split()
WRITTEN = "Yes, we only had breakfast. Then we painted the fence."


def hesitant(starts: list[float], total: float) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Audio of `total` seconds that the fake server, once steered with `say`, hears as SAID: one word of 0.4 s at
    each of `starts`."""
    spans = [(t, round(t + 0.4, 2)) for t in starts]
    samples, names = speech(spans, total)
    return samples, spans, dict(zip(names, SAID, strict=True))


@pytest.mark.parametrize("response_format", ["json", "text"])
async def test_fillers_and_repeats_are_removed(gateway_factory, response_format):
    g = gateway_factory()
    samples, _, say = hesitant([round(0.5 + 0.7 * k, 2) for k in range(len(SAID))], 12.0)
    g.steer(say=say)
    r = await g.transcribe(samples, response_format=response_format)
    assert r.status_code == 200
    assert (r.json()["text"] if response_format == "json" else r.text) == WRITTEN


async def test_fillers_and_repeats_leave_the_words_and_segments_of_verbose_json(gateway_factory):
    g = gateway_factory()
    # A long pause after "breakfast." cuts the audio into two pieces there; the cleanup sees the words of both.
    starts = [round(0.5 + 0.7 * k, 2) for k in range(7)] + [round(13.0 + 0.7 * k, 2) for k in range(len(SAID) - 7)]
    samples, spans, say = hesitant(starts, 25.0)
    g.steer(say=say)
    r = await g.transcribe(samples, response_format="verbose_json", **{"timestamp_granularities[]": "word"})
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == WRITTEN
    assert " ".join(w["word"] for w in body["words"]) == body["text"]
    assert [seg["text"] for seg in body["segments"]] == ["Yes, we only had breakfast.", "Then we painted the fence."]
    # The words kept keep their own times.
    kept = [t for k in (0, 1, 3, 4, 6, 8, 9, 12, 14, 15) for t in spans[k]]
    assert [t for w in body["words"] for t in (w["start"], w["end"])] == pytest.approx(kept, abs=0.011)


async def test_health_does_not_start_the_server(gateway_factory):
    g = gateway_factory()
    r = await g.client.get("/health")
    assert r.status_code == 200
    assert g.events() == []


async def test_model_list_has_every_served_model(gateway_factory):
    g = gateway_factory()
    r = await g.client.get("/v1/models")
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "list"
    assert [model["id"] for model in body["data"]] == [*(m.id for m in g.settings.models), AUTO]
    for model in body["data"]:
        assert set(model) == {"id", "object", "created", "owned_by"}
        assert model["object"] == "model"
        assert type(model["created"]) is int
        assert isinstance(model["owned_by"], str)
    assert g.events() == []


async def test_model_list_does_not_start_the_server_or_get_refused_while_busy(gateway_factory):
    g = gateway_factory()
    assert (await g.client.get("/v1/models")).status_code == 200
    assert g.events() == []

    g.steer(delay=1.5)
    samples, _, _ = talk(5.0)
    first = asyncio.create_task(g.transcribe(samples))
    while not g.events("request"):
        await asyncio.sleep(0.05)
    model_list = await g.client.get("/v1/models")
    assert model_list.status_code == 200
    assert (await first).status_code == 200
    assert len(g.events("start")) == 1


@pytest.mark.parametrize(("module", "step"), [(pieces, "plan"), (cleanup, "clean")])
async def test_others_are_answered_during_the_slow_steps_of_long_audio(gateway_factory, monkeypatch, module, step):
    g = gateway_factory(beside_max_upload=1000)
    began, go_on = threading.Event(), threading.Event()
    real = getattr(module, step)

    def slow(*args):
        began.set()
        assert go_on.wait(10), "nobody else was answered meanwhile"
        return real(*args)

    monkeypatch.setattr(module, step, slow)
    samples, _, _ = talk(50.0)
    first = asyncio.create_task(g.transcribe(samples))
    assert await asyncio.to_thread(began.wait, 20)
    assert (await g.client.get("/health")).status_code == 200
    assert (await g.transcribe(samples)).status_code == 429
    go_on.set()
    assert (await first).status_code == 200
