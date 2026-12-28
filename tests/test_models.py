"""Choosing the model and the language of a request; loading, switching and unloading the models."""

import asyncio
import os
from dataclasses import replace

import numpy as np
import pytest

from stt_gateway.audio import RATE
from stt_gateway.config import LANGUAGE_NAMES, Model
from stt_gateway.server import RESEND_SHIFT

from .conftest import s, speech

pytestmark = pytest.mark.anyio

# The tests' own models: what matters is how a model is described, not which one it is.
ENGLISH = Model("english", "english.gguf", ("en",), language_hint=False, english_cleanup=True)
MANY = Model("many", "many.gguf", ("de", "en", "fr"), language_hint=True, english_cleanup=False)
ONE = Model("one", "one.gguf", ("ru",), language_hint=False, english_cleanup=False)
UNTIMED = Model("untimed", "untimed.gguf", ("de", "fr"), language_hint=True, english_cleanup=False, word_times=False)
MODELS = (ENGLISH, MANY, ONE, UNTIMED)
TAKES_WORDS = replace(ENGLISH, word_characters=frozenset("abc -"))


def loaded(g) -> list[str]:
    """The model file of each engine start, in order."""
    return [os.path.basename(e["model"]) for e in g.events("start")]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def words(count: int = 4, total: float = 4.0) -> tuple[np.ndarray, list[str]]:
    return speech([(0.5 + 0.7 * k, 0.9 + 0.7 * k) for k in range(count)], total)


async def test_a_request_without_a_model_gets_the_first_one(gateway_factory):
    g = gateway_factory(models=MODELS)
    samples, names = words()
    r = await g.transcribe(samples)
    assert (r.status_code, r.json()["text"]) == (200, " ".join(names))
    assert loaded(g) == [ENGLISH.file]
    assert g.events("start")[0]["model"] == os.path.join(g.settings.model_dir, ENGLISH.file)


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.id)
async def test_a_request_gets_the_model_it_names(gateway_factory, model):
    g = gateway_factory(models=MODELS)
    samples, names = words()
    r = await g.transcribe(samples, model=model.id)
    assert (r.status_code, r.json()["text"]) == (200, " ".join(names))
    assert loaded(g) == [model.file]


async def test_an_unknown_model_is_refused_without_loading_any(gateway_factory):
    g = gateway_factory(models=MODELS)
    samples, _ = words()
    r = await g.transcribe(samples, model="whisper-1")
    assert r.status_code == 400
    error = r.json()["error"]
    assert (error["type"], error["code"]) == ("invalid_request_error", "model_not_found")
    assert "whisper-1" in error["message"]
    for m in MODELS:
        assert m.id in error["message"]
    assert g.events() == []


async def test_a_model_is_unloaded_before_another_one_is_loaded(gateway_factory):
    g = gateway_factory(models=MODELS)
    samples, _ = words()
    for model in (ENGLISH, ENGLISH, MANY, ONE, ONE, ENGLISH):
        assert (await g.transcribe(samples, model=model.id)).status_code == 200
    assert loaded(g) == [ENGLISH.file, MANY.file, ONE.file, ENGLISH.file]
    starts, exits = g.events("start"), g.events("exit")
    # Each engine but the last one was told to stop, and was gone, before the next one started.
    assert [e["pid"] for e in exits] == [e["pid"] for e in starts[:-1]]
    kinds = [e["event"] for e in g.events() if e["event"] in ("start", "exit")]
    assert kinds == ["start", "exit", "start", "exit", "start", "exit", "start"]
    assert [alive(e["pid"]) for e in starts] == [False, False, False, True]
    # Every model is warmed up when it is loaded.
    loads = " ".join(g.kinds()).split("start")[1:]
    assert [load.split() for load in loads] == [
        ["warm_up", "request", "request"],
        ["warm_up", "request"],
        ["warm_up", "request", "request"],
        ["warm_up", "request"],
    ]


async def test_the_loaded_model_is_unloaded_when_idle(gateway_factory):
    g = gateway_factory(models=MODELS, idle_timeout=0.5)
    samples, _ = words()
    assert (await g.transcribe(samples, model=ONE.id)).status_code == 200
    (start,) = g.events("start")
    assert alive(start["pid"])
    await asyncio.sleep(1.5)
    assert not g.running
    assert not alive(start["pid"])
    assert g.events("exit") == [{"event": "exit", "pid": start["pid"], "model": start["model"]}]


async def test_a_request_for_another_model_is_refused_while_one_is_transcribed(gateway_factory):
    g = gateway_factory(models=MODELS)
    g.steer(delay=1.0)
    samples, _ = words()
    first = asyncio.create_task(g.transcribe(samples, model=ENGLISH.id))
    while not g.events("request"):
        await asyncio.sleep(0.05)
    refused = await g.transcribe(samples, model=ONE.id)
    assert refused.status_code == 429
    assert refused.json()["error"]["code"] == "busy"
    assert (await first).status_code == 200
    assert loaded(g) == [ENGLISH.file]


async def test_a_failed_piece_restarts_the_engine_with_the_same_model(gateway_factory):
    g = gateway_factory(models=MODELS)
    g.steer(fail={"1": "crash"})
    samples, names = words()
    r = await g.transcribe(samples, model=MANY.id)
    assert (r.status_code, r.json()["text"]) == (200, " ".join(names))
    assert loaded(g) == [MANY.file, MANY.file]


async def test_every_start_gives_the_custom_words_to_the_model_that_takes_them_and_to_no_other(
    gateway_factory, caplog, monkeypatch
):
    monkeypatch.setenv("CUSTOM_WORDS", "-a b,xyz,cab")
    caplog.set_level("INFO", logger="stt_gateway.app")
    g = gateway_factory(models=(TAKES_WORDS, ONE), custom_words=("-a b", "xyz", "cab"))
    assert "custom words for english: 2" in caplog.text
    assert "custom words left out, english cannot write them: xyz" in caplog.text
    g.steer(fail={"1": "crash"})
    samples, _ = words()
    for model in (TAKES_WORDS.id, ONE.id, "auto"):
        assert (await g.transcribe(samples, model=model)).status_code == 200
    assert loaded(g) == [ENGLISH.file, ENGLISH.file, ONE.file, ENGLISH.file]
    assert [e["words"] for e in g.events("start")] == ["-a b\ncab", "-a b\ncab", "", "-a b\ncab"]
    assert [e["words"] for e in g.events("identify")] == [""]
    assert not any(word in arg for e in g.events("start") for arg in e["argv"] for word in g.settings.custom_words)


async def test_without_custom_words_the_engine_is_started_as_before(gateway_factory):
    g = gateway_factory(models=(TAKES_WORDS,))
    samples, _ = words()
    assert (await g.transcribe(samples)).status_code == 200
    assert [e["words"] for e in g.events("start")] == [""]


async def test_the_language_defaults_to_the_models_first_and_is_passed_to_a_model_that_takes_it(gateway_factory):
    g = gateway_factory(models=MODELS)
    samples, _ = words()
    assert (await g.transcribe(samples, model=MANY.id)).status_code == 200
    assert (await g.transcribe(samples, model=MANY.id, language="FR ")).status_code == 200
    assert [e["fields"].get("language") for e in g.events("request")] == ["de", "fr"]
    # The warm-up speaks the model's first language too.
    assert [e["fields"].get("language") for e in g.events("warm_up")] == ["de"]


@pytest.mark.parametrize("model", [ENGLISH, ONE], ids=lambda m: m.id)
async def test_a_model_without_a_language_hint_is_told_no_language(gateway_factory, model):
    g = gateway_factory(models=MODELS)
    samples, _ = words()
    assert (await g.transcribe(samples, model=model.id)).status_code == 200
    assert (await g.transcribe(samples, model=model.id, language=model.languages[0])).status_code == 200
    assert all("language" not in e["fields"] for e in g.events() if "fields" in e)


@pytest.mark.parametrize(("model", "language"), [(ENGLISH, "de"), (MANY, "ru"), (ONE, "en"), (MANY, "german")])
async def test_a_language_the_model_cannot_do_is_refused(gateway_factory, model, language):
    g = gateway_factory(models=MODELS)
    samples, _ = words()
    r = await g.transcribe(samples, model=model.id, language=language)
    assert r.status_code == 400
    error = r.json()["error"]
    assert (error["type"], error["code"]) == ("invalid_request_error", "unsupported_language")
    assert model.id in error["message"]
    assert repr(language) in error["message"]
    assert g.events() == []


@pytest.mark.parametrize(
    ("model", "language", "code", "named"),
    [
        (MANY, "de-DE", "de", "german"),
        (MANY, "FR_ca", "fr", "french"),
        (ENGLISH, "EN", "en", "english"),
        (ONE, "ru-RU", "ru", "russian"),
    ],
)
async def test_a_region_or_upper_case_language_is_the_bare_code(gateway_factory, model, language, code, named):
    g = gateway_factory(models=MODELS)
    samples, _ = words()
    r = await g.transcribe(samples, model=model.id, language=language, response_format="verbose_json")
    assert (r.status_code, r.json()["language"]) == (200, named)
    if model.language_hint:
        assert [e["fields"].get("language") for e in g.events("request")] == [code]


async def test_a_language_still_unsupported_after_normalizing_is_refused_as_sent(gateway_factory):
    g = gateway_factory(models=MODELS)
    samples, _ = words()
    r = await g.transcribe(samples, model=ENGLISH.id, language="fr-FR")
    assert r.status_code == 400
    error = r.json()["error"]
    assert error["code"] == "unsupported_language"
    assert "'fr-FR'" in error["message"]
    assert g.events() == []


@pytest.mark.parametrize(("model", "language"), [(ENGLISH, ""), (MANY, ""), (MANY, "fr"), (ONE, "")])
async def test_verbose_json_names_the_language(gateway_factory, model, language):
    g = gateway_factory(models=MODELS)
    samples, _ = words()
    r = await g.transcribe(samples, model=model.id, language=language, response_format="verbose_json")
    assert r.status_code == 200
    assert r.json()["language"] == LANGUAGE_NAMES[language or model.languages[0]]


SAID = "so so um the the cat uh sat".split()


@pytest.mark.parametrize(
    ("model", "written"),
    [(ENGLISH, "so the cat sat"), (MANY, " ".join(SAID)), (ONE, " ".join(SAID))],
    ids=[ENGLISH.id, MANY.id, ONE.id],
)
async def test_only_a_model_with_the_english_cleanup_is_cleaned(gateway_factory, model, written):
    g = gateway_factory(models=MODELS)
    samples, names = words(len(SAID), 8.0)
    g.steer(say=dict(zip(names, SAID, strict=True)))
    fields = {"response_format": "verbose_json", "timestamp_granularities[]": "word"}
    r = await g.transcribe(samples, model=model.id, **fields)
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == written
    assert " ".join(w["word"] for w in body["words"]) == written


def requests(g) -> list[int]:
    return [e["samples"] for e in g.events("request")]


async def test_a_model_without_word_times_hears_each_piece_alone_and_its_text_is_kept(gateway_factory):
    g = gateway_factory(models=MODELS)
    # Two pieces: a long pause after the fourth word cuts the audio there.
    spans = [(0.5 + 0.7 * k, 0.9 + 0.7 * k) for k in range(4)] + [(13.0 + 0.7 * k, 13.4 + 0.7 * k) for k in range(5)]
    samples, names = speech(spans, 25.0)
    said = ["Ja", ",", "das", "ist.", "Nun", "gut", ",", "also", "dann."]
    g.steer(say=dict(zip(names, said, strict=True)))
    r = await g.transcribe(samples, model=UNTIMED.id, response_format="verbose_json")
    assert r.status_code == 200
    body = r.json()
    assert body["text"] == "Ja, das ist. Nun gut, also dann."
    assert "words" not in body
    (first, second) = body["segments"]
    assert (first["text"], second["text"]) == ("Ja, das ist.", "Nun gut, also dann.")
    assert first["start"] == 0.0 and second["end"] == 25.0
    assert first["end"] == second["start"]
    # Each request is its piece alone, without context: the pieces add up to the audio.
    assert sum(requests(g)) == s(25.0)
    assert [e["fields"].get("language") for e in g.events("request")] == ["de", "de"]


async def test_word_timestamps_are_refused_for_a_model_without_word_times(gateway_factory):
    g = gateway_factory(models=MODELS)
    samples, names = words()
    fields = {"response_format": "verbose_json", "timestamp_granularities[]": "word"}
    r = await g.transcribe(samples, model=UNTIMED.id, **fields)
    assert r.status_code == 400
    error = r.json()["error"]
    assert (error["type"], error["code"]) == ("invalid_request_error", "unsupported_timestamp_granularity")
    assert UNTIMED.id in error["message"]
    assert g.events() == []
    # Formats without words ignore the field, as OpenAI's API does.
    r = await g.transcribe(samples, model=UNTIMED.id, response_format="json", **{"timestamp_granularities[]": "word"})
    assert (r.status_code, r.json()["text"]) == (200, " ".join(names))


@pytest.mark.parametrize("how", ["silent", "error"])
async def test_a_piece_of_a_model_without_word_times_is_sent_once_more_after_silence(gateway_factory, how):
    g = gateway_factory(models=MODELS)
    g.steer(fail={"2": how})
    samples, names = words(30, 22.0)
    r = await g.transcribe(samples, model=UNTIMED.id, response_format="verbose_json")
    assert (r.status_code, r.json()["text"]) == (200, " ".join(names))
    whole, piece, again = requests(g)
    assert (whole + piece, again) == (len(samples), piece + RESEND_SHIFT)
    # The silence shifts no times: the segments still meet where the pieces do.
    times = [(x["start"], x["end"]) for x in r.json()["segments"]]
    assert times == [(0.0, whole / RATE), (whole / RATE, 22.0)]


@pytest.mark.parametrize("first", ["silent", "error"])
@pytest.mark.parametrize("second", ["silent", "error"])
async def test_a_piece_of_a_model_without_word_times_without_words_twice_is_sent_in_halves(
    gateway_factory, first, second
):
    g = gateway_factory(models=MODELS)
    g.steer(fail={"1": first, "2": second, "3": "error"})  # the first half, too, gets a second try
    samples, names = words(15, 11.0)
    r = await g.transcribe(samples, model=UNTIMED.id, response_format="verbose_json")
    assert (r.status_code, r.json()["text"]) == (200, " ".join(names))  # no word is cut or lost
    _, _, half, again, rest = requests(g)
    assert (half + rest, again) == (len(samples), half + RESEND_SHIFT)
    assert [(x["start"], x["end"]) for x in r.json()["segments"]] == [(0.0, 11.0)]


async def test_a_part_that_still_gives_no_words_is_cut_again(gateway_factory):
    g = gateway_factory(models=MODELS)
    g.steer(fail={"1": "error", "2": "silent", "3": "error", "4": "error"})
    # The quietest places are the gaps: at 5.6 s, and at 2.4 s in the first half.
    samples, names = speech([(0.2, 2.4), (2.8, 5.6), (6.0, 9.0), (9.3, 11.8)], 12.0)
    r = await g.transcribe(samples, model=UNTIMED.id)
    assert (r.status_code, r.json()["text"]) == (200, " ".join(names))
    _, _, half, _, quarter, other_quarter, rest = requests(g)
    assert (quarter + other_quarter, half + rest) == (half, len(samples))


async def test_a_part_too_short_to_cut_that_fails_twice_fails_the_whole_request_clearly(gateway_factory):
    g = gateway_factory(models=MODELS)
    g.steer(fail={str(n): "error" for n in range(1, 20)})
    samples, _ = words(15, 11.0)
    r = await g.transcribe(samples, model=UNTIMED.id, response_format="verbose_json")
    assert (r.status_code, r.json()["error"]["code"]) == (502, "transcription_failed")
    assert list(r.json()) == ["error"]  # no partial transcript
    assert "piece 1 of 1" in r.json()["error"]["message"]


@pytest.mark.parametrize("how", ["cannot start", "hangs"])
async def test_an_engine_that_cannot_start_or_hangs_is_not_answered_by_cutting(gateway_factory, how):
    g = gateway_factory(models=MODELS, piece_timeout=1.0)
    if how == "hangs":
        g.steer(fail={"1": "hang", "2": "hang"})
    else:
        g.steer(fail_start=True)
    samples, _ = words(15, 11.0)  # long enough to be cut
    r = await g.transcribe(samples, model=UNTIMED.id)
    assert (r.status_code, r.json()["error"]["code"]) == (502, "transcription_failed")
    assert len(g.events("start")) == 2
    assert len(requests(g)) == (2 if how == "hangs" else 0)


@pytest.mark.parametrize(("how", "status"), [("silent", 200), ("error", 502)])
async def test_a_short_piece_is_not_cut_in_halves(gateway_factory, how, status):
    g = gateway_factory(models=MODELS)
    g.steer(fail={"1": how, "2": how})
    samples, _ = words()
    assert (await g.transcribe(samples, model=UNTIMED.id)).status_code == status
    assert len(requests(g)) == 2


async def test_each_model_is_warmed_up_with_its_own_longest_request(gateway_factory):
    g = gateway_factory(models=MODELS)
    samples, _ = words()
    for model in (MANY, UNTIMED):
        assert (await g.transcribe(samples, model=model.id)).status_code == 200
    timed, untimed = (e["samples"] for e in g.events("warm_up"))
    assert timed == s(g.settings.piece_max) + 2 * s(g.settings.piece_context)
    # Without context, the longest request is the longest piece sent once more after silence.
    assert untimed == s(g.settings.piece_max) + RESEND_SHIFT
