"""The model `auto`: hearing the language of a recording and choosing the model by it."""

import asyncio
import os

import numpy as np
import pytest

from stt_gateway.audio import RATE
from stt_gateway.config import AUTO, LANGUAGE_NAMES, Model
from stt_gateway.language import CLEAR_PLACES, ENOUGH, PLACE, PLACES, TRIES, WINDOW, decide, places

from .conftest import energy_vad, s

pytestmark = pytest.mark.anyio

ENGLISH = Model("english", "english.gguf", ("en",), language_hint=False, english_cleanup=True)
MANY = Model("many", "many.gguf", ("de", "en", "fr", "es"), language_hint=True, english_cleanup=False, word_times=False)
ONE = Model("one", "one.gguf", ("ru",), language_hint=False, english_cleanup=False)
MODELS = (ENGLISH, MANY, ONE)
SERVED = ("de", "en", "es", "fr", "ru")


def talk(*parts: tuple[float, int]) -> np.ndarray:
    """Speech (loud for 4 s of every 5) in parts of (seconds, peak); a peak of 0 is a part without speech."""
    samples = np.concatenate([np.full(s(seconds), peak, dtype=np.int16) for seconds, peak in parts])
    samples[np.arange(len(samples)) % s(5) >= s(4)] = 0
    return samples


def loaded(g) -> list[str]:
    return [os.path.basename(e["model"]) for e in g.events("start")]


@pytest.mark.parametrize(
    ("heard", "model", "language"),
    [
        ({"en": 0.9}, ENGLISH, "en"),
        ({"de": 0.9}, MANY, "de"),
        ({"fr": 0.9}, MANY, "fr"),
        ({"es": 0.9}, MANY, "es"),
        ({"ru": 0.9}, ONE, "ru"),
        ({"en": 0.59, "cy": 0.41}, ENGLISH, "en"),  # British English
        ({"de": 0.39, "af": 0.3, "nl": 0.2, "no": 0.11}, MANY, "de"),  # Swiss German
        ({"ca": 0.5, "gl": 0.41, "es": 0.09}, MANY, "es"),  # the Spanish of Spain
    ],
)
async def test_the_language_heard_chooses_the_model(gateway_factory, heard, model, language):
    g = gateway_factory(models=MODELS)
    g.steer(languages={"w2000": heard})
    r = await g.transcribe(talk((60, 2000)), model=AUTO, response_format="verbose_json")
    assert r.status_code == 200
    assert r.json()["language"] == LANGUAGE_NAMES[language]
    assert "w2000" in r.json()["text"]
    assert loaded(g) == [model.file]
    told = {e["fields"].get("language") for e in g.events("request")}
    assert told == {language if model.language_hint else None}
    (listened,) = g.events("identify")
    assert listened["model"] == os.path.join(g.settings.model_dir, g.settings.language_model)
    assert listened["cuda"] == ""  # no GPU memory is taken beside the speech model


@pytest.mark.parametrize("heard", [{"pl": 0.9}, {"uk": 0.72, "ru": 0.28}, {"cy": 0.97, "en": 0.03}])
async def test_a_language_without_a_model_is_refused_with_that_reason(gateway_factory, heard):
    g = gateway_factory(models=MODELS)
    g.steer(languages={"w2000": heard})
    r = await g.transcribe(talk((60, 2000)), model=AUTO)
    assert r.status_code == 400
    error = r.json()["error"]
    assert (error["type"], error["code"]) == ("invalid_request_error", "unsupported_language")
    assert f"does not transcribe the language {max(heard, key=heard.get)!r}" in error["message"]
    assert g.events("start") == []


@pytest.mark.parametrize("language", ["de", "de-CH", "FR"])
async def test_a_language_sent_along_is_used_without_listening(gateway_factory, language):
    g = gateway_factory(models=MODELS)
    r = await g.transcribe(talk((30, 2000)), model=AUTO, language=language)
    assert r.status_code == 200
    assert loaded(g) == [MANY.file]
    assert g.events("identify") == []


async def test_a_language_sent_along_that_no_model_transcribes_is_refused(gateway_factory):
    g = gateway_factory(models=MODELS)
    r = await g.transcribe(talk((30, 2000)), model=AUTO, language="pl")
    assert (r.status_code, r.json()["error"]["code"]) == (400, "unsupported_language")
    assert "does not transcribe the language 'pl'" in r.json()["error"]["message"]
    assert g.events() == []


async def test_a_recording_without_speech_is_handled_as_english(gateway_factory):
    g = gateway_factory(models=MODELS)
    r = await g.transcribe(np.zeros(s(60), dtype=np.int16), model=AUTO, response_format="verbose_json")
    assert (r.status_code, r.json()["text"], r.json()["language"]) == (200, "", "english")
    assert loaded(g) == [ENGLISH.file]
    assert g.events("identify") == []


async def test_music_taken_for_a_moment_of_speech_is_no_speech(gateway_factory):
    g = gateway_factory(models=MODELS)
    g.steer(languages={"w2000": {"la": 1.0}})
    # the voice detection finds about 0.6 s of speech in 90 s of an orchestra
    r = await g.transcribe(talk((80, 0), (0.6, 2000), (9.4, 0)), model=AUTO, response_format="verbose_json")
    assert (r.status_code, r.json()["language"]) == (200, "english")
    assert g.events("identify") == []


async def test_moments_of_speech_all_through_long_music_are_no_speech(gateway_factory):
    g = gateway_factory(models=MODELS)
    g.steer(languages={"w2000": {"la": 1.0}})
    # as the voice detection hears a full overture: up to 2.2 s here and there, over 3 s in all
    r = await g.transcribe(talk(*[(60, 0), (2.2, 2000)] * 8), model=AUTO, response_format="verbose_json")
    assert (r.status_code, r.json()["language"]) == (200, "english")
    assert g.events("identify") == []


async def test_music_and_an_opening_in_another_language_do_not_decide(gateway_factory):
    g = gateway_factory(models=MODELS)
    g.steer(languages={"w2000": {"de": 1.0}})
    # 30 s without speech and 60 s of English before 4 minutes of German
    r = await g.transcribe(talk((30, 0), (60, 3000), (240, 2000)), model=AUTO, response_format="verbose_json")
    assert r.json()["language"] == "german"
    (listened,) = g.events("identify")
    assert {"w2000", "w3000"} <= set(listened["peaks"])


@pytest.mark.parametrize("seconds", [0.2, 3.0])
async def test_a_short_recording_is_heard_whole(gateway_factory, seconds):
    g = gateway_factory(models=MODELS)
    g.steer(languages={"w2000": {"ru": 1.0}})
    r = await g.transcribe(talk((seconds, 2000)), model=AUTO)
    assert r.status_code == 200
    assert loaded(g) == [ONE.file]
    (listened,) = g.events("identify")
    assert listened["samples"] == max(s(seconds), RATE)


async def test_the_same_language_again_keeps_the_model_loaded(gateway_factory):
    g = gateway_factory(models=MODELS)
    g.steer(languages={"w2000": {"de": 1.0}})
    for _ in range(3):
        assert (await g.transcribe(talk((15, 2000)), model=AUTO)).status_code == 200
    assert loaded(g) == [MANY.file]
    assert len(g.events("identify")) == 3


async def test_word_times_are_refused_whatever_the_language(gateway_factory):
    g = gateway_factory(models=MODELS)
    fields = {"response_format": "verbose_json", "timestamp_granularities[]": "word"}
    for language in ("", "en"):
        r = await g.transcribe(talk((5, 2000)), model=AUTO, language=language, **fields)
        assert (r.status_code, r.json()["error"]["code"]) == (400, "unsupported_timestamp_granularity")
        assert AUTO in r.json()["error"]["message"]
    assert g.events() == []


@pytest.mark.parametrize("how", ["crash", "hang", "garbage"])
async def test_listening_that_fails_is_tried_once_more(gateway_factory, how):
    g = gateway_factory(models=MODELS, piece_timeout=3.0)
    g.steer(languages={"w2000": {"ru": 1.0}}, fail_identify={"1": how})
    assert (await g.transcribe(talk((5, 2000)), model=AUTO)).status_code == 200
    first, _ = g.events("identify")
    with pytest.raises(ProcessLookupError):
        os.kill(first["pid"], 0)
    assert loaded(g) == [ONE.file]


async def test_listening_that_fails_twice_fails_the_request_clearly(gateway_factory):
    g = gateway_factory(models=MODELS)
    g.steer(fail_identify={"1": "crash", "2": "garbage"})
    r = await g.transcribe(talk((5, 2000)), model=AUTO)
    assert (r.status_code, r.json()["error"]["code"]) == (502, "transcription_failed")
    assert "language" in r.json()["error"]["message"]
    assert g.events("start") == []


async def test_a_short_request_is_served_while_the_gateway_listens(gateway_factory):
    g = gateway_factory(models=MODELS, piece_timeout=3.0)
    g.steer(fail_identify={"1": "hang"})
    first = asyncio.create_task(g.transcribe(talk((5, 2000)), model=AUTO))
    while not g.events("identify"):
        await asyncio.sleep(0.05)
    assert (await g.transcribe(talk((5, 2000)))).status_code == 200
    assert len(g.events("identify")) == 1  # answered before the listening was tried again
    assert (await first).status_code == 200


def test_the_search_for_speech_does_not_grow_with_the_length():
    searched = []

    def vad(samples: np.ndarray) -> list[tuple[int, int]]:
        searched.append(len(samples))
        return energy_vad(samples)

    for minutes in (10, 120):
        searched.clear()
        found = places(talk((minutes * 60, 2000)), vad)
        assert len(found) == PLACES
        assert sum(searched) <= PLACES * WINDOW
        # The places are spread over the whole recording.
        sections = [start * PLACES // (minutes * 60 * RATE) for start, _ in found]
        assert sections == list(range(PLACES))
    # Without any speech there is a limit too.
    searched.clear()
    assert places(np.zeros(120 * 60 * RATE, dtype=np.int16), vad) == []
    assert sum(searched) <= PLACES * TRIES * WINDOW


def test_a_place_lies_where_the_speech_is():
    samples = np.zeros(20 * RATE, dtype=np.int16)
    samples[13 * RATE : 19 * RATE] = 2000
    ((start, speech),) = [p for p in places(samples, energy_vad) if p[1] >= ENOUGH]
    assert start <= 13 * RATE and start + PLACE >= 19 * RATE and start + PLACE <= len(samples)
    assert speech == 6 * RATE


@pytest.mark.parametrize(
    ("heard", "language"),
    [
        ([{"be": 0.6, "ru": 0.4}], "ru"),
        ([{"be": 0.3, "ru": 0.3, "uk": 0.4}], "uk"),
        ([{"uk": 0.6, "ru": 0.4}] * CLEAR_PLACES, "uk"),
        ([{"lb": 0.5, "yi": 0.3, "nl": 0.2}], "de"),
        ([{"sco": 0.8, "gd": 0.2}], "en"),
        ([{"cy": 0.6, "en": 0.4}], "en"),
        ([{"cy": 0.99, "en": 0.01}], "en"),  # one place of British English can sound like this
        ([{"cy": 0.95, "en": 0.05}] * CLEAR_PLACES, "cy"),
        ([{"cy": 0.99, "en": 0.01}] * CLEAR_PLACES + [{"en": 1.0}] * 2, "en"),
        ([{"ca": 0.5, "gl": 0.4, "es": 0.1}] * CLEAR_PLACES, "es"),  # Spanish as spoken in Spain
        ([{"ca": 0.96, "es": 0.04}] * CLEAR_PLACES, "ca"),
        ([{"de": 1.0}, {"en": 1.0}, {"de": 0.6, "en": 0.4}], "de"),
    ],
)
def test_close_relatives_count_together(heard, language):
    assert decide(heard, [1] * len(heard), SERVED)[0] == language


def test_a_short_recording_is_refused_only_when_its_language_is_sure():
    assert decide([{"gv": 0.59, "de": 0.27, "af": 0.14}], [1], SERVED)[0] == "de"
    assert decide([{"pl": 0.95, "ru": 0.05}], [1], SERVED)[0] == "pl"
    assert decide([{"pl": 0.6, "ru": 0.4}] * CLEAR_PLACES, [1] * CLEAR_PLACES, SERVED)[0] == "pl"
    assert decide([{"xx": 0.5}], [1], SERVED)[0] not in SERVED


@pytest.mark.parametrize("count", [1, 3, 8])
@pytest.mark.parametrize(
    "heard",
    [
        {"pt": 0.45, "gl": 0.40, "es": 0.15},
        {"uk": 0.45, "be": 0.30, "ru": 0.25},
        {"gl": 0.79, "pt": 0.21},
        {"pl": 0.65, "cs": 0.35},
    ],
)
def test_shares_added_together_or_guessed_do_not_serve_another_language(heard, count):
    assert decide([heard] * count, [1] * count, SERVED)[0] not in SERVED


@pytest.mark.parametrize(
    ("heard", "count", "language"),
    [
        ({"ca": 0.503, "gl": 0.411, "el": 0.043, "eu": 0.025, "es": 0.013}, 8, "es"),  # a show from Spain
        ({"gl": 0.589, "es": 0.225, "ca": 0.085, "is": 0.049}, 8, "es"),
        ({"en": 0.502, "cy": 0.495}, 8, "en"),
        ({"af": 0.292, "de": 0.258, "lb": 0.175, "yi": 0.105, "no": 0.084}, 8, "de"),  # a Swiss German show
        ({"cy": 0.99, "en": 0.01}, 1, "en"),
        ({"ca": 0.9, "es": 0.1}, 1, "es"),
    ],
)
def test_a_lookalike_in_front_counts_as_its_neighbour(heard, count, language):
    assert decide([heard] * count, [1] * count, SERVED)[0] == language


@pytest.mark.parametrize(
    ("heard", "count"),
    [
        ({"gl": 0.789, "ca": 0.144, "es": 0.037}, 8),  # a Galician show
        ({"gl": 0.747, "es": 0.106, "ca": 0.086, "eu": 0.059}, 8),  # another
        ({"ca": 0.96, "es": 0.04}, 8),
        ({"ca": 1.0}, 1),
        ({"af": 0.985, "de": 0.008}, 1),
    ],
)
def test_a_clear_lookalike_is_refused(heard, count):
    assert decide([heard] * count, [1] * count, SERVED)[0] not in SERVED


def test_a_place_counts_by_its_speech():
    assert decide([{"la": 1.0}, {"de": 1.0}], [1, 9], SERVED) == ("de", 0.9)
