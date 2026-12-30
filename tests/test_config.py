import pytest

from stt_gateway import config
from stt_gateway.audio import RATE
from stt_gateway.server import RESEND_SHIFT


def test_the_decided_values_fit_together():
    s = config.Settings()
    assert 0 < s.piece_min < s.piece_target < s.piece_max
    assert 2 * s.piece_min <= s.piece_target  # a rest over the target cut in half gives pieces of at least piece_min
    assert s.piece_context > 0
    # A piece sent once more is at most RESEND_SHIFT longer, which must stay within the longest request.
    assert s.piece_context >= 2 * RESEND_SHIFT / RATE
    assert s.idle_timeout > 0
    assert s.max_audio > s.beside_max_audio > s.piece_max
    assert s.beside_max_upload >= s.beside_max_audio * RATE * 2 + 4096  # such a recording as WAV, with its form
    assert s.max_upload >= s.max_audio * 48_000 * 2 * 2 + 4096  # 48 kHz 16-bit stereo WAV, with its form
    assert all(m.gpu_memory >= m.gpu_memory_idle > 0 for m in s.models)


def test_the_decided_values_ignore_the_environment():
    env = {"IDLE_TIMEOUT": "1", "PIECE_MAX": "60", "PIECE_TARGET": "50", "PIECE_CONTEXT": "0", "MAX_AUDIO": "9"}
    assert config.load(env) == config.load({})


def test_deployment_settings_come_from_the_environment_and_empty_keeps_the_default():
    settings = config.load(
        {
            "PORT": "9000",
            "ENGINE_THREADS": "",
            "MODEL_DIR": "/m",
            "FFMPEG": "/bin/ff",
            "GPU_RESERVE": "700",
            "MAX_UPLOAD": "9",
        }
    )
    assert settings.port == 9000
    assert settings.engine_threads == config.Settings().engine_threads
    assert settings.model_dir == "/m"
    assert settings.ffmpeg == "/bin/ff"
    assert settings.gpu_reserve == 700
    assert settings.max_upload == 9


@pytest.mark.parametrize("old", sorted(config.REPLACED))
def test_a_setting_no_longer_read_is_refused_with_its_replacement(old):
    with pytest.raises(ValueError, match=f"{old} is no longer read; use"):
        config.load({old: "1"})
    assert config.load({old: ""}) == config.load({})


def test_custom_words_are_separated_by_commas_or_line_breaks():
    env = {"CUSTOM_WORDS": " Grafana, Visual  Studio Code\r\nnode.js,\n\n,Grafana\n - Jellyfin,"}
    assert config.load(env).custom_words == ("Grafana", "Visual Studio Code", "node.js", "Jellyfin")
    for empty in ({}, {"CUSTOM_WORDS": ""}, {"CUSTOM_WORDS": " ,\n "}):
        assert config.load(empty).custom_words == ()


def test_only_the_english_model_gets_custom_words_and_only_those_it_can_write():
    s = config.load({"CUSTOM_WORDS": 'Grafana,C++,Zoë,<blank>,"quoted",-dash'})
    assert s.words_for(s.models[0]) == ["Grafana", "Zoë", "-dash"]
    assert [s.words_for(m) for m in s.models[1:]] == [[]] * (len(s.models) - 1)


def test_the_served_models_fit_together():
    models = config.Settings().models
    assert len({m.id for m in models}) == len(models)
    assert len({m.file for m in models} | {config.Settings().language_model}) == len(models) + 1
    assert config.AUTO not in {m.id for m in models}
    for m in models:
        assert m.languages
        assert len(set(m.languages)) == len(m.languages)
        assert set(m.languages) <= set(config.LANGUAGE_NAMES)
    # The default model, for requests that name none, is the English one, the only one cleaned of fillers.
    assert models[0].languages == ("en",)
    assert [m.english_cleanup for m in models] == [True] + [False] * (len(models) - 1)


def test_a_model_is_found_by_its_name_and_the_first_is_the_default():
    s = config.Settings()
    assert s.model("") is s.models[0]
    for m in s.models:
        assert s.model(m.id) is m
    assert s.model("whisper-1") is None


def test_a_language_gets_the_first_model_that_transcribes_it():
    s = config.Settings()
    for m in s.models:
        for language in m.languages:
            chosen = s.model_for(language)
            assert language in chosen.languages
            assert s.models.index(chosen) <= s.models.index(m)
    assert s.model_for("en") is s.models[0]
    assert s.model_for("xx") is None


def test_a_bad_deployment_value_is_refused_by_name():
    with pytest.raises(ValueError, match="PORT"):
        config.load({"PORT": "eighty"})
    with pytest.raises(ValueError, match="MAX_UPLOAD"):
        config.load({"MAX_UPLOAD": "0"})
