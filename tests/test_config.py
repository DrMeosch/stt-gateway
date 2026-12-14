import pytest

from stt_gateway import config
from stt_gateway.audio import RATE
from stt_gateway.transcribe import RESEND_SHIFT


def test_the_decided_values_fit_together():
    s = config.Settings()
    assert 0 < s.piece_min < s.piece_target < s.piece_max
    assert 2 * s.piece_min <= s.piece_target  # a rest over the target cut in half gives pieces of at least piece_min
    assert s.piece_context > 0
    # A piece sent once more is at most RESEND_SHIFT longer, which must stay within the longest request.
    assert s.piece_context >= 2 * RESEND_SHIFT / RATE
    assert s.idle_timeout > 0
    assert s.max_audio > s.piece_max


def test_the_decided_values_ignore_the_environment():
    env = {"IDLE_TIMEOUT": "1", "PIECE_MAX": "60", "PIECE_TARGET": "50", "PIECE_CONTEXT": "0", "MAX_AUDIO": "9"}
    assert config.load(env) == config.load({})


def test_deployment_settings_come_from_the_environment_and_empty_keeps_the_default():
    settings = config.load({"PORT": "9000", "PARAKEET_THREADS": "", "MODEL_PATH": "/m.gguf", "FFMPEG": "/bin/ff"})
    assert settings.port == 9000
    assert settings.parakeet_threads == config.Settings().parakeet_threads
    assert settings.model_path == "/m.gguf"
    assert settings.ffmpeg == "/bin/ff"


def test_a_bad_deployment_value_is_refused_by_name():
    with pytest.raises(ValueError, match="PORT"):
        config.load({"PORT": "eighty"})
