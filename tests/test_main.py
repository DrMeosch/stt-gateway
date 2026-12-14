import os

import stt_gateway  # noqa: F401


def test_onnxruntime_telemetry_is_off():
    # stt_gateway, imported above, turns it off before onnxruntime is loaded.
    assert os.environ["ORT_DISABLE_TELEMETRY"] == "1"
