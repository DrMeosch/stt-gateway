"""OpenAI-compatible speech-to-text gateway that splits long audio at pauses for a local parakeet-server."""

import os

# onnxruntime (for Silero VAD) would send usage telemetry to Microsoft; the gateway sends nothing off the host.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
