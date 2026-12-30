# syntax=docker/dockerfile:1.7
#
# One image per variant, both from this file:
#   CPU: docker buildx build --build-arg VARIANT=cpu .  (published for linux/arm64; it also builds on amd64)
#   CUDA 12 for NVIDIA Maxwell GPUs, and the CPU where no GPU is found (linux/amd64):
#     docker buildx build --build-arg VARIANT=cuda .
# The `test` target runs the tests in the image: docker buildx build --target test . (the tests need no GPU)
#
# The gateway is the container's main process; it starts the speech engine (transcribe.cpp, one process for each
# model in use) itself. The speech models and the VAD model are part of the image (checked against their SHA-256),
# so a container needs no download and no volume.
# The licences of the gateway and of everything the image adds to its base image are under
# /usr/share/doc/stt-gateway (LICENSE, THIRD-PARTY.md, transcribe.cpp/ with the licences of the speech engine, and
# ffmpeg/ with the source ffmpeg was built from).
#
# The published images are reproducible (see .github/workflows/images.yml), so that an update downloads only the layers
# whose content changed (Docker's classic image store: also every layer above them): what is copied into the image uses
# COPY --link, and what a RUN step writes there has no time of the build in it.

ARG VARIANT=cpu

FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS build-cpu
FROM nvidia/cuda:12.9.2-devel-ubuntu24.04@sha256:16656a1ef115bca9e1f820c6349876f1486d2b3c9a0e615773799fe402960dc5 AS build-cuda
FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS base-cpu
FROM nvidia/cuda:12.9.2-runtime-ubuntu24.04@sha256:6d2a0dabc50c3bf14d27fc66822b6b1f94a325807ace17bd1997762307790587 AS base-cuda

# The speech models, converted to GGUF and quantized by the transcribe.cpp project; each is stored under the name the
# requests use (see stt_gateway/config.py).
FROM scratch AS models
# English: NVIDIA parakeet-tdt-0.6b-v2 (CC-BY-4.0), 8-bit (Q8_0).
ADD --chmod=0644 --checksum=sha256:f0d0e99cebb6d3b83f1f7069b82b5d3c2e39a54545b0da039cb4bafd9c4e5caa \
    https://huggingface.co/handy-computer/parakeet-tdt-0.6b-v2-gguf/resolve/58239cf6d0ecb0af921e7936c1e5e0a8dba91dbb/parakeet-tdt-0.6b-v2-Q8_0.gguf \
    /parakeet-tdt-0.6b-v2.gguf
# German (also English, Spanish, French): NVIDIA canary-1b-flash (CC-BY-4.0), told the language of each request;
# 4-bit K-quants (Q4_K_M), so that it fits in about 1 GB of GPU memory, as the others do (see README.md).
ADD --chmod=0644 --checksum=sha256:ba671f83391f22e81bb62b5d3a941d38afef7c14e56cbf24fbb455ca7de81f7a \
    https://huggingface.co/handy-computer/canary-1b-flash-gguf/resolve/c1a2a0729e7fe5c0ac99b5919fe274930b1b0793/canary-1b-flash-Q4_K_M.gguf \
    /canary-1b-flash.gguf
# Russian: ai-sage GigaAM-v3 e2e-RNN-T (MIT), 8-bit (Q8_0).
ADD --chmod=0644 --checksum=sha256:78d63b47723b7f8d78c6113a6ef983b5a86e2a86f6c273e1f5cb6967b1c4467a \
    https://huggingface.co/handy-computer/gigaam-v3-e2e-rnnt-gguf/resolve/3efd5b39882ceadca5570a8fb9fa1a2c801d6d6d/gigaam-v3-e2e-rnnt-Q8_0.gguf \
    /gigaam-v3-e2e-rnnt.gguf
# The language of a recording, for the model name "auto": SpeechBrain lang-id-voxlingua107-ecapa (Apache-2.0), 8-bit
# (Q8_0).
ADD --chmod=0644 --checksum=sha256:063e6cb0af3d53085fc7d68356dfde5ecee2ffa7bc79855f7e4ff930081bfe3a \
    https://huggingface.co/handy-computer/lang-id-voxlingua107-ecapa-gguf/resolve/e59f0f3847e77723b7d58447ef9456fa0c7e9436/lang-id-voxlingua107-ecapa-Q8_0.gguf \
    /lang-id-voxlingua107-ecapa.gguf
# Silero VAD v6.2 (MIT).
ADD --chmod=0644 --checksum=sha256:1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3 \
    https://raw.githubusercontent.com/snakers4/silero-vad/be95df9152c0d7618fa1edfeb296fc3dae32376f/src/silero_vad/data/silero_vad.onnx \
    /silero_vad.onnx

# ffmpeg from the FFmpeg release tarball (signed by the FFmpeg release key), decoding audio only, under the LGPL 2.1
# or later: see docker/build-ffmpeg.sh. Built on the Ubuntu of both images, so it runs on either.
FROM base-cpu AS ffmpeg
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential xz-utils pkgconf zlib1g-dev libspeex-dev \
        $(if [ "$(uname -m)" = x86_64 ]; then echo nasm; fi) \
    && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:1a4d394ae63d190a526cd052eb4415c156b5c5e2df37efab41a7de0b8fde2433 \
    https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz /opt/ffmpeg/source/
COPY docker/build-ffmpeg.sh /opt/ffmpeg/source/
RUN /opt/ffmpeg/source/build-ffmpeg.sh /opt/ffmpeg/source/ffmpeg-9.1.tar.xz /opt/ffmpeg \
    && tar -xJf /opt/ffmpeg/source/ffmpeg-9.1.tar.xz -C /opt/ffmpeg/source --strip-components=1 --no-same-owner \
        ffmpeg-9.1/COPYING.LGPLv2.1 ffmpeg-9.1/LICENSE.md \
    && chmod 0644 /opt/ffmpeg/source/ffmpeg-9.1.tar.xz /opt/ffmpeg/source/COPYING.LGPLv2.1 /opt/ffmpeg/source/LICENSE.md

# The speech engine: the transcribe.cpp library and its Python binding, from the release 0.6.0 (see
# docker/build-transcribe.sh).
FROM build-${VARIANT} AS engine
ARG VARIANT
ARG TRANSCRIBE_COMMIT=fcdf11ce393741db1bf7a84c9d3b6d74c6684866
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates \
        $(if [ "$(uname -m)" = aarch64 ]; then echo g++-14; fi) \
    && rm -rf /var/lib/apt/lists/*
RUN git init -q /src \
    && git -C /src fetch -q --depth 1 https://github.com/handy-computer/transcribe.cpp "$TRANSCRIBE_COMMIT" \
    && git -C /src checkout -q FETCH_HEAD
COPY docker/build-transcribe.sh /usr/local/bin/
RUN build-transcribe.sh /src "$VARIANT" /opt/transcribe \
    && install -D -m 0644 /src/LICENSE /opt/transcribe/share/licenses/transcribe/LICENSE
RUN install -D -m 0644 -t /opt/transcribe-doc /src/LICENSE /src/THIRD-PARTY-LICENSES.md

FROM base-${VARIANT} AS app
# In the environment of the RUN steps: Python then writes .pyc files that are checked by the hash of their source, not
# its time, and useradd writes no date.
ARG SOURCE_DATE_EPOCH=0
# First, with only the base image below: Docker's classic image store downloads every layer above a changed one again,
# so after a new base image such a server downloads the models once more, but not after any other change.
COPY --link --from=models / /opt/models/
# The logs and ldconfig's cache file record when and where the step ran.
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv zlib1g libspeex1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* /var/log/apt /var/log/dpkg.log /var/log/alternatives.log /var/cache/ldconfig/aux-cache
COPY requirements.txt /opt/stt-gateway/
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --require-hashes -r /opt/stt-gateway/requirements.txt
COPY --link --from=ffmpeg /opt/ffmpeg/bin/ffmpeg /usr/local/bin/ffmpeg
COPY --link --from=ffmpeg /opt/ffmpeg/source/ /usr/share/doc/stt-gateway/ffmpeg/
COPY --link --from=engine /opt/transcribe/ /opt/transcribe/
COPY --link --from=engine /opt/transcribe-doc/ /usr/share/doc/stt-gateway/transcribe.cpp/
COPY --link docker/stt-engine /usr/local/bin/
COPY --link stt_gateway /opt/stt-gateway/stt_gateway
COPY --link LICENSE THIRD-PARTY.md /usr/share/doc/stt-gateway/
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/opt/stt-gateway:/opt/transcribe/python \
    TRANSCRIBE_LIBRARY=/opt/transcribe/lib/libtranscribe.so \
    PYTHONUNBUFFERED=1
RUN useradd --system --uid 10001 --no-create-home --home-dir /nonexistent stt
WORKDIR /tmp

FROM app AS test
COPY requirements-test.txt /opt/stt-gateway/
RUN /opt/venv/bin/pip install --no-cache-dir --require-hashes -r /opt/stt-gateway/requirements-test.txt
COPY pyproject.toml /opt/stt-gateway/
COPY tests /opt/stt-gateway/tests
USER stt
WORKDIR /opt/stt-gateway
RUN python -m pytest -p no:cacheprovider -q

FROM app AS runtime
USER stt
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\") or 8000}/health', timeout=4)"
ENTRYPOINT ["python", "-m", "stt_gateway"]
