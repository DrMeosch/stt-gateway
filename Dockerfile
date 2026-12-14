# syntax=docker/dockerfile:1.7
#
# One image per variant, both from this file:
#   CPU (linux/arm64): docker buildx build --build-arg VARIANT=cpu .
#   CUDA 12, NVIDIA Maxwell GPUs (linux/amd64): docker buildx build --build-arg VARIANT=cuda .
# The `test` target runs the tests in the image: docker buildx build --target test .
#
# The gateway is the container's main process; it starts parakeet-server itself. The speech model and the VAD
# model are part of the image (checked against their SHA-256), so a container needs no download and no volume.
# The licences of the gateway and of everything the image adds to its base image are under
# /usr/share/doc/stt-gateway (LICENSE, THIRD-PARTY.md, and ffmpeg/ with the source ffmpeg was built from).

ARG VARIANT=cpu

FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS build-cpu
FROM nvidia/cuda:12.9.2-devel-ubuntu24.04@sha256:16656a1ef115bca9e1f820c6349876f1486d2b3c9a0e615773799fe402960dc5 AS build-cuda
FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391 AS base-cpu
FROM nvidia/cuda:12.9.2-runtime-ubuntu24.04@sha256:6d2a0dabc50c3bf14d27fc66822b6b1f94a325807ace17bd1997762307790587 AS base-cuda

# parakeet-tdt-0.6b-v2 (CC-BY-4.0), converted for parakeet.cpp; each image holds one file under the same name.
# CPU: 8-bit weights.
FROM scratch AS model-cpu
ADD --checksum=sha256:2027e2e1a4dc60ccdd8558f93b15e7c0db4ef8895b4e82e889f3a6275d8119c6 \
    https://huggingface.co/mudler/parakeet-cpp-gguf/resolve/07a08a3a405d20c5434b9a1442f6e6cf571f57ad/tdt-0.6b-v2-q8_0.gguf \
    /parakeet-tdt-0.6b-v2.gguf
# CUDA: 5-bit K-quant weights, about 190 MiB less GPU memory than the 8-bit ones.
FROM scratch AS model-cuda
ADD --checksum=sha256:1ba06d039a2c38d2d1b6b512230ab62ecd04d8bf3be45234dd1ddc507b6393b8 \
    https://huggingface.co/mudler/parakeet-cpp-gguf/resolve/07a08a3a405d20c5434b9a1442f6e6cf571f57ad/tdt-0.6b-v2-q5_k.gguf \
    /parakeet-tdt-0.6b-v2.gguf
FROM model-${VARIANT} AS model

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

# parakeet-server from parakeet.cpp at a fixed commit.
FROM build-${VARIANT} AS parakeet
ARG VARIANT
ARG PARAKEET_COMMIT=01abde80dd018570f7590bf59fcb46a495e8c0c2
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN git init -q /src \
    && git -C /src fetch -q --depth 1 https://github.com/mudler/parakeet.cpp "$PARAKEET_COMMIT" \
    && git -C /src checkout -q FETCH_HEAD \
    && git -C /src submodule update -q --init --depth 1 third_party/ggml
COPY docker/build-parakeet.sh /usr/local/bin/
RUN build-parakeet.sh /src "$VARIANT" /opt/parakeet/bin

FROM base-${VARIANT} AS app
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv libgomp1 zlib1g libspeex1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=model /parakeet-tdt-0.6b-v2.gguf /opt/models/
# Silero VAD v6.2 (MIT).
ADD --checksum=sha256:1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3 \
    https://raw.githubusercontent.com/snakers4/silero-vad/be95df9152c0d7618fa1edfeb296fc3dae32376f/src/silero_vad/data/silero_vad.onnx \
    /opt/models/silero_vad.onnx
RUN chmod 0644 /opt/models/*
COPY requirements.txt /opt/stt-gateway/
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --require-hashes -r /opt/stt-gateway/requirements.txt
COPY --from=ffmpeg /opt/ffmpeg/bin/ffmpeg /usr/local/bin/ffmpeg
COPY --from=ffmpeg /opt/ffmpeg/source/ /usr/share/doc/stt-gateway/ffmpeg/
COPY --from=parakeet /opt/parakeet/bin/ /opt/parakeet/bin/
COPY stt_gateway /opt/stt-gateway/stt_gateway
COPY LICENSE THIRD-PARTY.md /usr/share/doc/stt-gateway/
ENV PATH=/opt/venv/bin:/opt/parakeet/bin:$PATH \
    PYTHONPATH=/opt/stt-gateway \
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
