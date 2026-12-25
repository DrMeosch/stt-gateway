# Third-party software and models

stt-gateway itself is under the MIT licence ([LICENSE](LICENSE)). Its images contain the third-party software and
models below, each under its own licence. This file is in each image as `/usr/share/doc/stt-gateway/THIRD-PARTY.md`.
The Python packages of `requirements.txt` carry their licences in the image's virtual environment
(`/opt/venv/lib/python3*/site-packages/*.dist-info`), and the Ubuntu packages theirs under `/usr/share/doc`.

## Models

The speech models are GGUF files converted from the original checkpoints and quantized by the transcribe.cpp project
(https://huggingface.co/handy-computer): the conversion renames and re-lays-out the tensors, and the quantization
stores them at reduced numeric precision; the weights were not retrained or fine-tuned. stt-gateway uses the files as
published and does not change them. Each is in the image under `/opt/models/`, named after the model.

### parakeet-tdt-0.6b-v2

parakeet-tdt-0.6b-v2 by NVIDIA, https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2, CC-BY-4.0,
https://creativecommons.org/licenses/by/4.0/. The file is `parakeet-tdt-0.6b-v2-Q8_0.gguf` of
https://huggingface.co/handy-computer/parakeet-tdt-0.6b-v2-gguf at revision
`58239cf6d0ecb0af921e7936c1e5e0a8dba91dbb`, as `/opt/models/parakeet-tdt-0.6b-v2.gguf`.

### canary-1b-flash

canary-1b-flash by NVIDIA, https://huggingface.co/nvidia/canary-1b-flash, CC-BY-4.0,
https://creativecommons.org/licenses/by/4.0/. The file is `canary-1b-flash-Q4_K_M.gguf` (4-bit K-quants) of
https://huggingface.co/handy-computer/canary-1b-flash-gguf at revision `c1a2a0729e7fe5c0ac99b5919fe274930b1b0793`,
as `/opt/models/canary-1b-flash.gguf`.

### GigaAM-v3 e2e RNN-T

GigaAM-v3 (the e2e RNN-T variant) by ai-sage (Salute Devices), https://huggingface.co/ai-sage/GigaAM-v3, MIT licence
(text below). The file is `gigaam-v3-e2e-rnnt-Q8_0.gguf` of
https://huggingface.co/handy-computer/gigaam-v3-e2e-rnnt-gguf at revision `3efd5b39882ceadca5570a8fb9fa1a2c801d6d6d`,
as `/opt/models/gigaam-v3-e2e-rnnt.gguf`.

    Copyright (c) 2026 Giga

### Silero VAD

`silero_vad.onnx` (v6.2) of https://github.com/snakers4/silero-vad at commit
`be95df9152c0d7618fa1edfeb296fc3dae32376f`, as `/opt/models/silero_vad.onnx`. MIT licence (text below):

    Copyright (c) 2020-present Silero Team

## Test speech

The smoke test clips in `.github/scripts/speech/` are in the repository only, not in the images. They are LibriVox
recordings (public domain) taken from LibriSpeech (https://www.openslr.org/12, CC-BY-4.0), Multilingual LibriSpeech
(https://www.openslr.org/94, CC-BY-4.0) and Russian LibriSpeech (https://www.openslr.org/96, public domain in the
USA); see the README there for each clip.

## Programs

### transcribe.cpp

The speech engine's library (`/opt/transcribe/lib/`: `libtranscribe.so`, the ggml libraries and their CPU and CUDA
backend modules) and its Python binding (`/opt/transcribe/python/transcribe_cpp`), built from
https://github.com/handy-computer/transcribe.cpp at commit `fcdf11ce393741db1bf7a84c9d3b6d74c6684866` (release
0.6.0) by [`docker/build-transcribe.sh`](docker/build-transcribe.sh). MIT licence (text below):

    Copyright (c) 2026 The transcribe.cpp authors

Its Unicode codepoint tables, taken from llama.cpp (MIT), are generated from the Unicode Character Database, under
the Unicode License V3 (text below).

It vendors and compiles in the components below. Their licence texts are also in each image under
`/usr/share/doc/stt-gateway/transcribe.cpp/` (transcribe.cpp's `LICENSE` and `THIRD-PARTY-LICENSES.md`).

### ggml

https://github.com/ggml-org/ggml at commit `2ca32666e16586ff4e8008b8c92f2e534b8e4f51` with transcribe.cpp's patches,
as vendored in transcribe.cpp. MIT licence (text below):

    Copyright (c) 2023-2026 The ggml authors

### miniz

miniz 3.1.1 (https://github.com/richgel999/miniz), as vendored in transcribe.cpp. MIT licence (text below):

    Copyright 2013-2014 RAD Game Tools and Valve Software
    Copyright 2010-2014 Rich Geldreich and Tenacious Software LLC

### FFmpeg

`/usr/local/bin/ffmpeg`, built from the FFmpeg 9.1 release (https://ffmpeg.org/releases/ffmpeg-9.1.tar.xz) by
[`docker/build-ffmpeg.sh`](docker/build-ffmpeg.sh), without `--enable-gpl`, `--enable-version3` or
`--enable-nonfree`, so it is under the GNU Lesser General Public License version 2.1 or later. FFmpeg is a trademark
of Fabrice Bellard. Each image holds the complete corresponding source under `/usr/share/doc/stt-gateway/ffmpeg/`:
the release tarball `ffmpeg-9.1.tar.xz`, the build script `build-ffmpeg.sh`, and FFmpeg's `LICENSE.md` and
`COPYING.LGPLv2.1`. `ffmpeg -buildconf` prints the configuration it was built with. Besides the C library, it links
only zlib and libspeex, from the image's Ubuntu packages `zlib1g` and `libspeex1` (their licences are under
`/usr/share/doc/zlib1g` and `/usr/share/doc/libspeex1`).

### NVIDIA CUDA (`cuda` image only)

The `cuda` image is built on NVIDIA's `nvidia/cuda:12.9.2-runtime-ubuntu24.04` image and contains NVIDIA CUDA
components (among them the CUDA runtime and cuBLAS libraries that the speech engine uses). They are licensed under
the NVIDIA Deep Learning Container License
(https://developer.download.nvidia.com/licenses/NVIDIA_Deep_Learning_Container_License.pdf) and the NVIDIA CUDA
Toolkit End User License Agreement (https://docs.nvidia.com/cuda/eula/index.html). By pulling or using the `cuda`
image you accept those terms. The `cpu` image contains no NVIDIA software.

## Licence texts

### MIT licence

For GigaAM-v3, Silero VAD, transcribe.cpp, ggml and miniz, each with its copyright notice above:

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

### Unicode License V3

    UNICODE LICENSE V3

    COPYRIGHT AND PERMISSION NOTICE

    Copyright © 1991-2026 Unicode, Inc.

    NOTICE TO USER: Carefully read the following legal agreement. BY
    DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
    SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
    TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
    DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

    Permission is hereby granted, free of charge, to any person obtaining a
    copy of data files and any associated documentation (the "Data Files") or
    software and any associated documentation (the "Software") to deal in the
    Data Files or Software without restriction, including without limitation
    the rights to use, copy, modify, merge, publish, distribute, and/or sell
    copies of the Data Files or Software, and to permit persons to whom the
    Data Files or Software are furnished to do so, provided that either (a)
    this copyright and permission notice appear with all copies of the Data
    Files or Software, or (b) this copyright and permission notice appear in
    associated Documentation.

    THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
    KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
    MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
    THIRD PARTY RIGHTS.

    IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
    BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
    OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
    WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
    ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
    FILES OR SOFTWARE.

    Except as contained in this notice, the name of a copyright holder shall
    not be used in advertising or otherwise to promote the sale, use or other
    dealings in these Data Files or Software without prior written
    authorization of the copyright holder.
