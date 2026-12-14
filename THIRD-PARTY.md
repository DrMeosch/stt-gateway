# Third-party software and models

stt-gateway itself is under the MIT licence ([LICENSE](LICENSE)). Its images contain the third-party software and
models below, each under its own licence. This file is in each image as `/usr/share/doc/stt-gateway/THIRD-PARTY.md`.
The Python packages of `requirements.txt` carry their licences in the image's virtual environment
(`/opt/venv/lib/python3*/site-packages/*.dist-info`), and the Ubuntu packages theirs under `/usr/share/doc`.

## Models

### parakeet-tdt-0.6b-v2

parakeet-tdt-0.6b-v2 by NVIDIA, https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2, CC-BY-4.0,
https://creativecommons.org/licenses/by/4.0/; converted to GGUF and quantized (q8_0, q5_k) by the parakeet.cpp
project, https://huggingface.co/mudler/parakeet-cpp-gguf.

The `cpu` image holds `tdt-0.6b-v2-q8_0.gguf` and the `cuda` image `tdt-0.6b-v2-q5_k.gguf` of
https://huggingface.co/mudler/parakeet-cpp-gguf at revision `07a08a3a405d20c5434b9a1442f6e6cf571f57ad`, as
`/opt/models/parakeet-tdt-0.6b-v2.gguf`. The files are used as published; stt-gateway does not change them.

### Silero VAD

`silero_vad.onnx` (v6.2) of https://github.com/snakers4/silero-vad at commit
`be95df9152c0d7618fa1edfeb296fc3dae32376f`, as `/opt/models/silero_vad.onnx`. MIT licence (text below):

    Copyright (c) 2020-present Silero Team

## Programs

### parakeet.cpp

`parakeet-server`, built from https://github.com/mudler/parakeet.cpp at commit
`01abde80dd018570f7590bf59fcb46a495e8c0c2`. It includes the code below. MIT licence (text below):

    Copyright (c) 2026 the parakeet.cpp authors

Its Unicode property tables are generated from the Unicode Character Database 16.0.0, under the Unicode License V3
(text below).

### ggml

https://github.com/ggml-org/ggml at commit `e705c5fed490514458bdd2eaddc43bd098fcce9b` (a submodule of parakeet.cpp),
compiled into `parakeet-server`. MIT licence (text below):

    Copyright (c) 2023-2026 The ggml authors

### cpp-httplib

`httplib.h` 0.18.3 (https://github.com/yhirose/cpp-httplib), as included in parakeet.cpp's server, compiled into
`parakeet-server`. MIT licence (text below):

    Copyright (c) 2024 Yuji Hirose. All rights reserved.
    Copyright (c) 2017 yhirose

### dr_wav

`dr_wav.h` 0.14.6 by David Reid (https://github.com/mackron/dr_libs), as included in parakeet.cpp, compiled into
`parakeet-server`. Its author offers it as public domain (Unlicense) or under MIT No Attribution; it is used here
under MIT No Attribution:

    Copyright 2023 David Reid

    Permission is hereby granted, free of charge, to any person obtaining a copy of
    this software and associated documentation files (the "Software"), to deal in
    the Software without restriction, including without limitation the rights to
    use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
    of the Software, and to permit persons to whom the Software is furnished to do
    so.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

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
components (among them the CUDA runtime and cuBLAS libraries that `parakeet-server` uses). They are licensed under
the NVIDIA Deep Learning Container License
(https://developer.download.nvidia.com/licenses/NVIDIA_Deep_Learning_Container_License.pdf) and the NVIDIA CUDA
Toolkit End User License Agreement (https://docs.nvidia.com/cuda/eula/index.html). By pulling or using the `cuda`
image you accept those terms. The `cpu` image contains no NVIDIA software.

## Licence texts

### MIT licence

For Silero VAD, parakeet.cpp, ggml and cpp-httplib, each with its copyright notice above:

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
