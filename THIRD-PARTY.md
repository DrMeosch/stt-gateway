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

### lang-id-voxlingua107-ecapa

lang-id-voxlingua107-ecapa by SpeechBrain, https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa, Apache
License 2.0, https://www.apache.org/licenses/LICENSE-2.0 (text below). It names the language of a recording and is
converted and quantized as the speech models are. The file is `lang-id-voxlingua107-ecapa-Q8_0.gguf` of
https://huggingface.co/handy-computer/lang-id-voxlingua107-ecapa-gguf at revision
`e59f0f3847e77723b7d58447ef9456fa0c7e9436`, as `/opt/models/lang-id-voxlingua107-ecapa.gguf`. Its notice:

    Modifications: handy-computer converted
    https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa at commit
    0253049 to GGUF for transcribe.cpp
    (https://github.com/handy-computer/transcribe.cpp). Conversion repackages the
    weights, renaming and re-laying-out tensors; the quantized files (Q8_0) also
    store them at reduced numeric precision. The weights were not retrained or
    fine-tuned.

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

### Apache License 2.0

For lang-id-voxlingua107-ecapa:

                                     Apache License
                               Version 2.0, January 2004
                            http://www.apache.org/licenses/

       TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

       1. Definitions.

          "License" shall mean the terms and conditions for use, reproduction,
          and distribution as defined by Sections 1 through 9 of this document.

          "Licensor" shall mean the copyright owner or entity authorized by
          the copyright owner that is granting the License.

          "Legal Entity" shall mean the union of the acting entity and all
          other entities that control, are controlled by, or are under common
          control with that entity. For the purposes of this definition,
          "control" means (i) the power, direct or indirect, to cause the
          direction or management of such entity, whether by contract or
          otherwise, or (ii) ownership of fifty percent (50%) or more of the
          outstanding shares, or (iii) beneficial ownership of such entity.

          "You" (or "Your") shall mean an individual or Legal Entity
          exercising permissions granted by this License.

          "Source" form shall mean the preferred form for making modifications,
          including but not limited to software source code, documentation
          source, and configuration files.

          "Object" form shall mean any form resulting from mechanical
          transformation or translation of a Source form, including but
          not limited to compiled object code, generated documentation,
          and conversions to other media types.

          "Work" shall mean the work of authorship, whether in Source or
          Object form, made available under the License, as indicated by a
          copyright notice that is included in or attached to the work
          (an example is provided in the Appendix below).

          "Derivative Works" shall mean any work, whether in Source or Object
          form, that is based on (or derived from) the Work and for which the
          editorial revisions, annotations, elaborations, or other modifications
          represent, as a whole, an original work of authorship. For the purposes
          of this License, Derivative Works shall not include works that remain
          separable from, or merely link (or bind by name) to the interfaces of,
          the Work and Derivative Works thereof.

          "Contribution" shall mean any work of authorship, including
          the original version of the Work and any modifications or additions
          to that Work or Derivative Works thereof, that is intentionally
          submitted to Licensor for inclusion in the Work by the copyright owner
          or by an individual or Legal Entity authorized to submit on behalf of
          the copyright owner. For the purposes of this definition, "submitted"
          means any form of electronic, verbal, or written communication sent
          to the Licensor or its representatives, including but not limited to
          communication on electronic mailing lists, source code control systems,
          and issue tracking systems that are managed by, or on behalf of, the
          Licensor for the purpose of discussing and improving the Work, but
          excluding communication that is conspicuously marked or otherwise
          designated in writing by the copyright owner as "Not a Contribution."

          "Contributor" shall mean Licensor and any individual or Legal Entity
          on behalf of whom a Contribution has been received by Licensor and
          subsequently incorporated within the Work.

       2. Grant of Copyright License. Subject to the terms and conditions of
          this License, each Contributor hereby grants to You a perpetual,
          worldwide, non-exclusive, no-charge, royalty-free, irrevocable
          copyright license to reproduce, prepare Derivative Works of,
          publicly display, publicly perform, sublicense, and distribute the
          Work and such Derivative Works in Source or Object form.

       3. Grant of Patent License. Subject to the terms and conditions of
          this License, each Contributor hereby grants to You a perpetual,
          worldwide, non-exclusive, no-charge, royalty-free, irrevocable
          (except as stated in this section) patent license to make, have made,
          use, offer to sell, sell, import, and otherwise transfer the Work,
          where such license applies only to those patent claims licensable
          by such Contributor that are necessarily infringed by their
          Contribution(s) alone or by combination of their Contribution(s)
          with the Work to which such Contribution(s) was submitted. If You
          institute patent litigation against any entity (including a
          cross-claim or counterclaim in a lawsuit) alleging that the Work
          or a Contribution incorporated within the Work constitutes direct
          or contributory patent infringement, then any patent licenses
          granted to You under this License for that Work shall terminate
          as of the date such litigation is filed.

       4. Redistribution. You may reproduce and distribute copies of the
          Work or Derivative Works thereof in any medium, with or without
          modifications, and in Source or Object form, provided that You
          meet the following conditions:

          (a) You must give any other recipients of the Work or
              Derivative Works a copy of this License; and

          (b) You must cause any modified files to carry prominent notices
              stating that You changed the files; and

          (c) You must retain, in the Source form of any Derivative Works
              that You distribute, all copyright, patent, trademark, and
              attribution notices from the Source form of the Work,
              excluding those notices that do not pertain to any part of
              the Derivative Works; and

          (d) If the Work includes a "NOTICE" text file as part of its
              distribution, then any Derivative Works that You distribute must
              include a readable copy of the attribution notices contained
              within such NOTICE file, excluding those notices that do not
              pertain to any part of the Derivative Works, in at least one
              of the following places: within a NOTICE text file distributed
              as part of the Derivative Works; within the Source form or
              documentation, if provided along with the Derivative Works; or,
              within a display generated by the Derivative Works, if and
              wherever such third-party notices normally appear. The contents
              of the NOTICE file are for informational purposes only and
              do not modify the License. You may add Your own attribution
              notices within Derivative Works that You distribute, alongside
              or as an addendum to the NOTICE text from the Work, provided
              that such additional attribution notices cannot be construed
              as modifying the License.

          You may add Your own copyright statement to Your modifications and
          may provide additional or different license terms and conditions
          for use, reproduction, or distribution of Your modifications, or
          for any such Derivative Works as a whole, provided Your use,
          reproduction, and distribution of the Work otherwise complies with
          the conditions stated in this License.

       5. Submission of Contributions. Unless You explicitly state otherwise,
          any Contribution intentionally submitted for inclusion in the Work
          by You to the Licensor shall be under the terms and conditions of
          this License, without any additional terms or conditions.
          Notwithstanding the above, nothing herein shall supersede or modify
          the terms of any separate license agreement you may have executed
          with Licensor regarding such Contributions.

       6. Trademarks. This License does not grant permission to use the trade
          names, trademarks, service marks, or product names of the Licensor,
          except as required for reasonable and customary use in describing the
          origin of the Work and reproducing the content of the NOTICE file.

       7. Disclaimer of Warranty. Unless required by applicable law or
          agreed to in writing, Licensor provides the Work (and each
          Contributor provides its Contributions) on an "AS IS" BASIS,
          WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
          implied, including, without limitation, any warranties or conditions
          of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
          PARTICULAR PURPOSE. You are solely responsible for determining the
          appropriateness of using or redistributing the Work and assume any
          risks associated with Your exercise of permissions under this License.

       8. Limitation of Liability. In no event and under no legal theory,
          whether in tort (including negligence), contract, or otherwise,
          unless required by applicable law (such as deliberate and grossly
          negligent acts) or agreed to in writing, shall any Contributor be
          liable to You for damages, including any direct, indirect, special,
          incidental, or consequential damages of any character arising as a
          result of this License or out of the use or inability to use the
          Work (including but not limited to damages for loss of goodwill,
          work stoppage, computer failure or malfunction, or any and all
          other commercial damages or losses), even if such Contributor
          has been advised of the possibility of such damages.

       9. Accepting Warranty or Additional Liability. While redistributing
          the Work or Derivative Works thereof, You may choose to offer,
          and charge a fee for, acceptance of support, warranty, indemnity,
          or other liability obligations and/or rights consistent with this
          License. However, in accepting such obligations, You may act only
          on Your own behalf and on Your sole responsibility, not on behalf
          of any other Contributor, and only if You agree to indemnify,
          defend, and hold each Contributor harmless for any liability
          incurred by, or claims asserted against, such Contributor by reason
          of your accepting any such warranty or additional liability.

       END OF TERMS AND CONDITIONS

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
