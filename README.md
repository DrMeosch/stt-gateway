# stt-gateway

An OpenAI-compatible speech-to-text service for English. It takes one ordinary upload of any length up to 2 hours,
cuts it into pieces of about 12 seconds at pauses, and has each piece transcribed by a local
[parakeet.cpp](https://github.com/mudler/parakeet.cpp) `parakeet-server` running NVIDIA's
`parakeet-tdt-0.6b-v2`. It has no authentication of its own: run it behind a proxy or API gateway that
authenticates the callers (see [Security](#security)).

Why the pieces: Parakeet's memory grows quickly with the length of what it hears (one 5-minute upload asked for
3.57 GB on a 2 GB GPU and took the server down), and Parakeet v2 drops whole stretches of speech in long uploads.
Short pieces fit the GPU and keep every word.

## What it does with a request

1. Decodes the upload with ffmpeg to 16 kHz mono: the common audio formats and containers (WAV, MP3, AAC and M4A,
   Ogg Vorbis, Opus and Speex, WebM and Matroska, FLAC, WMA, AMR, AC-3 and more; the full list is in
   [`docker/build-ffmpeg.sh`](docker/build-ffmpeg.sh)), also the audio of a video file.
2. Audio up to the piece target (12 s) goes to the server in one request. Longer audio is cut where
   [Silero VAD](https://github.com/snakers4/silero-vad) finds pauses, as the dictation tool
   [diktat](https://github.com/DrMeosch/diktat) does: each piece aims at 12 s and is
   at least 5 s and at most 15 s long; where no pause fits, the cut is hard, at 15 s (when that would leave under 5 s, the stretch is cut in half instead, so no piece is under 5 s).
3. Sends each piece with 2 s of the real audio on each side, asking for word timestamps. A word is kept only by the
   piece whose own interval holds the word's midpoint, so a word at a cut is neither lost nor repeated. The kept
   words are joined with single spaces and cleaned (see [Cleaning the transcript](#cleaning-the-transcript)); for
   `verbose_json` their times are shifted to the whole upload. No request
   to the server is ever longer than one piece plus its context (15 s + 2 x 2 s). Now and then `parakeet-server`
   hears nothing at all in a piece of speech, depending on the exact length of the request; a piece that comes back
   without words although Silero VAD finds speech in it is sent once more, half a second shorter (with half a second
   of silence added instead when it ends with the audio).
4. Starts `parakeet-server` on the first request and stops it after 10 minutes without one, so the model holds no
   memory while nothing is transcribed. Right after each start it sends the server one request of the longest
   length (one piece plus its context) of quiet noise: the server's memory grows with the longest request it has
   heard and is never given back, so it takes all it will need at the start and never more later. This costs the
   first request after a start the time of one more piece. A failed warm-up is logged and the server used as it is;
   if the warm-up stopped the server, it is started again without one.
5. Transcribes one request at a time. Another request that arrives meanwhile is refused at once with HTTP 429 and a
   `Retry-After` header; the caller retries, or goes to another instance.
6. If a piece fails (the server crashes, errs, hangs or answers without word timestamps), restarts the server and
   sends that piece once more. If it fails again, the whole request fails with an error naming the piece; there is
   never a partial transcript.
7. Refuses audio longer than 2 hours.

## Cleaning the transcript

Speech is full of hesitation sounds and accidentally repeated words, which Parakeet writes down as heard ("Yes, we
we only had uh breakfast"). Once the pieces' words are joined, the gateway removes them as diktat does:

- Filler sounds such as "uh" and "um", in any case and also held longer ("ummm"), but not inside other words, nor in
  hyphenated words ("uh-huh"), abbreviations ("ER") or units after a number ("5 um"). The sentence punctuation and
  the capital a filler carried move to the words next to it.
- A word said twice or more in a row is written once ("we we" becomes "we"), except the doubles that are correct
  English ("he had had enough"), which need three; so does a run joined by commas ("there, there was").
  Spelled-out numbers are never collapsed ("nine one one").

The lists are fixed in [`stt_gateway/config.py`](stt_gateway/config.py). It applies to every response format; in
`verbose_json` the words removed leave the segments and `words` too, and the words kept keep their times.

## API

`POST /v1/audio/transcriptions`, a multipart form as in OpenAI's API:

| Field | |
|---|---|
| `file` | the audio, required |
| `response_format` | `json` (default, `{"text": ...}`), `text`, or `verbose_json` (`duration`, `text`, one segment per piece with words) |
| `timestamp_granularities[]` | `word` adds `words` (`word`, `start`, `end`, in seconds) to `verbose_json` |
| `model`, `language`, `prompt`, ... | accepted and ignored: the model is fixed and English |

Errors use OpenAI's shape, `{"error": {"message", "type", "code"}}`:

| Status | `code` | When |
|---|---|---|
| 400 | `missing_file`, `invalid_form`, `invalid_audio`, `unsupported_response_format` | a bad request; the upload is not audio, or holds none |
| 400 | `audio_too_long` | more than 2 hours of audio |
| 429 | `busy` | another request is being transcribed; see `Retry-After` |
| 502 | `transcription_failed` | a piece failed twice, or the server did not start (twice) |

`GET /health` answers `{"status": "ok"}` while the gateway runs; it does not start `parakeet-server`.
`GET /v1/models` answers the available model list with `parakeet-tdt-0.6b-v2`; it does not start `parakeet-server`.

## Settings

The decided values are fixed in [`stt_gateway/config.py`](stt_gateway/config.py): pieces of target 12 s, at most 15 s,
at least 5 s, with 2 s of context; 10 minutes idle before `parakeet-server` stops; uploads up to 2 hours; the filler
sounds removed and the doubles kept. Only the
deployment settings below are read from environment variables; an unset or empty one keeps its default.

| Variable | Effect |
|---|---|
| `HOST`, `PORT` | address the gateway listens on (all interfaces, port 8000) |
| `MODEL_PATH` | the Parakeet model file `parakeet-server` loads (the one in the image) |
| `VAD_MODEL_PATH` | the Silero VAD model file (the one in the image) |
| `PARAKEET_SERVER` | the `parakeet-server` program the gateway starts |
| `PARAKEET_PORT` | port of `parakeet-server`, on 127.0.0.1 only, inside the container |
| `PARAKEET_THREADS` | CPU threads of `parakeet-server`; 0 leaves it its own default (all cores) |
| `FFMPEG` | the ffmpeg program |

## Images

One code base, two images, built and tested by GitHub Actions
([`.github/workflows/images.yml`](.github/workflows/images.yml)) and published to `ghcr.io/drmeosch/stt-gateway` on
every push to `main`:

| Tag | For |
|---|---|
| `cpu`, `cpu-<short sha>` | CPU only, linux/arm64. On CPUs with the dot-product instructions (ARMv8.2 and later server CPUs) it runs a build about twice as fast as the plain ARMv8 one it falls back to. |
| `cuda`, `cuda-<short sha>` | NVIDIA GPUs of compute capability 5.0 and 5.2 (Maxwell) with CUDA 12, linux/amd64. Needs an NVIDIA driver for CUDA 12.9 (575 or later; the 580 drivers are the last for Maxwell) and the NVIDIA Container Toolkit. It runs on a Quadro M620 (compute capability 5.0). |

The images hold the model files (NVIDIA's `parakeet-tdt-0.6b-v2`, CC-BY-4.0, converted to GGUF by the parakeet.cpp
project, and Silero VAD, MIT; see [Licence](#licence)), fetched and checked against their SHA-256 when the image is
built: the CPU image the model with 8-bit weights (about 0.9 GB), the CUDA image with 5-bit K-quant weights (about
0.7 GB, 190 MiB less GPU memory). A container downloads nothing and needs no volume.
The gateway is the container's main process and runs `parakeet-server` itself, so it needs no Docker access.

Run the CPU image:

```sh
docker run -d --name stt-gateway -p 127.0.0.1:8000:8000 ghcr.io/drmeosch/stt-gateway:cpu
curl -F file=@speech.ogg http://127.0.0.1:8000/v1/audio/transcriptions
```

Run the CUDA image:

```sh
docker run -d --name stt-gateway --gpus all -p 127.0.0.1:8000:8000 ghcr.io/drmeosch/stt-gateway:cuda
```

Memory: on a 2-core arm64 CPU, the CPU image transcribing 5 to 9 minutes of speech peaked at 1.3 to 2.2 GB
(the container, with the 0.9 GB model, measured with the earlier pieces of up to 30 s), at about 0.4 times the
length of the audio; one unsplit 5-minute request to `parakeet-server` alone peaked at 6.2 GB, and an unsplit
9-minute one ran out of 12.5 GB.

GPU memory: with the CUDA image, `parakeet-server` holds about 0.9 to 1 GB of GPU memory while it runs (derived
from the model and graph sizes, not measured on a card): its CUDA context, the 0.7 GB model, and the buffers of the
longest request, which the warm-up takes at the start. A longer upload needs no more, as no request is longer than
one piece plus its context (see [`stt_gateway/config.py`](stt_gateway/config.py)); it is all freed when the server
stops after the idle timeout. This leaves room for a second GPU service, such as text to speech, on a 2 GB card.

## Development

The code is Python (`stt_gateway/`); its dependencies are pinned with hashes in `requirements.txt`, generated from
`requirements.in` as its first line shows. The tests run against a fake `parakeet-server`
([`tests/fake_parakeet_server.py`](tests/fake_parakeet_server.py)) and need ffmpeg and the Silero model; the image's
`test` target runs them with both:

```sh
docker buildx build --target test .
```

Locally, with the dependencies of `requirements.txt` and `requirements-test.txt` installed:
`VAD_MODEL_PATH=<silero_vad.onnx> FFMPEG=<ffmpeg> python -m pytest`.

Build an image: `docker buildx build --build-arg VARIANT=cpu .` or `--build-arg VARIANT=cuda`. The base images,
the parakeet.cpp commit, the FFmpeg release and both model files are pinned in the [`Dockerfile`](Dockerfile).
ffmpeg is built from source in the image ([`docker/build-ffmpeg.sh`](docker/build-ffmpeg.sh)) with only what the
gateway needs: audio decoders and containers, the `file` and `pipe` protocols, no network.

## Security

The gateway is meant to run inside a trusted network, behind a proxy that authenticates its callers. Before you
run it anywhere else, know that:

- It has **no authentication** and no TLS. Anyone who can reach its port can use it. Never expose it to the
  internet or to an untrusted network directly; put an authenticating reverse proxy or API gateway in front of it.
- It listens on all interfaces (`HOST=0.0.0.0`) inside the container; publish the port to `127.0.0.1` or to a
  private network only, as in the examples above.
- It transcribes **one request at a time**; every other request gets HTTP 429 meanwhile, so a single slow or large
  upload holds the service for everyone.
- It sets **no limit on the size of an upload**. The 2-hour limit applies to the decoded audio; the upload itself is
  stored in the container's `/tmp` first. Limit the request body size in the proxy in front of it.
- It decodes untrusted uploads with ffmpeg. The image's ffmpeg is reduced to audio decoders and local files, and the
  container runs as an unprivileged user and holds no secrets, but keep the image up to date.

To report a vulnerability, see [SECURITY.md](SECURITY.md).

## Licence

stt-gateway is released under the [MIT licence](LICENSE). The images contain third-party software and models under
their own licences, listed with their notices in [THIRD-PARTY.md](THIRD-PARTY.md) and copied into each image under
`/usr/share/doc/stt-gateway/`:

- `parakeet-tdt-0.6b-v2` by NVIDIA (https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2), licensed under CC-BY-4.0
  (https://creativecommons.org/licenses/by/4.0/); converted to GGUF and quantized (q8_0, q5_k) by the parakeet.cpp
  project (https://huggingface.co/mudler/parakeet-cpp-gguf).
- parakeet.cpp, ggml, cpp-httplib and Silero VAD under the MIT licence; dr_wav under MIT No Attribution.
- ffmpeg under the LGPL 2.1 or later; the image holds its source tarball and build script under
  `/usr/share/doc/stt-gateway/ffmpeg/`.
- The `cuda` image is built on NVIDIA's CUDA runtime image and contains NVIDIA CUDA components, which are licensed
  under the NVIDIA Deep Learning Container License and the CUDA EULA. By pulling or using the `cuda` image you accept
  those terms.

The software is provided as is, without warranty or support.
