# stt-gateway

An OpenAI-compatible speech-to-text service for English, German, Russian, French and Spanish. It takes one ordinary
upload of any length up to 8 hours, cuts it into pieces of about 12 seconds at pauses, and has each piece transcribed
by a local speech model run by [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp), on an NVIDIA GPU or
on the CPU. It has no authentication of its own: run it behind a proxy or API gateway that authenticates the callers
(see [Security](#security)).

Why the pieces: a speech model's memory grows quickly with the length of what it hears (one 5-minute upload asked
for 3.57 GB on a 2 GB GPU and took the server down), and Parakeet v2 drops whole stretches of speech in long uploads.
Short pieces fit the GPU and keep every word.

## Models

The request's `model` field chooses the model; a request without one gets the English model.

| `model` | Language | Model | Licence |
|---|---|---|---|
| `parakeet-tdt-0.6b-v2` (default) | English | NVIDIA [parakeet-tdt-0.6b-v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) | CC-BY-4.0 |
| `canary-1b-flash` | German (also English, Spanish and French) | NVIDIA [canary-1b-flash](https://huggingface.co/nvidia/canary-1b-flash) | CC-BY-4.0 |
| `gigaam-v3-e2e-rnnt` | Russian | ai-sage [GigaAM-v3](https://huggingface.co/ai-sage/GigaAM-v3) e2e RNN-T | MIT |
| `auto` | the one spoken, of those above | one of the three, chosen by listening; see [The language of a recording](#the-language-of-a-recording) | |

All three are GGUF files converted and quantized by the transcribe.cpp project and are part of the image: Parakeet
and GigaAM with 8-bit weights (Q8_0), Canary with 4-bit K-quants (Q4_K_M) to fit the GPU (see
[Memory](#memory)). Canary is told the language of each request (German unless the request names another of its
four), so it writes German as German, also in short pieces; see [German](#german) for why it is not Parakeet v3, and
what it means that Canary does not time its words. The English model is the one of earlier versions, now run by
transcribe.cpp instead of parakeet.cpp: on 40 LibriSpeech test-clean utterances (public-domain LibriVox recordings)
it wrote the same text for 38 (measured); of the other two, one name is misheard differently by each ("Battleaxe",
"Badleax"), and one "anyone" is now "any one", so the WER is 2.2% against 2.0%.

The gateway runs a loaded model in a speech engine process of its own (`stt-engine`, see
[`stt_gateway/engine.py`](stt_gateway/engine.py)), started for the model of the first request and stopped after
10 minutes without one. A request for another model stops that process first unless another request is using it (see
[Two requests at once](#two-requests-at-once)), so its memory, GPU memory included, is free before the next model loads;
switching costs the new model's load and warm-up (seconds on a GPU, about 10 s on
the CPU), so a mix of languages is best served by one instance per model.

## The language of a recording

With the model name `auto` the gateway listens to the recording first and transcribes it with the first model of the
table that knows the language: English with Parakeet, German, French and Spanish with Canary, Russian with GigaAM.
`verbose_json` names the language found. When the request sends a `language`, the gateway does not listen and uses the
model for that one.

- It listens at up to 8 places of 10 s, one in each of 8 equal sections of the recording, so music or a short opening
  in another language does not decide. In each section it looks for speech with Silero VAD, from the middle outwards,
  30 s at a time and at most 5 times. So the time it takes has a limit that does not grow with the length.
- SpeechBrain's [lang-id-voxlingua107-ecapa](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa)
  (Apache-2.0, 8-bit) gives the probability of 107 languages for each place; the average, weighted by the seconds of
  speech, decides.
- Only the language with the largest share can count as another one; the shares of others are never added to it.
  The model mixes up close relatives: Belarusian counts as Russian, Luxembourgish and Yiddish as German, Scots as
  English.
- It also partly takes British English for Welsh, the Spanish of Spain for Catalan or Galician, and Swiss German for
  Afrikaans. When one of these is in front, it counts as English, Spanish or German if its share is at most 70% or
  speech was found at fewer than 4 places. Spanish and German must then have some share of their own: 0.5% for
  Spanish, 10% for German. So real Welsh with speech at fewer than 4 places still counts as English. Real Galician
  with speech at fewer than 4 places is mostly still taken for Spanish (14 of 16 single places of the two Galician
  shows below), but no longer with more; single places of Catalan are mostly refused (31 of 32).
- A recording in any other language is refused with 400 `unsupported_language`, not transcribed with the wrong model.
  With speech at fewer than 4 places the guess is less sure: there, if the language in front has at most 70%, the
  likeliest language the gateway knows is taken, provided it has at least 10%. Ukrainian and Portuguese in front are
  always refused. Fewer than 4 places with speech is always so under 40 s, and can also happen in a longer recording
  with little speech.
- With speech at only 4 to 6 places, Spanish from Spain can be refused as Catalan or Galician: in 34 of 420
  combinations of 4 places out of the 6 European Spanish shows measured this way, in 5 of 168 with 6 places, and in
  none with 8.
- Where no speech is found, the recording is handled as English. A place with less than 3 s of
  speech, and less than a tenth of the recording's length, counts as having none: voice detection hears such moments
  in music. So a recording whose speech is only such moments is handled as English too. In a
  recording of over 20 minutes in which speech is rare, the places searched can miss it.
- One recording gets one language: a part in another language is transcribed as if it were in the main one.
- The language model runs on the CPU, in a process of its own that ends when it has answered. It takes no GPU memory,
  and the loaded speech model stays loaded: the next recording in the same language costs only the listening.
- Listening is part of the request: others are treated as while it is transcribed (see
  [Two requests at once](#two-requests-at-once)), and if it fails twice the request fails with 502. A caller that gives
  up does not stop it, as with the transcription itself.

Measured on the CPU of a busy 2-core amd64 test machine (transcribe.cpp 0.6.0):

- Listening took 7 to 9 s for 10 minutes of speech and 7 to 16 s for 2 hours (three runs each).
- 40 public podcasts and radio shows, the first 9 to 34 minutes of one episode each: all 8 British, Irish and
  Scottish, 8 German and Swiss German, 2 Russian and 8 Spanish ones got their language. Of the other 14, 12 were
  refused: the Polish one, 4 Catalan, 3 of 4 Welsh, 2 of 3 Ukrainian and both Galician ones. The Welsh one with English
  in it was taken for English, the one that switches between Ukrainian and Russian for Russian. The limits above were
  chosen on these same shows, and only two Galician ones were among them.
- 256 single read sentences of [FLEURS](https://huggingface.co/datasets/google/fleurs) in ten languages: 251 were
  taken or refused as described above (Welsh ones, being short, as English), 37 of 40 German ones. Of their first 4 s
  alone, 238 of 247 were. A short recording has only one place to listen at, so send its `language` when it is known.

## What it does with a request

1. Reads the upload to the end, within the limits of [Uploads](#uploads), and then decodes it with ffmpeg to 16 kHz
   mono: the common audio formats and containers (WAV, MP3, AAC and M4A, Ogg Vorbis, Opus and Speex, WebM and
   Matroska, FLAC, WMA, AMR, AC-3 and more; the full list is in [`docker/build-ffmpeg.sh`](docker/build-ffmpeg.sh)),
   also the audio of a video file.
2. Audio up to the piece target (12 s) goes to the engine in one request. Longer audio is cut where
   [Silero VAD](https://github.com/snakers4/silero-vad) finds pauses, as the dictation tool
   [diktat](https://github.com/DrMeosch/diktat) does: each piece aims at 12 s and is at least 5 s and at most 15 s
   long; where no pause fits, the cut is hard, at 15 s (when that would leave under 5 s, the stretch is cut in half
   instead, so no piece is under 5 s).
3. Sends each piece with up to 2 s of the real audio on each side, asking for word timestamps. A word is kept by
   the piece whose own interval holds the word's midpoint, so a word at a cut is neither lost nor repeated; the first
   and last pieces also keep words that extend beyond the upload's outer edge. The kept words are joined with single
   spaces and cleaned (see [Cleaning the transcript](#cleaning-the-transcript)); for `verbose_json` their times are
   shifted to the whole upload. No request to the engine is ever longer than one
   piece plus its context (15 s + 2 x 2 s). Canary does not time its words, so it hears each piece alone, without
   context; see [German](#german). Now and then a model hears nothing at all in a piece of speech, depending on the
   exact length of the request; a piece that comes back without words although Silero VAD finds speech in it is
   sent once more, half a second shorter (with half a second of silence added instead when it ends with the audio).
   For Canary see step 6.
4. Starts the engine with the request's model on the first request and stops it after 10 minutes without one, so
   no model holds memory while nothing is transcribed (see [Models](#models)). Right after each start it sends the
   engine one request of quiet noise, as long as the longest request the model is ever sent (see
   [Memory](#memory)): the engine's memory grows with the longest request it has heard, so a GPU too full for it
   shows at the start and not in the middle of a recording. This costs the first request after a start the
   time of one more piece. A failed warm-up is logged and the engine used as it is; if the engine exited during the
   warm-up, or did not answer it in time (it hangs), it is stopped and started again without one, so the first
   piece goes to a fresh engine.
5. Transcribes one request of any length, and one short one beside it when there is room (see
   [Two requests at once](#two-requests-at-once)). Any other request that arrives meanwhile is refused with HTTP 429 and
   a `Retry-After` header; the caller retries, or goes to another instance.
6. If a piece fails (the engine crashes, errs, hangs or gives an answer without its text and words), restarts the
   engine with the same model and sends that piece once more. Canary gives an
   error for some pieces in which a word is said several times in a row ("Ja. Ja. Ja. Ja."), and gives it again for
   the same audio. So a Canary piece that fails, or comes back without words although it holds speech, is sent again
   with half a second of silence before it. If that gives no words either, it is cut in two at the quietest place
   near its middle and each part sent in the same way, cut again if need be while it is 5 s or longer. An engine
   that does not start or does not answer is not helped by cutting, so then nothing is cut. If a piece
   still fails, the whole request fails with an error naming the piece; there is never a partial transcript.
7. Refuses audio longer than 8 hours.

## Uploads

- **Size.** At most `MAX_UPLOAD` bytes, 5.6 GB unless set; a larger one is refused with 413, before it is read if its
  `Content-Length` says so and otherwise as soon as it passes the limit. 5.6 GB hold 8 hours of 48 kHz 16-bit stereo
  WAV (5.53 GB), and so of the usual compressed formats. Long videos and recordings with more channels or bits can need
  more.
- **Time.** An upload has 30 minutes to arrive and is then ended with 408. 341 MB, a podcast of 7.9 hours, need
  1.5 Mbit/s for that, 5.6 GB need 25 Mbit/s.
- **Others.** An upload that is still arriving keeps nobody out: a request takes its place for transcribing only once it
  has been read. If others took the places meanwhile (see [Two requests at once](#two-requests-at-once)), it gets
  429. When no place is free at its start, it gets 429 without being read.
- **Disk.** An upload over 1 MB is written once, to a file without a name in the container's `/tmp`, and is gone once it
  is decoded, refused or broken off, or when the gateway stops or is killed. All uploads together take at most twice
  `MAX_UPLOAD` (11.2 GB with the default); one that would pass that gets 429. With less free space than that, set
  `MAX_UPLOAD` to at most half of it. An upload that does not fit on the disk gets 429 `no_disk_space`: before it is
  read if its `Content-Length` says so, otherwise once the disk is full, and nothing of it is kept. For an upload over
  20 MB, what others still arriving have announced counts as taken; one up to 20 MB is compared with the free space
  only.

## Two requests at once

Two requests are decoded or transcribed at once if at least one of them is short: at most 10 minutes of audio and an
upload of at most 20 MB with a `Content-Length`. Which of the two came first does not matter. So a voice message does
not wait for a podcast. Everything else gets 429: a third request and a second long one. A larger upload counts as long;
it is refused before it is read unless the other request is already known to be short, and one that began to arrive
before is taken if the other is not long. A smaller upload with more than 10 minutes of audio is refused once decoded
that far.

- With the same model, both use the loaded engine and take turns piece by piece. This takes no more GPU memory.
- With another model, a second engine is started beside the first. On a GPU it starts only if there is room for the most
  its model takes, for what the first one may still take, and for `GPU_RESERVE`, the memory left to other programs on the
  same GPU. Without that room the short request gets 429 and the long one goes on; of two short ones, the newer gets
  429. On the CPU there is no such check.
- A failure of one request does not count for the other: a restarted engine only costs the other the time of the start.
- The long request may need to load its model while the short one already uses another, for example when its upload
  ended later, or with `auto`, which listens first. If there is no room for both, it waits until the short one is done.
- The second engine stays loaded until it was idle for 10 minutes or its memory is needed for a third model.

Each of the two is slower meanwhile. Measured on 4 cores of an amd64 machine without a GPU, in seconds per second of
audio: two English requests 1.2 each instead of 0.6; a Russian and an English one 0.9 and 0.8 instead of 0.5 and 0.6. Not
measured on a GPU.

## Cleaning the transcript

Speech is full of hesitation sounds and accidentally repeated words, which Parakeet writes down as heard ("Yes, we
we only had uh breakfast"). Once the pieces' words are joined, the gateway removes them from the transcripts of the
English model as diktat does (the German and Russian transcripts are left as the models write them):

- Filler sounds such as "uh" and "um", in any case and also held longer ("ummm"), but not inside other words, nor in
  hyphenated words ("uh-huh"), abbreviations ("ER") or units after a number ("5 um"). The sentence punctuation and
  the capital a filler carried move to the words next to it.
- A word said twice or more in a row is written once ("we we" becomes "we"), except the doubles that are correct
  English ("he had had enough"), which need three; so does a run joined by commas ("there, there was").
  Spelled-out numbers are never collapsed ("nine one one").

The lists are fixed in [`stt_gateway/config.py`](stt_gateway/config.py). It applies to every response format; in
`verbose_json` the words removed leave the segment text and, when requested, the top-level `words` too, while the
words kept keep their times.

## Custom words

Names and technical words the English model does not know come back as similar-sounding normal words. `CUSTOM_WORDS`
gives it a list to prefer, words or short phrases separated by commas or line breaks (a list copied with its bullets,
`- word`, works too):

```sh
docker run -d --name stt-gateway -p 127.0.0.1:8000:8000 \
  -e CUSTOM_WORDS='Grafana, Jellyfin, Visual Studio Code' ghcr.io/drmeosch/stt-gateway:latest
```

- The list applies to every English transcript of `parakeet-tdt-0.6b-v2`, also when `auto` chooses it. Canary and GigaAM
  take no list, so nothing changes for them. An empty or missing list changes nothing.
- It does not learn: a new word is added to the setting, and the container started again with it.
- Write a word as it should appear in the transcript. Only the case of its first letter is the model's choice: `htop`
  can come out as `Htop`. A listed `dns` does not match a transcript's `DNS`, so list abbreviations in capitals.
- The model has to begin the word on its own; the list then makes it more likely to go on with it (transcribe.cpp's
  phrase boosting). So a word it hears as something that starts differently is not found, a word that is a single
  token of the model gains nothing, and silence never becomes a word.
- Words with characters the model cannot write, such as `C++`, `R&D` or quotation marks, are left out. When it starts,
  the gateway logs how many words it uses and a warning that names those left out. A count far below the length of
  the list means that the separators are wrong.

Keep the list to the words that matter: they compete with each other, and the more there are, the likelier one replaces a
normal word. Measured with transcribe.cpp 0.6.0 and the image's model on the CPU, each recording transcribed whole:

| Words on the list | Listed words right | Words changed in unrelated speech | WER of that speech |
|---|---|---|---|
| none | 50 of 132 | | 1.65% |
| 22 | 99 of 132 | 0 of 2551 | 1.65% |
| 1000 | 89 of 132 | 13 of 2551 | 1.80% |
| 5000 | not measured | 17 of 2551 | 2.12% |

- The listed words are 22 product and program names in 132 synthetic sentences, 6 voices (Piper) for each name. The longer lists
  add names of software packages, many of them close to normal words. Names whose start is heard differently stayed wrong
  ("Orthelia" for "Authelia", "traffic" for "Traefik").
- The unrelated speech is 112 LibriSpeech test-clean utterances, 16 minutes. In 56 more synthetic sentences with normal
  words close to the 22 names ("mosquito", "lunar", "next cloud") neither 22 nor 1000 words changed anything.
- The list costs no measurable time per request. 1000 words take about 35 MB of memory, 5000 about 200 MB, not on the
  GPU.

## German

The German model is NVIDIA's canary-1b-flash, not Parakeet v3 (`parakeet-tdt-0.6b-v3`, NVIDIA's multilingual
Parakeet), because Parakeet v3 cannot be told the language. It detects the language itself, and its GGUF file has no
language prompt: transcribe.cpp ignores a language for it (told `de`, it wrote exactly the text it wrote without).
In short pieces it now and then takes German speech for English and writes English-sounding nonsense. Canary is told
the language in its prompt and writes the language it is told.

Measured with transcribe.cpp 0.6.0 on the CPU of a 2-core amd64 test machine: 60 German utterances (14.8 minutes,
9 speakers) of the test set of
[Multilingual LibriSpeech](https://huggingface.co/datasets/facebook/multilingual_librispeech), which are
public-domain LibriVox recordings. Each utterance was transcribed whole for the word error rate (WER) and,
to see drift into another language, also cut into 5-second pieces transcribed alone:

| Model, weights | WER | 5 s pieces with drift (of 175) | Utterances with WER over 50% |
|---|---|---|---|
| parakeet-tdt-0.6b-v3, Q8_0, language detected | 9.7% | 19 | 4 |
| parakeet-tdt-0.6b-v3, Q8_0, told `de` | 9.7% (the same text) | 19 | 4 |
| nemotron-labs-unified-asr-0.6b, Q8_0, told `de` | 9.0% | 12 | 3 |
| canary-180m-flash, Q8_0, told `de` | 4.2% | 3 | 0 |
| canary-1b-flash, Q8_0, told `de` | 4.1% | 3 | 0 |
| canary-1b-flash, Q5_K_M, told `de` | 4.2% | 3 | 0 |
| **canary-1b-flash, Q4_K_M, told `de` (the image's)** | 4.0% | 3 | 0 |

A piece has drifted when under half of its words are in the utterance's text. The three of the Canary models are
German words heard wrong or a book title read out that the reference text leaves out, not another language; those
of Parakeet v3 are English words. The image has canary-1b-flash with 4-bit K-quants (Q4_K_M): as accurate as the
8-bit file here (and on LibriSpeech, 1.59% against 1.62%, as published with the GGUF files), it fits the GPU (see
[Memory](#memory)) and on the CPU it is a little faster (0.65 against 0.75 times the length of the audio, measured).
canary-180m-flash is as accurate on these recordings and much smaller, but its published German WER on FLEURS is
7.33% against 6.13% for canary-1b-flash.

Canary is told the request's `language` (`de` when absent; also `en`, `es` or `fr`) and always transcribes; it is
never asked to translate.

**No word timestamps.** transcribe.cpp does not give Canary's word times (upstream they are experimental, and the
port leaves them out). So the gateway sends each piece to Canary alone, without the 2 s of context on each side, and
takes all the words of a piece as its own; the text is joined as for the other models (Canary writes a space before
punctuation, "hatten , legte", which the gateway joins to the word before it). What this changes:

- Most cuts are at pauses Silero VAD finds, where no word is cut. Where no pause fits within 15 s the cut is hard,
  and a word right at it may be lost or heard in part by both pieces; the timed models keep such a word whole.
- `verbose_json` has one segment for each piece that contributes words after cleanup, with that piece's times, but
  no `words`: asking for them (`timestamp_granularities[]=word`) is refused with 400 `unsupported_timestamp_granularity`.

## API

`POST /v1/audio/transcriptions`, a multipart form as in OpenAI's API:

| Field | |
|---|---|
| `file` | the audio, required |
| `response_format` | `json` (default, `{"text": ...}`), `text`, or `verbose_json` (`task`, `language`, `duration`, `text`, one segment for each piece that contributes words after cleanup) |
| `timestamp_granularities[]` | In `verbose_json`, `word` adds top-level `words` (`word`, `start`, `end`, in seconds); other response formats ignore it. For `canary-1b-flash`, which does not time its words, and for `auto`, which may choose it, it is refused with `verbose_json` |
| `model` | the model, one of [Models](#models); `parakeet-tdt-0.6b-v2` when absent or empty; `auto` chooses it by the language |
| `language` | the language of the audio as an ISO 639-1 code (`en`, `de`, `ru`, ...; case and a region such as `en-US` or `de_DE` are ignored); the model's own language when absent. It chooses the model only for `auto`, which listens for the language when it is absent. `canary-1b-flash` is told it (`de`, `en`, `es` or `fr`); the English and Russian models take only their one language |
| `prompt`, `temperature`, ... | accepted and ignored |

Errors use OpenAI's shape, `{"error": {"message", "type", "code"}}`. For every 4xx in this table the gateway's log has a
line with the status, the `code` and the message, and also one for an upload the caller broke off (`upload_incomplete`):

| Status | `code` | When |
|---|---|---|
| 400 | `missing_file`, `invalid_form`, `invalid_audio`, `unsupported_response_format` | a bad request; the upload is not audio, or holds none |
| 400 | `model_not_found` | `model` names no model of the gateway; the message lists them. There is no fallback to another model |
| 400 | `unsupported_language` | the model does not transcribe the `language` asked for, or, for `auto`, the one spoken; the message contains "does not transcribe the language" and lists those it does |
| 400 | `unsupported_timestamp_granularity` | word timestamps (`verbose_json` with `timestamp_granularities[]=word`) from a model that does not time its words, or from `auto` |
| 400 | `audio_too_long` | more than 8 hours of audio |
| 408 | `upload_timeout` | the upload took more than 30 minutes to arrive (see [Uploads](#uploads)) |
| 413 | `upload_too_large` | the upload is larger than `MAX_UPLOAD` |
| 429 | `busy` | another request is being transcribed and this one cannot run beside it (see [Two requests at once](#two-requests-at-once)), or other uploads take up the space for this one; see `Retry-After` |
| 429 | `no_disk_space` | the upload does not fit on the disk now (see [Uploads](#uploads)); see `Retry-After` |
| 502 | `transcription_failed` | a piece could not be transcribed although it was tried again (see [What it does with a request](#what-it-does-with-a-request), step 6), the engine did not start (twice), or the language could not be heard (twice) |

`verbose_json` names the language transcribed (`english`, `german`, `russian`, `spanish` or `french`).

`GET /health` answers `{"status": "ok"}` while the gateway runs; it does not start the engine.
`GET /v1/models` answers `{"object": "list", "data": [...]}`. Each model entry has its `id`, `object: "model"`, the current Unix-second `created` time, and `owned_by: "stt-gateway"`; the entries are in the table's order, `auto` last. It does not start the engine or get refused while a transcription is busy.

## Settings

The decided values are fixed in [`stt_gateway/config.py`](stt_gateway/config.py): pieces of target 12 s, at most 15 s,
at least 5 s, with 2 s of context; 10 minutes idle before the engine stops; the models and their languages; uploads up
to 8 hours and 30 minutes to arrive; what counts as short beside another request; the filler sounds removed and the
doubles kept. Only the deployment settings below are read from environment variables; an unset or empty one keeps its
default.

| Variable | Effect |
|---|---|
| `HOST`, `PORT` | address the gateway listens on (all interfaces, port 8000) |
| `MODEL_DIR` | the directory of the model files, each named `<model>.gguf` (the image's `/opt/models`) |
| `VAD_MODEL_PATH` | the Silero VAD model file (the one in the image) |
| `ENGINE` | the speech engine program the gateway starts (the image's `stt-engine`) |
| `ENGINE_PORT` | first port of the engines, one per model in the order of [Models](#models), on 127.0.0.1 only, inside the container (8081, so 8081 to 8083) |
| `ENGINE_THREADS` | CPU threads of an engine; 0 leaves the value to the engine's own default |
| `GPU_RESERVE` | GPU memory in MiB that a second engine must leave free for other programs, such as text to speech (0); see [Two requests at once](#two-requests-at-once) |
| `MAX_UPLOAD` | largest upload in bytes (5600000000); twice as much space is needed in `/tmp`, see [Uploads](#uploads) |
| `FFMPEG` | the ffmpeg program |
| `CUSTOM_WORDS` | words the English model prefers, separated by commas or line breaks (none); see [Custom words](#custom-words) |

`MODEL_PATH`, `PARAKEET_SERVER`, `PARAKEET_PORT` and `PARAKEET_THREADS` of earlier versions are no longer read; the
gateway refuses to start while one is set, naming its replacement.

## Images

One code base, built and tested by GitHub Actions ([`.github/workflows/images.yml`](.github/workflows/images.yml))
and published to `ghcr.io/drmeosch/stt-gateway` on every push to `main`:

| Tag | For |
|---|---|
| `latest`, `<short sha>` | Any machine: one tag for both platforms, linux/amd64 the `cuda` image and linux/arm64 the `cpu` image; Docker pulls the one for the machine. |
| `cuda`, `cuda-<short sha>` | linux/amd64. NVIDIA GPUs of compute capability 5.0 and 5.2 (Maxwell) with CUDA 12: needs an NVIDIA driver for CUDA 12.9 (575 or later; the 580 drivers are the last for Maxwell) and the NVIDIA Container Toolkit. Without a GPU it runs on the CPU. |
| `cpu`, `cpu-<short sha>` | linux/arm64, CPU only. |

After a publish, the workflow also proposes the new `cuda` and `cpu` images, pinned by digest, to the maintainer's
deployment, as a pull request in its repository.

An update downloads only the layers that changed: after a change to the gateway's code alone that is well under 1 MB,
and the speech models, about 1.6 GB, keep their layer until they change. For that the published images are built
reproducibly (`SOURCE_DATE_EPOCH` and `rewrite-timestamp` in the workflow), so that every time in the files the build
adds is 1970-01-01. A new base image, or a new version of a package installed with `apt-get`, changes the layers it is
in. Docker's classic image store (the `overlay2` storage driver) also downloads every layer above a changed one again.
The models lie directly above the base image, so such a server downloads them once more after a new base image, but not
after new packages.

The engine chooses where a model runs each time it loads one: on the GPU when CUDA finds one, and otherwise on the
CPU, with the build of ggml's CPU code for the best instruction set the CPU has (from plain x86-64 to AVX-512 on amd64,
from ARMv8.0 to SME on arm64). The gateway's log names the device for every load, for example
`loaded /opt/models/canary-1b-flash.gguf in 2.1 s on CPU (CPU, Intel(R) Xeon(R) CPU E3-1225 v5 @ 3.30GHz)`. So the
`cuda` image, and `latest` on amd64, also runs on a machine without a GPU, or when started without `--gpus`; each
start of the engine then logs that CUDA found no usable driver.

The images hold the model files (see [Models](#models) and [Licence](#licence)) and Silero VAD, fetched and checked
against their SHA-256 when the image is built. A container downloads nothing and needs no volume. The gateway is the
container's main process and starts the engine itself, so it needs no Docker access.

Run it on the CPU:

```sh
docker run -d --name stt-gateway -p 127.0.0.1:8000:8000 ghcr.io/drmeosch/stt-gateway:latest
curl -F file=@speech.ogg http://127.0.0.1:8000/v1/audio/transcriptions
curl -F file=@sprache.ogg -F model=canary-1b-flash http://127.0.0.1:8000/v1/audio/transcriptions
curl -F file=@rech.ogg -F model=gigaam-v3-e2e-rnnt http://127.0.0.1:8000/v1/audio/transcriptions
```

Run it on an NVIDIA GPU:

```sh
docker run -d --name stt-gateway --gpus all -p 127.0.0.1:8000:8000 ghcr.io/drmeosch/stt-gateway:latest
```

## Memory

Only loaded models take memory: one, or two once two requests at once have needed different models (see
[Two requests at once](#two-requests-at-once)). An engine gives all of it back when it stops, after the idle timeout or
for another model. Each figure below is marked as measured, derived (computed from measured or published sizes) or
sourced (published by others). The figures of the longest request come from one request of real speech of that length:
19 s (a 15 s piece with 2 s of context on each side) for Parakeet and GigaAM, 15.5 s (a 15 s piece sent once more with
silence added) for Canary, which hears its pieces without context.

| | parakeet-tdt-0.6b-v2 (Q8_0) | canary-1b-flash (Q4_K_M) | gigaam-v3-e2e-rnnt (Q8_0) |
|---|---|---|---|
| Model file | 0.73 GB | 0.68 GB | 0.27 GB |
| Weights in memory (measured) | 696 MiB | 646 MiB | 261 MiB |
| Compute buffers of the longest request (measured, CPU) | 78 MiB | 210 MiB and an 18 MiB decoder cache | 21 MiB |
| Engine process peak, longest request, CPU (measured) | 1.31 GB | 1.45 GB | 0.48 GB |
| Engine process peak over the test recordings, CPU (measured) | 1.37 GB | 1.56 GB | 0.51 GB |
| GPU memory, highest (measured on a Quadro M620, 2 GB) | 848 MiB | 936 MiB | 327 MiB |
| GPU memory between requests (measured, same card) | 770 MiB | 758 MiB | 313 MiB |

The language model of `auto` (27 MB file) adds a process with a peak of about 0.15 GB (measured) for the seconds it
listens. It runs on the CPU with the GPU hidden from it, so the GPU figures stay as they are.

Measured with transcribe.cpp 0.6.0 on a 2-core amd64 CPU without a GPU. On the CPU, the process peak holds the
weights (memory-mapped from the file, so in reclaimable page cache), the compute buffers, the model's convolution
weights converted from 16 to 32 bits for the CPU, and Python. The test recordings are those of [German](#german),
40 Russian utterances of [Russian LibriSpeech](https://www.openslr.org/96/) and 40 English ones of LibriSpeech
test-clean (all public-domain LibriVox recordings), each transcribed whole, some longer than any piece.

GPU memory was read once per second while each model transcribed a clip and then 4 to 8 minutes, so shorter peaks can be
missing. An engine gives a part back between requests and takes it again. Two models together fit a 2 GB card when nothing
else uses it, all three do not. The 8-bit Canary file has 1.05 GB of weights, about 0.4 GB more than the 4-bit one.

Speed on that CPU, in seconds per second of audio (measured): Parakeet 0.51, Canary 0.65, GigaAM 0.39.

The gateway holds the whole decoded recording in memory, about 0.12 GB per hour. Measured with an English podcast of
7.9 hours and the model `auto` on 8 cores of a busy amd64 machine without a GPU: 3 hours and 35 minutes, and at most
1.7 GB for the gateway and the engine together. For that long the service takes only short requests beside it.

## Development

The code is Python (`stt_gateway/`); its dependencies are pinned with hashes in `requirements.txt`, generated from
`requirements.in` as its first line shows. The tests run against a fake engine
([`tests/fake_engine.py`](tests/fake_engine.py)) and need ffmpeg and the Silero model; the image's `test` target
runs them with both:

```sh
docker buildx build --target test .
```

This builds the default `cpu` variant (on amd64 or arm64); `--build-arg VARIANT=cuda` builds the `cuda` variant,
amd64 only (the tests need no GPU).

The image builds of CI also run a smoke test ([`.github/scripts/smoke_image.sh`](.github/scripts/smoke_image.sh)): it
transcribes generated audio and then one short public-domain speech clip per language
([`.github/scripts/speech/`](.github/scripts/speech/README.md)) with every model that takes the language, through the
real engine and models, and has `auto` find the language of each clip.

Locally, with the dependencies of `requirements.txt` and `requirements-test.txt` installed:
`VAD_MODEL_PATH=<silero_vad.onnx> FFMPEG=<ffmpeg> python -m pytest`.

Build an image: `docker buildx build --build-arg VARIANT=cpu .` or `--build-arg VARIANT=cuda`. The base images,
the transcribe.cpp commit, the FFmpeg release and the model files are pinned in the [`Dockerfile`](Dockerfile).
transcribe.cpp is built by [`docker/build-transcribe.sh`](docker/build-transcribe.sh); ffmpeg is built from source
in the image ([`docker/build-ffmpeg.sh`](docker/build-ffmpeg.sh)) with only what the gateway needs: audio decoders
and containers, the `file` and `pipe` protocols, no network.

## Security

The gateway is meant to run inside a trusted network, behind a proxy that authenticates its callers. Before you
run it anywhere else, know that:

- It has **no authentication** and no TLS. Anyone who can reach its port can use it. Never expose it to the
  internet or to an untrusted network directly; put an authenticating reverse proxy or API gateway in front of it.
- It listens on all interfaces (`HOST=0.0.0.0`) inside the container; publish the port to `127.0.0.1` or to a
  private network only, as in the examples above.
- It transcribes **two requests at a time**, at most one of them long; every other request gets HTTP 429
  meanwhile. So one caller with long recordings can keep out those of all others.
- It limits the size and the time of an upload and the disk space of all of them (see [Uploads](#uploads)), but not the
  number of connections: uploads that together fill the space keep new ones out until they are done or ended.
- It decodes untrusted uploads with ffmpeg. The image's ffmpeg is reduced to audio decoders and local files, and the
  container runs as an unprivileged user and holds no secrets, but keep the image up to date.

To report a vulnerability, see [SECURITY.md](SECURITY.md).

## Licence

stt-gateway is released under the [MIT licence](LICENSE). The images contain third-party software and models under
their own licences, listed with their notices in [THIRD-PARTY.md](THIRD-PARTY.md) and copied into each image under
`/usr/share/doc/stt-gateway/`:

- `parakeet-tdt-0.6b-v2` (https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) and `canary-1b-flash`
  (https://huggingface.co/nvidia/canary-1b-flash) by NVIDIA, licensed under CC-BY-4.0
  (https://creativecommons.org/licenses/by/4.0/); GigaAM-v3 by ai-sage (https://huggingface.co/ai-sage/GigaAM-v3)
  under the MIT licence. All three converted to GGUF and quantized by the transcribe.cpp project
  (https://huggingface.co/handy-computer).
- `lang-id-voxlingua107-ecapa` by SpeechBrain (https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa) under
  the Apache License 2.0, converted and quantized by the same project.
- transcribe.cpp, ggml, miniz and Silero VAD under the MIT licence.
- ffmpeg under the LGPL 2.1 or later; the image holds its source tarball and build script under
  `/usr/share/doc/stt-gateway/ffmpeg/`.
- The `cuda` image is built on NVIDIA's CUDA runtime image and contains NVIDIA CUDA components, which are licensed
  under the NVIDIA Deep Learning Container License and the CUDA EULA. By pulling or using the `cuda` image you accept
  those terms.

The software is provided as is, without warranty or support.
