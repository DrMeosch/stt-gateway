#!/usr/bin/env bash
# The smoke test of a built image, run by the image builds of CI:
#   smoke_image.sh <image> <container name>
# starts the gateway, waits for /health, checks that the speech engine's libraries and ffmpeg find all the libraries
# they need, and transcribes 3 s of generated audio, and one short public-domain speech clip per language (English,
# German, Russian; .github/scripts/speech/), with every model the gateway lists that takes the language, through the
# real engine and models; the model auto also has to find the language of each clip itself. The CI hosts have no GPU,
# so the CUDA image is checked on the CPU it falls back to. The gateway has custom words: it has to count them for the
# English model, and transcribe.cpp must log no complaint about them.
# The container is removed at the end, also when the test fails.
set -euo pipefail
image=$1 name=$2
clips=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/speech

trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run -d --name "$name" -e CUSTOM_WORDS='Grafana, Visual Studio Code' "$image"
healthy=
for _ in $(seq 60); do
  if docker exec "$name" python -c \
    "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" 2>/dev/null; then
    healthy=yes
    break
  fi
  sleep 1
done
if [ -z "$healthy" ]; then
  docker logs "$name"
  echo "the gateway did not answer /health" >&2
  exit 1
fi

# The CUDA backend module needs the NVIDIA driver's libcuda only once it finds a GPU; it loads it itself.
if docker exec "$name" sh -c 'for f in /opt/transcribe/lib/*.so "$(command -v ffmpeg)"; do ldd "$f"; done' |
  grep 'not found' | grep -v 'libcuda\.so'; then
  echo "the speech engine or ffmpeg misses libraries" >&2
  exit 1
fi
docker exec "$name" ffmpeg -hide_banner -version

docker exec "$name" ffmpeg -nostdin -loglevel error -f lavfi -i sine=frequency=440:duration=3 /tmp/smoke.flac
docker exec "$name" python -c '
import httpx
models = httpx.get("http://127.0.0.1:8000/v1/models", timeout=10).json()["data"]
assert models, "no models listed"
for model in models:
    with open("/tmp/smoke.flac", "rb") as f:
        r = httpx.post("http://127.0.0.1:8000/v1/audio/transcriptions", files={"file": f},
                       data={"model": model["id"], "response_format": "verbose_json"}, timeout=600)
    print(model["id"], r.status_code, r.text)
    r.raise_for_status()
    assert r.json()["duration"] > 2.9
'

for clip in en.flac de.opus ru.wav; do docker cp "$clips/$clip" "$name:/tmp/$clip"; done
docker exec "$name" python -c '
import httpx
clips = {
    "en.flac": ("en", "english", {"what", "like", "doing"}),
    "de.opus": ("de", "german", {"das", "ist", "reise", "gibt"}),
    "ru.wav": ("ru", "russian", {"ряд", "нет", "княжны", "комнат"}),
}
models = [m["id"] for m in httpx.get("http://127.0.0.1:8000/v1/models", timeout=10).json()["data"]]
assert models, "no models listed"
done_models, done_clips = set(), set()
for model in models:
    for clip, (language, name, expected) in clips.items():
        with open("/tmp/" + clip, "rb") as f:
            r = httpx.post("http://127.0.0.1:8000/v1/audio/transcriptions", files={"file": f},
                           data={"model": model, "language": language, "response_format": "verbose_json"},
                           timeout=600)
        if r.status_code == 400 and r.json()["error"]["code"] == "unsupported_language":
            print(model, clip, "skipped: the model does not do this language")
            continue
        assert r.status_code == 200, (model, clip, r.status_code, r.text)
        body = r.json()
        print(model, clip, repr(body["text"]))
        assert body["text"].strip(), (model, clip, "no text")
        assert body["language"] == name, (model, clip, body["language"])
        heard = {w.strip(".,!?;:\"\u00ab\u00bb()") for w in body["text"].lower().split()}
        assert heard & expected, (model, clip, "none of", sorted(expected), "in", body["text"])
        done_models.add(model)
        done_clips.add(clip)
for clip, (language, name, expected) in clips.items():
    with open("/tmp/" + clip, "rb") as f:
        r = httpx.post("http://127.0.0.1:8000/v1/audio/transcriptions", files={"file": f},
                       data={"model": "auto", "response_format": "verbose_json"}, timeout=600)
    print("auto, not told the language:", clip, r.status_code, r.text)
    r.raise_for_status()
    assert r.json()["language"] == name, (clip, r.json()["language"])
assert done_models == set(models), ("models that transcribed no clip", set(models) - done_models)
assert done_clips == set(clips), ("clips that no model transcribed", set(clips) - done_clips)
'
docker logs "$name" 2>&1 | tail -n 40
# transcribe.cpp warns about words the model cannot write, and about words given to a model that takes none.
if docker logs "$name" 2>&1 | grep vocabulary; then
  echo "the speech engine ignored custom words" >&2
  exit 1
fi
docker logs "$name" 2>&1 | grep 'custom words for parakeet-tdt-0.6b-v2: 2'
