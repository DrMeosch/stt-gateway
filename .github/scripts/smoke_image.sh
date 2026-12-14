#!/usr/bin/env bash
# The smoke test of a built image, run by the image builds of CI (.github/workflows/images.yml):
#   smoke_image.sh <image> <container name> transcribe  start the gateway, wait for /health, and transcribe 3 s of
#                                                       generated audio through the real parakeet-server and model
#   smoke_image.sh <image> <container name> link        start the gateway, wait for /health, and check that
#                                                       parakeet-server and ffmpeg find all their libraries and start
#                                                       (for the CUDA image on a host without a GPU, where it cannot
#                                                       transcribe)
# The container is removed at the end, also when the test fails.
set -euo pipefail
image=$1 name=$2 mode=$3

trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run -d --name "$name" "$image"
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

case "$mode" in
  transcribe)
    docker exec "$name" ffmpeg -nostdin -loglevel error -f lavfi -i sine=frequency=440:duration=3 /tmp/smoke.flac
    docker exec "$name" python -c '
import httpx
with open("/tmp/smoke.flac", "rb") as f:
    r = httpx.post("http://127.0.0.1:8000/v1/audio/transcriptions", files={"file": f},
                   data={"response_format": "verbose_json"}, timeout=600)
print(r.status_code, r.text)
r.raise_for_status()
assert r.json()["duration"] > 2.9
'
    ;;
  link)
    if docker exec "$name" sh -c 'for f in /opt/parakeet/bin/parakeet-server* "$(command -v ffmpeg)"; do ldd "$f"; done' |
      grep 'not found'; then
      echo "parakeet-server or ffmpeg misses libraries" >&2
      exit 1
    fi
    docker exec "$name" parakeet-server --version
    docker exec "$name" ffmpeg -hide_banner -version
    ;;
  *)
    echo "unknown mode $mode" >&2
    exit 2
    ;;
esac
docker logs "$name" 2>&1 | tail -n 20
