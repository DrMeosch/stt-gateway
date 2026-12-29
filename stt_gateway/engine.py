"""The speech engine: one process that loads one model with transcribe.cpp and transcribes the gateway's pieces.

    python -m stt_gateway.engine --model FILE [--host 127.0.0.1] [--port 8081] [--threads N] [--needs MIB]

The gateway starts it for the model a request asks for and stops it when idle, or when another model is asked for and
no request is using this one.
With --needs it exits instead of loading the model when the GPU has less than that much memory free.
A process of its own keeps a crash or a hang of the native code away from the gateway, and its exit frees all the
memory the model held, GPU memory included.

transcribe.cpp runs the model on the first GPU it can use (CUDA, in the CUDA image) and on the CPU when there is
none: the image's CUDA module reports no device where no GPU or no NVIDIA driver is found.

The environment variable CUSTOM_WORDS holds, one per line, words the model prefers in every request when it hears
something similar. The model must take such a list (Parakeet does), and no word may hold a control token such as
<blank>: transcribe.cpp refuses the request.

    python -m stt_gateway.engine --model FILE --identify N [--threads N]

names the language instead, with a language model: it reads one WAV from stdin, hears each N samples of it on their
own, writes a JSON list with the probability of every language ({"de": 0.98, ...}) for each to stdout, and exits. It
always runs on the CPU, so it takes no GPU memory beside the speech model.

HTTP on --host:--port, one request at a time:
- GET /health answers 200 once the model is loaded.
- POST /v1/audio/transcriptions, a multipart form with `file` (a 16 kHz mono 16-bit WAV) and optionally `language`
  (passed to the model as its language prompt), answers {"text": ..., "words": [{"word", "start", "end"}, ...]},
  the times in seconds from the start of the file. Models that time only their tokens (GigaAM) get words made of
  their tokens: a token that starts with the SentencePiece word mark starts a word.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import sys
import time
import wave
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

log = logging.getLogger("stt_gateway.engine")

RATE = 16000
WORD_MARK = "▁"  # SentencePiece's mark of a word start


def words_of(result) -> list[dict]:
    """The words of a transcribe_cpp Result, with times in seconds: its words, or, when it has only tokens, words
    made of the tokens."""
    if result.words:
        timed = [(w.text, w.t0_ms, w.t1_ms) for w in result.words]
    else:
        timed = join_tokens([(t.text, t.t0_ms, t.t1_ms) for t in result.tokens])
    return [
        {"word": text.strip(), "start": round(t0 / 1000, 3), "end": round(t1 / 1000, 3)}
        for text, t0, t1 in timed
        if text.strip()
    ]


def join_tokens(tokens: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    """Words made of SentencePiece tokens (text, start, end): a token starting with the word mark or a space starts a
    word, the others continue it; a word spans its tokens' times. A token that is only the mark (GigaAM sends one
    before some words) starts the word of the next token, from its own start, unless that token is punctuation,
    which stays on the word before."""
    words: list[tuple[str, int, int]] = []
    mark: int | None = None  # the start of a lone word mark waiting for its word
    for text, t0, t1 in tokens:
        starts = text.startswith((WORD_MARK, " "))
        piece = text.replace(WORD_MARK, " ").strip()
        if not piece:
            if starts and mark is None:
                mark = t0
            continue
        if mark is not None and not any(c.isalnum() for c in piece):
            mark = None
        if starts or mark is not None or not words:
            words.append((piece, t0 if mark is None else mark, t1))
        else:
            prev, p0, _ = words[-1]
            words[-1] = (prev + piece, p0, t1)
        mark = None
    return words


def read_wav(data: bytes) -> np.ndarray:
    """The samples of a 16 kHz mono 16-bit WAV file as float32 in [-1, 1)."""
    with wave.open(io.BytesIO(data)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("the audio must be a 16 kHz mono 16-bit WAV file")
        samples = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return samples.astype(np.float32) / 32768.0


def parse_form(content_type: str, body: bytes) -> tuple[bytes, dict[str, str]]:
    """The file and the other fields of a multipart form."""
    head = f"Content-Type: {content_type}\r\n\r\n".encode()
    data, fields = b"", {}
    for part in BytesParser(policy=HTTP).parsebytes(head + body).iter_parts():
        name = part.get_param("name", header="content-disposition")
        payload = part.get_payload(decode=True) or b""
        if name == "file":
            data = payload
        elif name:
            fields[name] = payload.decode()
    return data, fields


class Engine:
    def __init__(self, model_path: str, threads: int, words: list[str]) -> None:
        import transcribe_cpp

        began = time.monotonic()
        self._model = transcribe_cpp.Model(model_path)
        self._session = self._model.session(n_threads=threads)
        self._words = words
        device = self._model.device
        log.info(
            "loaded %s in %.1f s on %s (%s, %s)",
            model_path,
            time.monotonic() - began,
            self._model.backend,
            device.name,
            device.description,
        )

    def transcribe(self, pcm: np.ndarray, language: str | None) -> dict:
        result = self._session.run(pcm, language=language or None, timestamps="auto", vocabulary=self._words)
        return {"text": result.text, "words": words_of(result)}


def lacks_memory(needed: int) -> bool:
    """Whether the GPU the model would run on has less than `needed` MiB free. Without a GPU, or with one that does
    not report its memory, nothing is lacking."""
    import transcribe_cpp

    gpu = next((d for d in transcribe_cpp.backends() if d.device_type == "gpu" and d.memory_total), None)
    if gpu is None or gpu.memory_free >= needed << 20:
        return False
    log.warning("%s has %d MiB free, %d MiB are needed; not loading", gpu.name, gpu.memory_free >> 20, needed)
    return True


def identify(model_path: str, threads: int, pcm: np.ndarray, length: int) -> list[dict[str, float]]:
    """The probability of each language in each `length` samples of `pcm`."""
    import transcribe_cpp

    with transcribe_cpp.Model(model_path, backend="cpu") as model, model.langid_session(n_threads=threads) as session:
        return [
            {c.code: c.p for c in session.run(pcm[at : at + length]).candidates} for at in range(0, len(pcm), length)
        ]


def handler(engine: Engine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def answer(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/health":
                self.answer(200, {"status": "ok"})
            else:
                self.answer(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:
            if self.path != "/v1/audio/transcriptions":
                self.answer(404, {"error": {"message": "not found"}})
                return
            try:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                data, fields = parse_form(self.headers["Content-Type"], body)
                pcm = read_wav(data)
            except (ValueError, TypeError, EOFError, wave.Error) as e:
                self.answer(400, {"error": {"message": f"bad request: {e}"}})
                return
            try:
                self.answer(200, engine.transcribe(pcm, fields.get("language")))
            except Exception as e:  # an error of the native engine
                log.exception("transcription failed")
                self.answer(500, {"error": {"message": f"{type(e).__name__}: {e}"}})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m stt_gateway.engine")
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--needs", type=int, default=0, metavar="MIB")
    parser.add_argument("--identify", type=int, metavar="N")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.identify:
        json.dump(identify(args.model, args.threads, read_wav(sys.stdin.buffer.read()), args.identify), sys.stdout)
        return
    if args.needs and lacks_memory(args.needs):
        sys.exit(1)
    engine = Engine(args.model, args.threads, os.environ.get("CUSTOM_WORDS", "").splitlines())
    HTTPServer((args.host, args.port), handler(engine)).serve_forever()


if __name__ == "__main__":
    main()
