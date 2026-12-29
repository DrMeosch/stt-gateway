#!/usr/bin/env python3
"""A stand-in for the speech engine (stt_gateway.engine): the same command line and HTTP shape, no model.

It "hears" a word wherever the audio is loud: each run of loud 10 ms frames is one word, named after its peak
sample value (`w<peak>`), with its start and end in seconds from the start of the uploaded WAV. So a word cut by
a piece boundary is heard, shortened, by both pieces, as a real model would.

The directory in FAKE_ENGINE_DIR records what happens and steers failures:
- events.jsonl: one line per start ({"event": "start", "pid": ..., "model": ..., "words": ..., "argv": ...}),
  per exit after SIGTERM ({"event": "exit", "pid": ...}) and per transcription request
  ({"event": "request", "samples": ..., "rate": ..., "fields": {...}}); a request whose upload is named
  warm-up.wav, the gateway's warm-up, is recorded as {"event": "warm_up", ...} instead.
- control.json (optional): {"fail_start": true} exits at start; {"fail": {"<n>": "<how>"}} fails the n-th
  request, and {"fail_warm_up": {"<n>": "<how>"}} the n-th warm-up, counted over all starts (how: "crash" exits,
  "error" answers HTTP 500, "hang" never answers, nor any later transcription request: the server is stuck,
  "no_words" answers without word timestamps, "silent" answers without any words); {"delay": <seconds>} delays
  every answer; {"say": {"w<peak>": "<text>"}} hears those words as the given text instead;
  {"load_delay": <seconds>} delays the start of answering (the model loading); {"gpu_free": <MiB>} is the free GPU
  memory: an engine started with --needs more records {"event": "no_room", "model": ..., "needs": ...} and exits;
  {"exit_delay": <seconds>} delays the exit after SIGTERM.

With --identify it stands in for the language model: each N samples of the WAV on stdin are in the language that
control.json gives for their peak, {"languages": {"w<peak>": {"<code>": <probability>}}}, or else in English. It records
{"event": "identify", "peaks": [...], ...}; {"fail_identify": {"<n>": "<how>"}} fails the n-th time (how: "crash"
exits, "hang" never answers, "garbage" writes no JSON).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import signal
import sys
import threading
import time
import wave
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

STATE = os.environ["FAKE_ENGINE_DIR"]
LOUD = 1000
FRAME = 0.01
lock = threading.Lock()
stuck = threading.Event()


def control() -> dict:
    try:
        with open(os.path.join(STATE, "control.json")) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def record(event: dict) -> int:
    """Append an event; returns how many events of its kind there have been, this one included."""
    with lock:
        path = os.path.join(STATE, "events.jsonl")
        with open(path, "a") as f:
            f.write(json.dumps(event) + "\n")
        with open(path) as f:
            return sum(1 for line in f if json.loads(line)["event"] == event["event"])


def words(samples: np.ndarray, rate: int) -> list[dict]:
    frame = round(rate * FRAME)
    count = len(samples) // frame
    loud = [np.abs(samples[i * frame : (i + 1) * frame].astype(np.int32)).max() >= LOUD for i in range(count)]
    found, start = [], None
    for i, on in enumerate(loud + [False]):
        if on and start is None:
            start = i
        elif not on and start is not None:
            peak = int(np.abs(samples[start * frame : i * frame].astype(np.int32)).max())
            found.append(
                {"word": f"w{peak}", "start": round(start * FRAME, 3), "end": round(i * FRAME, 3), "conf": 0.99}
            )
            start = None
    return found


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
        body = self.rfile.read(int(self.headers["Content-Length"]))
        head = f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode()
        fields, data, filename = {}, b"", None
        for part in BytesParser(policy=HTTP).parsebytes(head + body).iter_parts():
            name = part.get_param("name", header="content-disposition")
            if name == "file":
                data = part.get_payload(decode=True)
                filename = part.get_filename()
            else:
                fields[name] = part.get_payload(decode=True).decode()
        with wave.open(io.BytesIO(data)) as w:
            rate = w.getframerate()
            samples = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
            channels = w.getnchannels()
        warm_up = filename == "warm-up.wav"
        event = "warm_up" if warm_up else "request"
        n = record({"event": event, "samples": len(samples), "rate": rate, "channels": channels, "fields": fields})
        steer = control()
        time.sleep(steer.get("delay", 0))
        how = steer.get("fail_warm_up" if warm_up else "fail", {}).get(str(n))
        if how == "crash":
            os._exit(3)
        if how == "hang" or stuck.is_set():
            stuck.set()
            time.sleep(3600)
        if how == "error":
            self.answer(500, {"error": {"message": "internal transcription error", "type": "server_error"}})
            return
        heard = [] if how == "silent" else words(samples, rate)
        for w in heard:
            w["word"] = steer.get("say", {}).get(w["word"], w["word"])
        text = " ".join(w["word"] for w in heard)
        if how == "no_words":
            self.answer(200, {"text": text})
            return
        self.answer(
            200,
            {
                "task": "transcribe",
                "language": "en",
                "duration": len(samples) / rate,
                "text": text,
                "segments": [],
                "words": heard,
            },
        )


def identify(model: str, length: int) -> None:
    with wave.open(io.BytesIO(sys.stdin.buffer.read())) as w:
        samples = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    peaks = [f"w{np.abs(samples[i : i + length].astype(np.int32)).max()}" for i in range(0, len(samples), length)]
    cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
    n = record(
        {
            "event": "identify",
            "model": model,
            "samples": len(samples),
            "peaks": peaks,
            "cuda": cuda,
            "pid": os.getpid(),
            "words": os.environ.get("CUSTOM_WORDS"),
        }
    )
    steer = control()
    how = steer.get("fail_identify", {}).get(str(n))
    if how == "crash":
        sys.exit(3)
    if how == "hang":
        time.sleep(3600)
    known = steer.get("languages", {})
    print("garbage" if how == "garbage" else json.dumps([known.get(peak, {"en": 1.0}) for peak in peaks]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--needs", type=int, default=0)
    parser.add_argument("--identify", type=int)
    args = parser.parse_args()
    if args.identify:
        identify(args.model, args.identify)
        return
    if args.needs > control().get("gpu_free", args.needs):
        record({"event": "no_room", "model": args.model, "needs": args.needs})
        sys.exit(1)
    record(
        {
            "event": "start",
            "pid": os.getpid(),
            "model": args.model,
            "threads": args.threads,
            "words": os.environ.get("CUSTOM_WORDS"),
            "argv": sys.argv[1:],
        }
    )
    if control().get("fail_start"):
        sys.exit(1)
    time.sleep(control().get("load_delay", 0))

    def terminate(*_: object) -> None:
        time.sleep(control().get("exit_delay", 0))
        record({"event": "exit", "pid": os.getpid(), "model": args.model})
        os._exit(0)

    signal.signal(signal.SIGTERM, terminate)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
