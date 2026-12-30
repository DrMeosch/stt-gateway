"""The OpenAI-compatible HTTP API."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from collections.abc import AsyncIterator, Iterable

import numpy as np
from starlette.applications import Starlette
from starlette.datastructures import FormData, UploadFile
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route
from starlette.types import Message

from . import audio
from .audio import RATE
from .config import AUTO, LANGUAGE_NAMES, Model, Settings
from .server import Engines, NoRoom
from .transcribe import Transcriber, TranscriptionFailed, Vad

log = logging.getLogger("stt_gateway.app")

FORMATS = ("json", "text", "verbose_json")


class Refused(Exception):
    """An upload is not taken; `response` says why."""

    def __init__(self, response: Response) -> None:
        self.response = response


def error(status: int, message: str, kind: str, code: str, headers: dict[str, str] | None = None) -> JSONResponse:
    """An error in OpenAI's shape. A refusal (4xx) is logged with its reason, a failure (5xx) where it happens."""
    if status < 500:
        # The message can quote the caller or ffmpeg: %r keeps it on one line, the precision keeps that line short.
        level = logging.INFO if status == 429 else logging.WARNING
        log.log(level, "refused with %d %s: %.1000r", status, code, message)
    body = {"error": {"message": message, "type": kind, "code": code}}
    return JSONResponse(body, status_code=status, headers=headers)


def create_app(settings: Settings, vad: Vad | None = None) -> Starlette:
    """The gateway. `vad` finds the speech segments of 16 kHz samples; Silero VAD unless given."""
    if vad is None:
        from .vad import SileroVad

        vad = SileroVad(settings.vad_model_path)
    for model in settings.models:
        if settings.custom_words and model.word_characters:
            usable = settings.words_for(model)
            log.info("custom words for %s: %d", model.id, len(usable))
            if unusable := [word for word in settings.custom_words if word not in usable]:
                log.warning("custom words left out, %s cannot write them: %s", model.id, ", ".join(unusable))
    engines = Engines(settings)
    transcriber = Transcriber(settings, engines, vad)
    running = 0  # the requests being decoded or transcribed
    stored = 0  # the bytes of all uploads being read or decoded
    names = [*(m.id for m in settings.models), AUTO]
    spoken = settings.languages

    async def health(_: Request) -> Response:
        return JSONResponse({"status": "ok"})

    async def models(_: Request) -> Response:
        created = int(time.time())
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {"id": name, "object": "model", "created": created, "owned_by": "stt-gateway"} for name in names
                ],
            }
        )

    async def transcriptions(request: Request) -> Response:
        # One request of any length, and a short one beside it. Nothing waits for its turn, so the caller can retry or
        # go elsewhere at once. An upload takes no place while it is read, so a slow one keeps nobody out; one that
        # finds no place before that is refused without being read.
        nonlocal running
        placed = False
        try:
            async with received(request) as form:
                upload = form.get("file")
                if not isinstance(upload, UploadFile):
                    return error(400, "missing required field 'file'", "invalid_request_error", "missing_file")
                response_format = str(form.get("response_format") or "json")
                if response_format not in FORMATS:
                    return error(
                        400,
                        f"unsupported response_format {response_format!r}; use one of {', '.join(FORMATS)}",
                        "invalid_request_error",
                        "unsupported_response_format",
                    )
                granularities = form.getlist("timestamp_granularities[]")
                named, sent = str(form.get("model") or "").strip(), str(form.get("language") or "").strip()
                auto = named == AUTO
                chosen = choose(named, sent)
                if isinstance(chosen, Response):
                    return chosen
                model, language = chosen
                # AUTO may choose a model that does not time its words, so it never promises them.
                name = AUTO if auto else model.id
                if response_format == "verbose_json" and "word" in granularities and (auto or not model.word_times):
                    return error(
                        400,
                        f"the model {name} does not time its words; leave out timestamp_granularities[]=word "
                        "(verbose_json still has the segments with their times) or use another model",
                        "invalid_request_error",
                        "unsupported_timestamp_granularity",
                    )
                if not place(request):  # taken while this upload was read
                    return busy()
                beside = running > 0
                running += 1
                placed = True
                max_audio = settings.beside_max_audio if beside else settings.max_audio
                try:
                    samples = await asyncio.to_thread(audio.decode, upload.file, settings.ffmpeg, max_audio)
                except audio.DecodeError as e:
                    return error(400, f"could not decode the audio: {e}", "invalid_request_error", "invalid_audio")
            return await transcribe(samples, model, language, response_format, granularities, auto and not sent, beside)
        except Refused as e:
            return e.response
        finally:
            if placed:
                running -= 1

    def place(request: Request) -> bool:
        """Whether the request can be transcribed now: alone, or beside another one if it is announced as small."""
        size = announced(request)
        return not running or (running == 1 and size is not None and size <= settings.beside_max_upload)

    def announced(request: Request) -> int | None:
        """The size of the request's body by its Content-Length, None without one."""
        size = request.headers.get("content-length", "")
        return int(size) if size.isdecimal() else None

    @contextlib.asynccontextmanager
    async def received(request: Request) -> AsyncIterator[FormData]:
        """The form of a request that finds a place, read within the limits of size and time. Its file is gone from the
        disk after it."""
        nonlocal stored
        size = 0

        def check(more: int) -> None:
            """Refuses the request if its body cannot grow by `more` bytes."""
            if size + more > settings.max_upload:
                raise Refused(
                    error(
                        413,
                        f"the upload is larger than the {settings.max_upload / 1e6:g} MB accepted",
                        "invalid_request_error",
                        "upload_too_large",
                    )
                )
            if stored + more > 2 * settings.max_upload:
                raise Refused(busy("; other uploads take up the space for this one"))

        async def receive() -> Message:
            nonlocal size, stored
            message = await request.receive()
            more = len(message.get("body", b""))
            check(more)
            size += more
            stored += more
            return message

        check(announced(request) or 0)
        if not place(request):
            raise Refused(busy())
        try:
            try:
                async with asyncio.timeout(settings.upload_timeout):
                    form = await Request(request.scope, receive).form(max_files=1)
            except HTTPException as e:  # a malformed form
                raise Refused(
                    error(400, f"malformed form upload: {e.detail}", "invalid_request_error", "invalid_form")
                ) from None
            except ClientDisconnect:  # nobody reads this answer; the log has it
                raise Refused(
                    error(400, "the upload was broken off", "invalid_request_error", "upload_incomplete")
                ) from None
            except TimeoutError:
                raise Refused(
                    error(
                        408,
                        f"the upload took longer than the {settings.upload_timeout / 60:g} minutes accepted",
                        "invalid_request_error",
                        "upload_timeout",
                        headers={"Connection": "close"},  # or the rest would still be received
                    )
                ) from None
            try:
                yield form
            finally:
                await form.close()
        finally:
            stored -= size

    def busy(reason: str = "") -> Response:
        return error(
            429,
            f"busy transcribing another request{reason}; retry later",
            "rate_limit_error",
            "busy",
            headers={"Retry-After": str(settings.retry_after)},
        )

    async def transcribe(
        samples: np.ndarray,
        model: Model,
        language: str,
        response_format: str,
        granularities: list,
        listen: bool,
        beside: bool,
    ) -> Response:
        """The answer for decoded audio. `listen`: hear its language first and choose the model by it."""
        max_audio = settings.beside_max_audio if beside else settings.max_audio
        if len(samples) == 0:
            return error(400, "the upload contains no audio", "invalid_request_error", "invalid_audio")
        if len(samples) > max_audio * RATE:
            if beside:
                # Not "longer than", the words of audio_too_long: callers take those for a refusal for good.
                return busy(f"; only recordings of up to {max_audio / 60:g} minutes are taken beside it")
            return error(
                400,
                f"the audio is longer than the {settings.max_audio / 60:g} minutes accepted",
                "invalid_request_error",
                "audio_too_long",
            )
        try:
            if listen:
                heard = await transcriber.language(samples)
                if heard is not None:
                    model = settings.model_for(heard)
                    if model is None:
                        return unsupported(AUTO, heard, spoken, " spoken in the audio")
                    language = heard
            result = await transcriber(samples, model, language if model.language_hint else None, beside)
        except NoRoom as e:
            return busy(f" ({e})")
        except TranscriptionFailed as e:
            log.error("%s", e)
            return error(502, str(e), "server_error", "transcription_failed")

        if response_format == "text":
            return PlainTextResponse(result.text)
        if response_format == "json":
            return JSONResponse({"text": result.text})
        body: dict[str, object] = {
            "task": "transcribe",
            "language": LANGUAGE_NAMES[language],
            "duration": result.duration,
            "text": result.text,
            "segments": [
                {"id": i, "start": s.start, "end": s.end, "text": s.text} for i, s in enumerate(result.segments)
            ],
        }
        if "word" in granularities:
            body["words"] = [{"word": w.text, "start": w.start, "end": w.end} for w in result.words]
        return JSONResponse(body)

    def choose(name: str, sent: str) -> tuple[Model, str] | Response:
        """The model a request asks for (the first one if it names none) and the language of its audio (the model's
        first if it names none), or the error to answer when either is unknown. AUTO gets the model of the language;
        without a language that is the default one, used unless another language is heard."""
        code = re.split("[-_]", sent.lower())[0]
        if name == AUTO:
            model = settings.model_for(code) if code else settings.models[0]
            if model is None:
                return unsupported(AUTO, sent, spoken)
            return model, code or model.languages[0]
        model = settings.model(name)
        if model is None:
            return error(
                400,
                f"the model {name!r} does not exist; use one of {', '.join(names)}",
                "invalid_request_error",
                "model_not_found",
            )
        language = code or model.languages[0]
        if language not in model.languages:
            return unsupported(model.id, sent, model.languages)
        return model, language

    def unsupported(name: str, language: str, known: Iterable[str], where: str = "") -> Response:
        # Callers behind a proxy that drops the code look for the words "does not transcribe the language".
        return error(
            400,
            f"the model {name} does not transcribe the language {language!r}{where}; use one of "
            f"{', '.join(known)} (ISO 639-1 codes)",
            "invalid_request_error",
            "unsupported_language",
        )

    async def internal_error(_: Request, exc: Exception) -> Response:
        # Starlette raises the exception again after this answer, so the server logs it.
        return error(500, f"internal error: {type(exc).__name__}: {exc}", "server_error", "internal_error")

    @contextlib.asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await engines.close()

    app = Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/v1/models", models, methods=["GET"]),
            Route("/v1/audio/transcriptions", transcriptions, methods=["POST"]),
        ],
        exception_handlers={Exception: internal_error},
        lifespan=lifespan,
    )
    app.state.engines = engines
    app.state.transcriber = transcriber
    return app
