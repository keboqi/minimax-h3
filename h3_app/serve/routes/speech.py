"""Speech synthesis, voice design, voice cloning CRUD, turn detection, and SFX/music DiT routes (`h3_app.serve.routes.speech`)."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

from fastapi import Body, FastAPI, Request
from fastapi.responses import JSONResponse, Response
import numpy as np

from ..http_utils import (
    GatewayContext,
    ModelKindMismatchError,
    NO_AUDIO_FRAMES,
    float_wav_to_pcm16_bytes,
    parse_multipart_form_data,
)
from ..execution import stream_response
from ..memory import RunnerLease


def register_speech_routes(app: FastAPI, ctx: GatewayContext) -> None:

    @app.post("/v1/audio/speech")
    async def create_speech(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        text = str(body.get("input") if body.get("input") is not None else body.get("text") or "")
        if not text.strip():
            return JSONResponse(status_code=400, content={"error": {"message": "input text must not be empty"}})

        mid, err = ctx.resolve_for_endpoint(
            body.get("model"),
            allowed_kinds={"drama3", "s2pro", "qwen_voice", "zonos3"},
        )
        if err is not None:
            return err
        assert mid is not None
        kind = ctx.kind_of(mid)

        refs = body.get("references")
        if kind == "zonos3" and isinstance(refs, list):
            # Registered voices are resolved by the leased runner, in the original order.
            refs = [ref for ref in refs if not isinstance(ref, dict) or not ref.get("voice")]
            refs = [
                {**ref, "audio": ref.get("audio") or ref.get("ref_audio"), "text": ref.get("text") or ref.get("ref_text")}
                if isinstance(ref, dict) else ref for ref in refs
            ]
        parsed_refs, err_resp = ctx.parse_references_list(
            refs,
            require_text=(kind == "drama3"),
        )
        if err_resp is not None:
            return err_resp
        assert parsed_refs is not None

        resp_fmt = str(body.get("response_format") or "wav").strip().lower()
        want_stream = bool(body.get("stream", False))

        def sampling_options(*, drama: bool = False) -> dict[str, Any]:
            try:
                seed = int(body["seed"]) if body.get("seed") is not None else -1
                top_k = int(body.get("top_k", 0 if drama else 30))
                options = {
                    "text": text,
                    "references": parsed_refs,
                    "max_new_tokens": int(body.get("max_new_tokens") or (2048 if drama else 1024)),
                    "temperature": float(body.get("temperature", 1.0 if drama else 0.8)),
                    "top_p": float(body.get("top_p", 0.9 if drama else 0.8)),
                    "top_k": 0 if drama and top_k >= (1 << 29) else top_k,
                    "seed": seed if seed >= 0 else None,
                }
                if not drama:
                    options["repetition_penalty"] = float(body.get("repetition_penalty", 1.1))
                return options
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid sampling parameter: {exc}") from exc

        def pcm_stream(lease: RunnerLease) -> Response | None:
            runner = lease.runner
            if not hasattr(runner, "synthesize_stream"):
                return None
            options = sampling_options()

            def chunks(cancel: threading.Event):
                for chunk in runner.synthesize_stream(**options, cancel_event=cancel):
                    yield np.clip(chunk * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()

            return stream_response(chunks, media_type="audio/pcm", on_finish=lease.release)

        def synthesize(runner: Any, cancel: threading.Event) -> Response:
            if kind == "s2pro":
                audio = runner.synthesize_wav(**sampling_options(), response_format=resp_fmt, cancel_event=cancel)
            elif kind == "drama3":
                audio = runner.synthesize_wav(**sampling_options(drama=True), cancel_event=cancel)
            else:
                audio = runner.synthesize_speech_http(body=body, references=parsed_refs, cancel_event=cancel)
            if kind != "s2pro" and resp_fmt == "pcm" and audio:
                audio = float_wav_to_pcm16_bytes(audio)
            if not audio:
                return JSONResponse(
                    status_code=500, content={"error": {"message": f"{mid} {NO_AUDIO_FRAMES} for request"}},
                )
            return Response(content=audio, media_type="audio/pcm" if resp_fmt == "pcm" else "audio/wav")

        return await ctx.run_leased_call(request, mid, synthesize, stream=pcm_stream if want_stream else None)

    @app.post("/v1/audio/voices/design")
    async def design_voice_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        mid, err = ctx.resolve_for_endpoint(body.get("model"), allowed_kinds={"qwen_voice", "zonos3"})
        if err is not None:
            return err
        assert mid is not None
        return await ctx.run_leased_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.design_voice_http(body=body, cancel_event=cancel_ev),
            binary_media_type="audio/wav",
        )

    @app.get("/v1/audio/voices")
    @app.get("/v1/voices")
    async def list_voices_endpoint(model: str | None = None) -> Response:
        try:
            mid = ctx.resolve_model_id(model, allowed_kinds={"zonos3"})
            return await ctx.run_leased_call(None, mid, lambda runner, _: {"voices": runner.list_voices_http()})
        except ModelKindMismatchError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except KeyError:
            return JSONResponse({"voices": []})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

    @app.post("/v1/audio/voices")
    @app.post("/v1/voices")
    async def create_voice_endpoint(request: Request) -> Response:
        ctype = (request.headers.get("content-type") or "").lower()
        params: dict[str, Any] = {}
        audio_bytes: bytes | None = None
        if "multipart/form-data" in ctype:
            raw_body = await request.body()
            try:
                fields, files = parse_multipart_form_data(raw_body, request.headers.get("content-type", ""))
            except ValueError as exc:
                return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
            params = dict(fields)
            file_entry = files.get("audio_sample") or files.get("file")
            if file_entry is not None:
                audio_bytes = file_entry[1]
        else:
            try:
                body = await request.json()
                if isinstance(body, dict):
                    params = body
            except Exception as exc:
                return JSONResponse(status_code=400, content={"error": {"message": f"Invalid JSON: {exc}"}})
            if params.get("audio_path") or params.get("audio"):
                src, err_resp = ctx.resolve_media_source(
                    params,
                    "Voice creation",
                    path_keys=("audio_path",),
                    b64_keys=("audio",),
                    kind_noun="audio",
                )
                if err_resp is not None:
                    return err_resp
                audio_bytes = src.read_bytes() if isinstance(src, Path) else src

        if not audio_bytes:
            return JSONResponse(status_code=400, content={"error": {"message": "Voice creation requires audio sample"}})

        mid, err = ctx.resolve_for_endpoint(params.get("model"), allowed_kinds={"zonos3"})
        if err is not None:
            return err
        assert mid is not None
        return await ctx.run_leased_call(
            request, mid, lambda runner, _: runner.create_voice_http(audio_bytes=audio_bytes, params=params),
        )

    @app.delete("/v1/audio/voices/{voice_name}")
    @app.delete("/v1/voices/{voice_name}")
    async def delete_voice_endpoint(voice_name: str, model: str | None = None) -> Response:
        mid, err = ctx.resolve_for_endpoint(model, allowed_kinds={"zonos3"})
        if err is not None:
            return err
        assert mid is not None

        def delete(runner: Any, _: threading.Event) -> Response:
            if not runner.delete_voice_http(voice_name):
                return JSONResponse(status_code=404, content={"error": {"message": f"Voice {voice_name!r} not found"}})
            return JSONResponse({"deleted": True, "name": voice_name})

        return await ctx.run_leased_call(None, mid, delete)

    @app.post("/v1/audio/turn_detection")
    async def turn_detection_endpoint(body: dict[str, Any] = Body(...)) -> Response:
        mid, err = ctx.resolve_for_endpoint(body.get("model"), allowed_kinds={"fish_realtime"})
        if err is not None:
            return err
        assert mid is not None
        return await ctx.run_leased_call(None, mid, lambda runner, _: runner.step_atd_http(body))

    @app.post("/v1/audio/sfx")
    async def create_sfx_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        mid, err = ctx.resolve_for_endpoint(body.get("model"), allowed_kinds={"stable_audio3"})
        if err is not None:
            return err
        assert mid is not None
        return await ctx.run_leased_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.generate_sfx_http(body=body, cancel_event=cancel_ev),
            binary_media_type="audio/wav",
        )
