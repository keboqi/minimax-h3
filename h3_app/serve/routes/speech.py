"""Speech synthesis, voice design, voice cloning CRUD, turn detection, and SFX/music DiT routes (`h3_app.serve.routes.speech`)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import threading
from typing import Any

from fastapi import Body, FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
import numpy as np

from ..http_utils import (
    GatewayContext,
    ModelKindMismatchError,
    NO_AUDIO_FRAMES,
    decode_inline_audio_field,
    float_wav_to_pcm16_bytes,
    parse_multipart_form_data,
)
from ..memory import EngineOverloadedError


def register_speech_routes(app: FastAPI, ctx: GatewayContext) -> None:
    supervisor = ctx.supervisor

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

        parsed_refs, err_resp = ctx.parse_references_list(
            body.get("references"),
            require_text=(kind == "drama3"),
        )
        if err_resp is not None:
            return err_resp
        assert parsed_refs is not None

        resp_fmt = str(body.get("response_format") or "wav").strip().lower()
        want_stream = bool(body.get("stream", False))

        try:
            lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
            runner = lease.runner
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

        if want_stream and hasattr(runner, "synthesize_stream"):
            try:
                max_new_tokens = int(body.get("max_new_tokens") or 1024)
                temperature = float(body.get("temperature", 0.8))
                top_p = float(body.get("top_p", 0.8))
                top_k = int(body.get("top_k", 30))
                rep_pen = float(body.get("repetition_penalty", 1.1))
                raw_seed = body.get("seed")
                seed = int(raw_seed) if raw_seed is not None and int(raw_seed) >= 0 else None
            except (TypeError, ValueError) as exc:
                lease.release()
                return JSONResponse(status_code=400, content={"error": {"message": f"Invalid sampling parameter: {exc}"}})

            cancel_ev = threading.Event()

            async def _pcm_chunk_gen():
                loop = asyncio.get_running_loop()
                q_async: asyncio.Queue[bytes | BaseException | None] = asyncio.Queue()

                def _produce() -> None:
                    try:
                        for chunk_f32 in runner.synthesize_stream(  # type: ignore[attr-defined]
                            text=text,
                            references=parsed_refs,
                            max_new_tokens=max_new_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            repetition_penalty=rep_pen,
                            seed=seed,
                            cancel_event=cancel_ev,
                        ):
                            pcm16 = np.clip(chunk_f32 * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()
                            loop.call_soon_threadsafe(q_async.put_nowait, pcm16)
                        loop.call_soon_threadsafe(q_async.put_nowait, None)
                    except BaseException as exc:
                        loop.call_soon_threadsafe(q_async.put_nowait, exc)
                    finally:
                        lease.release()

                threading.Thread(target=_produce, daemon=True).start()
                try:
                    while True:
                        item = await q_async.get()
                        if item is None:
                            break
                        if isinstance(item, BaseException):
                            raise item
                        yield item
                finally:
                    cancel_ev.set()

            return StreamingResponse(_pcm_chunk_gen(), media_type="audio/pcm")

        cancel_ev = threading.Event()
        watcher, was_disconnected = ctx.start_disconnect_watcher(request, cancel_ev)
        try:
            if kind == "s2pro":
                max_new_tokens = int(body.get("max_new_tokens") or 1024)
                temperature = float(body.get("temperature", 0.8))
                top_p = float(body.get("top_p", 0.8))
                top_k = int(body.get("top_k", 30))
                rep_pen = float(body.get("repetition_penalty", 1.1))
                raw_seed = body.get("seed")
                seed = int(raw_seed) if raw_seed is not None and int(raw_seed) >= 0 else None
                audio_bytes = await asyncio.to_thread(
                    runner.synthesize_wav,  # type: ignore[attr-defined]
                    text=text,
                    references=parsed_refs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=rep_pen,
                    seed=seed,
                    response_format=resp_fmt,
                    cancel_event=cancel_ev,
                )
            elif kind == "drama3":
                max_new_tokens = int(body.get("max_new_tokens") or 2048)
                temperature = float(body.get("temperature", 1.0))
                top_p = float(body.get("top_p", 0.9))
                top_k = int(body.get("top_k", 0))
                if top_k >= (1 << 29):
                    top_k = 0
                raw_seed = body.get("seed")
                seed = int(raw_seed) if raw_seed is not None and int(raw_seed) >= 0 else None
                audio_bytes = await asyncio.to_thread(
                    runner.synthesize_wav,  # type: ignore[attr-defined]
                    text=text,
                    references=parsed_refs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    seed=seed,
                    cancel_event=cancel_ev,
                )
                if resp_fmt == "pcm" and audio_bytes:
                    audio_bytes = float_wav_to_pcm16_bytes(audio_bytes)
            else:
                audio_bytes = await asyncio.to_thread(
                    runner.synthesize_speech_http,  # type: ignore[attr-defined]
                    body=body,
                    references=parsed_refs,
                    cancel_event=cancel_ev,
                )
                if resp_fmt == "pcm" and audio_bytes:
                    audio_bytes = float_wav_to_pcm16_bytes(audio_bytes)
        except asyncio.CancelledError:
            cancel_ev.set()
            raise
        except EngineOverloadedError as exc:
            return JSONResponse(
                status_code=503,
                headers={"Retry-After": "2"},
                content={"error": {"message": str(exc)}},
            )
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})
        finally:
            cancel_ev.set()
            watcher.cancel()
            lease.release()

        if was_disconnected():
            return Response(content=b"", status_code=499)
        if not audio_bytes:
            return JSONResponse(
                status_code=500,
                content={"error": {"message": f"{mid} {NO_AUDIO_FRAMES} for request"}},
            )
        media_type = "audio/pcm" if resp_fmt == "pcm" else "audio/wav"
        return Response(content=audio_bytes, media_type=media_type)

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
            lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
            try:
                voices = await asyncio.to_thread(lease.runner.list_voices_http)  # type: ignore[attr-defined]
            finally:
                lease.release()
            return JSONResponse({"voices": voices})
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
            if params.get("audio_path"):
                p = Path(str(params["audio_path"])).resolve()
                if not ctx.media_policy.is_allowed(p) or not p.is_file():
                    return JSONResponse(status_code=400, content={"error": {"message": f"Invalid audio_path: {p}"}})
                audio_bytes = p.read_bytes()
            elif params.get("audio"):
                audio_bytes = decode_inline_audio_field(str(params["audio"]))

        if not audio_bytes:
            return JSONResponse(status_code=400, content={"error": {"message": "Voice creation requires audio sample"}})

        mid, err = ctx.resolve_for_endpoint(params.get("model"), allowed_kinds={"zonos3"})
        if err is not None:
            return err
        assert mid is not None
        try:
            lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
            try:
                res = await asyncio.to_thread(
                    lease.runner.create_voice_http,  # type: ignore[attr-defined]
                    audio_bytes=audio_bytes,
                    params=params,
                )
            finally:
                lease.release()
            return JSONResponse(res)
        except EngineOverloadedError as exc:
            return JSONResponse(status_code=503, headers={"Retry-After": "2"}, content={"error": {"message": str(exc)}})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

    @app.delete("/v1/audio/voices/{voice_name}")
    @app.delete("/v1/voices/{voice_name}")
    async def delete_voice_endpoint(voice_name: str, model: str | None = None) -> Response:
        mid, err = ctx.resolve_for_endpoint(model, allowed_kinds={"zonos3"})
        if err is not None:
            return err
        assert mid is not None
        try:
            lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
            try:
                deleted = await asyncio.to_thread(lease.runner.delete_voice_http, voice_name)  # type: ignore[attr-defined]
            finally:
                lease.release()
            if not deleted:
                return JSONResponse(status_code=404, content={"error": {"message": f"Voice {voice_name!r} not found"}})
            return JSONResponse({"deleted": True, "name": voice_name})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

    @app.post("/v1/audio/turn_detection")
    async def turn_detection_endpoint(body: dict[str, Any] = Body(...)) -> Response:
        mid, err = ctx.resolve_for_endpoint(body.get("model"), allowed_kinds={"fish_realtime"})
        if err is not None:
            return err
        assert mid is not None
        try:
            lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
            try:
                res = await asyncio.to_thread(lease.runner.step_atd_http, body)  # type: ignore[attr-defined]
            finally:
                lease.release()
            return JSONResponse(res)
        except EngineOverloadedError as exc:
            return JSONResponse(status_code=503, headers={"Retry-After": "2"}, content={"error": {"message": str(exc)}})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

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
