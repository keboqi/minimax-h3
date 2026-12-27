"""ASR transcriptions/translations, speaker embeddings, stem separation, diarization, and word alignment routes (`h3_app.serve.routes.audio`)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import threading
from typing import Any

from fastapi import Body, FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from ..http_utils import (
    GatewayContext,
    decode_inline_audio_field,
    parse_multipart_form_data,
)
from ..memory import EngineOverloadedError

_ASR_KINDS = frozenset({"moss", "zonos3", "qwen_asr", "cohere_transcribe", "nemotron_transcribe"})


def register_audio_routes(app: FastAPI, ctx: GatewayContext) -> None:
    supervisor = ctx.supervisor

    async def _handle_audio_to_text(request: Request, *, task: str) -> Response:
        ctype = (request.headers.get("content-type") or "").lower()
        audio_source: Path | bytes | None = None
        params: dict[str, Any] = {}

        if "application/json" in ctype:
            try:
                body = await request.json()
            except Exception as exc:
                return JSONResponse(status_code=400, content={"error": {"message": f"Invalid JSON body: {exc}"}})
            if not isinstance(body, dict):
                return JSONResponse(status_code=400, content={"error": {"message": "JSON body must be an object"}})
            params = body
            raw_clips = body.get("clips")
            if isinstance(raw_clips, list):
                clips_resolved: list[dict[str, Any]] = []
                for idx, item in enumerate(raw_clips):
                    if not isinstance(item, dict):
                        return JSONResponse(
                            status_code=400,
                            content={"error": {"message": f"clips[{idx}] must be an object"}},
                        )
                    src, err_resp = ctx.resolve_media_source(
                        item,
                        f"clips[{idx}]",
                        path_keys=("audio_path",),
                        b64_keys=("audio",),
                        kind_noun="audio",
                    )
                    if err_resp is not None:
                        return err_resp
                    entry: dict[str, Any] = {k: v for k, v in item.items() if k not in {"audio_path", "audio"}}
                    if isinstance(src, Path):
                        entry["audio_path"] = src
                    else:
                        entry["audio_bytes"] = src
                    clips_resolved.append(entry)
                params["_clips"] = clips_resolved
                audio_source = b""
            else:
                raw_path = str(body.get("audio_path") or "").strip()
                raw_b64 = str(body.get("audio") or "").strip()
                if raw_path:
                    p = Path(raw_path)
                    if not ctx.media_policy.is_allowed(p):
                        return JSONResponse(
                            status_code=403,
                            content={"error": {"message": "audio_path is outside allowed_media_dir"}},
                        )
                    if not p.is_file():
                        return JSONResponse(
                            status_code=400,
                            content={"error": {"message": f"audio_path does not exist: {raw_path}"}},
                        )
                    audio_source = p.resolve()
                elif raw_b64:
                    try:
                        audio_source = decode_inline_audio_field(raw_b64)
                    except Exception as exc:
                        return JSONResponse(status_code=400, content={"error": {"message": f"Invalid base64 audio: {exc}"}})
                else:
                    return JSONResponse(
                        status_code=400,
                        content={"error": {"message": "JSON request requires `audio_path`, base64 `audio`, or `clips`"}},
                    )
        elif "multipart/form-data" in ctype:
            try:
                raw_body = await request.body()
                fields, files = parse_multipart_form_data(raw_body, request.headers.get("content-type", ""))
            except Exception as exc:
                return JSONResponse(status_code=400, content={"error": {"message": f"Invalid multipart body: {exc}"}})
            if "file" not in files:
                return JSONResponse(status_code=400, content={"error": {"message": "Multipart request requires `file`"}})
            audio_source = files["file"][1]
            params = fields
        else:
            return JSONResponse(
                status_code=415,
                content={"error": {"message": f"Unsupported Content-Type: {ctype or 'missing'}"}},
            )

        allowed = {"zonos3"} if task == "translate" else set(_ASR_KINDS)
        mid, err = ctx.resolve_for_endpoint(params.get("model"), allowed_kinds=allowed)
        if err is not None:
            return err
        assert mid is not None
        kind = ctx.kind_of(mid)

        try:
            lease = await asyncio.to_thread(supervisor.acquire_lease, mid)
            runner = lease.runner
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})

        try:
            prompt = str(params.get("prompt") or "")
            language = str(params.get("language") or "auto")
            resp_fmt = str(
                params.get("response_format")
                or ("verbose_json" if (kind == "moss" or "_clips" in params) else "json")
            ).strip().lower()
            temperature = float(params["temperature"]) if params.get("temperature") not in (None, "") else 0.0
            top_p = float(params["top_p"]) if params.get("top_p") not in (None, "") else 0.95
            top_k = int(params["top_k"]) if params.get("top_k") not in (None, "") else 50
            rep_pen = float(params["repetition_penalty"]) if params.get("repetition_penalty") not in (None, "") else 1.0
            raw_max_tok = params.get("max_new_tokens")
            max_new_tokens = int(raw_max_tok) if raw_max_tok not in (None, "") else None
        except (TypeError, ValueError) as exc:
            lease.release()
            return JSONResponse(status_code=400, content={"error": {"message": f"Invalid parameter: {exc}"}})

        cancel_ev = threading.Event()
        watcher, was_disconnected = ctx.start_disconnect_watcher(request, cancel_ev)
        try:
            if kind == "moss":
                result = await asyncio.to_thread(
                    runner.transcribe,  # type: ignore[attr-defined]
                    audio_source,
                    prompt=prompt,
                    language=language,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=rep_pen,
                    max_new_tokens=max_new_tokens,
                    cancel_event=cancel_ev,
                )
            elif kind == "nemotron_transcribe":
                result = await asyncio.to_thread(
                    runner.transcribe_http,  # type: ignore[attr-defined]
                    audio_bytes=audio_source if isinstance(audio_source, bytes) else None,
                    audio_path=audio_source if isinstance(audio_source, Path) else None,
                    prompt=prompt,
                    max_new_tokens=max_new_tokens or 16384,
                    temperature=temperature,
                    cancel_event=cancel_ev,
                )
            elif kind == "qwen_asr":
                result = await asyncio.to_thread(
                    runner.transcribe_http,  # type: ignore[attr-defined]
                    audio_bytes=audio_source if isinstance(audio_source, bytes) and "_clips" not in params else None,
                    audio_path=audio_source if isinstance(audio_source, Path) else None,
                    clips=params.get("_clips"),
                    language=None if language.lower() in {"", "auto", "auto-detect"} else language,
                    prompt=prompt,
                    max_new_tokens=max_new_tokens or 4096,
                    temperature=temperature,
                    cancel_event=cancel_ev,
                )
            elif kind == "cohere_transcribe":
                raw_align = params.get("align_words")
                align_words = (
                    str(raw_align).strip().lower() not in {"0", "false", "no", "off", ""}
                    if isinstance(raw_align, str)
                    else bool(raw_align)
                )
                result = await asyncio.to_thread(
                    runner.transcribe_http,  # type: ignore[attr-defined]
                    audio_bytes=audio_source if isinstance(audio_source, bytes) and "_clips" not in params else None,
                    audio_path=audio_source if isinstance(audio_source, Path) else None,
                    clips=params.get("_clips"),
                    language=None if language.lower() in {"", "auto", "auto-detect"} else language,
                    transcript_mode=str(params.get("transcript_mode") or "verbatim"),
                    align_words=align_words,
                    max_new_tokens=max_new_tokens or 1024,
                    cancel_event=cancel_ev,
                )
            else:
                result = await asyncio.to_thread(
                    runner.transcribe_or_translate_http,  # type: ignore[attr-defined]
                    audio_source=audio_source,
                    params=params,
                    task=task,
                    cancel_event=cancel_ev,
                )
        except asyncio.CancelledError:
            cancel_ev.set()
            raise
        except EngineOverloadedError as exc:
            return JSONResponse(status_code=503, headers={"Retry-After": "2"}, content={"error": {"message": str(exc)}})
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})
        finally:
            cancel_ev.set()
            watcher.cancel()
            lease.release()

        if was_disconnected():
            return Response(content="", status_code=499)
        if resp_fmt == "text":
            return PlainTextResponse(str(result.get("text") or ""))
        if resp_fmt == "json":
            return JSONResponse({"text": str(result.get("text") or "")})
        return JSONResponse(result)

    @app.post("/v1/audio/transcriptions")
    async def transcriptions_endpoint(request: Request) -> Response:
        return await _handle_audio_to_text(request, task="transcribe")

    @app.post("/v1/audio/translations")
    async def translations_endpoint(request: Request) -> Response:
        return await _handle_audio_to_text(request, task="translate")

    @app.post("/v1/audio/embeddings")
    async def audio_embeddings_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        mid, err = ctx.resolve_for_endpoint(body.get("model"), allowed_kinds={"wespeaker"})
        if err is not None:
            return err
        assert mid is not None

        audio_sources, _items, err_resp = ctx.resolve_media_batch(
            body,
            list_key="clips",
            path_keys=("audio_path",),
            b64_keys=("audio", "base64"),
            kind_noun="audio",
        )
        if err_resp is not None:
            return err_resp
        assert audio_sources is not None

        normalize = bool(body.get("normalize", True))
        return_sim = bool(body.get("return_similarity", False))
        return await ctx.run_leased_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.embed_http(
                audio_sources=audio_sources,
                normalize=normalize,
                return_similarity=return_sim,
                cancel_event=cancel_ev,
            ),
        )

    @app.post("/v1/audio/separate")
    async def audio_separate_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        mid, err = ctx.resolve_for_endpoint(body.get("model"), allowed_kinds={"voice_isolator", "sr_corrnet"})
        if err is not None:
            return err
        assert mid is not None
        kind = ctx.kind_of(mid)

        audio_sources, _items, err_resp = ctx.resolve_media_batch(
            body,
            list_key="clips",
            path_keys=("audio_path",),
            b64_keys=("audio", "base64"),
            kind_noun="audio",
        )
        if err_resp is not None:
            return err_resp
        assert audio_sources is not None

        if kind == "sr_corrnet":
            speaker_count = int(body.get("speaker_count", 2))
            return await ctx.run_leased_call(
                request,
                mid,
                lambda runner, cancel_ev: runner.separate_http(
                    audio_sources=audio_sources,
                    speaker_count=speaker_count,
                    cancel_event=cancel_ev,
                ),
            )

        return_backing = bool(body.get("return_backing", True))
        return await ctx.run_leased_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.separate_http(
                audio_sources=audio_sources,
                return_backing=return_backing,
                cancel_event=cancel_ev,
            ),
        )

    @app.post("/v1/audio/diarize")
    async def audio_diarize_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        mid, err = ctx.resolve_for_endpoint(body.get("model"), allowed_kinds={"nemotron_diar"})
        if err is not None:
            return err
        assert mid is not None

        src, err_resp = ctx.resolve_media_source(
            body,
            "request",
            path_keys=("audio_path",),
            b64_keys=("audio", "base64"),
            kind_noun="audio",
        )
        if err_resp is not None:
            return err_resp
        assert src is not None
        onset = float(body.get("onset", 0.5))
        offset = float(body.get("offset", 0.5))
        return await ctx.run_leased_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.diarize_http(
                audio_source=src,
                onset=onset,
                offset=offset,
                cancel_event=cancel_ev,
            ),
        )

    @app.post("/v1/audio/align")
    async def align_audio_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        mid, err = ctx.resolve_for_endpoint(body.get("model"), allowed_kinds={"qwen_aligner"})
        if err is not None:
            return err
        assert mid is not None

        raw_clips = body.get("clips")
        raw_lines = body.get("lines")
        mode = "clips" if isinstance(raw_clips, list) else ("lines" if isinstance(raw_lines, list) else "single")

        clips_payload: list[dict[str, Any]] = []
        audio_sources: list[Path | bytes | None] = []
        single_source: Path | bytes | None = None

        if mode == "clips":
            srcs, items, err_resp = ctx.resolve_media_batch(
                body,
                list_key="clips",
                path_keys=("audio_path", "audio_file"),
                b64_keys=("audio", "base64"),
                kind_noun="audio",
            )
            if err_resp is not None:
                return err_resp
            assert srcs is not None and items is not None
            clips_payload = items
            audio_sources = list(srcs)
        else:
            src, err_resp = ctx.resolve_media_source(
                body,
                "request",
                path_keys=("audio_path", "audio_file"),
                b64_keys=("audio", "base64"),
                kind_noun="audio",
            )
            if err_resp is not None:
                return err_resp
            single_source = src
            if mode == "single":
                text = str(body.get("text") or "").strip()
                if not text:
                    return JSONResponse(
                        status_code=400,
                        content={"error": {"message": "Provide `clips`, `lines`, or `text` to align"}},
                    )
                clips_payload = [
                    {
                        "text": text,
                        "language": str(body.get("language") or ""),
                        **({"duration": body["duration"]} if body.get("duration") is not None else {}),
                    }
                ]
                audio_sources = [single_source]

        def _exec(runner: Any, cancel_ev: threading.Event) -> dict[str, Any]:
            if mode == "lines":
                assert single_source is not None
                return runner.align_lines_request(
                    audio_source=single_source,
                    lines=[str(ln) for ln in raw_lines],
                    language=str(body.get("language") or ""),
                    cancel_event=cancel_ev,
                )
            return runner.align_words_request(
                clips=clips_payload,
                audio_sources=audio_sources,
                cancel_event=cancel_ev,
            )

        return await ctx.run_leased_call(request, mid, _exec)
