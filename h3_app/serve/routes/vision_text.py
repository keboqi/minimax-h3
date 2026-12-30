"""Vision (geometry, image SR, Unlimited-SVG), text translation, chat completions, and full-duplex WebSocket routes (`h3_app.serve.routes.vision_text`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse, Response

from ..http_utils import GatewayContext
from ..memory import RunnerLease


def register_vision_text_routes(app: FastAPI, ctx: GatewayContext) -> None:

    @app.post("/v1/vision/geometry")
    async def vision_geometry_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        mid, err = ctx.resolve_for_endpoint(body.get("model"), allowed_kinds={"depth_pro2", "moge3"})
        if err is not None:
            return err
        assert mid is not None

        image_sources, _items, err_resp = ctx.resolve_media_batch(
            body,
            list_key="images",
            path_keys=("image_path",),
            b64_keys=("image", "base64"),
            kind_noun="image",
        )
        if err_resp is not None:
            return err_resp
        assert image_sources is not None

        outputs_mode = str(body.get("outputs") or "depth").strip().lower()
        preset = str(body.get("preset") or "").strip() or None
        refine_steps = int(body.get("refine_steps", 3))

        return await ctx.run_leased_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.estimate_geometry_http(
                image_sources=image_sources,
                outputs=outputs_mode,
                preset=preset,
                refine_steps=refine_steps,
                cancel_event=cancel_ev,
            ),
        )

    @app.post("/v1/vision/upscale")
    async def vision_upscale_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        mid, err = ctx.resolve_for_endpoint(body.get("model"), allowed_kinds={"kandinsky_imagesr"})
        if err is not None:
            return err
        assert mid is not None

        default_scale = float(body.get("scale", 2.0))
        default_creativity = float(body.get("creativity", 4.0))
        image_sources, items, err_resp = ctx.resolve_media_batch(
            body,
            list_key="images",
            path_keys=("image_path",),
            b64_keys=("image", "base64"),
            kind_noun="image",
        )
        if err_resp is not None:
            return err_resp
        assert image_sources is not None and items is not None
        scales = [float(item.get("scale", default_scale)) for item in items]
        creativities = [float(item.get("creativity", default_creativity)) for item in items]

        return await ctx.run_leased_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.upscale_images_http(
                image_sources=image_sources,
                scales=scales,
                creativities=creativities,
                scale=default_scale,
                creativity=default_creativity,
                cancel_event=cancel_ev,
            ),
        )

    @app.post("/v1/vision/segment")
    async def vision_segment_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        mid, err = ctx.resolve_for_endpoint(body.get("model"), allowed_kinds={"sam31"})
        if err is not None:
            return err
        assert mid is not None

        src, err_resp = ctx.resolve_media_source(
            body,
            "request",
            path_keys=("image_path",),
            b64_keys=("image", "base64"),
            kind_noun="image",
        )
        if err_resp is not None:
            return err_resp
        assert src is not None

        raw_queries = body.get("queries")
        if isinstance(raw_queries, list) and raw_queries:
            queries = [q for q in raw_queries if isinstance(q, dict)]
        else:
            queries = [
                {
                    "text": body.get("text") or "",
                    "bboxes": body.get("bboxes"),
                    "positive_coords": body.get("positive_coords"),
                    "negative_coords": body.get("negative_coords"),
                    "threshold": body.get("threshold", 0.5),
                    "refine_iterations": body.get("refine_iterations", 2),
                    "individual_masks": body.get("individual_masks", True),
                }
            ]

        return await ctx.run_leased_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.segment_http(
                image_source=src,
                queries=queries,
                cancel_event=cancel_ev,
            ),
        )

    @app.post("/v1/vision/svg")
    async def vision_svg_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        mid, err = ctx.resolve_for_endpoint(body.get("model"), allowed_kinds={"unlimited_svg"})
        if err is not None:
            return err
        assert mid is not None

        src, err_resp = ctx.resolve_media_source(
            body,
            "request",
            path_keys=("image_path",),
            b64_keys=("image", "base64"),
            kind_noun="image",
        )
        if err_resp is not None:
            return err_resp
        assert src is not None
        raw_bytes = src.read_bytes() if isinstance(src, Path) else src
        temperature = float(body.get("temperature", 0.0))
        seed = int(body.get("seed", -1))
        max_new_tokens = int(body.get("max_new_tokens", 30000))
        image_size = int(body.get("image_size", 2048))
        prompt = str(body.get("prompt") or "<image> SVG:")
        preview_raw = str(body.get("preview_path") or "").strip()
        preview_path: Path | None = None
        if preview_raw:
            cand_preview = Path(preview_raw)
            if cand_preview.suffix.lower() != ".svg":
                return JSONResponse(
                    status_code=400,
                    content={"error": {"message": "preview_path must have a .svg extension"}},
                )
            if not ctx.media_policy.is_allowed(cand_preview):
                return JSONResponse(
                    status_code=403,
                    content={"error": {"message": "preview_path is outside allowed_media_dir"}},
                )
            preview_path = cand_preview.resolve()

        def svg_stream(lease: RunnerLease) -> Response:
            return ctx.sse_from_sync_iter(
                lambda cancel_ev: lease.runner.vectorize_stream(  # type: ignore[attr-defined]
                    raw_bytes,
                    temperature=temperature,
                    seed=seed,
                    max_new_tokens=max_new_tokens,
                    image_size=image_size,
                    prompt=prompt,
                    preview_path=preview_path,
                    cancel_event=cancel_ev,
                ),
                on_finish=lease.release,
                serialize=json.dumps,
                emit_error_event=True,
            )

        return await ctx.run_leased_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.vectorize_http(
                image_bytes=raw_bytes,
                temperature=temperature,
                seed=seed,
                max_new_tokens=max_new_tokens,
                image_size=image_size,
                prompt=prompt,
                preview_path=preview_path,
                cancel_event=cancel_ev,
            ),
            stream=svg_stream if body.get("stream") else None,
        )

    @app.post("/v1/text/translate")
    async def translate_text_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        mid, err = ctx.resolve_for_endpoint(body.get("model"), allowed_kinds={"hymt2"})
        if err is not None:
            return err
        assert mid is not None
        return await ctx.run_leased_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.translate_lines_http(body, cancel_event=cancel_ev),
        )

    @app.post("/v1/chat/completions")
    async def chat_completions_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        mid, err = ctx.resolve_for_endpoint(
            body.get("model"),
            allowed_kinds={"fish_realtime", "zonos3", "hymt2"},
        )
        if err is not None:
            return err
        assert mid is not None

        def chat_stream(lease: RunnerLease) -> Response | None:
            if not hasattr(lease.runner, "chat_completions_stream_http"):
                return None
            return ctx.sse_from_sync_iter(
                lambda cancel: lease.runner.chat_completions_stream_http(body=body, cancel_event=cancel),
                on_finish=lease.release,
            )

        return await ctx.run_leased_call(
            request, mid,
            lambda runner, cancel: runner.chat_completions_http(body=body, cancel_event=cancel),
            stream=chat_stream if body.get("stream") else None,
        )

    async def _run_realtime_ws(ws: WebSocket, *, allowed_kinds: set[str]) -> None:
        model_param = ws.query_params.get("model", "")
        try:
            mid = ctx.resolve_model_id(model_param, allowed_kinds=allowed_kinds)
            lease = await ctx.acquire_lease(mid)
        except Exception as exc:
            print(f"[h3-serve] WebSocket reject {ws.url.path} (model={model_param!r}): {exc}", flush=True)
            try:
                await ws.accept()
                await ws.send_text(json.dumps({"type": "error", "code": "ws_init_failed", "message": str(exc)}))
                await ws.close(code=1011, reason=str(exc)[:120])
            except Exception:
                pass
            return
        try:
            await lease.runner.handle_realtime_websocket(ws)  # type: ignore[attr-defined]
        finally:
            lease.release()

    @app.websocket("/v1/realtime")
    async def realtime_websocket(ws: WebSocket) -> None:
        await _run_realtime_ws(ws, allowed_kinds={"haru", "amphion_live", "minicpm_o"})

    @app.websocket("/ws/minicpmo")
    async def minicpm_o_websocket(ws: WebSocket) -> None:
        await _run_realtime_ws(ws, allowed_kinds={"minicpm_o"})

    @app.websocket("/ws/amphionlive")
    async def amphionlive_websocket(ws: WebSocket) -> None:
        await _run_realtime_ws(ws, allowed_kinds={"amphion_live"})
