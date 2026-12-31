"""3D mesh generation, PBR texturing, and multi-view rendering routes (`h3_app.serve.routes.mesh3d`).

Exposes Kandinsky3D inside the unified `h3-serve` FastAPI gateway:
- `POST /v1/vision/mesh3d`         — Image -> 3D GLB mesh (`kandinsky3d_geo`, JSON + SSE `stream`)
- `POST /v1/vision/texture3d`      — Image + Mesh -> PBR textured GLB (`kandinsky3d_tex`, JSON + SSE `stream`)
- `POST /v1/vision/mesh3d/render`  — Deterministic multi-angle turnaround PNG / contact sheet from a mesh
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, Request
from fastapi.responses import JSONResponse, Response

from ..http_utils import GatewayContext
from ..memory import RunnerLease

_ALLOWED_MESH_EXTENSIONS = frozenset({".glb", ".gltf", ".obj", ".ply", ".stl"})


def _validate_optional_glb_output_path(ctx: GatewayContext, raw_path: Any) -> tuple[Path | None, Response | None]:
    raw = str(raw_path or "").strip()
    if not raw:
        return None, None
    cand = Path(raw)
    if cand.suffix.lower() != ".glb":
        return None, JSONResponse(
            status_code=400,
            content={"error": {"message": "output_path must have a .glb extension"}},
        )
    if not ctx.media_policy.is_allowed(cand):
        return None, JSONResponse(
            status_code=403,
            content={"error": {"message": "output_path is outside allowed_media_dir"}},
        )
    return cand.resolve(), None


def _resolve_optional_mask(ctx: GatewayContext, body: dict[str, Any]) -> tuple[Path | bytes | None, Response | None]:
    has_mask = any(str(body.get(k) or "").strip() for k in ("mask_path", "mask", "mask_base64"))
    if not has_mask:
        return None, None
    return ctx.resolve_media_source(
        body,
        "mask",
        path_keys=("mask_path",),
        b64_keys=("mask", "mask_base64"),
        kind_noun="mask image",
    )


def _resolve_mesh_source(ctx: GatewayContext, body: dict[str, Any]) -> tuple[Path | bytes | None, str, Response | None]:
    src, err = ctx.resolve_media_source(
        body,
        "mesh",
        path_keys=("mesh_path",),
        b64_keys=("mesh", "mesh_base64", "glb", "glb_base64"),
        kind_noun="3D mesh",
    )
    if err is not None:
        return None, "glb", err
    assert src is not None
    if isinstance(src, Path):
        ext = src.suffix.lower()
        if ext and ext not in _ALLOWED_MESH_EXTENSIONS:
            return None, "glb", JSONResponse(
                status_code=400,
                content={"error": {"message": f"Unsupported mesh file extension: {ext}"}},
            )
        file_type = ext.lstrip(".") or "glb"
    else:
        file_type = str(body.get("mesh_format") or "glb").strip().lower().lstrip(".") or "glb"
    return src, file_type, None


def _parse_optional_int(val: Any, name: str, *, min_value: int | None = None) -> tuple[int | None, Response | None]:
    if val is None or val == "":
        return None, None
    try:
        parsed = int(val)
    except (TypeError, ValueError):
        return None, JSONResponse(status_code=400, content={"error": {"message": f"{name} must be an integer"}})
    if min_value is not None and parsed < min_value:
        return None, JSONResponse(
            status_code=400,
            content={"error": {"message": f"{name} must be >= {min_value}"}},
        )
    return parsed, None


def _parse_optional_float(val: Any, name: str, *, min_value: float | None = None) -> tuple[float | None, Response | None]:
    if val is None or val == "":
        return None, None
    try:
        parsed = float(val)
    except (TypeError, ValueError):
        return None, JSONResponse(status_code=400, content={"error": {"message": f"{name} must be a number"}})
    if min_value is not None and parsed < min_value:
        return None, JSONResponse(
            status_code=400,
            content={"error": {"message": f"{name} must be >= {min_value}"}},
        )
    return parsed, None


def register_mesh3d_routes(app: FastAPI, ctx: GatewayContext) -> None:

    @app.post("/v1/vision/mesh3d")
    async def vision_mesh3d_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        mid, err = ctx.resolve_for_endpoint(body.get("model"), allowed_kinds={"kandinsky3d_geo"})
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

        mask_src, mask_err = _resolve_optional_mask(ctx, body)
        if mask_err is not None:
            return mask_err

        out_path, out_err = _validate_optional_glb_output_path(ctx, body.get("output_path"))
        if out_err is not None:
            return out_err

        seed, err_v = _parse_optional_int(body.get("seed", 42), "seed")
        if err_v is not None:
            return err_v
        anchor_seed, err_v = _parse_optional_int(body.get("anchor_voxel_seed", 42), "anchor_voxel_seed")
        if err_v is not None:
            return err_v
        coarse_steps, err_v = _parse_optional_int(body.get("coarse_steps"), "coarse_steps", min_value=1)
        if err_v is not None:
            return err_v
        detail_steps, err_v = _parse_optional_int(body.get("detail_steps"), "detail_steps", min_value=1)
        if err_v is not None:
            return err_v
        max_faces, err_v = _parse_optional_int(body.get("max_faces"), "max_faces", min_value=100)
        if err_v is not None:
            return err_v
        guidance_scale, err_v = _parse_optional_float(body.get("guidance_scale"), "guidance_scale", min_value=0.0)
        if err_v is not None:
            return err_v
        coarse_guidance_scale, err_v = _parse_optional_float(
            body.get("coarse_guidance_scale"), "coarse_guidance_scale", min_value=0.0
        )
        if err_v is not None:
            return err_v
        decode_budget, err_v = _parse_optional_float(
            body.get("decode_budget_seconds"), "decode_budget_seconds", min_value=1.0
        )
        if err_v is not None:
            return err_v
        preview_res, err_v = _parse_optional_int(
            body.get("preview_resolution", 512), "preview_resolution", min_value=64
        )
        if err_v is not None:
            return err_v

        call_kwargs: dict[str, Any] = {
            "image_source": src,
            "mask_source": mask_src,
            "invert_mask": bool(body.get("invert_mask", False)),
            "remove_background": bool(body.get("remove_background", False)),
            "seed": 42 if seed is None else seed,
            "anchor_voxel_seed": 42 if anchor_seed is None else anchor_seed,
            "coarse_steps": coarse_steps,
            "detail_steps": detail_steps,
            "guidance_scale": guidance_scale,
            "coarse_guidance_scale": coarse_guidance_scale,
            "max_faces": max_faces,
            "decode_budget_seconds": decode_budget,
            "output_path": out_path,
            "render_preview": bool(body.get("render_preview", False)),
            "preview_resolution": 512 if preview_res is None else preview_res,
            "return_coarse_mesh": bool(body.get("return_coarse_mesh", False)),
        }

        def mesh_stream(lease: RunnerLease) -> Response:
            return ctx.sse_from_sync_iter(
                lambda cancel_ev: lease.runner.generate_mesh_stream(  # type: ignore[attr-defined]
                    **call_kwargs, cancel_event=cancel_ev
                ),
                on_finish=lease.release,
                serialize=json.dumps,
                emit_error_event=True,
            )

        return await ctx.run_leased_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.generate_mesh_http(**call_kwargs, cancel_event=cancel_ev),
            stream=mesh_stream if body.get("stream") else None,
        )

    @app.post("/v1/vision/texture3d")
    async def vision_texture3d_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        mid, err = ctx.resolve_for_endpoint(body.get("model"), allowed_kinds={"kandinsky3d_tex"})
        if err is not None:
            return err
        assert mid is not None

        img_src, err_resp = ctx.resolve_media_source(
            body,
            "request",
            path_keys=("image_path",),
            b64_keys=("image", "base64"),
            kind_noun="image",
        )
        if err_resp is not None:
            return err_resp
        assert img_src is not None

        mesh_src, mesh_type, mesh_err = _resolve_mesh_source(ctx, body)
        if mesh_err is not None:
            return mesh_err
        assert mesh_src is not None

        mask_src, mask_err = _resolve_optional_mask(ctx, body)
        if mask_err is not None:
            return mask_err

        out_path, out_err = _validate_optional_glb_output_path(ctx, body.get("output_path"))
        if out_err is not None:
            return out_err

        seed, err_v = _parse_optional_int(body.get("seed", 42), "seed")
        if err_v is not None:
            return err_v
        steps, err_v = _parse_optional_int(body.get("num_inference_steps"), "num_inference_steps", min_value=1)
        if err_v is not None:
            return err_v
        guidance_scale, err_v = _parse_optional_float(body.get("guidance_scale"), "guidance_scale", min_value=0.0)
        if err_v is not None:
            return err_v
        mat_guidance, err_v = _parse_optional_float(
            body.get("material_guidance_scale"), "material_guidance_scale", min_value=0.0
        )
        if err_v is not None:
            return err_v
        render_timeout, err_v = _parse_optional_float(
            body.get("render_timeout_seconds", 600.0), "render_timeout_seconds", min_value=5.0
        )
        if err_v is not None:
            return err_v
        xatlas_timeout, err_v = _parse_optional_float(
            body.get("xatlas_timeout_seconds", 300.0), "xatlas_timeout_seconds", min_value=5.0
        )
        if err_v is not None:
            return err_v
        preview_res, err_v = _parse_optional_int(
            body.get("preview_resolution", 512), "preview_resolution", min_value=64
        )
        if err_v is not None:
            return err_v

        renderer_val = str(body.get("renderer") or "").strip().lower() or None
        if renderer_val is not None and renderer_val not in {"auto", "blender", "native"}:
            return JSONResponse(
                status_code=400,
                content={"error": {"message": "renderer must be one of: auto, blender, native"}},
            )

        call_kwargs: dict[str, Any] = {
            "image_source": img_src,
            "mesh_source": mesh_src,
            "mesh_file_type": mesh_type,
            "mask_source": mask_src,
            "invert_mask": bool(body.get("invert_mask", False)),
            "remove_background": bool(body.get("remove_background", False)),
            "seed": seed,
            "num_inference_steps": steps,
            "guidance_scale": guidance_scale,
            "material_guidance_scale": mat_guidance,
            "renderer": renderer_val,
            "render_timeout_seconds": 600.0 if render_timeout is None else render_timeout,
            "xatlas_timeout_seconds": 300.0 if xatlas_timeout is None else xatlas_timeout,
            "output_path": out_path,
            "return_textures": bool(body.get("return_textures", False)),
            "render_preview": bool(body.get("render_preview", False)),
            "preview_resolution": 512 if preview_res is None else preview_res,
        }

        def texture_stream(lease: RunnerLease) -> Response:
            return ctx.sse_from_sync_iter(
                lambda cancel_ev: lease.runner.texture_mesh_stream(  # type: ignore[attr-defined]
                    **call_kwargs, cancel_event=cancel_ev
                ),
                on_finish=lease.release,
                serialize=json.dumps,
                emit_error_event=True,
            )

        return await ctx.run_leased_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.texture_mesh_http(**call_kwargs, cancel_event=cancel_ev),
            stream=texture_stream if body.get("stream") else None,
        )

    @app.post("/v1/vision/mesh3d/render")
    async def vision_mesh3d_render_endpoint(body: dict[str, Any] = Body(...)) -> Response:
        from ..models.kandinsky3d import render_mesh_http

        mesh_src, mesh_type, mesh_err = _resolve_mesh_source(ctx, body)
        if mesh_err is not None:
            return mesh_err
        assert mesh_src is not None

        res, err_v = _parse_optional_int(body.get("resolution", 512), "resolution", min_value=64)
        if err_v is not None:
            return err_v

        raw_angles = body.get("angles")
        angles: list[tuple[str, float, float]] | None = None
        if isinstance(raw_angles, list) and raw_angles:
            angles = []
            for idx, entry in enumerate(raw_angles):
                if not isinstance(entry, dict):
                    return JSONResponse(
                        status_code=400,
                        content={"error": {"message": f"angles[{idx}] must be an object"}},
                    )
                try:
                    az = float(entry.get("azimuth_deg", 0.0))
                    el = float(entry.get("elevation_deg", 12.0))
                except (TypeError, ValueError):
                    return JSONResponse(
                        status_code=400,
                        content={"error": {"message": f"angles[{idx}] azimuth_deg/elevation_deg must be numeric"}},
                    )
                label = str(entry.get("label") or f"view_{idx}")
                angles.append((label, az, el))

        raw_bg = body.get("background")
        bg: tuple[int, int, int] = (244, 246, 249)
        if isinstance(raw_bg, (list, tuple)) and len(raw_bg) == 3:
            try:
                bg = (
                    max(0, min(255, int(raw_bg[0]))),
                    max(0, min(255, int(raw_bg[1]))),
                    max(0, min(255, int(raw_bg[2]))),
                )
            except (TypeError, ValueError):
                return JSONResponse(
                    status_code=400,
                    content={"error": {"message": "background must be a 3-element RGB integer list"}},
                )

        try:
            payload = await asyncio.to_thread(
                render_mesh_http,
                mesh_source=mesh_src,
                mesh_file_type=mesh_type,
                angles=angles,
                resolution=512 if res is None else min(2048, res),
                background=bg,
                include_contact_sheet=bool(body.get("include_contact_sheet", True)),
            )
            return JSONResponse(payload)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": {"message": str(exc)}})
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": {"message": str(exc)}})


__all__ = ["register_mesh3d_routes"]
