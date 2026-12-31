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
from typing import Any, Callable

from fastapi import Body, FastAPI, Request
from fastapi.responses import JSONResponse, Response

from ..http_utils import GatewayContext
from ..memory import RunnerLease

_ALLOWED_MESH_EXTENSIONS = frozenset({".glb", ".gltf", ".obj", ".ply", ".stl"})


def _err(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message}})


def _validate_optional_glb_output_path(ctx: GatewayContext, raw_path: Any) -> tuple[Path | None, Response | None]:
    raw = str(raw_path or "").strip()
    if not raw:
        return None, None
    cand = Path(raw)
    if cand.suffix.lower() != ".glb":
        return None, _err(400, "output_path must have a .glb extension")
    if not ctx.media_policy.is_allowed(cand):
        return None, _err(403, "output_path is outside allowed_media_dir")
    return cand.resolve(), None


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
            return None, "glb", _err(400, f"Unsupported mesh file extension: {ext}")
        return src, ext.lstrip(".") or "glb", None
    return src, str(body.get("mesh_format") or "glb").strip().lower().lstrip(".") or "glb", None


def _resolve_common_3d_inputs(
    ctx: GatewayContext, body: dict[str, Any],
) -> tuple[dict[str, Any] | None, Response | None]:
    img_src, err = ctx.resolve_media_source(
        body, "request", path_keys=("image_path",), b64_keys=("image", "base64"), kind_noun="image"
    )
    if err is not None:
        return None, err
    mask_src: Path | bytes | None = None
    if any(str(body.get(k) or "").strip() for k in ("mask_path", "mask", "mask_base64")):
        mask_src, err = ctx.resolve_media_source(
            body, "mask", path_keys=("mask_path",), b64_keys=("mask", "mask_base64"), kind_noun="mask image"
        )
        if err is not None:
            return None, err
    out_path, err = _validate_optional_glb_output_path(ctx, body.get("output_path"))
    if err is not None:
        return None, err
    return {
        "image_source": img_src,
        "mask_source": mask_src,
        "invert_mask": bool(body.get("invert_mask", False)),
        "remove_background": bool(body.get("remove_background", False)),
        "output_path": out_path,
        "render_preview": bool(body.get("render_preview", False)),
    }, None


def _parse_numeric_fields(
    body: dict[str, Any],
    specs: tuple[tuple[str, str, Callable[[Any], Any], str, Any, Any], ...],
) -> tuple[dict[str, Any], Response | None]:
    """Parse `(body_key, kwarg_key, cast, type_label, default, min_value)` field specs."""
    parsed: dict[str, Any] = {}
    for body_key, kw_key, cast, type_label, default, min_val in specs:
        raw = body.get(body_key, default)
        if raw is None or raw == "":
            parsed[kw_key] = default
            continue
        try:
            val = cast(raw)
        except (TypeError, ValueError):
            return {}, _err(400, f"{body_key} must be {type_label}")
        if min_val is not None and val < min_val:
            return {}, _err(400, f"{body_key} must be >= {min_val}")
        parsed[kw_key] = val
    return parsed, None


_MIN_FACES = 100
_MESH3D_NUM_SPECS = (
    ("seed", "seed", int, "an integer", 42, None),
    ("anchor_voxel_seed", "anchor_voxel_seed", int, "an integer", 42, None),
    ("coarse_steps", "coarse_steps", int, "an integer", None, 1),
    ("detail_steps", "detail_steps", int, "an integer", None, 1),
    ("max_faces", "max_faces", int, "an integer", None, _MIN_FACES),
    ("guidance_scale", "guidance_scale", float, "a number", None, 0.0),
    ("coarse_guidance_scale", "coarse_guidance_scale", float, "a number", None, 0.0),
    ("decode_budget_seconds", "decode_budget_seconds", float, "a number", None, 1.0),
    ("preview_resolution", "preview_resolution", int, "an integer", 512, 64),
)

_TEXTURE3D_NUM_SPECS = (
    ("seed", "seed", int, "an integer", 42, None),
    ("num_inference_steps", "num_inference_steps", int, "an integer", None, 1),
    ("guidance_scale", "guidance_scale", float, "a number", None, 0.0),
    ("material_guidance_scale", "material_guidance_scale", float, "a number", None, 0.0),
    ("max_uv_faces", "max_uv_faces", int, "an integer", 50_000, _MIN_FACES),
    ("render_timeout_seconds", "render_timeout_seconds", float, "a number", 600.0, 5.0),
    ("xatlas_timeout_seconds", "xatlas_timeout_seconds", float, "a number", None, 5.0),
    ("preview_resolution", "preview_resolution", int, "an integer", 512, 64),
)


def register_mesh3d_routes(app: FastAPI, ctx: GatewayContext) -> None:
    def _stream_runner(lease: RunnerLease, method_name: str, call_kwargs: dict[str, Any]) -> Response:
        return ctx.sse_from_sync_iter(
            lambda cancel_ev: getattr(lease.runner, method_name)(**call_kwargs, cancel_event=cancel_ev),
            on_finish=lease.release,
            serialize=json.dumps,
            emit_error_event=True,
        )

    @app.post("/v1/vision/mesh3d")
    async def vision_mesh3d_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        mid, err = ctx.resolve_for_endpoint(body.get("model"), allowed_kinds={"kandinsky3d_geo"})
        if err is not None:
            return err
        assert mid is not None
        common, err = _resolve_common_3d_inputs(ctx, body)
        if err is not None:
            return err
        nums, err = _parse_numeric_fields(body, _MESH3D_NUM_SPECS)
        if err is not None:
            return err
        call_kwargs = {
            **(common or {}),
            **nums,
            "return_coarse_mesh": bool(body.get("return_coarse_mesh", False)),
        }
        return await ctx.run_leased_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.generate_mesh_http(**call_kwargs, cancel_event=cancel_ev),
            stream=(lambda lease: _stream_runner(lease, "generate_mesh_stream", call_kwargs)) if body.get("stream") else None,
        )

    @app.post("/v1/vision/texture3d")
    async def vision_texture3d_endpoint(request: Request, body: dict[str, Any] = Body(...)) -> Response:
        mid, err = ctx.resolve_for_endpoint(body.get("model"), allowed_kinds={"kandinsky3d_tex"})
        if err is not None:
            return err
        assert mid is not None
        common, err = _resolve_common_3d_inputs(ctx, body)
        if err is not None:
            return err
        mesh_src, mesh_type, err = _resolve_mesh_source(ctx, body)
        if err is not None:
            return err
        nums, err = _parse_numeric_fields(body, _TEXTURE3D_NUM_SPECS)
        if err is not None:
            return err
        renderer_val = str(body.get("renderer") or "").strip().lower() or None
        if renderer_val is not None and renderer_val not in {"auto", "blender", "native", "official", "fast"}:
            return _err(400, "renderer must be one of: auto, blender, native, official, fast")
        call_kwargs = {
            **(common or {}),
            "mesh_source": mesh_src,
            "mesh_file_type": mesh_type,
            **nums,
            "renderer": renderer_val,
            "return_textures": bool(body.get("return_textures", False)),
        }
        return await ctx.run_leased_call(
            request,
            mid,
            lambda runner, cancel_ev: runner.texture_mesh_http(**call_kwargs, cancel_event=cancel_ev),
            stream=(lambda lease: _stream_runner(lease, "texture_mesh_stream", call_kwargs)) if body.get("stream") else None,
        )

    @app.post("/v1/vision/mesh3d/render")
    async def vision_mesh3d_render_endpoint(body: dict[str, Any] = Body(...)) -> Response:
        from ..models.kandinsky3d import render_mesh_http

        mesh_src, mesh_type, err = _resolve_mesh_source(ctx, body)
        if err is not None:
            return err
        nums, err = _parse_numeric_fields(body, (("resolution", "resolution", int, "an integer", 512, 64),))
        if err is not None:
            return err

        angles: list[tuple[str, float, float]] | None = None
        raw_angles = body.get("angles")
        if isinstance(raw_angles, list) and raw_angles:
            angles = []
            for idx, entry in enumerate(raw_angles):
                if not isinstance(entry, dict):
                    return _err(400, f"angles[{idx}] must be an object")
                try:
                    angles.append((
                        str(entry.get("label") or f"view_{idx}"),
                        float(entry.get("azimuth_deg", 0.0)),
                        float(entry.get("elevation_deg", 12.0)),
                    ))
                except (TypeError, ValueError):
                    return _err(400, f"angles[{idx}] azimuth_deg/elevation_deg must be numeric")

        bg: tuple[int, int, int] = (244, 246, 249)
        raw_bg = body.get("background")
        if isinstance(raw_bg, (list, tuple)) and len(raw_bg) == 3:
            try:
                bg = tuple(max(0, min(255, int(c))) for c in raw_bg)  # type: ignore[assignment]
            except (TypeError, ValueError):
                return _err(400, "background must be a 3-element RGB integer list")

        try:
            payload = await asyncio.to_thread(
                render_mesh_http,
                mesh_source=mesh_src,
                mesh_file_type=mesh_type,
                angles=angles,
                resolution=min(2048, int(nums["resolution"])),
                background=bg,
                include_contact_sheet=bool(body.get("include_contact_sheet", True)),
            )
            return JSONResponse(payload)
        except ValueError as exc:
            return _err(400, str(exc))
        except Exception as exc:
            return _err(500, str(exc))


__all__ = ["register_mesh3d_routes"]
