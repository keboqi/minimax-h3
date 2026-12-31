"""Unified `h3-serve` runners for Kandinsky3D Geometry and PBR Texture (`h3_app.serve.models.kandinsky3d`).

Co-hosts `ai-forever/Kandinsky3D-geo` (two-stage DINOv3 + HybridFlow DiT + sparse 2048^3 VAE
with CUDA mesh repair/decimation) and `ai-forever/Kandinsky3D-tex` (six-view CogView4 PBR
albedo + metallic-roughness diffusion and DEF UV baking) inside the shared `h3-serve` CUDA
context alongside SAM 3.1, Depth Pro 2, MoGe-3, Kandinsky ImageSR, Unlimited-SVG, and audio
models:

- Staged pinned-CPU offload (`placement="staged"`) or full GPU residency (`placement="resident"`)
  for Geometry, and `model` / `sequential` / `none` offload for Texture, plus `<0.5s` pinned-RAM
  `/sleep` and `/wake_up` coordinated by `ModelSupervisor`.
- Built-in zero-Blender native orthographic six-view rasterizer (`render_six_view_native`) matching
  `blender_six_view.py` + `texture_projection.py` geometry/camera conventions (`renderer="auto"`
  prefers Blender when installed and falls back cleanly to the native rasterizer).
- Optional external foreground alpha mask compositing (`mask_source`) for seamless zero-RMBG
  interoperability with co-hosted SAM 3.1 masks and Ming-Image Design-Layer RGBA cutouts.
- Built-in deterministic multi-view turnaround & hero preview renderer (`render_mesh_views`)
  producing shaded PNGs and contact sheets from any textured or untextured mesh.
- Step-level cancellation via `cancel_event` and SSE progress streaming.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import FunctionType
import gc
import io
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Iterator, Sequence

import numpy as np
from PIL import Image, ImageOps
import torch

from h3_app.serve.models._common import (
    cuda_sync,
    cuda_sync_and_empty_cache,
    offload_module_to_pinned_cpu,
    restore_module_to_device,
)

DEFAULT_KANDINSKY3D_GEO_MODEL_ID = "ai-forever/Kandinsky3D-geo"
DEFAULT_KANDINSKY3D_TEX_MODEL_ID = "ai-forever/Kandinsky3D-tex"
DEFAULT_KANDINSKY3D_DINO_MODEL_ID = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
DEFAULT_KANDINSKY3D_RMBG_MODEL_ID = "briaai/RMBG-2.0"

_SIX_VIEW_ELEVATIONS: tuple[float, ...] = (
    0.0,
    0.0,
    0.0,
    0.0,
    math.pi / 2.0,
    3.0 * math.pi / 2.0,
)
_SIX_VIEW_AZIMUTHS: tuple[float, ...] = (
    0.0,
    math.pi / 2.0,
    math.pi,
    3.0 * math.pi / 2.0,
    0.0,
    0.0,
)
_SIX_VIEW_CAMERA_RADIUS = 1.5
_DEFAULT_TURNAROUND_ANGLES: tuple[tuple[str, float, float], ...] = (
    ("front", 270.0, 12.0),
    ("front_right", 315.0, 12.0),
    ("right", 0.0, 12.0),
    ("back", 90.0, 12.0),
    ("left", 180.0, 12.0),
    ("front_left", 225.0, 12.0),
)


class _RequestCancelledError(RuntimeError):
    """Raised inside pipeline step callbacks when a client cancels an in-flight 3D job."""


# ---------------------------------------------------------------------------
# FlexGEMM Triton 3.6+ Compatibility Patch (shared with MoGe-3 / cu130)
# ---------------------------------------------------------------------------


def patch_flex_gemm_triton_kernels() -> bool:
    """Patch FlexGEMM Triton kernels for Triton 3.6+ strict pointer constness and int32 sentinels."""
    import importlib
    import importlib.util
    import sys

    spec = importlib.util.find_spec("flex_gemm")
    locations = list(getattr(spec, "submodule_search_locations", None) or ()) if spec else []
    if not locations:
        return False
    pkg_root = Path(locations[0])
    changed = False

    def _atomic_write(target: Path, content: str, mod_name: str) -> None:
        tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}")
        try:
            tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        mod = sys.modules.get(mod_name)
        if mod is not None:
            try:
                importlib.reload(mod)
            except Exception:
                pass

    hashmap_target = pkg_root / "kernels" / "triton" / "hashmap.py"
    if hashmap_target.is_file():
        try:
            source = hashmap_target.read_text(encoding="utf-8")
        except OSError:
            source = ""
        old_cast = "    keys_ptr_32 = tl.cast(keys_ptr, tl.pointer_type(tl.int32))"
        tl_import = "import triton.language as tl"
        if old_cast in source and "_H3_PTR_HAS_CONST" not in source and tl_import in source:
            patched = source.replace(
                tl_import,
                (
                    f"{tl_import}\n"
                    '_H3_PTR_HAS_CONST = "const" in __import__("inspect").signature(tl.pointer_type.__init__).parameters'
                ),
                1,
            ).replace(
                old_cast,
                (
                    "    if keys_ptr.dtype.element_ty == tl.int32:\n"
                    "        keys_ptr_32 = keys_ptr\n"
                    "    elif _H3_PTR_HAS_CONST:\n"
                    "        keys_ptr_32 = tl.cast(keys_ptr, tl.pointer_type(tl.int32, keys_ptr.dtype.address_space, keys_ptr.dtype.const))\n"
                    "    else:\n"
                    "        keys_ptr_32 = tl.cast(keys_ptr, tl.pointer_type(tl.int32))"
                ),
            )
            _atomic_write(hashmap_target, patched, "flex_gemm.kernels.triton.hashmap")
            changed = True

    sentinel_files = (
        (("kernels", "triton", "sample", "index_weighted_sum.py"), "flex_gemm.kernels.triton.sample.index_weighted_sum"),
        (("kernels", "triton", "spconv", "sparse_conv_implicit_gemm.py"), "flex_gemm.kernels.triton.spconv.sparse_conv_implicit_gemm"),
        (("kernels", "triton", "spconv", "sparse_conv_implicit_gemm_splitk.py"), "flex_gemm.kernels.triton.spconv.sparse_conv_implicit_gemm_splitk"),
        (("kernels", "triton", "spconv", "sparse_conv_masked_implicit_gemm.py"), "flex_gemm.kernels.triton.spconv.sparse_conv_masked_implicit_gemm"),
        (("kernels", "triton", "spconv", "sparse_conv_masked_implicit_gemm_splitk.py"), "flex_gemm.kernels.triton.spconv.sparse_conv_masked_implicit_gemm_splitk"),
    )
    for rel_parts, mod_name in sentinel_files:
        target = pkg_root.joinpath(*rel_parts)
        if not target.is_file():
            continue
        try:
            source = target.read_text(encoding="utf-8")
        except OSError:
            continue
        patched = source.replace("!= 0xffffffff", "!= -1").replace("other=0xffffffff", "other=-1")
        if patched != source:
            _atomic_write(target, patched, mod_name)
            changed = True

    return changed


# ---------------------------------------------------------------------------
# Image, Mask & Mesh I/O Helpers
# ---------------------------------------------------------------------------


def _load_pil_image(source: Path | bytes) -> Image.Image:
    if isinstance(source, Path):
        with Image.open(source) as im:
            return ImageOps.exif_transpose(im).copy()
    with Image.open(io.BytesIO(source)) as im:
        return ImageOps.exif_transpose(im).copy()


def _has_meaningful_alpha(image: Image.Image) -> bool:
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return False
    alpha = np.asarray(image.convert("RGBA").getchannel("A"), dtype=np.uint8)
    return bool(alpha.size > 0 and alpha.min() < 250 and alpha.max() > 5)


def prepare_conditioning_rgba(
    image_source: Path | bytes,
    *,
    mask_source: Path | bytes | None = None,
    invert_mask: bool = False,
) -> tuple[Image.Image, bool]:
    """Load an input image and optionally apply an external alpha mask (e.g., SAM 3.1 or Ming-Image layer).

    Returns ``(pil_image, has_alpha_mask)``. When ``mask_source`` is supplied, the image is
    returned in ``RGBA`` mode with the mask applied as its alpha channel.
    """
    img = _load_pil_image(image_source)
    if mask_source is not None:
        mask_im = _load_pil_image(mask_source)
        if mask_im.mode in ("RGBA", "LA") and _has_meaningful_alpha(mask_im):
            alpha_im = mask_im.convert("RGBA").getchannel("A")
        else:
            alpha_im = mask_im.convert("L")
        if alpha_im.size != img.size:
            alpha_im = alpha_im.resize(img.size, Image.Resampling.BILINEAR)
        if invert_mask:
            alpha_arr = 255 - np.asarray(alpha_im, dtype=np.uint8)
            alpha_im = Image.fromarray(alpha_arr, mode="L")
        rgba = img.convert("RGBA")
        rgba.putalpha(alpha_im)
        return rgba, True

    if _has_meaningful_alpha(img):
        return img.convert("RGBA"), True
    return img.convert("RGB"), False


def _image_to_png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _export_mesh_glb_bytes(mesh: Any) -> bytes:
    data = mesh.export(file_type="glb")
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    if isinstance(data, str):
        return data.encode("utf-8")
    raise TypeError(f"Unexpected GLB export payload type: {type(data).__name__}")


def _load_trimesh_from_source(mesh_source: Path | bytes, *, file_type: str = "glb") -> Any:
    import trimesh

    if isinstance(mesh_source, Path):
        loaded = trimesh.load(str(mesh_source), force="scene", process=False)
    else:
        loaded = trimesh.load(io.BytesIO(mesh_source), file_type=file_type, force="scene", process=False)
    if isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    elif isinstance(loaded, trimesh.Scene):
        # Scene.to_geometry copies meshes without their imported vertex normals.
        # Our single-mesh GLBs already use world coordinates and need no flattening.
        nodes = loaded.graph.nodes_geometry
        if len(nodes) == 1:
            transform, name = loaded.graph[next(iter(nodes))]
            mesh = loaded.geometry[name] if np.array_equal(transform, np.eye(4)) else loaded.to_geometry()
        else:
            mesh = loaded.to_geometry()
        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError("No triangle mesh geometry found in input mesh")
    else:
        raise TypeError(f"Unsupported mesh object: {type(loaded).__name__}")
    if not len(mesh.vertices) or not len(mesh.faces):
        raise ValueError("Input mesh has no vertices or faces")
    return mesh


def _write_bytes_atomic(output_path: Path, data: bytes) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(f"{output_path.stem}.tmp.{os.getpid()}{output_path.suffix}")
    try:
        tmp.write_bytes(data)
        tmp.replace(output_path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _mesh_metadata(mesh: Any) -> dict[str, Any]:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts):
        vmin = verts.min(axis=0).tolist()
        vmax = verts.max(axis=0).tolist()
    else:
        vmin = [0.0, 0.0, 0.0]
        vmax = [0.0, 0.0, 0.0]
    watertight = False
    try:
        watertight = bool(mesh.is_watertight)
    except Exception:
        pass
    return {
        "vertices": int(len(verts)),
        "faces": int(len(faces)),
        "watertight": watertight,
        "bounds": {"min": [round(float(x), 5) for x in vmin], "max": [round(float(x), 5) for x in vmax]},
    }


# ---------------------------------------------------------------------------
# Zero-Blender Native Six-View Orthographic Rasterizer & Multi-View Renderer
# ---------------------------------------------------------------------------


def _blender_normalized_vertices_and_normals(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_normals: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match Blender's glTF Z-up axis mapping and unit-extent centering from `blender_six_view.py`.

    Returns ``(verts_world [V, 3], vert_normals [V, 3], face_normals [F, 3])`` in float32.
    """
    v = np.asarray(vertices, dtype=np.float64)[:, (0, 2, 1)].copy()
    v[:, 1] *= -1.0
    f = np.asarray(faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        raise ValueError("Cannot normalize an empty triangle mesh")
    lo = v.min(axis=0)
    hi = v.max(axis=0)
    longest = float((hi - lo).max())
    if longest <= 1e-12:
        raise ValueError("Input mesh has zero spatial extent")
    v = v * (1.0 / longest)
    v = v - (v.min(axis=0) + v.max(axis=0)) * 0.5

    tri = v[f]
    raw_fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn_len = np.linalg.norm(raw_fn, axis=1, keepdims=True)
    face_normals = np.divide(raw_fn, np.maximum(fn_len, 1e-12))

    if vertex_normals is not None and len(vertex_normals) == len(v):
        vn = np.asarray(vertex_normals, dtype=np.float64)[:, (0, 2, 1)].copy()
        vn[:, 1] *= -1.0
        vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
        vn = np.divide(vn, np.maximum(vn_len, 1e-12))
    else:
        vn = np.zeros_like(v)
        for corner in range(3):
            np.add.at(vn, f[:, corner], raw_fn)
        vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
        vn = np.divide(vn, np.maximum(vn_len, 1e-12))

    return v.astype(np.float32), vn.astype(np.float32), face_normals.astype(np.float32)


def _ortho_world_to_camera(elevation_rad: float, azimuth_rad: float, radius: float = _SIX_VIEW_CAMERA_RADIUS) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(world_to_camera [3, 4], cam_pos [3])`` matching Blender's ``(-loc).to_track_quat('-Z', 'Y')``."""
    cam_pos = np.array(
        [
            radius * math.cos(azimuth_rad) * math.cos(elevation_rad),
            radius * math.sin(azimuth_rad) * math.cos(elevation_rad),
            radius * math.sin(elevation_rad),
        ],
        dtype=np.float64,
    )
    z_axis = cam_pos / max(float(np.linalg.norm(cam_pos)), 1e-12)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z_axis, world_up))) > 0.9999:
        # Exact top / bottom pole cameras matching Blender's `(-loc).to_track_quat('-Z', 'Y')`
        if z_axis[2] > 0.0:
            x_axis = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
            y_axis = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        else:
            x_axis = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
            y_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        x_axis = np.cross(world_up, z_axis)
        x_axis /= max(float(np.linalg.norm(x_axis)), 1e-12)
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= max(float(np.linalg.norm(y_axis)), 1e-12)

    rot = np.stack((x_axis, y_axis, z_axis), axis=0)  # rows = camera basis in world space
    trans = -(rot @ cam_pos)
    mat = np.concatenate((rot, trans[:, None]), axis=1).astype(np.float32)
    return mat, cam_pos.astype(np.float32)


def _rasterize_ortho_zbuffer(
    verts_world: np.ndarray,
    faces: np.ndarray,
    world_to_camera: np.ndarray,
    resolution: int,
    *,
    ortho_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized orthographic z-buffer triangle rasterizer.

    Matches `texture_projection.inverse_projection`'s exact pixel-center convention:
    ``grid_x = 2 * cam_x / ortho_scale``, ``grid_y = -2 * cam_y / ortho_scale``, with
    pixel ``(col, row)`` centered at ``((col + 0.5) / res - 0.5) * ortho_scale``.

    Returns ``(face_id [H, W] int32 (-1 bg), bary [H, W, 3] float32, depth [H, W] float32 (inf bg))``.
    """
    res = int(resolution)
    rot = world_to_camera[:, :3].astype(np.float64)
    trans = world_to_camera[:, 3].astype(np.float64)
    cam = verts_world.astype(np.float64) @ rot.T + trans[None, :]  # [V, 3]

    # Map camera XY in [-ortho_scale/2, +ortho_scale/2] to pixel centers [0, res)
    inv_scale = float(res) / float(ortho_scale)
    px = (cam[:, 0] + 0.5 * ortho_scale) * inv_scale - 0.5
    py = (0.5 * ortho_scale - cam[:, 1]) * inv_scale - 0.5
    pz = -cam[:, 2]  # positive distance in front of camera

    f = np.asarray(faces, dtype=np.int64)
    x0, x1, x2 = px[f[:, 0]], px[f[:, 1]], px[f[:, 2]]
    y0, y1, y2 = py[f[:, 0]], py[f[:, 1]], py[f[:, 2]]
    z0, z1, z2 = pz[f[:, 0]], pz[f[:, 1]], pz[f[:, 2]]

    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    xmin = np.maximum(0, np.ceil(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32))
    xmax = np.minimum(res - 1, np.floor(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32))
    ymin = np.maximum(0, np.ceil(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32))
    ymax = np.minimum(res - 1, np.floor(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32))

    # Keep non-degenerate triangles overlapping the viewport
    valid_tri = (np.abs(denom) > 1e-10) & (xmin <= xmax) & (ymin <= ymax)
    tri_ids = np.flatnonzero(valid_tri)

    zbuf = np.full((res, res), np.inf, dtype=np.float64)
    face_id = np.full((res, res), -1, dtype=np.int32)
    bary = np.zeros((res, res, 3), dtype=np.float32)

    if len(tri_ids) == 0:
        return face_id, bary, zbuf.astype(np.float32)

    bw = xmax[tri_ids] - xmin[tri_ids] + 1
    bh = ymax[tri_ids] - ymin[tri_ids] + 1
    areas = bw.astype(np.int64) * bh.astype(np.int64)

    # Keep the original small-fragment sort and chunk boundaries for shared-edge ties.
    # Medium triangles used to run individually in face order (first fragment wins).
    large_ids = tri_ids[areas > 8192]
    for mask, budget, sort_depth in (
        (areas <= 64, 500_000, True),
        ((areas > 64) & (areas <= 8192), 65_536, False),
    ):
        small_ids = tri_ids[mask]
        s_areas = areas[mask]
        s_bw = bw[mask]
        s_xmin = xmin[small_ids]
        s_ymin = ymin[small_ids]
        cum = np.cumsum(s_areas)
        start = 0
        n_small = len(small_ids)
        zbuf_flat = zbuf.ravel()
        fid_flat = face_id.ravel()
        bary_flat = bary.reshape(-1, 3)

        while start < n_small:
            base = int(cum[start - 1]) if start > 0 else 0
            end = int(np.searchsorted(cum, base + budget, side="right"))
            if end <= start:
                end = start + 1
            end = min(end, n_small)

            sl = slice(start, end)
            chunk_tids = small_ids[sl]
            chunk_areas = s_areas[sl]
            total_cands = int(chunk_areas.sum())
            if total_cands > 0:
                # Expand each triangle's bounding box into flat (tri_local, px, py)
                offsets = np.cumsum(chunk_areas) - chunk_areas
                local_idx = np.arange(total_cands, dtype=np.int32) - np.repeat(offsets.astype(np.int32), chunk_areas)
                w_rep = np.repeat(s_bw[sl], chunk_areas)
                cx = np.repeat(s_xmin[sl], chunk_areas) + (local_idx % w_rep)
                cy = np.repeat(s_ymin[sl], chunk_areas) + (local_idx // w_rep)

                t_idx = np.repeat(chunk_tids, chunk_areas)
                d_val = denom[t_idx]
                w0 = ((y1[t_idx] - y2[t_idx]) * (cx - x2[t_idx]) + (x2[t_idx] - x1[t_idx]) * (cy - y2[t_idx])) / d_val
                w1 = ((y2[t_idx] - y0[t_idx]) * (cx - x2[t_idx]) + (x0[t_idx] - x2[t_idx]) * (cy - y2[t_idx])) / d_val
                w2 = 1.0 - w0 - w1
                inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
                if np.any(inside):
                    ix = cx[inside]
                    iy = cy[inside]
                    iw0 = w0[inside]
                    iw1 = w1[inside]
                    iw2 = w2[inside]
                    it = t_idx[inside]
                    iz = iw0 * z0[it] + iw1 * z1[it] + iw2 * z2[it]
                    pix = iy * res + ix
                    if sort_depth:
                        order = np.argsort(-iz)
                        visible = order[iz[order] < zbuf_flat[pix[order]]]
                        zbuf_flat[pix[visible]] = iz[visible]
                    else:
                        closer = iz < zbuf_flat[pix]
                        np.minimum.at(zbuf_flat, pix, iz)
                        visible = np.flatnonzero(closer & (iz == zbuf_flat[pix]))[::-1]
                    pix_c = pix[visible]
                    fid_flat[pix_c] = it[visible]
                    bary_flat[pix_c, 0] = iw0[visible]
                    bary_flat[pix_c, 1] = iw1[visible]
                    bary_flat[pix_c, 2] = iw2[visible]
            start = end

    # Large triangles (typically very few)
    for t_idx in large_ids:
        x_lo, x_hi = int(xmin[t_idx]), int(xmax[t_idx])
        y_lo, y_hi = int(ymin[t_idx]), int(ymax[t_idx])
        yy, xx = np.mgrid[y_lo : y_hi + 1, x_lo : x_hi + 1]
        d_val = denom[t_idx]
        w0 = ((y1[t_idx] - y2[t_idx]) * (xx - x2[t_idx]) + (x2[t_idx] - x1[t_idx]) * (yy - y2[t_idx])) / d_val
        w1 = ((y2[t_idx] - y0[t_idx]) * (xx - x2[t_idx]) + (x0[t_idx] - x2[t_idx]) * (yy - y2[t_idx])) / d_val
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not np.any(inside):
            continue
        iz = w0 * z0[t_idx] + w1 * z1[t_idx] + w2 * z2[t_idx]
        sub_z = zbuf[y_lo : y_hi + 1, x_lo : x_hi + 1]
        hit = inside & (iz < sub_z)
        if np.any(hit):
            sub_z[hit] = iz[hit]
            face_id[y_lo : y_hi + 1, x_lo : x_hi + 1][hit] = int(t_idx)
            bary[y_lo : y_hi + 1, x_lo : x_hi + 1, 0][hit] = w0[hit]
            bary[y_lo : y_hi + 1, x_lo : x_hi + 1, 1][hit] = w1[hit]
            bary[y_lo : y_hi + 1, x_lo : x_hi + 1, 2][hit] = w2[hit]

    return face_id, bary, zbuf.astype(np.float32)


def render_six_view_native(
    mesh: Any,
    *,
    resolution: int = 512,
) -> tuple[list[dict[str, np.ndarray]], list[np.ndarray], list[np.ndarray]]:
    """Zero-Blender native six-view orthographic conditioning renderer for `Kandinsky3DTexturePipeline`.

    Produces ``(rendered, normal_maps, position_maps)`` in the exact view order, coordinate frame,
    and buffer layout expected by `Kandinsky3DTexturePipeline.generate_texture_maps` and
    `kandinsky3d.texture_projection.run_def`.
    """
    verts_in = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    verts_world, _, face_normals = _blender_normalized_vertices_and_normals(verts_in, faces)

    res = int(resolution)
    rendered: list[dict[str, np.ndarray]] = []
    normal_maps: list[np.ndarray] = []
    position_maps: list[np.ndarray] = []

    # The face-normal AOV is view-independent. Preserve Blender's fp16 rounding.
    fn = np.clip(face_normals * 0.5 + 0.5, 0.0, 1.0).astype(np.float16)
    fn_norm = np.sqrt(np.sum(fn ** 2, axis=-1, keepdims=True)) + np.float16(1e-6)
    normal_lut = (fn / fn_norm).astype(np.float32)

    def render_view(elev: float, azim: float):
        w2c, cam_pos = _ortho_world_to_camera(elev, azim, _SIX_VIEW_CAMERA_RADIUS)
        fid, bary, raw_depth = _rasterize_ortho_zbuffer(verts_world, faces, w2c, res, ortho_scale=1.0)
        hit = fid >= 0

        position = np.zeros((res, res, 3), dtype=np.float32)
        normal = np.zeros((res, res, 3), dtype=np.float32)
        cosine = np.zeros((res, res), dtype=np.float32)

        if np.any(hit):
            hy, hx = np.nonzero(hit)
            hf = fid[hy, hx]
            hb = bary[hy, hx]
            fv = faces[hf]

            pos_h = (verts_world[fv[:, 0]] * hb[:, 0:1]
                     + verts_world[fv[:, 1]] * hb[:, 1:2]
                     + verts_world[fv[:, 2]] * hb[:, 2:3])
            position[hy, hx] = pos_h.astype(np.float16).astype(np.float32)

            # Face-normal AOV mapped [-1, 1] -> [0, 1] and fp16-normalized as in `blender.py`
            normal[hy, hx] = normal_lut[hf]

            # Face normal dot camera direction, mapped [-1, 1] -> [0, 1] (matches Blender glTF import)
            view_dir = cam_pos[None, :] - pos_h
            dot_val = np.sum(face_normals[hf] * view_dir, axis=-1)
            cosine[hy, hx] = np.clip(dot_val * 0.5 + 0.5, 0.0, 1.0).astype(np.float32)

        # Depth normalization matching `blender.py`: background -> 0.0, nearest -> 1.0
        cam_radius = float(np.linalg.norm(w2c[:, 3]))
        d_min = cam_radius - math.sqrt(3.0)
        d_max = cam_radius + math.sqrt(3.0)
        depth_raw = np.where(hit, raw_depth, d_max)
        depth_clamped = np.clip(depth_raw, d_min, d_max).astype(np.float32)
        d_span = float(depth_clamped.max() - depth_clamped.min())
        if d_span <= 1e-8:
            depth_norm = np.zeros((res, res), dtype=np.float32)
        else:
            depth_norm = (1.0 - (depth_clamped - depth_clamped.min()) / d_span).astype(np.float32)
            depth_norm[~hit] = 0.0

        return {"position": position, "depth": depth_norm, "cosine": cosine, "world_to_camera": w2c}, normal

    # map preserves the pipeline's camera order. Limit parallel scratch buffers at high resolution.
    workers = min(os.cpu_count() or 1, 3 if res <= 512 and len(faces) <= 100_000 else 1)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="k3d-view") as pool:
        for view, normal in pool.map(render_view, _SIX_VIEW_ELEVATIONS, _SIX_VIEW_AZIMUTHS):
            rendered.append(view)
            normal_maps.append(normal)
            position_maps.append(view["position"])

    return rendered, normal_maps, position_maps


def _extract_mesh_albedo_and_uv(mesh: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extract optional ``(albedo_rgb_float [H, W, 3], uv [V, 2])`` from a textured trimesh."""
    visual = getattr(mesh, "visual", None)
    uv = getattr(visual, "uv", None)
    if uv is None:
        return None, None
    uv_arr = np.asarray(uv, dtype=np.float32)
    if uv_arr.ndim != 2 or uv_arr.shape[1] != 2 or len(uv_arr) != len(mesh.vertices):
        return None, None
    tex_img = None
    mat = getattr(visual, "material", None)
    if mat is not None:
        tex_img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    if tex_img is None:
        tex_img = getattr(visual, "image", None)
    if tex_img is None:
        return None, None
    if isinstance(tex_img, Image.Image):
        albedo = np.asarray(tex_img.convert("RGB"), dtype=np.float32) / 255.0
    else:
        arr = np.asarray(tex_img, dtype=np.float32)
        if arr.max() > 1.0:
            arr = arr / 255.0
        albedo = arr[..., :3]
    return albedo, uv_arr


def render_mesh_views(
    mesh: Any,
    *,
    angles: Sequence[tuple[str, float, float]] = _DEFAULT_TURNAROUND_ANGLES,
    resolution: int = 512,
    background: tuple[int, int, int] = (244, 246, 249),
    include_contact_sheet: bool = True,
) -> dict[str, Any]:
    """Render deterministic shaded multi-angle views (and optional turnaround contact sheet) of any mesh.

    Uses the mesh's PBR ``baseColorTexture`` when present, or neutral clay shading for untextured
    geometry meshes. Runs purely on CPU NumPy/Pillow with zero Blender or OpenGL dependency.
    """
    verts_in = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    v_normals_in = getattr(mesh, "vertex_normals", None)
    verts_world, vert_normals, _face_normals = _blender_normalized_vertices_and_normals(
        verts_in, faces, v_normals_in
    )
    albedo_tex, uv_arr = _extract_mesh_albedo_and_uv(mesh)
    res = max(64, min(2048, int(resolution)))
    bg_rgb = np.array(background, dtype=np.float32) / 255.0

    # Key, fill, and rim directional lights in camera space
    key_dir = np.array([0.45, 0.55, 0.70], dtype=np.float32)
    key_dir /= np.linalg.norm(key_dir)
    fill_dir = np.array([-0.65, 0.25, 0.50], dtype=np.float32)
    fill_dir /= np.linalg.norm(fill_dir)

    rendered_views: list[dict[str, Any]] = []
    pil_images: list[Image.Image] = []

    for label, azim_deg, elev_deg in angles:
        w2c, _cam_pos = _ortho_world_to_camera(
            math.radians(float(elev_deg)),
            math.radians(float(azim_deg)),
            _SIX_VIEW_CAMERA_RADIUS,
        )
        fid, bary, _depth = _rasterize_ortho_zbuffer(verts_world, faces, w2c, res, ortho_scale=1.18)
        hit = fid >= 0
        canvas = np.broadcast_to(bg_rgb[None, None, :], (res, res, 3)).copy()
        alpha = np.zeros((res, res), dtype=np.uint8)

        if np.any(hit):
            hy, hx = np.nonzero(hit)
            hf = fid[hy, hx]
            hb = bary[hy, hx]
            fv = faces[hf]

            vn_h = (vert_normals[fv] * hb[..., None]).sum(axis=1)
            vn_h /= np.maximum(np.linalg.norm(vn_h, axis=-1, keepdims=True), 1e-12)
            # Rotate normals into camera space for consistent studio 3-point lighting
            n_cam = vn_h @ w2c[:, :3].T
            n_cam /= np.maximum(np.linalg.norm(n_cam, axis=-1, keepdims=True), 1e-12)

            ndotl_key = np.clip(n_cam @ key_dir, 0.0, 1.0)
            ndotl_fill = np.clip(n_cam @ fill_dir, 0.0, 1.0)
            rim = np.power(np.clip(1.0 - np.abs(n_cam[:, 2]), 0.0, 1.0), 2.5)

            if albedo_tex is not None and uv_arr is not None:
                uv_h = (uv_arr[fv] * hb[..., None]).sum(axis=1)
                th, tw = albedo_tex.shape[:2]
                tu = np.clip(np.rint(uv_h[:, 0] * (tw - 1)).astype(np.int32), 0, tw - 1)
                tv = np.clip(np.rint((1.0 - uv_h[:, 1]) * (th - 1)).astype(np.int32), 0, th - 1)
                base_color = albedo_tex[tv, tu]
                # Gentle lighting so textured albedo remains crisp and faithful
                shade = (0.55 + 0.38 * ndotl_key + 0.14 * ndotl_fill + 0.08 * rim)[:, None]
                lit = np.clip(base_color * shade, 0.0, 1.0)
            else:
                clay = np.array([0.76, 0.78, 0.81], dtype=np.float32)[None, :]
                shade = (0.28 + 0.58 * ndotl_key + 0.20 * ndotl_fill + 0.16 * rim)[:, None]
                lit = np.clip(clay * shade, 0.0, 1.0)

            canvas[hy, hx] = lit
            alpha[hy, hx] = 255

        rgba = np.concatenate((np.rint(canvas * 255.0).astype(np.uint8), alpha[..., None]), axis=-1)
        im = Image.fromarray(rgba, mode="RGBA")
        pil_images.append(im)
        rendered_views.append(
            {
                "label": str(label),
                "azimuth_deg": float(azim_deg),
                "elevation_deg": float(elev_deg),
                "width": res,
                "height": res,
                "png_base64": _image_to_png_b64(im),
            }
        )

    result: dict[str, Any] = {"views": rendered_views, "textured": albedo_tex is not None}
    if include_contact_sheet and pil_images:
        cols = min(3, len(pil_images))
        rows = math.ceil(len(pil_images) / cols)
        sheet = Image.new("RGB", (cols * res, rows * res), background)
        for idx, view_im in enumerate(pil_images):
            r, c = divmod(idx, cols)
            flat = Image.new("RGB", (res, res), background)
            flat.paste(view_im, mask=view_im.getchannel("A"))
            sheet.paste(flat, (c * res, r * res))
        result["contact_sheet_png_base64"] = _image_to_png_b64(sheet)
        result["contact_sheet_size"] = [sheet.width, sheet.height]
    return result


# ---------------------------------------------------------------------------
# Submodule Discovery Helpers for Pinned-RAM Sleep / Wake
# ---------------------------------------------------------------------------


def _pipeline_torch_modules(pipe: Any, names: Sequence[str]) -> list[torch.nn.Module]:
    mods: list[torch.nn.Module] = []
    seen: set[int] = set()
    for name in names:
        mod = getattr(pipe, name, None)
        if isinstance(mod, torch.nn.Module) and id(mod) not in seen:
            seen.add(id(mod))
            mods.append(mod)
    rmbg = getattr(pipe, "_background_remover", None)
    rmbg_mod = getattr(rmbg, "model", None) if rmbg is not None else None
    if isinstance(rmbg_mod, torch.nn.Module) and id(rmbg_mod) not in seen:
        mods.append(rmbg_mod)
    return mods


@contextmanager
def _preserve_postprocess_faces(pipe: Any, max_faces: int | None):
    postprocess = getattr(pipe, "postprocess", None)
    if max_faces is None or not isinstance(postprocess, dict):
        yield
        return
    had_key = "n_faces" in postprocess
    prev_val = postprocess.get("n_faces")
    postprocess["n_faces"] = int(max_faces)
    try:
        yield
    finally:
        if had_key:
            postprocess["n_faces"] = prev_val
        else:
            postprocess.pop("n_faces", None)


def _wrap_uv_mesh(vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray | None = None) -> Any:
    try:
        import trimesh

        vis = trimesh.visual.texture.TextureVisuals(uv=uv) if uv is not None else None
        return trimesh.Trimesh(vertices=vertices, faces=faces, visual=vis, process=False, validate=False)
    except ModuleNotFoundError:
        from types import SimpleNamespace

        return SimpleNamespace(vertices=vertices, faces=faces, visual=SimpleNamespace(uv=uv) if uv is not None else None)


def _remap_uv_mesh(source: Any, mapping: np.ndarray, faces: np.ndarray, uv: np.ndarray) -> Any:
    """Split UV seams without turning them into shading discontinuities."""
    vertices = np.asarray(source.vertices, dtype=np.float32)
    result = _wrap_uv_mesh(vertices[mapping], faces, uv)
    normals = getattr(source, "vertex_normals", None)
    if normals is None:
        # Array-only mesh inputs do not have trimesh's lazy normal computation.
        triangles = np.asarray(source.faces, dtype=np.int64)
        a, b, c = vertices[triangles].transpose(1, 0, 2)
        face_normals = np.cross(b - a, c - a)
        normals = np.zeros_like(vertices)
        for corner in triangles.T:
            np.add.at(normals, corner, face_normals)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    result.vertex_normals = np.asarray(normals)[mapping]
    return result


def _decimate_mesh_to_target(mesh: Any, target_faces: int) -> Any:
    """Fast CPU QEM decimation fallback when GPU `libmesh.simplify` stops above `target_faces`."""
    target = max(100, int(target_faces))
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) <= int(target * 1.05):
        return mesh

    try:
        import igl

        res = igl.decimate(
            np.ascontiguousarray(verts, dtype=np.float64),
            np.ascontiguousarray(faces, dtype=np.int32),
            target,
        )
        # libigl 2.6+ returns (V, F, J, I); older bindings return (ok, V, F, J, I)
        dv, df = (res[1], res[2]) if len(res) == 5 else (res[0], res[1])
        if len(dv) >= 3 and len(df) >= 1:
            return _wrap_uv_mesh(np.asarray(dv, dtype=np.float32), np.asarray(df, dtype=np.int64))
    except Exception:
        pass

    try:
        import pyfqmr

        simplifier = pyfqmr.Simplify()
        simplifier.setMesh(np.ascontiguousarray(verts, dtype=np.float64), np.ascontiguousarray(faces, dtype=np.int32))
        simplifier.simplify_mesh(target_count=target, aggressiveness=5, preserve_border=True, verbose=False)
        dv, df, _ = simplifier.getMesh()
        if len(dv) >= 3 and len(df) >= 1:
            return _wrap_uv_mesh(np.asarray(dv, dtype=np.float32), np.asarray(df, dtype=np.int64))
    except Exception:
        pass

    try:
        import fast_simplification

        ratio = max(0.01, min(0.99, 1.0 - (float(target) / float(len(faces)))))
        dv, df = fast_simplification.simplify(
            np.ascontiguousarray(verts, dtype=np.float32),
            np.ascontiguousarray(faces, dtype=np.int32),
            target_reduction=ratio,
        )
        if len(dv) >= 3 and len(df) >= 1:
            return _wrap_uv_mesh(np.asarray(dv, dtype=np.float32), np.asarray(df, dtype=np.int64))
    except Exception:
        pass

    return mesh


def _gpu_total_gib(device: torch.device) -> float:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    try:
        idx = device.index if device.index is not None else 0
        return float(torch.cuda.get_device_properties(idx).total_memory) / (1024.0 ** 3)
    except Exception:
        return 0.0


def _resolve_geo_placement(placement: str | None, device: torch.device) -> str:
    eff = str(placement or "auto").strip().lower()
    if eff in {"staged", "resident"}:
        return eff
    # Resident mode uses ~17 GiB steady / ~30 GiB peak VRAM and <3 GiB host RAM (vs ~18 GiB pinned CPU RAM).
    return "resident" if _gpu_total_gib(device) >= 40.0 else "staged"


def _resolve_tex_offload(offload: str | None, device: torch.device) -> str:
    eff = str(offload or "auto").strip().lower()
    if eff in {"model", "sequential", "none"}:
        return eff
    # Resident (`none`) uses ~12.6 GiB steady / ~23.6 GiB peak VRAM and <3 GiB host RAM.
    vram_gib = _gpu_total_gib(device)
    if vram_gib >= 32.0:
        return "none"
    if vram_gib >= 20.0:
        return "model"
    return "sequential"


def _trim_host_heap() -> None:
    """Ask glibc to return freed arena pages back to the OS after unloading multi-GB models."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


def _offload_module_for_sleep(mod: torch.nn.Module, device: torch.device) -> None:
    """Move a multi-GB Kandinsky3D submodule to pageable CPU RAM on sleep.

    Avoids `pin_memory()` on 13-18 GiB checkpoints because PyTorch's persistent
    `CachingHostAllocator` takes ~15s to pin and retains the locked host RAM even after
    `wake_up()` or `unload_model()`. Pageable CPU offload sleeps in ~1-2s, wakes in <1s,
    and returns 100% of host RAM to the OS upon wake/unload.
    """
    mod.to("cpu", non_blocking=False)


def _clean_mesh_for_uv(mesh: Any) -> Any:
    """Drop non-finite vertices and zero-area/duplicate triangles so UV unwrappers never stall on slivers."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(verts) < 3 or len(faces) < 1:
        raise ValueError("Input mesh has no valid triangles for UV unwrapping")
    finite_v = np.isfinite(verts).all(axis=1)
    valid_f = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 2] != faces[:, 0])
        & (faces >= 0).all(axis=1)
        & (faces < len(verts)).all(axis=1)
    )
    if valid_f.any():
        valid_f &= finite_v[faces].all(axis=1)
    faces = faces[valid_f]
    if not len(faces):
        raise ValueError("Input mesh has no finite non-degenerate faces")
    tri = verts[faces]
    area2 = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    faces = faces[area2 > 1e-12]
    if not len(faces):
        raise ValueError("Input mesh has only zero-area faces")
    used, inv = np.unique(faces, return_inverse=True)
    clean_verts = verts[used].astype(np.float32)
    clean_faces = inv.reshape(-1, 3).astype(np.int64)
    return _wrap_uv_mesh(clean_verts, clean_faces)


def _uv_interiors_overlap(tri: np.ndarray, conflicts: np.ndarray | None = None) -> bool:
    """Sweep U bounds, then test separating edges on candidate CCW triangles."""
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    order = np.argsort(lo[:, 0])
    lo, hi, tri = lo[order], hi[order], tri[order]
    ends = np.searchsorted(lo[:, 0], hi[:, 0])

    def separated(a, b):
        # A shared edge or vertex has no positive-area intersection.
        edge = np.roll(a, -1, axis=1) - a
        delta = b[:, None, :, :] - a[:, :, None, :]
        cross = edge[:, :, None, 0] * delta[..., 1] - edge[:, :, None, 1] * delta[..., 0]
        return (cross <= 0).all(axis=2).any(axis=1)

    for start in range(0, len(tri), 128):
        rows = np.arange(start, min(start + 128, len(tri)))[:, None]
        # Bound temporary arrays even for long, thin or coincident triangles.
        stop = int(ends[rows].max())
        for left in range(start + 1, stop, 1024):
            cols = np.arange(left, min(left + 1024, stop))
            candidates = ((rows < cols) & (cols < ends[rows])
                          & (lo[rows, 1] < hi[cols, 1]) & (hi[rows, 1] > lo[cols, 1]))
            i, j = np.nonzero(candidates)
            for offset in range(0, len(i), 8192):
                chunk = slice(offset, offset + 8192)
                a, b = tri[start + i[chunk]], tri[left + j[chunk]]
                overlaps = ~(separated(a, b) | separated(b, a))
                if overlaps.any():
                    if conflicts is None:
                        return True
                    # Removing one endpoint per conflicting pair leaves disjoint interiors.
                    conflicts[order[left + j[chunk][overlaps]]] = True
    return conflicts is not None and bool(conflicts.any())


def _validate_uv_fast(vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray,
                      *, conflicts: np.ndarray | None = None) -> bool:
    """Fast vectorized UV validity check (milliseconds instead of per-triangle Python loops)."""
    if uv.ndim != 2 or uv.shape != (len(vertices), 2) or not len(faces):
        return False
    if not np.isfinite(uv).all():
        return False
    if float(uv.min()) < -1e-4 or float(uv.max()) > 1.0 + 1e-4:
        return False
    span = uv.max(axis=0) - uv.min(axis=0)
    if float(span[0]) <= 1e-5 or float(span[1]) <= 1e-5:
        return False
    tri_uv = uv[faces].astype(np.float64)
    e1 = tri_uv[:, 1] - tri_uv[:, 0]
    e2 = tri_uv[:, 2] - tri_uv[:, 0]
    doubled_area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    collapsed = np.abs(doubled_area) <= 1e-12
    if collapsed.any():
        if conflicts is None:
            return False
        conflicts[collapsed] = True
    clockwise = doubled_area < 0
    tri_uv[clockwise] = tri_uv[clockwise, ::-1]
    return not _uv_interiors_overlap(tri_uv, conflicts)


def _finish_uv_atlas(
    source: Any, mapping: np.ndarray, faces: np.ndarray, uv: np.ndarray, resolution: int, method: str
) -> tuple[Any, str]:
    """Keep healthy charts intact and reserve a padded strip for isolated bad faces."""
    vertices = np.asarray(source.vertices)
    conflicts = np.zeros(len(faces), dtype=bool)
    if _validate_uv_fast(vertices[mapping], faces, uv, conflicts=conflicts):
        return _remap_uv_mesh(source, mapping, faces, uv), method

    count = int(conflicts.sum())
    # A single bad triangle must not turn a 100k-face mesh into 100k UV seams.
    # Reject globally broken atlases so the caller can try another projection.
    cell = 16 if count <= (resolution // 16) * (resolution // 64) else 12
    columns = max(1, resolution // cell)
    # Scaling to make room can collapse extremely thin triangles at float32
    # precision. Check the final coordinates before detaching the patches.
    for _ in range(4):
        count = int(conflicts.sum())
        rows = math.ceil(count / columns)
        if not count or count == len(faces) or rows * cell > resolution // 4:
            raise ValueError(f"Unusable {method} atlas ({count} conflicting faces of {len(faces)})")
        scaled = uv.astype(np.float32, copy=True)
        scaled[:, 1] *= 1 - rows * cell / resolution
        remaining = ~conflicts
        extra = np.zeros(remaining.sum(), dtype=bool)
        if _validate_uv_fast(vertices[mapping], faces[remaining], scaled, conflicts=extra):
            break
        conflicts[remaining] = extra
    else:
        raise ValueError(f"Could not repair {method} atlas")

    used, inverse = np.unique(faces[~conflicts], return_inverse=True)
    kept = scaled[used]
    ids = np.arange(count)
    origins = np.column_stack((ids % columns * cell, resolution - (1 + ids // columns) * cell))
    patches = (origins[:, None, :] + np.array([[3, 3], [cell - 3, 3], [3, cell - 3]])) / resolution
    packed = np.vstack((kept, patches.reshape(-1, 2))).astype(np.float32)
    remap = np.concatenate((mapping[used], mapping[faces[conflicts].ravel()]))
    repaired = np.empty_like(faces)
    repaired[~conflicts] = inverse.reshape(-1, 3)
    repaired[conflicts] = np.arange(len(used), len(remap)).reshape(-1, 3)
    return _remap_uv_mesh(source, remap, repaired, packed), method + "_repaired"


def _shelf_pack_boxes(widths: np.ndarray, heights: np.ndarray, pad: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Shelf-pack 2D bounding boxes into a tight square canvas; returns `(xs, ys, side)`."""
    n = len(widths)
    order = np.lexsort((-widths, -heights))
    ow = widths[order]
    oh = heights[order]

    def _try_pack(side: float) -> tuple[bool, np.ndarray, np.ndarray]:
        ox = np.empty(n, dtype=np.float64)
        oy = np.empty(n, dtype=np.float64)
        cur_x = 0.0
        cur_y = 0.0
        row_h = 0.0
        for i in range(n):
            w_i = float(ow[i])
            h_i = float(oh[i])
            if w_i > side:
                return False, ox, oy
            if cur_x > 0.0 and cur_x + pad + w_i > side:
                cur_y += row_h + pad
                cur_x = 0.0
                row_h = 0.0
            if cur_y + h_i > side:
                return False, ox, oy
            ox[i] = cur_x
            oy[i] = cur_y
            cur_x += w_i + pad
            if h_i > row_h:
                row_h = h_i
        return True, ox, oy

    total_area = float(np.sum((widths + pad) * (heights + pad)))
    lo = max(float(widths.max()), float(heights.max()), math.sqrt(max(total_area, 1e-12)))
    hi = lo
    ok, best_ox, best_oy = _try_pack(hi)
    while not ok:
        hi *= 1.5
        ok, best_ox, best_oy = _try_pack(hi)
    best_side = hi
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        ok_m, ox_m, oy_m = _try_pack(mid)
        if ok_m:
            hi = mid
            best_side, best_ox, best_oy = mid, ox_m, oy_m
        else:
            lo = mid

    xs = np.empty(n, dtype=np.float64)
    ys = np.empty(n, dtype=np.float64)
    xs[order] = best_ox
    ys[order] = best_oy
    return xs, ys, max(best_side, 1e-9)


def build_box_island_uv_atlas(mesh: Any, *, uv_resolution: int = 2048) -> Any:
    """Build a six-direction atlas while keeping adjacent faces in shared charts."""
    return _box_island_atlas(mesh, uv_resolution)[0]


def _box_island_atlas(mesh: Any, uv_resolution: int) -> tuple[Any, str]:
    """Build and validate a connected-island orthographic atlas.

    Splits faces into 6 dominant-normal buckets (`±X, ±Y, ±Z`), separates edge-connected islands
    within each bucket so distinct parts (hair strands, limbs, clothing folds) never collide, and
    shelf-packs all islands into `[0, 1]^2` with 2-texel gutter padding.
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    n_faces = len(faces)
    if not len(verts) or not n_faces:
        raise ValueError("Cannot build UV atlas for an empty mesh")

    tri = verts[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    axis = np.argmax(np.abs(fn), axis=1)
    sign = (fn[np.arange(n_faces), axis] >= 0.0).astype(np.int64)
    buckets = axis * 2 + sign  # 0..5

    # Group edge-connected faces inside the same normal bucket via SciPy connected_components
    island_labels: np.ndarray | None = None
    try:
        from scipy import sparse
        from scipy.sparse.csgraph import connected_components

        e01 = np.sort(faces[:, [0, 1]], axis=1)
        e12 = np.sort(faces[:, [1, 2]], axis=1)
        e20 = np.sort(faces[:, [2, 0]], axis=1)
        edges = np.concatenate((e01, e12, e20), axis=0)
        ebuck = np.tile(buckets, 3)
        eface = np.tile(np.arange(n_faces, dtype=np.int64), 3)
        order = np.lexsort((edges[:, 1], edges[:, 0], ebuck))
        s_edges = edges[order]
        s_buck = ebuck[order]
        s_face = eface[order]
        same = (
            (s_buck[1:] == s_buck[:-1])
            & (s_edges[1:, 0] == s_edges[:-1, 0])
            & (s_edges[1:, 1] == s_edges[:-1, 1])
        )
        if same.any():
            fa = s_face[:-1][same]
            fb = s_face[1:][same]
            adj = sparse.coo_matrix(
                (np.ones(len(fa), dtype=np.int8), (fa, fb)),
                shape=(n_faces, n_faces),
            )
            _, island_labels = connected_components(adj, directed=False, return_labels=True)
        else:
            island_labels = np.arange(n_faces, dtype=np.int64)
    except Exception:
        island_labels = buckets.copy()

    # Split vertices only at chart boundaries, even on highly fragmented meshes.
    # Vectorized packing avoids a Python mesh allocation per island.
    _, labels = np.unique(island_labels, return_inverse=True)
    labels = labels.ravel()
    keys = labels[:, None] * np.int64(len(verts)) + faces
    unique, inverse = np.unique(keys, return_inverse=True)
    chart, mapping = np.divmod(unique, len(verts))
    out_faces = inverse.reshape(-1, 3)
    chart_bucket = np.empty(int(labels.max()) + 1, dtype=np.int64)
    chart_bucket[labels] = buckets
    direction = chart_bucket[chart]
    axis = direction // 2
    pts = verts[mapping]
    u = np.where(axis == 0, pts[:, 1], pts[:, 0]) * np.where(direction % 2, 1, -1)
    v = np.where(axis == 2, pts[:, 1], pts[:, 2])
    local = np.column_stack((u, v))
    starts = np.r_[0, np.flatnonzero(np.diff(chart)) + 1]
    local -= np.minimum.reduceat(local, starts, axis=0)[chart]
    widths, heights = np.maximum(np.maximum.reduceat(local, starts, axis=0), 1e-6).T
    est_side = max(widths.max(), heights.max(), math.sqrt(float(widths @ heights)))
    margin = 2.0 / max(256, uv_resolution)
    pad = est_side * 2.5 * margin
    xs, ys, side = _shelf_pack_boxes(widths, heights, pad)
    local += np.column_stack((xs, ys))[chart]
    packed = (local * ((1 - 2 * margin) / side) + margin).astype(np.float32)
    return _finish_uv_atlas(mesh, mapping, out_faces, packed, uv_resolution, "box_island")


_XATLAS_WORKER_SCRIPT = r"""
import sys
import numpy as np
import xatlas

in_path, out_path, uv_res = sys.argv[1], sys.argv[2], int(sys.argv[3])
with np.load(in_path, allow_pickle=False) as src:
    verts = np.ascontiguousarray(src["vertices"], dtype=np.float32)
    faces = np.ascontiguousarray(src["faces"], dtype=np.uint32)

atlas = xatlas.Atlas()
atlas.add_mesh(verts, faces)

chart_opts = xatlas.ChartOptions()
chart_opts.max_cost = 16.0
chart_opts.normal_deviation_weight = 0.25
chart_opts.straightness_weight = 0.5
chart_opts.normal_seam_weight = 0.5
chart_opts.max_iterations = 1

pack_opts = xatlas.PackOptions()
pack_opts.resolution = uv_res
pack_opts.max_chart_size = uv_res
pack_opts.padding = 2
pack_opts.bilinear = True
pack_opts.blockAlign = True
pack_opts.bruteForce = False
pack_opts.rotate_charts = False
pack_opts.rotate_charts_to_axis = False
pack_opts.create_image = False

atlas.generate(chart_options=chart_opts, pack_options=pack_opts)
if atlas.atlas_count != 1 or atlas.width <= 0 or atlas.height <= 0:
    raise RuntimeError(f"xatlas produced {atlas.atlas_count} atlases ({atlas.width}x{atlas.height})")

vmapping, indices, uv = atlas[0]
np.savez(
    out_path,
    vmapping=np.asarray(vmapping, dtype=np.int64),
    faces=np.asarray(indices, dtype=np.int64),
    uv=np.asarray(uv, dtype=np.float32),
)
"""


def _stop_subprocess(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _run_xatlas_tuned_subprocess(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    uv_resolution: int,
    work_dir: Path,
    timeout_seconds: float,
    cancel_event: threading.Event | None = None,
    on_heartbeat: Callable[[float], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run memory-bounded, 4x4 block-aligned xatlas in a cancellable subprocess."""
    in_npz = work_dir / "uv_in.npz"
    out_npz = work_dir / "uv_out.npz"
    np.savez(
        in_npz,
        vertices=np.asarray(vertices, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.uint32),
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", _XATLAS_WORKER_SCRIPT, str(in_npz), str(out_npz), str(int(uv_resolution))],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    started = time.monotonic()
    last_beat = started
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                _stop_subprocess(proc)
                raise _RequestCancelledError("UV unwrapping cancelled")
            ret = proc.poll()
            if ret is not None:
                break
            now = time.monotonic()
            elapsed = now - started
            if elapsed >= timeout_seconds:
                _stop_subprocess(proc)
                raise TimeoutError(f"xatlas timed out after {timeout_seconds:g}s")
            if on_heartbeat is not None and (now - last_beat) >= 2.0:
                on_heartbeat(elapsed)
                last_beat = now
            time.sleep(0.25)
        stdout, stderr = proc.communicate(timeout=2.0)
    finally:
        _stop_subprocess(proc)

    if proc.returncode != 0 or not out_npz.is_file():
        detail = (stderr or stdout or "no output").strip()[-500:]
        raise RuntimeError(f"xatlas worker failed (exit {proc.returncode}): {detail}")

    with np.load(out_npz, allow_pickle=False) as res:
        vmapping = np.asarray(res["vmapping"], dtype=np.int64)
        out_faces = np.asarray(res["faces"], dtype=np.int64)
        uv = np.asarray(res["uv"], dtype=np.float32)
    return vmapping, out_faces, uv


def prepare_mesh_uv_fast(
    source_mesh: Any,
    *,
    uv_resolution: int = 2048,
    max_uv_faces: int | None = 50_000,
    work_dir: str | Path | None = None,
    xatlas_timeout_seconds: float = 60.0,
    skip_xatlas: bool = False,
    cancel_event: threading.Event | None = None,
    emit: Callable[[str, float], None] | None = None,
) -> tuple[Any, str]:
    """Prepare a validated, zero-overlap UV atlas quickly without hanging or spiking RAM.

    Cleans degenerate triangles, optionally QEM-decimates oversized meshes (`> max_uv_faces`)
    in <0.5s so `xatlas` stays fast (~10-25s for 30k-50k faces with ~55% UV coverage), runs
    block-aligned `xatlas` in a cancellable subprocess with live SSE heartbeats, and falls back
    cleanly to `build_box_island_uv_atlas` if `xatlas` times out or is unavailable.
    Method names end in `_repaired` when individual faces needed separate UV patches.
    """
    if cancel_event is not None and cancel_event.is_set():
        raise _RequestCancelledError("UV unwrapping cancelled")
    cleaned = _clean_mesh_for_uv(source_mesh)
    if max_uv_faces is not None and int(max_uv_faces) >= 100 and len(cleaned.faces) > int(int(max_uv_faces) * 1.05):
        if emit is not None:
            emit(f"decimate ({len(cleaned.faces):,} -> {int(max_uv_faces):,} faces)", 0.10)
        cleaned = _clean_mesh_for_uv(_decimate_mesh_to_target(cleaned, int(max_uv_faces)))
    verts = np.asarray(cleaned.vertices, dtype=np.float32)
    faces = np.asarray(cleaned.faces, dtype=np.int64)
    n_faces = len(faces)
    if emit is not None:
        emit(f"uv_unwrap ({n_faces:,} faces)", 0.12)

    if skip_xatlas:
        if emit is not None:
            emit(f"uv_unwrap (fast box-atlas · {n_faces:,} faces)", 0.22)
        return _box_island_atlas(cleaned, int(uv_resolution))
    timeout = max(5.0, min(float(xatlas_timeout_seconds or 60.0), 180.0))
    tmp_ctx = tempfile.TemporaryDirectory(prefix="h3-uv-", dir=str(work_dir) if work_dir else None)
    try:
        with tmp_ctx as uv_tmp:
            vmapping, out_faces, uv = _run_xatlas_tuned_subprocess(
                verts,
                faces,
                uv_resolution=int(uv_resolution),
                work_dir=Path(uv_tmp),
                timeout_seconds=timeout,
                cancel_event=cancel_event,
                on_heartbeat=(
                    (lambda el: emit(f"uv_unwrap ({n_faces:,} faces · {int(el)}s)", min(0.23, 0.12 + 0.10 * (el / timeout))))
                    if emit is not None
                    else None
                ),
            )
            if (
                vmapping.ndim == 1
                and out_faces.ndim == 2
                and len(out_faces) == n_faces
                and out_faces.shape[1] == 3
                and len(vmapping) > 0
                and int(vmapping.min()) >= 0
                and int(vmapping.max()) < len(verts)
                and int(out_faces.min()) >= 0
                and int(out_faces.max()) < len(vmapping)
            ):
                if not np.isfinite(uv).all() or uv.min() < -1e-4 or uv.max() > 1.0001:
                    raise ValueError("Invalid xatlas UV coordinates")
                uv_clamped = np.clip(uv, 0.0, 1.0).astype(np.float32)
                return _finish_uv_atlas(cleaned, vmapping, out_faces, uv_clamped, int(uv_resolution), "xatlas")
    except _RequestCancelledError:
        raise
    except Exception:
        pass

    if cancel_event is not None and cancel_event.is_set():
        raise _RequestCancelledError("UV unwrapping cancelled")
    if emit is not None:
        emit(f"uv_unwrap (fast box-atlas · {n_faces:,} faces)", 0.22)
    return _box_island_atlas(cleaned, int(uv_resolution))


def _import_kandinsky3d_error_message(exc: Exception) -> str:
    return (
        "Kandinsky3D runtime package (`kandinsky3d`) is not installed in the h3-serve Python environment. "
        "Install Kandinsky3D and its CUDA extensions (`kandinsky3d`, `kandinsky3d-ops`, `flex_gemm`, "
        "`trimesh`, `mapbox-earcut`, `xatlas`) via setup_h3.py or Modal image rebuild. "
        f"Original import error: {exc}"
    )


# ---------------------------------------------------------------------------
# Shared Kandinsky3D Runner Base (`ManagedModelRunner`)
# ---------------------------------------------------------------------------


class _Kandinsky3DRunnerBase:
    """Shared lock, sleep/stop state, streaming thread harness, and GLB export for Kandinsky3D runners."""

    model_id: str = ""

    def __init__(
        self,
        pipe: Any,
        *,
        model_id: str,
        device: torch.device | str = "cuda:0",
        rmbg_path: str | Path | None = None,
    ) -> None:
        self.pipe = pipe
        self.model_id = model_id
        self.device = torch.device(device)
        self.rmbg_path = Path(rmbg_path).expanduser().resolve() if rmbg_path else None
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sleeping = False
        self._active_requests = 0

    @property
    def is_sleeping(self) -> bool:
        with self._state_lock:
            return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return self._active_requests

    def stop(self) -> None:
        with self._lock:
            pipe = self.pipe
            self.pipe = None
            if pipe is not None:
                if hasattr(pipe, "remove_all_hooks"):
                    try:
                        pipe.remove_all_hooks()
                    except Exception:
                        pass
                for name in getattr(self, "_SUBMODULE_NAMES", ()):
                    try:
                        setattr(pipe, name, None)
                    except Exception:
                        pass
                del pipe
            if hasattr(self, "_rmbg_remover"):
                self._rmbg_remover = None
            with self._state_lock:
                self._sleeping = True
            _trim_host_heap()
            cuda_sync_and_empty_cache(self.device)
            _trim_host_heap()

    def _run_stream(
        self,
        thread_name: str,
        worker_fn: Callable[[queue.Queue[dict[str, Any] | BaseException | None]], None],
        cancel_event: threading.Event,
    ) -> Iterator[dict[str, Any]]:
        with self._state_lock:
            self._active_requests += 1

        event_q: queue.Queue[dict[str, Any] | BaseException | None] = queue.Queue()

        def _entry() -> None:
            try:
                with torch.inference_mode():
                    worker_fn(event_q)
            except BaseException as exc:
                event_q.put(exc)
            finally:
                with self._state_lock:
                    self._active_requests -= 1
                event_q.put(None)

        thread = threading.Thread(target=_entry, daemon=True, name=thread_name)
        try:
            thread.start()
        except BaseException:
            with self._state_lock:
                self._active_requests -= 1
            raise
        try:
            while True:
                item = event_q.get()
                if item is None:
                    break
                if isinstance(item, _RequestCancelledError):
                    return
                if isinstance(item, BaseException):
                    raise item
                try:
                    yield item
                except GeneratorExit:
                    if item.get("type") != "done":
                        cancel_event.set()
                    raise
        finally:
            thread.join(timeout=5.0)

    @staticmethod
    def _collect_http(stream: Iterator[dict[str, Any]], label: str) -> dict[str, Any]:
        final: dict[str, Any] | None = None
        for ev in stream:
            if ev.get("type") == "done":
                final = ev
        if final is None:
            raise RuntimeError(f"Kandinsky3D {label} request did not produce a completed mesh")
        return final

    def _finalize_glb_payload(
        self,
        mesh: Any,
        *,
        elapsed_s: float,
        output_path: Path | None,
        render_preview: bool,
        preview_resolution: int,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        glb_bytes = _export_mesh_glb_bytes(mesh)
        if output_path is not None:
            _write_bytes_atomic(output_path, glb_bytes)
        payload: dict[str, Any] = {
            "type": "done",
            "model": self.model_id,
            "bytes": len(glb_bytes),
            "elapsed_s": round(elapsed_s, 2),
            **_mesh_metadata(mesh),
            **(extra or {}),
        }
        if output_path is not None:
            payload["output_path"] = str(output_path)
        else:
            payload["glb_base64"] = base64.b64encode(glb_bytes).decode("ascii")
        if render_preview:
            rendered = render_mesh_views(
                mesh,
                angles=(("hero", 300.0, 12.0),),
                resolution=int(preview_resolution),
                include_contact_sheet=False,
            )
            if rendered["views"]:
                payload["preview_png_base64"] = rendered["views"][0]["png_base64"]
        return payload


# ---------------------------------------------------------------------------
# Kandinsky3D Geometry Runner (`ManagedModelRunner`)
# ---------------------------------------------------------------------------


class Kandinsky3DGeometryRunner(_Kandinsky3DRunnerBase):
    """Unified `h3-serve` runner for `ai-forever/Kandinsky3D-geo` (Image -> 3D Triangle Mesh GLB)."""

    model_id: str = DEFAULT_KANDINSKY3D_GEO_MODEL_ID
    _SUBMODULE_NAMES: tuple[str, ...] = (
        "image_encoder",
        "coarse_transformer",
        "coarse_vae",
        "transformer",
        "vae",
    )

    def __init__(
        self,
        pipe: Any,
        *,
        model_id: str = DEFAULT_KANDINSKY3D_GEO_MODEL_ID,
        device: torch.device | str = "cuda:0",
        placement: str = "staged",
        rmbg_path: str | Path | None = None,
    ) -> None:
        super().__init__(pipe, model_id=model_id, device=device, rmbg_path=rmbg_path)
        self.placement = _resolve_geo_placement(placement, self.device)
        self._generated_meshes = 0

    def footprint_mib(self) -> float:
        # Staged pinned-CPU offload peaks at ~14-18 GiB (one component resident on GPU at a time);
        # resident mode keeps all 8.77B parameters in VRAM (~30-36 GiB).
        return (32.0 if self.placement == "resident" else 18.0) * 1024.0

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "placement": self.placement,
                "active_requests": int(self._active_requests),
                "generated_meshes": int(self._generated_meshes),
            }

    @classmethod
    def load(
        cls,
        model_path: str | Path,
        *,
        dino_path: str | Path | None = None,
        rmbg_path: str | Path | None = None,
        placement: str = "staged",
        dtype: str = "float16",
        dit_flash_backend: str | None = None,
        vae_flash_backend: str | None = None,
        model_id: str = DEFAULT_KANDINSKY3D_GEO_MODEL_ID,
        device: torch.device | str = "cuda:0",
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "Kandinsky3DGeometryRunner":
        patch_flex_gemm_triton_kernels()
        if dit_flash_backend:
            os.environ["KANDINSKY3D_DIT_FLASH_BACKEND"] = str(dit_flash_backend).strip().lower()
        if vae_flash_backend:
            os.environ["KANDINSKY3D_VAE_FLASH_BACKEND"] = str(vae_flash_backend).strip().lower()

        try:
            from kandinsky3d import Kandinsky3DGeometryPipeline
        except Exception as exc:
            raise RuntimeError(_import_kandinsky3d_error_message(exc)) from exc

        dev = torch.device(device)
        torch_dtype = torch.bfloat16 if str(dtype or "float16").strip().lower() == "bfloat16" else torch.float16
        eff_placement = _resolve_geo_placement(placement, dev)

        src = Path(model_path).expanduser().resolve()
        load_kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "local_files_only": True,
            "pinned_cpu_offload": False,
        }
        if dino_path:
            load_kwargs["dino_model_id"] = str(Path(dino_path).expanduser().resolve())
            load_kwargs["dino_revision"] = None
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if token:
            load_kwargs["token"] = token

        stamp(f"Loading Kandinsky3D Geometry ({eff_placement}, {torch_dtype}) from {src.name}")
        pipe = Kandinsky3DGeometryPipeline.from_pretrained(str(src), **load_kwargs)
        if dev.type == "cuda":
            gpu_id = dev.index if dev.index is not None else 0
            if eff_placement == "resident":
                pipe.to(dev)
                _trim_host_heap()
            else:
                pipe.enable_pinned_cpu_offload(gpu_id=gpu_id)
        return cls(
            pipe,
            model_id=model_id,
            device=dev,
            placement=eff_placement,
            rmbg_path=rmbg_path,
        )

    def _ensure_local_rmbg(self) -> None:
        if self.rmbg_path is None or getattr(self.pipe, "_background_remover", None) is not None:
            return
        from kandinsky3d.background_removal import RMBGBackgroundRemover

        self.pipe._background_remover = RMBGBackgroundRemover.from_pretrained(
            str(self.rmbg_path),
            device="cpu",
            trust_remote_code=True,
            local_files_only=True,
        )

    def sleep(self) -> None:
        with self._lock:
            with self._state_lock:
                if self._sleeping:
                    return
                if self._active_requests > 0:
                    raise RuntimeError("Cannot sleep Kandinsky3DGeometryRunner while requests are active")
            for mod in _pipeline_torch_modules(self.pipe, self._SUBMODULE_NAMES):
                _offload_module_for_sleep(mod, self.device)
            cuda_sync_and_empty_cache(self.device)
            with self._state_lock:
                self._sleeping = True

    def wake_up(self) -> None:
        with self._lock:
            with self._state_lock:
                if not self._sleeping:
                    return
            if self.placement == "resident":
                for mod in _pipeline_torch_modules(self.pipe, self._SUBMODULE_NAMES):
                    restore_module_to_device(mod, self.device)
                cuda_sync(self.device)
                _trim_host_heap()
            elif self.device.type == "cuda" and hasattr(self.pipe, "_stage_device"):
                self.pipe._stage_device = self.device
            with self._state_lock:
                self._sleeping = False

    def generate_mesh_stream(
        self,
        *,
        image_source: Path | bytes,
        mask_source: Path | bytes | None = None,
        invert_mask: bool = False,
        remove_background: bool = False,
        seed: int = 42,
        anchor_voxel_seed: int = 42,
        coarse_steps: int | None = None,
        detail_steps: int | None = None,
        guidance_scale: float | None = None,
        coarse_guidance_scale: float | None = None,
        max_faces: int | None = None,
        decode_budget_seconds: float | None = None,
        output_path: Path | None = None,
        render_preview: bool = False,
        preview_resolution: int = 512,
        return_coarse_mesh: bool = False,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Run two-stage Kandinsky3D geometry generation while yielding structured SSE progress events."""
        cancel_event = cancel_event or threading.Event()

        def _worker(event_q: queue.Queue[dict[str, Any] | BaseException | None]) -> None:
            t0 = time.monotonic()
            with self._lock:
                if self._sleeping:
                    raise RuntimeError("Kandinsky3DGeometryRunner is sleeping; wake_up() before inference")
                if cancel_event is not None and cancel_event.is_set():
                    raise _RequestCancelledError("Cancelled before starting geometry generation")

                event_q.put({"type": "progress", "stage": "prepare", "progress": 0.02, "elapsed_s": 0.0})
                pil_img, has_alpha = prepare_conditioning_rgba(
                    image_source,
                    mask_source=mask_source,
                    invert_mask=invert_mask,
                )
                effective_rmbg = bool(remove_background) and not has_alpha
                if not has_alpha and not effective_rmbg:
                    raise ValueError(
                        "Kandinsky3D geometry requires an RGBA image with foreground alpha, a `mask` / "
                        "`mask_path`, or `remove_background: true`."
                    )
                if effective_rmbg:
                    self._ensure_local_rmbg()

                coarse_total = int(coarse_steps or 50)
                detail_total = int(detail_steps or 30)

                def _on_step(_pipe: Any, index: int, _timestep: Any, info: dict[str, Any]) -> None:
                    if cancel_event is not None and cancel_event.is_set():
                        raise _RequestCancelledError("Geometry generation cancelled")
                    stage = str((info or {}).get("stage") or "coarse")
                    step_num = int(index) + 1
                    total = coarse_total if stage == "coarse" else detail_total
                    base = 0.05 if stage == "coarse" else 0.45
                    frac = base + 0.35 * min(1.0, step_num / max(1, total))
                    event_q.put(
                        {
                            "type": "progress",
                            "stage": stage,
                            "step": step_num,
                            "total_steps": total,
                            "progress": round(frac, 4),
                            "elapsed_s": round(time.monotonic() - t0, 2),
                        }
                    )

                call_kwargs: dict[str, Any] = {
                    "seed": int(seed),
                    "anchor_voxel_seed": int(anchor_voxel_seed),
                    "remove_background": effective_rmbg,
                    "callback_on_step_end": _on_step,
                    "return_intermediates": bool(return_coarse_mesh),
                }
                for key, val, cast in (
                    ("coarse_num_inference_steps", coarse_steps, int),
                    ("num_inference_steps", detail_steps, int),
                    ("guidance_scale", guidance_scale, float),
                    ("coarse_guidance_scale", coarse_guidance_scale, float),
                    ("decode_budget_seconds", decode_budget_seconds, float),
                ):
                    if val is not None:
                        call_kwargs[key] = cast(val)

                with _preserve_postprocess_faces(self.pipe, max_faces):
                    out = self.pipe(pil_img, **call_kwargs)

                if cancel_event is not None and cancel_event.is_set():
                    raise _RequestCancelledError("Geometry generation cancelled")

                mesh = out.meshes[0]
                if max_faces is not None and len(getattr(mesh, "faces", ())) > int(int(max_faces) * 1.05):
                    event_q.put(
                        {
                            "type": "progress",
                            "stage": f"decimate ({len(mesh.faces):,} -> {int(max_faces):,} faces)",
                            "progress": 0.88,
                            "elapsed_s": round(time.monotonic() - t0, 2),
                        }
                    )
                    mesh = _decimate_mesh_to_target(mesh, int(max_faces))
                event_q.put({"type": "progress", "stage": "export", "progress": 0.92, "elapsed_s": round(time.monotonic() - t0, 2)})
                extra: dict[str, Any] = {"seed": int(seed)}
                if return_coarse_mesh and getattr(out, "coarse_meshes", None):
                    extra["coarse_glb_base64"] = base64.b64encode(_export_mesh_glb_bytes(out.coarse_meshes[0])).decode("ascii")
                done_payload = self._finalize_glb_payload(
                    mesh,
                    elapsed_s=time.monotonic() - t0,
                    output_path=output_path,
                    render_preview=render_preview,
                    preview_resolution=preview_resolution,
                    extra=extra,
                )
                with self._state_lock:
                    self._generated_meshes += 1
                cuda_sync_and_empty_cache(self.device)
                event_q.put(done_payload)

        return self._run_stream("h3-kandinsky3d-geo", _worker, cancel_event)

    def generate_mesh_http(self, **kwargs: Any) -> dict[str, Any]:
        return self._collect_http(self.generate_mesh_stream(**kwargs), "geometry")


# ---------------------------------------------------------------------------
# Kandinsky3D Texture Runner (`ManagedModelRunner`)
# ---------------------------------------------------------------------------


def _check_texture_cancel(event: threading.Event | None) -> None:
    if event is not None and event.is_set():
        raise _RequestCancelledError("Texture generation cancelled")


@contextmanager
def _cancel_between_forwards(pipe: Any, event: threading.Event | None):
    # The pinned pipeline has no step callback. Each denoising step calls
    # the transformer once or twice, followed by VAE decoding.
    handles = []
    try:
        if event is not None:
            for module in _pipeline_torch_modules(pipe, ("transformer", "vae")):
                handles.append(module.register_forward_pre_hook(lambda *_: _check_texture_cancel(event)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def _extend_uv_edges(baked: np.ndarray, valid: np.ndarray) -> None:
    """Pad empty UV gutters from the nearest covered texel, including both PBR channels."""
    from scipy.ndimage import distance_transform_edt

    covered = np.asarray(valid, dtype=bool)
    if covered.shape != baked.shape[:2] or not covered.any() or covered.all():
        return
    # Only touch the gutters. Preserve upstream inpainting on all surface texels.
    y, x = distance_transform_edt(~covered, return_distances=False, return_indices=True)
    near = ~covered & (np.abs(y - np.arange(len(y), dtype=np.int32)[:, None]) <= 4)
    near &= np.abs(x - np.arange(x.shape[1], dtype=np.int32)) <= 4
    baked[near] = baked[y[near], x[near]]


def _cancellable_bake(run_def: Callable, event: threading.Event | None, *args: Any):
    """Check cancellation between upstream projection stages and each F2 channel."""
    _check_texture_cancel(event)
    if event is not None and isinstance(run_def, FunctionType):
        # run_def has no callback. Bind its stage calls in a private namespace
        # so concurrent runners never see another request's cancellation token.
        namespace = run_def.__globals__.copy()

        def checked(stage):
            def invoke(*a, **kw):
                _check_texture_cancel(event)
                return stage(*a, **kw)
            return invoke

        for name in ("rasterize_uv_surface", "inverse_projection", "conflict_ownership",
                     "build_f2_context", "f2_fill"):
            if name in namespace:
                namespace[name] = checked(namespace[name])
        local = FunctionType(run_def.__code__, namespace, run_def.__name__,
                             run_def.__defaults__, run_def.__closure__)
        local.__kwdefaults__ = run_def.__kwdefaults__
        run_def = local
    result = run_def(*args)
    _check_texture_cancel(event)
    return result


class Kandinsky3DTextureRunner(_Kandinsky3DRunnerBase):
    """Unified `h3-serve` runner for `ai-forever/Kandinsky3D-tex` (Image + Mesh -> PBR Textured GLB)."""

    model_id: str = DEFAULT_KANDINSKY3D_TEX_MODEL_ID
    _SUBMODULE_NAMES: tuple[str, ...] = ("transformer", "vae")

    def __init__(
        self,
        pipe: Any,
        *,
        model_id: str = DEFAULT_KANDINSKY3D_TEX_MODEL_ID,
        device: torch.device | str = "cuda:0",
        offload: str = "model",
        blender_path: str | Path | None = None,
        renderer: str = "auto",
        rmbg_path: str | Path | None = None,
    ) -> None:
        super().__init__(pipe, model_id=model_id, device=device, rmbg_path=rmbg_path)
        self.offload = _resolve_tex_offload(offload, self.device)
        self.blender_path = str(Path(blender_path).expanduser().resolve()) if blender_path else None
        eff_renderer = str(renderer or "auto").strip().lower()
        self.renderer = eff_renderer if eff_renderer in {"auto", "blender", "native", "official", "fast"} else "auto"
        self._rmbg_remover: Any = None
        self._textured_meshes = 0

    def footprint_mib(self) -> float:
        return (12.0 if self.offload == "sequential" else 24.0) * 1024.0

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "offload": self.offload,
                "renderer": self.renderer,
                "active_requests": int(self._active_requests),
                "textured_meshes": int(self._textured_meshes),
            }

    def _apply_placement(self) -> None:
        if self.device.type != "cuda":
            return
        gpu_id = self.device.index if self.device.index is not None else 0
        if self.offload == "model" and hasattr(self.pipe, "enable_model_cpu_offload"):
            self.pipe.enable_model_cpu_offload(gpu_id=gpu_id)
        elif self.offload == "sequential" and hasattr(self.pipe, "enable_sequential_cpu_offload"):
            self.pipe.enable_sequential_cpu_offload(gpu_id=gpu_id)
        elif hasattr(self.pipe, "to"):
            self.pipe.to(self.device)

    @classmethod
    def load(
        cls,
        model_path: str | Path,
        *,
        offload: str = "model",
        blender_path: str | Path | None = None,
        renderer: str = "auto",
        rmbg_path: str | Path | None = None,
        uv_resolution: int | None = None,
        render_resolution: int | None = None,
        model_id: str = DEFAULT_KANDINSKY3D_TEX_MODEL_ID,
        device: torch.device | str = "cuda:0",
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "Kandinsky3DTextureRunner":
        try:
            from kandinsky3d.pipelines.kandinsky3d_texture import Kandinsky3DTexturePipeline
        except Exception as exc:
            raise RuntimeError(_import_kandinsky3d_error_message(exc)) from exc

        dev = torch.device(device)
        src = Path(model_path).expanduser().resolve()
        # Texture DiT requires bfloat16 on CUDA (explicitly rejects float16)
        torch_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        eff_offload = _resolve_tex_offload(offload, dev)

        load_kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "local_files_only": True,
        }
        if uv_resolution is not None:
            load_kwargs["uv_resolution"] = int(uv_resolution)
        if render_resolution is not None:
            load_kwargs["render_resolution"] = int(render_resolution)
        if blender_path:
            load_kwargs["blender_path"] = str(Path(blender_path).expanduser().resolve())

        stamp(f"Loading Kandinsky3D Texture ({eff_offload}, {torch_dtype}) from {src.name}")
        pipe = Kandinsky3DTexturePipeline.from_pretrained(str(src), **load_kwargs)
        runner = cls(
            pipe,
            model_id=model_id,
            device=dev,
            offload=eff_offload,
            blender_path=blender_path,
            renderer=renderer,
            rmbg_path=rmbg_path,
        )
        runner._apply_placement()
        if dev.type == "cuda" and eff_offload == "none":
            _trim_host_heap()
        return runner

    def _resolve_blender_executable(self, requested_renderer: str) -> str | None:
        # Only launch Blender when explicitly requested.
        if requested_renderer not in {"blender", "official"}:
            return None
        from kandinsky3d.rendering.blender import resolve_blender

        return resolve_blender(self.blender_path)

    def _get_rmbg_remover(self) -> Any:
        if self._rmbg_remover is not None:
            return self._rmbg_remover
        from kandinsky3d.background_removal import RMBGBackgroundRemover, RMBG_MODEL_ID, RMBG_REVISION

        if self.rmbg_path is not None and self.rmbg_path.is_dir():
            self._rmbg_remover = RMBGBackgroundRemover.from_pretrained(
                str(self.rmbg_path),
                device=str(self.device),
                trust_remote_code=True,
                local_files_only=True,
            )
        else:
            self._rmbg_remover = RMBGBackgroundRemover.from_pretrained(
                RMBG_MODEL_ID,
                revision=RMBG_REVISION,
                device=str(self.device),
                trust_remote_code=True,
                local_files_only=True,
            )
        return self._rmbg_remover

    def sleep(self) -> None:
        with self._lock:
            with self._state_lock:
                if self._sleeping:
                    return
                if self._active_requests > 0:
                    raise RuntimeError("Cannot sleep Kandinsky3DTextureRunner while requests are active")
            if hasattr(self.pipe, "remove_all_hooks"):
                try:
                    self.pipe.remove_all_hooks()
                except Exception:
                    pass
            for mod in _pipeline_torch_modules(self.pipe, self._SUBMODULE_NAMES):
                _offload_module_for_sleep(mod, self.device)
            if self._rmbg_remover is not None and isinstance(getattr(self._rmbg_remover, "model", None), torch.nn.Module):
                _offload_module_for_sleep(self._rmbg_remover.model, self.device)
            cuda_sync_and_empty_cache(self.device)
            with self._state_lock:
                self._sleeping = True

    def wake_up(self) -> None:
        with self._lock:
            with self._state_lock:
                if not self._sleeping:
                    return
            if self.offload == "none":
                for mod in _pipeline_torch_modules(self.pipe, self._SUBMODULE_NAMES):
                    restore_module_to_device(mod, self.device)
                cuda_sync(self.device)
                _trim_host_heap()
            else:
                self._apply_placement()
            with self._state_lock:
                self._sleeping = False

    @contextmanager
    def _stage_heartbeat(
        self,
        stage_label: str,
        start_frac: float,
        end_frac: float,
        expected_seconds: float,
        emit: Callable[[str, float], None],
        cancel_event: threading.Event | None,
    ) -> Iterator[None]:
        stop_ev = threading.Event()
        started = time.monotonic()

        def _beat() -> None:
            while not stop_ev.wait(2.5):
                if cancel_event is not None and cancel_event.is_set():
                    return
                el = time.monotonic() - started
                frac = start_frac + (end_frac - start_frac) * min(0.95, el / max(expected_seconds, 1.0))
                try:
                    emit(f"{stage_label} ({int(el)}s)", frac)
                except Exception:
                    return

        thread = threading.Thread(target=_beat, daemon=True, name=f"h3-k3d-hb-{stage_label}")
        thread.start()
        try:
            yield
        finally:
            stop_ev.set()
            thread.join(timeout=1.0)

    @torch.inference_mode()
    def _run_native_texture_pipeline(
        self,
        source_rgba: Image.Image,
        mesh: Any,
        *,
        generator: torch.Generator | None,
        num_inference_steps: int | None,
        guidance_scale: float | None,
        material_guidance_scale: float | None,
        max_uv_faces: int | None,
        blender_exe: str | None,
        skip_xatlas: bool,
        render_timeout_seconds: float,
        xatlas_timeout_seconds: float,
        cancel_event: threading.Event | None,
        emit: Callable[[str, float], None],
    ) -> tuple[Any, str]:
        import trimesh
        from kandinsky3d.pipelines.kandinsky3d_texture.output import Kandinsky3DTexturePipelineOutput
        from kandinsky3d.texture_projection import run_def

        pipe = self.pipe
        uv_res = int(getattr(pipe.config, "uv_resolution", 2048))
        render_res = int(getattr(pipe.config, "render_resolution", 512))
        canvas_h = int(getattr(pipe.config, "canvas_height", 1536))

        with tempfile.TemporaryDirectory(prefix="h3-kandinsky3d-tex-") as tmp_dir:
            prepared_mesh, uv_method = prepare_mesh_uv_fast(
                mesh,
                uv_resolution=uv_res,
                max_uv_faces=max_uv_faces,
                work_dir=tmp_dir,
                skip_xatlas=skip_xatlas,
                xatlas_timeout_seconds=xatlas_timeout_seconds,
                cancel_event=cancel_event,
                emit=emit,
            )
            emit("render_six_view", 0.25)
            if blender_exe is not None:
                from kandinsky3d.rendering.blender import render_six_view as render_six_view_blender

                rendered, normal_maps, position_maps = render_six_view_blender(
                    prepared_mesh,
                    tmp_dir,
                    blender_path=blender_exe,
                    resolution=render_res,
                    timeout_seconds=float(render_timeout_seconds),
                )
            else:
                rendered, normal_maps, position_maps = render_six_view_native(
                    prepared_mesh, resolution=render_res
                )
            aligned_image = source_rgba
            if bool(getattr(pipe.config, "align_image_to_mesh", True)):
                aligned_image = pipe._align_image_to_depth(
                    source_rgba,
                    [item["depth"] for item in rendered],
                    size=canvas_h // 3,
                )
            emit("diffuse_textures", 0.40)
            with self._stage_heartbeat("diffuse_textures", 0.40, 0.76, 25.0, emit, cancel_event):
                diffusion = pipe.generate_texture_maps(
                    aligned_image,
                    position_maps=position_maps,
                    normal_maps=normal_maps,
                    generator=generator,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    material_guidance_scale=material_guidance_scale,
                    output_type="pt",
                    return_dict=True,
                )
            emit("project_bake", 0.78)
            albedo_views = pipe._split_contact_sheet(diffusion.albedo[0])
            material_views = pipe._split_contact_sheet(diffusion.material[0])
            views = [
                np.concatenate((albedo, material[..., 1:2], material[..., :1]), axis=-1)
                for albedo, material in zip(albedo_views, material_views)
            ]
            exec_dev = getattr(pipe, "_execution_device", self.device)
            with self._stage_heartbeat("project_bake", 0.78, 0.93, 20.0, emit, cancel_event):
                baked, observed, diagnostics = _cancellable_bake(
                    run_def,
                    cancel_event,
                    prepared_mesh,
                    views,
                    rendered,
                    uv_res,
                    exec_dev,
                    [1.0] * 6,
                )
                coverage = diagnostics["surface"]["valid"]
                del diagnostics, observed
                _extend_uv_edges(baked, coverage)

        albedo_image = Image.fromarray(baked[..., :3], mode="RGB")
        metallic_roughness = np.zeros((*baked.shape[:2], 3), dtype=np.uint8)
        metallic_roughness[..., 1] = baked[..., 3]  # glTF G = roughness
        metallic_roughness[..., 2] = baked[..., 4]  # glTF B = metallic
        mr_image = Image.fromarray(metallic_roughness, mode="RGB")
        material = trimesh.visual.texture.PBRMaterial(
            baseColorTexture=albedo_image,
            metallicRoughnessTexture=mr_image,
            metallicFactor=1.0,
            roughnessFactor=1.0,
        )
        prepared_mesh.visual = trimesh.visual.texture.TextureVisuals(
            uv=np.asarray(prepared_mesh.visual.uv),
            image=albedo_image,
            material=material,
        )
        return (
            Kandinsky3DTexturePipelineOutput(
                albedo=diffusion.albedo,
                material=diffusion.material,
                latents=diffusion.latents,
                mesh=prepared_mesh,
                albedo_texture=albedo_image,
                metallic_roughness_texture=mr_image,
            ),
            uv_method,
        )

    def texture_mesh_stream(
        self,
        *,
        image_source: Path | bytes,
        mesh_source: Path | bytes,
        mesh_file_type: str = "glb",
        mask_source: Path | bytes | None = None,
        invert_mask: bool = False,
        remove_background: bool = False,
        seed: int | None = 42,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        material_guidance_scale: float | None = None,
        max_uv_faces: int | None = 50_000,
        renderer: str | None = None,
        render_timeout_seconds: float = 600.0,
        xatlas_timeout_seconds: float | None = None,
        output_path: Path | None = None,
        return_textures: bool = False,
        render_preview: bool = False,
        preview_resolution: int = 512,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Generate six-view PBR albedo + metallic-roughness maps and bake them onto a mesh."""
        cancel_event = cancel_event or threading.Event()

        def _worker(event_q: queue.Queue[dict[str, Any] | BaseException | None]) -> None:
            t0 = time.monotonic()

            def _emit(stage: str, frac: float) -> None:
                _check_texture_cancel(cancel_event)
                event_q.put(
                    {
                        "type": "progress",
                        "stage": stage,
                        "progress": round(frac, 4),
                        "elapsed_s": round(time.monotonic() - t0, 2),
                    }
                )

            with self._lock, _cancel_between_forwards(self.pipe, cancel_event):
                if self._sleeping:
                    raise RuntimeError("Kandinsky3DTextureRunner is sleeping; wake_up() before inference")
                _emit("prepare", 0.04)
                pil_img, has_alpha = prepare_conditioning_rgba(
                    image_source,
                    mask_source=mask_source,
                    invert_mask=invert_mask,
                )
                effective_rmbg = bool(remove_background) and not has_alpha
                if not has_alpha and not effective_rmbg:
                    raise ValueError(
                        "Kandinsky3D texturing requires an RGBA image with foreground alpha, a `mask` / "
                        "`mask_path`, or `remove_background: true`."
                    )
                if effective_rmbg:
                    bg_remover = self._get_rmbg_remover()
                    pil_img = bg_remover(pil_img.convert("RGB")).convert("RGBA")
                    if isinstance(getattr(bg_remover, "model", None), torch.nn.Module):
                        _offload_module_for_sleep(bg_remover.model, self.device)
                        cuda_sync_and_empty_cache(self.device)

                mesh = _load_trimesh_from_source(mesh_source, file_type=mesh_file_type)
                eff_renderer = str(renderer or self.renderer or "auto").strip().lower()
                if eff_renderer not in {"auto", "blender", "native", "official", "fast"}:
                    raise ValueError(f"Unsupported Kandinsky3D texture renderer: {eff_renderer!r}")

                gen: torch.Generator | None = None
                if seed is not None and int(seed) >= 0:
                    gen_dev = self.device if self.device.type == "cuda" else torch.device("cpu")
                    gen = torch.Generator(device=gen_dev).manual_seed(int(seed))

                blender_exe = self._resolve_blender_executable(eff_renderer)
                official = eff_renderer == "official"
                used_renderer = "native" if eff_renderer == "auto" else eff_renderer
                uv_method = "upstream_xatlas" if official else "pipeline"
                if xatlas_timeout_seconds is None:
                    uv_timeout = 300.0 if official else 60.0
                else:
                    uv_timeout = float(xatlas_timeout_seconds)

                # Upstream owns UV preparation, Blender, diffusion and baking.
                # Never substitute the native renderer or fallback atlas on failure.
                if official or not hasattr(self.pipe, "generate_texture_maps"):
                    _emit("texture_pipeline", 0.20)
                    call_kwargs: dict[str, Any] = {
                        "generator": gen,
                        "remove_background": False,
                        "render_timeout_seconds": float(render_timeout_seconds),
                        "xatlas_timeout_seconds": uv_timeout,
                    }
                    if blender_exe is not None:
                        call_kwargs["blender_path"] = blender_exe
                    for key, val, cast in (
                        ("num_inference_steps", num_inference_steps, int),
                        ("guidance_scale", guidance_scale, float),
                        ("material_guidance_scale", material_guidance_scale, float),
                    ):
                        if val is not None:
                            call_kwargs[key] = cast(val)
                    with self._stage_heartbeat("texture_pipeline", 0.20, 0.93, 120.0, _emit, cancel_event):
                        textured = self.pipe(pil_img, mesh, **call_kwargs)
                else:
                    textured, uv_method = self._run_native_texture_pipeline(
                        pil_img,
                        mesh,
                        generator=gen,
                        num_inference_steps=num_inference_steps,
                        guidance_scale=guidance_scale,
                        material_guidance_scale=material_guidance_scale,
                        max_uv_faces=max_uv_faces,
                        blender_exe=blender_exe,
                        skip_xatlas=eff_renderer == "fast",
                        render_timeout_seconds=float(render_timeout_seconds),
                        xatlas_timeout_seconds=uv_timeout,
                        cancel_event=cancel_event,
                        emit=_emit,
                    )

                _emit("export", 0.94)
                extra: dict[str, Any] = {"renderer": used_renderer, "uv_method": uv_method}
                if return_textures:
                    albedo_im = getattr(textured, "albedo_texture", None)
                    mr_im = getattr(textured, "metallic_roughness_texture", None)
                    if isinstance(albedo_im, Image.Image):
                        extra["albedo_png_base64"] = _image_to_png_b64(albedo_im)
                    if isinstance(mr_im, Image.Image):
                        extra["metallic_roughness_png_base64"] = _image_to_png_b64(mr_im)
                done_payload = self._finalize_glb_payload(
                    textured.mesh,
                    elapsed_s=time.monotonic() - t0,
                    output_path=output_path,
                    render_preview=render_preview,
                    preview_resolution=preview_resolution,
                    extra=extra,
                )
                with self._state_lock:
                    self._textured_meshes += 1
                cuda_sync_and_empty_cache(self.device)
                event_q.put(done_payload)

        return self._run_stream("h3-kandinsky3d-tex", _worker, cancel_event)

    def texture_mesh_http(self, **kwargs: Any) -> dict[str, Any]:
        return self._collect_http(self.texture_mesh_stream(**kwargs), "texture")


def render_mesh_http(
    *,
    mesh_source: Path | bytes,
    mesh_file_type: str = "glb",
    angles: Sequence[tuple[str, float, float]] | None = None,
    resolution: int = 512,
    background: tuple[int, int, int] = (244, 246, 249),
    include_contact_sheet: bool = True,
) -> dict[str, Any]:
    """Render multi-angle turnaround views & optional contact sheet directly from a mesh source."""
    mesh = _load_trimesh_from_source(mesh_source, file_type=mesh_file_type)
    resolved_angles = tuple(angles) if angles else _DEFAULT_TURNAROUND_ANGLES
    rendered = render_mesh_views(
        mesh,
        angles=resolved_angles,
        resolution=int(resolution),
        background=background,
        include_contact_sheet=bool(include_contact_sheet),
    )
    return {**_mesh_metadata(mesh), **rendered}


__all__ = [
    "DEFAULT_KANDINSKY3D_DINO_MODEL_ID",
    "DEFAULT_KANDINSKY3D_GEO_MODEL_ID",
    "DEFAULT_KANDINSKY3D_RMBG_MODEL_ID",
    "DEFAULT_KANDINSKY3D_TEX_MODEL_ID",
    "Kandinsky3DGeometryRunner",
    "Kandinsky3DTextureRunner",
    "build_box_island_uv_atlas",
    "patch_flex_gemm_triton_kernels",
    "prepare_conditioning_rgba",
    "prepare_mesh_uv_fast",
    "render_mesh_http",
    "render_mesh_views",
    "render_six_view_native",
]
