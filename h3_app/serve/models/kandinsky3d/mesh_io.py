"""Mesh, image, conditioning RGBA, decimation, and runtime helpers for Kandinsky3D (`h3-serve`)."""

from __future__ import annotations

import base64
from contextlib import contextmanager
import gc
import io
import math
import os
from pathlib import Path
import secrets
import sys
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageOps
import torch

DEFAULT_KANDINSKY3D_GEO_MODEL_ID = "ai-forever/Kandinsky3D-geo"
DEFAULT_KANDINSKY3D_TEX_MODEL_ID = "ai-forever/Kandinsky3D-tex"
DEFAULT_KANDINSKY3D_DINO_MODEL_ID = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
DEFAULT_KANDINSKY3D_RMBG_MODEL_ID = "briaai/RMBG-2.0"

_MAX_CONDITIONING_DIM = 2048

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


def _pkg():
    from . import __name__ as pkg_name

    return sys.modules[pkg_name]


def resolve_seed(seed: int | None) -> int:
    """Resolve `None` or negative (`-1`) seeds to a fresh non-negative 31-bit integer."""
    if seed is None:
        return secrets.randbelow(2**31 - 1)
    val = int(seed)
    return secrets.randbelow(2**31 - 1) if val < 0 else val


# ---------------------------------------------------------------------------
# FlexGEMM Triton 3.6+ & Kandinsky3D SM120 Batched-Attention Patches
# ---------------------------------------------------------------------------


def patch_flex_gemm_triton_kernels() -> bool:
    """Patch FlexGEMM Triton kernels for Triton 3.6+ strict pointer constness and int32 sentinels."""
    import importlib
    import importlib.util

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


def patch_kandinsky3d_batched_kandi_attention() -> bool:
    """Allow SM120 `kandi` fused attention to run per-item when CFG batches `B >= 2`."""
    try:
        from kandinsky3d.nn.dit import inference_stack as dit_stack
    except Exception:
        return False
    if getattr(dit_stack, "_h3_batched_kandi_patched", False):
        return False

    orig_sdpa = dit_stack._sdpa

    def _batched_kandi_sdpa(q, k, v, q_sizes, kv_sizes):
        if getattr(dit_stack, "_dit_flash_pref", "") == "kandi" and len(q_sizes) > 1:
            fused = dit_stack.fused_ops()
            outputs = []
            qo = ko = 0
            for nq, nk in zip(q_sizes, kv_sizes):
                out_i = fused.attention(q[qo : qo + nq], k[ko : ko + nk], v[ko : ko + nk])
                if out_i is None:
                    return orig_sdpa(q, k, v, q_sizes, kv_sizes)
                outputs.append(out_i)
                qo += nq
                ko += nk
            return torch.cat(outputs, dim=0)
        return orig_sdpa(q, k, v, q_sizes, kv_sizes)

    dit_stack._sdpa = _batched_kandi_sdpa
    dit_stack._h3_batched_kandi_patched = True
    return True


# ---------------------------------------------------------------------------
# Image, Conditioning RGBA & Mesh I/O Helpers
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


def _downscale_rgba_premultiplied(rgba: Image.Image, max_dim: int) -> Image.Image:
    """Downscale an RGBA image without bleeding transparent background RGB into foreground edges."""
    w, h = rgba.size
    longest = max(w, h)
    if longest <= max_dim:
        return rgba
    scale = float(max_dim) / float(longest)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    arr = np.asarray(rgba, dtype=np.float32)
    alpha_f = arr[..., 3:4] / 255.0
    premult_rgb = np.clip(np.rint(arr[..., :3] * alpha_f), 0.0, 255.0).astype(np.uint8)
    alpha_u8 = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
    rgb_resized = np.asarray(
        Image.fromarray(premult_rgb, mode="RGB").resize((nw, nh), Image.Resampling.BOX),
        dtype=np.float32,
    )
    a_resized = np.asarray(
        Image.fromarray(alpha_u8, mode="L").resize((nw, nh), Image.Resampling.BOX),
        dtype=np.float32,
    )
    a_norm = a_resized[..., None] / 255.0
    unpremult = np.where(a_norm > (1.0 / 255.0), rgb_resized / np.maximum(a_norm, 1e-4), 0.0)
    out = np.concatenate(
        (np.clip(np.rint(unpremult), 0.0, 255.0).astype(np.uint8), np.clip(np.rint(a_resized), 0.0, 255.0).astype(np.uint8)[..., None]),
        axis=-1,
    )
    return Image.fromarray(out, mode="RGBA")


def prepare_conditioning_rgba(
    image_source: Path | bytes,
    *,
    mask_source: Path | bytes | None = None,
    invert_mask: bool = False,
) -> tuple[Image.Image, bool]:
    """Load an input image and optionally apply an external alpha mask (e.g., SAM 3.1 or Ming-Image layer).

    Returns ``(pil_image, has_alpha_mask)``. Zeroes RGB under fully transparent pixels so downstream
    resizing never bleeds background colors into foreground silhouettes, and bounds oversized >2048px
    camera photos cleanly.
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
        alpha_arr = np.asarray(alpha_im, dtype=np.uint8)
        if invert_mask:
            alpha_arr = (255 - alpha_arr).astype(np.uint8)
        rgba_arr = np.asarray(img.convert("RGBA"), dtype=np.uint8).copy()
        rgba_arr[..., 3] = alpha_arr
        rgba_arr[alpha_arr == 0, :3] = 0
        out_rgba = Image.fromarray(rgba_arr, mode="RGBA")
        if max(out_rgba.size) > _MAX_CONDITIONING_DIM:
            out_rgba = _downscale_rgba_premultiplied(out_rgba, _MAX_CONDITIONING_DIM)
        return out_rgba, True

    if _has_meaningful_alpha(img):
        rgba_arr = np.asarray(img.convert("RGBA"), dtype=np.uint8).copy()
        rgba_arr[rgba_arr[..., 3] == 0, :3] = 0
        out_rgba = Image.fromarray(rgba_arr, mode="RGBA")
        if max(out_rgba.size) > _MAX_CONDITIONING_DIM:
            out_rgba = _downscale_rgba_premultiplied(out_rgba, _MAX_CONDITIONING_DIM)
        return out_rgba, True

    rgb = img.convert("RGB")
    if max(rgb.size) > _MAX_CONDITIONING_DIM:
        w, h = rgb.size
        scale = float(_MAX_CONDITIONING_DIM) / float(max(w, h))
        rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.BOX)
    return rgb, False


def sanitize_rgba_for_3d_conditioning(image: Image.Image) -> Image.Image:
    """Despeckle invisible `alpha <= 3` matting noise and pad border-touching crops.

    Upstream `prepare_canvas(..., recenter=True)` and `_align_image_to_depth(...)` compute
    the foreground bounding box via `alpha > 0` and silently skip centering/rescaling whenever
    any foreground pixel touches an image edge (`x0 == 0` or `y1 == H - 1`). In addition,
    upstream `prepare_canvas` runs an anisotropic `cv2.resize(img, (1024, 1024))` whenever
    `H != W`, squashing 16:9 / 9:16 objects by 1.77x and breaking 2D-to-3D alignment with
    Stage 2 texturing. Clearing invisible 1-3/255 alpha dust and centering non-square or tight
    crops inside a square transparent canvas preserves exact 1:1 subject proportions.
    """
    if image.mode != "RGBA":
        return image
    arr = np.asarray(image, dtype=np.uint8)
    alpha = arr[..., 3]
    if alpha.size == 0 or int(alpha.max()) < 32:
        return image

    cleaned: np.ndarray | None = None
    dust = (alpha > 0) & (alpha <= 3)
    if bool(dust.any()):
        cleaned = arr.copy()
        cleaned[dust] = 0
        alpha = cleaned[..., 3]

    ys, xs = np.nonzero(alpha > 0)
    if len(xs) == 0:
        return image
    h, w = alpha.shape
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    fg_frac = float(len(xs)) / float(h * w)

    base_side = max(h, w)
    min_margin = max(2, int(math.ceil(base_side * 0.015))) if fg_frac < 0.98 else 0
    touches_or_tight = (
        x0 < min_margin
        or y0 < min_margin
        or (w - 1 - x1) < min_margin
        or (h - 1 - y1) < min_margin
    )
    is_non_square = h != w

    if is_non_square or (touches_or_tight and fg_frac < 0.98):
        fg_w = x1 - x0 + 1
        fg_h = y1 - y0 + 1
        pad = max(2, int(round(max(base_side, fg_w, fg_h) * 0.025))) if touches_or_tight else 0
        side = max(base_side + (2 * pad if touches_or_tight else 0), fg_w + 2 * pad, fg_h + 2 * pad)
        src = cleaned if cleaned is not None else arr
        crop = src[y0 : y1 + 1, x0 : x1 + 1]
        canvas = np.zeros((side, side, 4), dtype=np.uint8)
        oy = (side - fg_h) // 2
        ox = (side - fg_w) // 2
        canvas[oy : oy + fg_h, ox : ox + fg_w] = crop
        out_im = Image.fromarray(canvas, mode="RGBA")
        if side > _MAX_CONDITIONING_DIM:
            return _downscale_rgba_premultiplied(out_im, _MAX_CONDITIONING_DIM)
        return out_im

    return Image.fromarray(cleaned, mode="RGBA") if cleaned is not None else image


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
        # Single-mesh GLBs with identity transform preserve smooth vertex normals directly.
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


# ---------------------------------------------------------------------------
# Device Placement, Memory & Submodule Helpers
# ---------------------------------------------------------------------------


def _gpu_total_gib(device: torch.device) -> float:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    try:
        idx = device.index if device.index is not None else 0
        return float(torch.cuda.get_device_properties(idx).total_memory) / (1024.0**3)
    except Exception:
        return 0.0


def _gpu_free_gib(device: torch.device) -> float:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    try:
        free_b, _total_b = torch.cuda.mem_get_info(device)
        return float(free_b) / (1024.0**3)
    except Exception:
        return 0.0


def _resolve_geo_placement(placement: str | None, device: torch.device) -> str:
    eff = str(placement or "auto").strip().lower()
    if eff in {"staged", "resident"}:
        return eff
    # Resident mode uses ~17 GiB steady / ~30 GiB peak VRAM and <3 GiB host RAM.
    return "resident" if _pkg()._gpu_total_gib(device) >= 40.0 else "staged"


def _resolve_tex_offload(offload: str | None, device: torch.device) -> str:
    eff = str(offload or "auto").strip().lower()
    if eff in {"model", "sequential", "none"}:
        return eff
    vram_gib = _pkg()._gpu_total_gib(device)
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
    """Move a multi-GB Kandinsky3D submodule to pageable CPU RAM on sleep."""
    del device
    mod.to("cpu", non_blocking=False)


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


def _import_kandinsky3d_error_message(exc: Exception) -> str:
    return (
        "Kandinsky3D runtime package (`kandinsky3d`) is not installed in the h3-serve Python environment. "
        "Install Kandinsky3D and its CUDA extensions (`kandinsky3d`, `kandinsky3d-ops`, `flex_gemm`, "
        "`trimesh`, `mapbox-earcut`, `xatlas`) via setup_h3.py or Modal image rebuild. "
        f"Original import error: {exc}"
    )
