"""Deterministic 2.5D layered RGBA decomposition for Soundstage playback and DoF.

Builds 1–3 cliff-free premultiplied-safe layers directly from existing local
assets (still RGB, native Depth Pro 2 / MoGe-3 depth map, and active SAM 3.1
masks) with zero neural downloads and zero GPU requirement:

- Fixes hero ``subject_z`` pivot and heals bimodal thin-prop depth (e.g. spoons).
- Splits depth plateaus automatically (1, 2, or 3 ordered layers ``L0..L2``).
- Uses exact Voronoi scoping (``dist_to_l1 < dist_to_l0`` and ``<= 40px``) when
  extending mid-layer ``L1`` behind near-layer ``L2`` so ``L1`` never bleeds
  white halos onto ``L0`` background regions.
- Computes tight ink-preserving RGB-guided sub-pixel alpha (``band_radius=1``)
  and fills narrow 36px disocclusion rims via Navier-Stokes inpainting (with
  pure-SciPy distance-fill fallback when ``cv2`` is unavailable).
- Packs smooth, cliff-free per-layer depth maps into one ``<=960px`` RGB8 PNG
  (``R=L0, G=L1, B=L2``) with per-layer ``[d_min, d_max]`` bounds in JSON.

This module intentionally avoids importing numpy, scipy, or cv2 at module import
time so status checks stay instant inside any runtime.
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
from uuid import uuid4

from PIL import Image

from h3_app.errors import H3Error
from h3_app.jobs import check_cancelled
from h3_app.soundstage.effect_enhancement import revision
from h3_app.soundstage.effect_regions import MASK_FOLDER, classify_region_role
from .depth import DEPTH_FOLDER

_LOG = logging.getLogger(__name__)

LAYERS_VERSION = 1
ALGO_VERSION = 2
MANIFEST_SUFFIX = ".layers1.json"
LAYER_FILE_PATTERN = r"([\w-]+\.(?:jpg|jpeg|png))\.[0-9a-f]{16}\.(?:l[0-2]|ldepth)\.(?:webp|png)"
_LAYER_RE = re.compile(LAYER_FILE_PATTERN)
_STILL_RE = re.compile(r"[\w-]+\.(?:jpg|jpeg|png)")

_EXCLUDED_ROLES = frozenset({"shelter", "light_source", "opening", "sky"})
VALID_BATCH_MODES = frozenset({"missing_and_outdated", "outdated", "missing", "all"})
_DEPTH_PACK_MAX_LONG_EDGE = 960
_RIM_PX = 36
_RIM_BLEED_PX = 2
_VORONOI_MAX_PX = 40.0

_FILE_HASH_CACHE: dict[tuple[str, int, int], str] = {}
_FILE_HASH_CACHE_LIMIT = 4096


def is_valid_layer_file(image: str, filename: str) -> bool:
    """Validate that ``filename`` is a canonical layer PNG for ``image``."""
    match = _LAYER_RE.fullmatch(str(filename or ""))
    return bool(match and match[1] == image)


def layer_filename(image: str, input_sig: str, kind: str) -> str:
    if not _STILL_RE.fullmatch(str(image or "")):
        raise H3Error("Invalid still filename for depth layer.")
    sig = str(input_sig or "")[:16].lower()
    if not re.fullmatch(r"[0-9a-f]{16}", sig):
        raise H3Error("Invalid depth layer signature.")
    if kind not in ("l0", "l1", "l2", "ldepth"):
        raise H3Error(f"Invalid depth layer kind: {kind}")
    return f"{image}.{sig}.{kind}.webp"


def manifest_path(folder: Path | str, image: str) -> Path:
    return Path(folder) / DEPTH_FOLDER / f"{image}{MANIFEST_SUFFIX}"


def layer_url(project: str, filename: str) -> str:
    from urllib.parse import quote

    return f"/soundstage/api/video/effect-layer?name={quote(project)}&file={quote(filename)}"


def _file_content_sig(path: Path) -> str:
    """Transfer-portable 16-hex SHA-256 digest of file bytes, cached by (path, mtime_ns, size)."""
    try:
        st = path.stat()
    except OSError:
        return ""
    key = (str(path), st.st_mtime_ns, st.st_size)
    cached = _FILE_HASH_CACHE.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
    except OSError:
        return ""
    sig = digest.hexdigest()[:16]
    if len(_FILE_HASH_CACHE) >= _FILE_HASH_CACHE_LIMIT:
        _FILE_HASH_CACHE.clear()
    _FILE_HASH_CACHE[key] = sig
    return sig


def _hash_payload(payload) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _depth_meta_path(folder: Path, depth_file: str) -> Path:
    return folder / DEPTH_FOLDER / re.sub(r"\.depth\.png$", ".depth.json", depth_file)


def layers_input_signature(
    folder: Path | str,
    image: str,
    depth_file: str,
    *,
    regions: Sequence[dict] | None = None,
) -> dict:
    """Compute transfer-portable content-addressed hashes for a still's layer pack."""
    root = Path(folder)
    still_sig = _hash_payload([image, _file_content_sig(root / image)])
    depth_sig = _file_content_sig(root / DEPTH_FOLDER / str(depth_file)) if depth_file else ""
    mask_dir = root / MASK_FOLDER
    region_rows = []
    for region in regions or ():
        if not isinstance(region, dict):
            continue
        rid = str(region.get("id") or "")
        role = str(region.get("role") or "") or classify_region_role(region.get("label"))
        mask_name = str(region.get("mask") or "")
        m_hash = _file_content_sig(mask_dir / mask_name) if mask_name else ""
        depth_m = region.get("depth_m")
        depth_val = round(float(depth_m), 2) if isinstance(depth_m, (int, float)) else None
        region_rows.append([rid, role, mask_name, m_hash, depth_val])
    region_rows.sort()
    regions_sig = _hash_payload(region_rows)
    input_sig = revision([LAYERS_VERSION, ALGO_VERSION, still_sig, str(depth_file), depth_sig, regions_sig])[:16]
    return {
        "input_sig": input_sig,
        "still_sig": still_sig,
        "depth_file": str(depth_file),
        "depth_sig": depth_sig,
        "regions_sig": regions_sig,
        "regions_count": len(region_rows),
        "algo_version": ALGO_VERSION,
    }


def _read_manifest(folder: Path, image: str, *, dir_names: Collection[str] | None = None) -> dict | None:
    name = f"{image}{MANIFEST_SUFFIX}"
    if dir_names is not None and name not in dir_names:
        return None
    path = manifest_path(folder, image)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def _file_exists(folder: Path, filename: str, dir_names: Collection[str] | None) -> bool:
    if not filename:
        return False
    if dir_names is not None:
        return filename in dir_names
    return (folder / DEPTH_FOLDER / filename).is_file()


def inspect_layers(
    folder: Path | str,
    image: str,
    depth_file: str | None,
    *,
    regions: Sequence[dict] | None = None,
    dir_names: Collection[str] | None = None,
) -> dict:
    """O(1) status check for a still's deterministic depth-layer pack.

    Returns dict with ``status`` in ``{"missing", "outdated", "ready", "single_layer"}``,
    optional ``reason``, ``count``, ``depth_file``, ``layers``, ``hero_z``, ``input_sig``.
    """
    root = Path(folder)
    if not depth_file:
        return {
            "status": "missing",
            "reason": None,
            "count": 0,
            "depth_file": None,
            "layers": [],
            "hero_z": None,
            "input_sig": None,
        }
    sigs = layers_input_signature(root, image, depth_file, regions=regions)
    meta = _read_manifest(root, image, dir_names=dir_names)
    if meta is None:
        return {
            "status": "missing",
            "reason": None,
            "count": 0,
            "depth_file": None,
            "layers": [],
            "hero_z": None,
            "input_sig": sigs["input_sig"],
        }

    reason = None
    if int(meta.get("version") or 0) != LAYERS_VERSION or int(meta.get("algo_version") or 0) != ALGO_VERSION:
        reason = "algo_changed"
    elif meta.get("still_sig") != sigs["still_sig"]:
        reason = "still_changed"
    elif meta.get("depth_file") != sigs["depth_file"] or meta.get("depth_sig") != sigs["depth_sig"]:
        reason = "depth_changed"
    elif meta.get("regions_sig") != sigs["regions_sig"]:
        prev_count = int(meta.get("regions_count") or 0)
        reason = "segments_added" if (prev_count == 0 and sigs["regions_count"] > 0) else "segments_changed"

    status = str(meta.get("status") or "")
    if status == "single_layer" or int(meta.get("count") or 0) == 1:
        return {
            "status": "outdated" if reason else "single_layer",
            "reason": reason,
            "count": 1,
            "depth_file": None,
            "layers": [],
            "hero_z": meta.get("hero_z"),
            "input_sig": sigs["input_sig"],
        }

    pack_depth = str(meta.get("pack_depth_file") or "")
    raw_layers = meta.get("layers") if isinstance(meta.get("layers"), list) else []
    valid_layers = []
    files_ok = is_valid_layer_file(image, pack_depth) and _file_exists(root, pack_depth, dir_names)
    if files_ok and len(raw_layers) >= 2:
        for entry in raw_layers:
            if not isinstance(entry, dict):
                files_ok = False
                break
            fname = str(entry.get("file") or "")
            if not is_valid_layer_file(image, fname) or not _file_exists(root, fname, dir_names):
                files_ok = False
                break
            valid_layers.append({
                "file": fname,
                "d_min": float(entry.get("d_min", 0.0)),
                "d_max": float(entry.get("d_max", 1.0)),
                "d_med": float(entry.get("d_med", 0.5)),
            })
    else:
        files_ok = False

    if not files_ok:
        return {
            "status": "missing",
            "reason": None,
            "count": 0,
            "depth_file": None,
            "layers": [],
            "hero_z": None,
            "input_sig": sigs["input_sig"],
        }

    return {
        "status": "outdated" if reason else "ready",
        "reason": reason,
        "count": len(valid_layers),
        "depth_file": pack_depth,
        "layers": valid_layers,
        "hero_z": meta.get("hero_z"),
        "input_sig": sigs["input_sig"],
    }


def _load_cv2():
    try:
        import cv2
        return cv2
    except ImportError:
        return None


def _box_filter(arr, r: int, cv2):
    if cv2 is not None:
        return cv2.boxFilter(arr, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT_101)
    from scipy import ndimage
    return ndimage.uniform_filter(arr, size=2 * r + 1, mode="reflect")


def _dilate_ellipse(mask_bool, radius: int, cv2):
    import numpy as np
    if radius <= 0 or not mask_bool.any():
        return mask_bool.copy()
    if cv2 is not None:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        return cv2.dilate(mask_bool.astype(np.uint8), k) > 0
    from scipy import ndimage
    return ndimage.distance_transform_edt(~mask_bool) <= float(radius)


def _erode_ellipse(mask_bool, radius: int, cv2):
    import numpy as np
    if radius <= 0 or mask_bool.all() or not mask_bool.any():
        return mask_bool.copy()
    if cv2 is not None:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        return cv2.erode(mask_bool.astype(np.uint8), k) > 0
    from scipy import ndimage
    return ndimage.distance_transform_edt(mask_bool) > float(radius)


def _gaussian_blur(arr, sigma: float, cv2):
    if cv2 is not None:
        return cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, sigmaY=sigma)
    from scipy import ndimage
    return ndimage.gaussian_filter(arr, sigma=sigma, mode="reflect")


def _color_guided_filter(I_rgb, p, r: int = 2, eps: float = 3e-4, cv2=None):
    """He et al. 2013 RGB color guided filter (float32, I_rgb and p in [0, 1])."""
    import numpy as np

    I = I_rgb.astype(np.float32)
    p = p.astype(np.float32)
    Ir, Ig, Ib = I[..., 0], I[..., 1], I[..., 2]

    mean_Ir = _box_filter(Ir, r, cv2)
    mean_Ig = _box_filter(Ig, r, cv2)
    mean_Ib = _box_filter(Ib, r, cv2)
    mean_p = _box_filter(p, r, cv2)

    cov_rp = _box_filter(Ir * p, r, cv2) - mean_Ir * mean_p
    cov_gp = _box_filter(Ig * p, r, cv2) - mean_Ig * mean_p
    cov_bp = _box_filter(Ib * p, r, cv2) - mean_Ib * mean_p

    rr = _box_filter(Ir * Ir, r, cv2) - mean_Ir * mean_Ir + eps
    rg = _box_filter(Ir * Ig, r, cv2) - mean_Ir * mean_Ig
    rb = _box_filter(Ir * Ib, r, cv2) - mean_Ir * mean_Ib
    gg = _box_filter(Ig * Ig, r, cv2) - mean_Ig * mean_Ig + eps
    gb = _box_filter(Ig * Ib, r, cv2) - mean_Ig * mean_Ib
    bb = _box_filter(Ib * Ib, r, cv2) - mean_Ib * mean_Ib + eps

    c00 = gg * bb - gb * gb
    c01 = rb * gb - rg * bb
    c02 = rg * gb - rb * gg
    c11 = rr * bb - rb * rb
    c12 = rg * rb - rr * gb
    c22 = rr * gg - rg * rg
    det = rr * c00 + rg * c01 + rb * c02
    inv_det = 1.0 / np.maximum(det, 1e-10)

    ar = (c00 * cov_rp + c01 * cov_gp + c02 * cov_bp) * inv_det
    ag = (c01 * cov_rp + c11 * cov_gp + c12 * cov_bp) * inv_det
    ab = (c02 * cov_rp + c12 * cov_gp + c22 * cov_bp) * inv_det
    b = mean_p - ar * mean_Ir - ag * mean_Ig - ab * mean_Ib

    q = _box_filter(ar, r, cv2) * Ir + _box_filter(ag, r, cv2) * Ig + _box_filter(ab, r, cv2) * Ib + _box_filter(b, r, cv2)
    return np.clip(q, 0.0, 1.0)


def _nearest_value_fill(arr, valid_mask):
    import numpy as np
    from scipy import ndimage

    if valid_mask.all():
        return arr.copy()
    if not valid_mask.any():
        return np.zeros_like(arr)
    _, indices = ndimage.distance_transform_edt(~valid_mask, return_indices=True)
    return arr[tuple(indices)]


def _build_soft_alpha(rgb, hard_mask, band_radius: int = 1, gf_r: int = 2, gf_eps: float = 3e-4, cv2=None):
    import numpy as np

    dil = _dilate_ellipse(hard_mask, band_radius, cv2)
    ero = _erode_ellipse(hard_mask, band_radius, cv2)
    band = dil & (~ero)
    if not band.any():
        return hard_mask.astype(np.float32), band
    raw = hard_mask.astype(np.float32)
    q = _color_guided_filter(rgb, raw, r=gf_r, eps=gf_eps, cv2=cv2)
    q_sharp = np.clip((q - 0.15) / 0.70, 0.0, 1.0)
    alpha = np.where(ero, 1.0, np.where(dil, q_sharp, 0.0)).astype(np.float32)
    return alpha, band


def _unmix_foreground(rgb, alpha, band_mask, radius: int = 4, cv2=None):
    """Ink-preserving unmixing: solid & dark ink pixels (alpha >= 0.85) stay 100% original RGB."""
    import numpy as np

    F_out = rgb.copy()
    semi = band_mask & (alpha > 0.05) & (alpha < 0.85)
    if not semi.any():
        return F_out
    fg_sure = alpha >= 0.88
    bg_sure = alpha <= 0.08
    if not fg_sure.any() or not bg_sure.any():
        return F_out

    w_fg = fg_sure.astype(np.float32)
    w_bg = bg_sure.astype(np.float32)
    den_fg = _box_filter(w_fg, radius, cv2)
    den_bg = _box_filter(w_bg, radius, cv2)

    F_est = np.empty_like(rgb)
    B_est = np.empty_like(rgb)
    for c in range(3):
        F_est[..., c] = _box_filter(rgb[..., c] * w_fg, radius, cv2) / np.maximum(den_fg, 1e-4)
        B_est[..., c] = _box_filter(rgb[..., c] * w_bg, radius, cv2) / np.maximum(den_bg, 1e-4)

    F_near = _nearest_value_fill(rgb, fg_sure)
    B_near = _nearest_value_fill(rgb, bg_sure)
    F_est = np.where((den_fg > 0.05)[..., None], F_est, F_near)
    B_est = np.where((den_bg > 0.05)[..., None], B_est, B_near)

    diff_b = np.abs(rgb - B_est).max(axis=2)
    active = semi & (diff_b > 0.04)
    if not active.any():
        return F_out

    a = alpha[..., None]
    unmixed = np.clip((rgb - (1.0 - a) * B_est) / np.maximum(a, 0.25), 0.0, 1.0)
    conf = np.clip((alpha - 0.10) / 0.50, 0.0, 1.0)
    w_unmix = np.clip((0.85 - alpha) / 0.35, 0.0, 1.0)
    F_band = conf[..., None] * unmixed + (1.0 - conf[..., None]) * F_est
    F_blend = F_band * w_unmix[..., None] + rgb * (1.0 - w_unmix[..., None])
    return np.where(active[..., None], F_blend, F_out)


def _smooth_layer_depth(d_norm, valid_mask, cv2=None):
    """Produce a cliff-free smooth depth field for a single layer."""
    import numpy as np

    if not valid_mask.any():
        return d_norm.astype(np.float32).copy()
    vals = d_norm[valid_mask]
    lo_clip = float(np.percentile(vals, 5))
    hi_clip = float(np.percentile(vals, 95))
    d_clamped = np.clip(d_norm, lo_clip, hi_clip)
    d_ext = _nearest_value_fill(d_clamped, valid_mask).astype(np.float32)
    d_smooth = _gaussian_blur(d_ext, 5.0, cv2)
    if cv2 is not None:
        gx = cv2.Sobel(d_ext, cv2.CV_32F, 1, 0, ksize=3) * 0.25
        gy = cv2.Sobel(d_ext, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    else:
        from scipy import ndimage
        gx = ndimage.sobel(d_ext, axis=1) * 0.25
        gy = ndimage.sobel(d_ext, axis=0) * 0.25
    gmag = np.hypot(gx, gy)
    cliff_w = np.clip((gmag - 0.015) / 0.03, 0.0, 1.0)
    cliff_w = _gaussian_blur(cliff_w.astype(np.float32), 4.0, cv2)
    out = d_ext * (1.0 - cliff_w) + d_smooth * cliff_w
    out = _gaussian_blur(out.astype(np.float32), 1.5, cv2)
    return np.clip(out, lo_clip, hi_clip).astype(np.float32)


def _inpaint_narrow_rim(canvas_rgb, hole_bool, rim_px: int = _RIM_PX, bleed_px: int = _RIM_BLEED_PX, cv2=None):
    """Inpaint ONLY the narrow inner rim (<= rim_px) inside hole_bool using strictly outside pixels."""
    import numpy as np
    from scipy import ndimage

    if not hole_bool.any():
        return canvas_rgb.copy(), np.zeros(hole_bool.shape, dtype=bool)
    hole_full = _dilate_ellipse(hole_bool, bleed_px, cv2)
    dist_in = ndimage.distance_transform_edt(hole_full)
    rim_mask = hole_full & (dist_in <= rim_px)
    if not rim_mask.any():
        return canvas_rgb.copy(), rim_mask

    if cv2 is not None:
        rgb_u8 = np.clip(np.round(canvas_rgb * 255.0), 0, 255).astype(np.uint8)
        rim_u8 = rim_mask.astype(np.uint8) * 255
        filled = cv2.inpaint(rgb_u8, rim_u8, inpaintRadius=9, flags=cv2.INPAINT_NS)
        out = canvas_rgb.copy()
        out[rim_mask] = filled[rim_mask].astype(np.float32) / 255.0
        return out, rim_mask

    # Pure-SciPy fallback if OpenCV is unavailable
    valid = ~hole_full
    filled = _nearest_value_fill(canvas_rgb, valid)
    soft = np.stack([ndimage.gaussian_filter(filled[..., c], sigma=2.5, mode="reflect") for c in range(3)], axis=2)
    out = canvas_rgb.copy()
    out[rim_mask] = soft[rim_mask]
    return out, rim_mask


def repair_thin_object_depth(rgb, d_norm, obj_mask, char_mask, inv_min: float, inv_max: float, *, cv2=None):
    """Repair bimodal thin object SAM masks (e.g. spoons) by propagating near-end depth."""
    import numpy as np

    if not obj_mask.any() or not char_mask.any():
        return d_norm, False
    char_d = float(np.median(d_norm[char_mask]))
    obj_d50 = float(np.percentile(d_norm[obj_mask], 50))
    obj_d90 = float(np.percentile(d_norm[obj_mask], 90))

    def to_z(dn: float) -> float:
        return 1.0 / max(inv_min + dn * (inv_max - inv_min), 1e-4)

    char_z = to_z(char_d)
    p10_z = to_z(obj_d90)
    p50_z = to_z(obj_d50)
    if p10_z <= 1.35 * char_z and p50_z >= 2.0 * char_z:
        near_px = obj_mask & (d_norm >= char_d * 0.80)
        target_d = float(np.median(d_norm[near_px])) if near_px.any() else char_d
        soft_obj = _color_guided_filter(rgb, obj_mask.astype(np.float32), r=3, eps=5e-4, cv2=cv2)
        obj_tight = soft_obj > 0.30
        repaired = np.where(obj_tight, np.maximum(d_norm, target_d), d_norm)
        return repaired.astype(np.float32), True
    return d_norm, False


def _find_histogram_valley(vals, d_lo: float, d_hi: float, bins: int = 64, cv2=None) -> float:
    import numpy as np

    sub = vals[(vals >= d_lo) & (vals <= d_hi)]
    if sub.size < 200:
        return 0.5 * (d_lo + d_hi)
    hist, edges = np.histogram(sub, bins=bins, range=(d_lo, d_hi))
    if cv2 is not None:
        hist_s = cv2.GaussianBlur(hist.astype(np.float32).reshape(1, -1), (1, 7), 1.5).ravel()
    else:
        from scipy import ndimage
        hist_s = ndimage.gaussian_filter1d(hist.astype(np.float32), sigma=1.5)
    i0 = max(1, int(bins * 0.15))
    i1 = min(bins - 1, int(bins * 0.85))
    idx = i0 + int(np.argmin(hist_s[i0:i1]))
    return float(0.5 * (edges[idx] + edges[idx + 1]))


def split_layers_auto(d_rep, regions: Sequence[dict], hero_inv_d: float, *, cv2=None):
    """Deterministic zero-hardcoding depth-band splitter -> ordered back-to-front layer specs.

    Returns ``(layer_specs, debug_dict)`` where ``layer_specs`` is ``[]`` for 1-layer flat shots,
    1 item for 2-layer shots (``L1`` over ``L0``), or 2 items for 3-layer shots (``L1`` + ``L2``
    with exact Voronoi ``dist_to_l1 < dist_to_l0`` scoping for ``L1_behind_L2``).
    """
    import numpy as np
    from scipy import ndimage

    H, W = d_rep.shape
    total_px = float(H * W)

    char_regs = [r for r in regions if r.get("role") == "character"]
    obj_regs = [r for r in regions if r.get("role") == "object"]
    surf_regs = [r for r in regions if r.get("role") == "surface"]

    bg_init = np.ones((H, W), dtype=bool)
    for r in char_regs + obj_regs:
        bg_init &= (~r["mask"])
    for r in surf_regs:
        if r["d50"] > 0.40:
            bg_init &= (~r["mask"])
    if bg_init.mean() < 0.08:
        bg_init = d_rep < float(np.percentile(d_rep, 40))
    bg_d50_global = float(np.median(d_rep[bg_init]))

    hero_anchor = np.zeros((H, W), dtype=bool)
    if char_regs:
        for r in char_regs:
            hero_anchor |= r["mask"]
        for r in obj_regs:
            if r["d50"] >= max(bg_d50_global + 0.025, hero_inv_d * 0.70):
                hero_anchor |= (r["mask"] & (d_rep >= max(bg_d50_global + 0.02, hero_inv_d * 0.55)))
    elif obj_regs:
        for r in obj_regs:
            if r["d50"] >= bg_d50_global + 0.04:
                hero_anchor |= r["mask"]

    if not hero_anchor.any():
        p15, p85 = float(np.percentile(d_rep, 15)), float(np.percentile(d_rep, 85))
        if (p85 - p15) < 0.14:
            return [], {"case": "flat_no_sam"}
        t = _find_histogram_valley(d_rep, p15, p85, cv2=cv2)
        fg = d_rep > t
        lbl, n = ndimage.label(fg)
        if n > 0:
            sizes = ndimage.sum(fg, lbl, range(1, n + 1))
            keep = [i + 1 for i, sz in enumerate(sizes) if sz >= total_px * 0.015]
            fg = np.isin(lbl, keep)
        if fg.mean() < 0.015 or fg.mean() > 0.85:
            return [], {"case": "flat_no_island"}
        return [{"name": "l1", "mask": fg, "visible": fg, "depth_med": float(np.median(d_rep[fg]))}], {"case": "depth_only_2layer", "t": round(t, 3)}

    ring_in = _dilate_ellipse(hero_anchor, 12, cv2)
    ring_out = _dilate_ellipse(hero_anchor, 56, cv2)
    ring = ring_out & (~ring_in)
    ring_bg = ring & (d_rep < hero_inv_d - 0.025)
    ring_bg_d = float(np.median(d_rep[ring_bg])) if ring_bg.sum() > 500 else bg_d50_global
    hero_gap = hero_inv_d - ring_bg_d
    if hero_gap < 0.030:
        return [], {"case": "flat_hero_gap", "hero_gap": round(hero_gap, 3)}

    t_bg_hero = _find_histogram_valley(d_rep[ring_out], ring_bg_d, hero_inv_d, cv2=cv2)
    t_bg_hero = float(np.clip(t_bg_hero, ring_bg_d + 0.25 * hero_gap, ring_bg_d + 0.55 * hero_gap))

    near_zone = _dilate_ellipse(hero_anchor, 24, cv2)
    fg_raw = ((d_rep > t_bg_hero) & near_zone) | hero_anchor
    lbl_fg, _ = ndimage.label(fg_raw)
    keep_fg = set(np.unique(lbl_fg[hero_anchor & fg_raw])) - {0}
    fg_all = np.isin(lbl_fg, list(keep_fg))

    l2_mask = np.zeros((H, W), dtype=bool)
    l2_reasons = []
    l1_ref_d = hero_inv_d

    for r in obj_regs + surf_regs:
        if r["mask"].sum() < total_px * 0.002:
            continue
        if (r["d50"] - l1_ref_d) >= 0.065:
            mid_t = max(l1_ref_d + 0.5 * (r["d50"] - l1_ref_d), l1_ref_d + 0.045)
            prox = _dilate_ellipse(r["mask"], 32, cv2)
            island_raw = (d_rep > mid_t) & prox
            lbl_i, _ = ndimage.label(island_raw)
            keep_i = set(np.unique(lbl_i[r["mask"] & island_raw])) - {0}
            isl = np.isin(lbl_i, list(keep_i)) | r["mask"]
            if isl.sum() > 0 and (isl & hero_anchor).sum() / max(hero_anchor.sum(), 1) < 0.55:
                l2_mask |= isl
                l2_reasons.append(f"sam:{r.get('label', '')}({r['d50']:.2f})")

    ledge_thresh = max(l1_ref_d + 0.20, 0.56)
    ultra_near = (d_rep > ledge_thresh) & (~l2_mask)
    if ultra_near.sum() >= total_px * 0.015:
        lbl_u, nu = ndimage.label(ultra_near)
        for idx in range(1, nu + 1):
            comp = lbl_u == idx
            if comp.sum() < total_px * 0.015:
                continue
            ys, _ = np.where(comp)
            if ys.mean() >= H * 0.68:
                l2_mask |= comp
                l2_reasons.append(f"ledge(>{ledge_thresh:.2f},cov={comp.mean():.3f})")

    if l2_mask.any() and (fg_all & (~l2_mask)).sum() < total_px * 0.01:
        l2_mask[:] = False
        l2_reasons = []

    if not l2_mask.any():
        return (
            [{"name": "l1", "mask": fg_all, "visible": fg_all, "depth_med": float(np.median(d_rep[fg_all]))}],
            {"case": "2layer", "ring_bg": round(ring_bg_d, 3), "t_bg_hero": round(t_bg_hero, 3)},
        )

    l1_visible = fg_all & (~l2_mask)
    l0_visible = (~fg_all) & (~l2_mask)
    if l1_visible.any() and l0_visible.any():
        dist_to_l1 = ndimage.distance_transform_edt(~l1_visible)
        dist_to_l0 = ndimage.distance_transform_edt(~l0_visible)
        l1_behind_l2 = l2_mask & (dist_to_l1 < dist_to_l0) & (dist_to_l1 <= _VORONOI_MAX_PX)
    else:
        l1_behind_l2 = np.zeros((H, W), dtype=bool)

    return (
        [
            {"name": "l1", "mask": l1_visible | l1_behind_l2, "visible": l1_visible, "behind_l2": l1_behind_l2,
             "depth_med": float(np.median(d_rep[l1_visible]))},
            {"name": "l2", "mask": l2_mask, "visible": l2_mask, "depth_med": float(np.median(d_rep[l2_mask]))},
        ],
        {"case": "3layer", "ring_bg": round(ring_bg_d, 3), "t_bg_hero": round(t_bg_hero, 3), "l2_reasons": l2_reasons},
    )


def _atomic_save_webp(
    image_pil: Image.Image,
    target: Path,
    *,
    lossless: bool = False,
    quality: int = 92,
    alpha_quality: int = 100,
    method: int = 4,
) -> None:
    tmp = target.with_name(f".{target.name}.{uuid4().hex[:8]}.tmp")
    try:
        kwargs = {"format": "WEBP", "lossless": lossless, "method": method}
        if not lossless:
            kwargs["quality"] = quality
            if image_pil.mode == "RGBA":
                kwargs["alpha_quality"] = alpha_quality
        image_pil.save(tmp, **kwargs)
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(target: Path, payload: dict) -> None:
    tmp = target.with_name(f".{target.name}.{uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _prune_old_files(depth_dir: Path, image: str, keep_names: set[str]) -> None:
    prefix = f"{image}."
    for entry in depth_dir.iterdir():
        if not entry.name.startswith(prefix):
            continue
        if is_valid_layer_file(image, entry.name) and entry.name not in keep_names:
            try:
                entry.unlink(missing_ok=True)
            except OSError:
                pass


def generate_still_layers(
    folder: Path | str,
    image: str,
    depth_file: str,
    *,
    regions: Sequence[dict] | None = None,
    force: bool = False,
) -> dict:
    """Build and atomically commit the deterministic depth-layer pack for one still."""
    import numpy as np

    root = Path(folder)
    depth_dir = root / DEPTH_FOLDER
    depth_dir.mkdir(parents=True, exist_ok=True)
    if not force:
        cur = inspect_layers(root, image, depth_file, regions=regions)
        if cur["status"] in ("ready", "single_layer"):
            return cur

    sigs = layers_input_signature(root, image, depth_file, regions=regions)
    input_sig = sigs["input_sig"]

    still_path = root / image
    depth_png_path = depth_dir / depth_file
    depth_json_path = _depth_meta_path(root, depth_file)
    if not still_path.is_file() or not depth_png_path.is_file():
        raise H3Error(f"Missing still or depth file for {image}.")

    cv2 = _load_cv2()
    rgb = np.array(Image.open(still_path).convert("RGB"), dtype=np.float32) / 255.0
    H, W = rgb.shape[:2]
    da = np.array(Image.open(depth_png_path))
    if da.ndim == 3 and da.shape[2] >= 2:
        d_norm = (da[..., 0].astype(np.float32) * 256.0 + da[..., 1].astype(np.float32)) / 65535.0
    else:
        d_norm = da.astype(np.float32) / 255.0
    if d_norm.shape != (H, W):
        d_norm = np.array(
            Image.fromarray((np.clip(d_norm, 0.0, 1.0) * 65535.0).astype(np.uint16)).resize((W, H), Image.BILINEAR),
            dtype=np.float32,
        ) / 65535.0

    dj = {}
    try:
        dj = json.loads(depth_json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        pass
    inv_min = float(dj.get("inv_min", 0.0))
    inv_max = float(dj.get("inv_max", 1.0))

    mask_dir = root / MASK_FOLDER
    loaded_regions = []
    for r in regions or ():
        if not isinstance(r, dict):
            continue
        role = str(r.get("role") or "").lower() or classify_region_role(r.get("label"))
        if role in _EXCLUDED_ROLES:
            continue
        mask_name = str(r.get("mask") or "")
        mp = mask_dir / mask_name
        if not mask_name or not mp.is_file():
            continue
        arr = np.array(Image.open(mp))
        a = arr[..., 3] if (arr.ndim == 3 and arr.shape[2] == 4) else (arr if arr.ndim == 2 else arr[..., 0])
        if a.shape != (H, W):
            a = np.array(Image.fromarray(a).resize((W, H), Image.BILINEAR))
        ma = a > 127
        if ma.sum() < 50:
            continue
        loaded_regions.append({**r, "role": role, "mask": ma, "d50": float(np.median(d_norm[ma]))})

    char_union = np.zeros((H, W), dtype=bool)
    for r in loaded_regions:
        if r["role"] == "character":
            char_union |= r["mask"]
    d_rep = d_norm.copy()
    repaired_labels = []
    for r in loaded_regions:
        if r["role"] == "object":
            d_rep, did = repair_thin_object_depth(rgb, d_rep, r["mask"], char_union, inv_min, inv_max, cv2=cv2)
            if did:
                r["d50"] = float(np.median(d_rep[r["mask"]]))
                repaired_labels.append(str(r.get("label") or r.get("id") or ""))

    char_regs = [r for r in loaded_regions if r["role"] == "character"]
    obj_regs = [r for r in loaded_regions if r["role"] == "object"]
    if char_regs:
        hero_inv_d = max(r["d50"] for r in char_regs)
    elif obj_regs:
        hero_inv_d = max(r["d50"] for r in obj_regs)
    else:
        orig_sz = float(dj.get("subject_z") or 2.0)
        hero_inv_d = float(np.clip((1.0 / max(orig_sz, 0.1) - inv_min) / max(1e-4, inv_max - inv_min), 0.01, 0.99))
    hero_z = round(1.0 / max(inv_min + hero_inv_d * (inv_max - inv_min), 1e-4), 3)

    specs, dbg = split_layers_auto(d_rep, loaded_regions, hero_inv_d, cv2=cv2)

    if not specs:
        manifest = {
            "version": LAYERS_VERSION,
            "algo_version": ALGO_VERSION,
            "status": "single_layer",
            "count": 1,
            "input_sig": input_sig,
            "still_sig": sigs["still_sig"],
            "depth_file": sigs["depth_file"],
            "depth_sig": sigs["depth_sig"],
            "regions_sig": sigs["regions_sig"],
            "regions_count": sigs["regions_count"],
            "hero_z": hero_z,
            "hero_inv_d": round(hero_inv_d, 4),
            "repaired_objects": repaired_labels,
            "case": dbg.get("case"),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        _atomic_write_json(manifest_path(root, image), manifest)
        _prune_old_files(depth_dir, image, set())
        return inspect_layers(root, image, depth_file, regions=regions)

    fg_layers = []
    for sp in specs:
        alpha, band = _build_soft_alpha(rgb, sp["mask"], band_radius=1, gf_r=2, gf_eps=3e-4, cv2=cv2)
        F_rgb = _unmix_foreground(rgb, alpha, band, radius=4, cv2=cv2)
        fg_layers.append({**sp, "alpha": alpha, "band": band, "rgb": F_rgb})

    if len(fg_layers) == 2:
        l1, l2 = fg_layers[0], fg_layers[1]
        l1_vis = l1["visible"]
        l1_behind = l1["behind_l2"]
        if l1_behind.any():
            l1_seeded = _nearest_value_fill(rgb, l1_vis)
            l1_filled, _ = _inpaint_narrow_rim(l1_seeded, l1_behind, rim_px=int(_VORONOI_MAX_PX), bleed_px=0, cv2=cv2)
            l1["rgb"] = np.where(l1_behind[..., None], l1_filled, l1["rgb"])
            l1["alpha"] = np.where(l1_behind, 1.0, l1["alpha"])
        l1["rgb_bleed"] = _nearest_value_fill(l1["rgb"], l1["alpha"] > 0.05)
        l1["depth"] = _smooth_layer_depth(d_rep, l1_vis, cv2=cv2)
        l2["rgb_bleed"] = _nearest_value_fill(l2["rgb"], l2["alpha"] > 0.05)
        l2["depth"] = _smooth_layer_depth(d_rep, l2["mask"], cv2=cv2)
        peel_for_l0 = l1_vis | l2["mask"]
        l0_valid = ~peel_for_l0
    else:
        l1 = fg_layers[0]
        l1["rgb_bleed"] = _nearest_value_fill(l1["rgb"], l1["alpha"] > 0.05)
        l1["depth"] = _smooth_layer_depth(d_rep, l1["mask"], cv2=cv2)
        peel_for_l0 = l1["mask"]
        l0_valid = ~peel_for_l0

    l0_filled, _ = _inpaint_narrow_rim(rgb, peel_for_l0, rim_px=_RIM_PX, bleed_px=_RIM_BLEED_PX, cv2=cv2)
    l0_depth = _smooth_layer_depth(d_rep, l0_valid, cv2=cv2)

    all_layers = [("l0", l0_filled, None, l0_depth, l0_valid)] + [
        (fl["name"], fl["rgb_bleed"], fl["alpha"], fl["depth"], fl["alpha"] > 0.5)
        for fl in fg_layers
    ]

    # Pack smooth per-layer depth maps into one <=960px RGB8 PNG (R=L0, G=L1, B=L2).
    scale = min(1.0, _DEPTH_PACK_MAX_LONG_EDGE / max(1, W, H))
    dw = max(32, int(round(W * scale)))
    dh = max(32, int(round(H * scale)))
    packed_d = np.zeros((dh, dw, 3), dtype=np.uint8)

    keep_names = set()
    layer_entries = []
    for idx, (kind, l_rgb, l_alpha, l_depth, l_valid) in enumerate(all_layers):
        fname = layer_filename(image, input_sig, kind)
        keep_names.add(fname)
        if l_alpha is None:
            img_out = Image.fromarray(np.clip(np.round(l_rgb * 255.0), 0, 255).astype(np.uint8), mode="RGB")
            _atomic_save_webp(img_out, depth_dir / fname, lossless=False, quality=92, method=4)
        else:
            rgba = np.concatenate([l_rgb, l_alpha[..., None]], axis=2)
            img_out = Image.fromarray(np.clip(np.round(rgba * 255.0), 0, 255).astype(np.uint8), mode="RGBA")
            _atomic_save_webp(img_out, depth_dir / fname, lossless=False, quality=94, alpha_quality=100, method=4)

        d_min = float(l_depth.min())
        d_max = float(l_depth.max())
        if d_max - d_min < 1e-4:
            d_max = min(1.0, d_min + 1e-4)
        d_med = float(np.median(l_depth[l_valid])) if l_valid.any() else float(np.median(l_depth))
        d_norm_ch = np.clip((l_depth - d_min) / (d_max - d_min), 0.0, 1.0)
        if (dw, dh) != (W, H):
            d_ch = np.array(
                Image.fromarray(np.round(d_norm_ch * 255.0).astype(np.uint8), mode="L").resize((dw, dh), Image.BILINEAR)
            )
        else:
            d_ch = np.round(d_norm_ch * 255.0).astype(np.uint8)
        packed_d[..., idx] = d_ch
        layer_entries.append({
            "file": fname,
            "kind": kind,
            "d_min": round(d_min, 5),
            "d_max": round(d_max, 5),
            "d_med": round(d_med, 5),
        })

    pack_depth_name = layer_filename(image, input_sig, "ldepth")
    keep_names.add(pack_depth_name)
    _atomic_save_webp(Image.fromarray(packed_d, mode="RGB"), depth_dir / pack_depth_name, lossless=True, method=4)

    manifest = {
        "version": LAYERS_VERSION,
        "algo_version": ALGO_VERSION,
        "status": "ready",
        "count": len(layer_entries),
        "pack_depth_file": pack_depth_name,
        "layers": layer_entries,
        "input_sig": input_sig,
        "still_sig": sigs["still_sig"],
        "depth_file": sigs["depth_file"],
        "depth_sig": sigs["depth_sig"],
        "regions_sig": sigs["regions_sig"],
        "regions_count": sigs["regions_count"],
        "hero_z": hero_z,
        "hero_inv_d": round(hero_inv_d, 4),
        "repaired_objects": repaired_labels,
        "case": dbg.get("case"),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    _atomic_write_json(manifest_path(root, image), manifest)
    _prune_old_files(depth_dir, image, keep_names)
    return inspect_layers(root, image, depth_file, regions=regions)


def generate_batch(
    folder: Path | str,
    items: Sequence[dict],
    run=None,
    *,
    mode: str = "missing_and_outdated",
    max_workers: int = 4,
    on_progress: Callable[[str], None] | None = None,
) -> dict:
    """CPU-parallel batch generation of deterministic 2.5D depth-layer packs."""
    if mode not in VALID_BATCH_MODES:
        raise H3Error(f"Unsupported depth layers batch mode: {mode}")
    root = Path(folder)
    depth_dir = root / DEPTH_FOLDER
    dir_names = {p.name for p in depth_dir.iterdir()} if depth_dir.is_dir() else set()

    seen: set[str] = set()
    targets: list[dict] = []
    for item in items:
        image = str(item.get("image") or "")
        depth_file = item.get("depth_file")
        if not image or not depth_file or image in seen:
            continue
        seen.add(image)
        regions = item.get("regions")
        info = inspect_layers(root, image, depth_file, regions=regions, dir_names=dir_names)
        status = info["status"]
        should_run = (
            mode == "all"
            or (mode == "outdated" and status == "outdated")
            or (mode == "missing" and status == "missing")
            or (mode == "missing_and_outdated" and status in ("missing", "outdated"))
        )
        if should_run:
            targets.append({"image": image, "depth_file": depth_file, "regions": regions})

    total = len(targets)
    if not total:
        msg = "All 2.5D depth layers are already up to date."
        if run is not None:
            run.status = msg
        return {"total": 0, "done": 0, "ready": 0, "single_layer": 0, "errors": []}

    done = 0
    ready = 0
    single = 0
    errors: list[str] = []
    workers = max(1, min(int(max_workers or 1), total))

    def _task(spec):
        if run is not None and getattr(run, "stop_requested", False):
            return None
        return generate_still_layers(
            root, spec["image"], spec["depth_file"], regions=spec["regions"], force=(mode == "all")
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_task, spec): spec["image"] for spec in targets}
        for fut in as_completed(futures):
            check_cancelled()
            if run is not None and getattr(run, "stop_requested", False):
                break
            image = futures[fut]
            done += 1
            try:
                res = fut.result()
                if res is not None:
                    if res["status"] == "single_layer":
                        single += 1
                    elif res["status"] == "ready":
                        ready += 1
            except Exception as exc:
                _LOG.warning("Depth layer pack failed for %s: %s", image, exc)
                errors.append(f"{image}: {exc}")
            msg = f"Built 2.5D depth layers {done}/{total}…"
            if run is not None and not getattr(run, "stop_requested", False):
                run.status = msg
            if on_progress is not None:
                on_progress(msg)

    summary = f"2.5D depth layers ready ({ready} multi-layer" + (f", {single} flat" if single else "") + (f", {len(errors)} failed" if errors else "") + ")."
    if run is not None and not getattr(run, "stop_requested", False):
        run.status = summary
    return {"total": total, "done": done, "ready": ready, "single_layer": single, "errors": errors}
