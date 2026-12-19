"""Server-side Moebius (0.22B) clean background plates for Soundstage 3D Look.

Fuses SAM 3.1 solid foreground masks, Depth Pro 2 / MoGe-3 metric depth, and
MoGe-3 surface normals into a halo-safe occluder mask, then inpaints local
square 512x512 context crops through the ComfyUI ``H3InpaintMoebius`` node.

Tracks content-addressed input signatures in ``<image>.moebius1.json`` so the
UI, Generation Center, and local workshop agents can detect outdated plates
whenever a still, depth map, normal map, or SAM 3.1 segment mask changes.

This module intentionally avoids importing torch, diffusers, cv2, or comfy at
module import time so it stays safe inside the CPU Workshop runtime.
"""
from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory
from urllib.parse import quote
from uuid import uuid4

from PIL import Image

from h3_app.errors import H3Error
from h3_app.graph import Graph
from h3_app.jobs import check_cancelled
from h3_app.soundstage.effect_enhancement import revision
from h3_app.soundstage.effect_regions import MASK_FOLDER, classify_region_role
from h3_models import MODEL_SPECS, SOUNDSTAGE_MOEBIUS_MODEL_KEY, SOUNDSTAGE_MOEBIUS_VAE_KEY
from .depth import DEPTH_FOLDER

_LOG = logging.getLogger(__name__)

MOEBIUS_NODE = "H3InpaintMoebius"
PLATE_VERSION = 2
ALGO_VERSION = 1
PLATE_ENGINE = "moebius"
PLATE_SUFFIX = ".moebius1.png"
MANIFEST_SUFFIX = ".moebius1.json"
PLATE_PATTERN = r"([\w-]+\.(?:jpg|jpeg|png))\.[0-9a-f]{16}\.moebius1\.png"
_PLATE_RE = re.compile(PLATE_PATTERN)
_STILL_RE = re.compile(r"[\w-]+\.(?:jpg|jpeg|png)")

_EXCLUDED_ROLES = frozenset({"surface", "opening", "shelter"})
_SERVEABLE_OUTDATED_REASONS = frozenset({
    "segments_added",
    "segments_changed",
    "normal_changed",
    "model_changed",
})
VALID_BATCH_MODES = frozenset({"missing_and_outdated", "outdated", "missing", "all"})
_PLATE_MAX_LONG_EDGE = 1280
_MOEBIUS_CROP_SIZE = 512
_DEFAULT_STEPS = 20
_DEFAULT_CFG = 2.0


class UnsuitableBackground(H3Error):
    """This still has too little depth separation or visible context to fill."""


def is_valid_plate_file(image: str, filename: str) -> bool:
    """Validate that ``filename`` is a canonical Moebius plate for ``image``."""
    match = _PLATE_RE.fullmatch(str(filename or ""))
    return bool(match and match[1] == image)


def plate_filename(image: str, plate_sig: str) -> str:
    if not _STILL_RE.fullmatch(str(image or "")):
        raise H3Error("Invalid still filename for background plate.")
    sig = str(plate_sig or "")[:16].lower()
    if not re.fullmatch(r"[0-9a-f]{16}", sig):
        raise H3Error("Invalid plate signature.")
    return f"{image}.{sig}{PLATE_SUFFIX}"


def manifest_path(folder: Path | str, image: str) -> Path:
    return Path(folder) / DEPTH_FOLDER / f"{image}{MANIFEST_SUFFIX}"


def plate_url(project: str, filename: str) -> str:
    return f"/soundstage/api/video/effect-background?name={quote(project)}&file={quote(filename)}"


_FILE_HASH_CACHE: dict[tuple[str, int, int], str] = {}
_FILE_HASH_CACHE_LIMIT = 4096


def _stat_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _file_content_sig(path: Path) -> str:
    """Return a transfer-portable 16-hex SHA-256 digest of file bytes, cached by (path, mtime_ns, size)."""
    stat = _stat_sig(path)
    if stat is None:
        return ""
    key = (str(path), stat[0], stat[1])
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


def _dilate_circle_exact(mask_bool, radius: float):
    """Exact circular dilation via Euclidean distance transform (mathematically identical, much faster)."""
    from scipy import ndimage

    if not mask_bool.any() or radius <= 0:
        return mask_bool.copy()
    return ndimage.distance_transform_edt(~mask_bool) <= float(radius)


def _hash_payload(payload) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def model_signature() -> str:
    return _hash_payload([
        ALGO_VERSION,
        MODEL_SPECS[SOUNDSTAGE_MOEBIUS_MODEL_KEY].expected_sha256,
        MODEL_SPECS[SOUNDSTAGE_MOEBIUS_VAE_KEY].expected_sha256,
    ])


def plate_input_signature(
    folder: Path | str,
    image: str,
    depth_file: str,
    *,
    normal_file: str | None = None,
    regions: Sequence[dict] | None = None,
) -> dict:
    """Compute transfer-portable content-addressed hashes and combined input signature for a still."""
    root = Path(folder)
    still_sig = _hash_payload([image, _file_content_sig(root / image)])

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
        region_rows.append([
            rid,
            role,
            mask_name,
            m_hash,
            depth_val,
        ])
    region_rows.sort()
    regions_sig = _hash_payload(region_rows)
    mod_sig = model_signature()
    clean_normal = str(normal_file) if normal_file else None
    input_sig = revision([still_sig, str(depth_file), clean_normal or "", regions_sig, mod_sig])[:16]
    return {
        "input_sig": input_sig,
        "still_sig": still_sig,
        "depth_file": str(depth_file),
        "normal_file": clean_normal,
        "regions_sig": regions_sig,
        "regions_count": len(region_rows),
        "model_sig": mod_sig,
    }


def _read_manifest(
    folder: Path,
    image: str,
    *,
    dir_names: Collection[str] | None = None,
) -> dict | None:
    m_name = f"{image}{MANIFEST_SUFFIX}"
    if dir_names is not None and m_name not in dir_names:
        return None
    m_path = folder / DEPTH_FOLDER / m_name
    try:
        data = json.loads(m_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("engine") != PLATE_ENGINE:
        return None
    return data


def _write_manifest(folder: Path, image: str, payload: dict) -> None:
    m_path = manifest_path(folder, image)
    m_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = m_path.with_suffix(f".{uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(m_path)
    finally:
        tmp.unlink(missing_ok=True)


def inspect_plate(
    folder: Path | str,
    image: str,
    depth_file: str | None,
    *,
    normal_file: str | None = None,
    regions: Sequence[dict] | None = None,
    dir_names: Collection[str] | None = None,
) -> dict:
    """Pure-Python status check for a still's Moebius background plate.

    Returns a dict with ``status`` in ``{"disabled", "missing", "outdated", "ready"}``,
    optional ``reason``, ``file`` (safe-to-serve PNG filename or None),
    ``mask_source``, ``regions_count``, ``disabled``, and ``input_sig``.
    """
    root = Path(folder)
    if not depth_file:
        return {
            "status": "missing",
            "reason": None,
            "file": None,
            "mask_source": None,
            "regions_count": 0,
            "disabled": False,
            "input_sig": None,
        }
    sigs = plate_input_signature(root, image, depth_file, normal_file=normal_file, regions=regions)
    meta = _read_manifest(root, image, dir_names=dir_names)
    if meta is None:
        return {
            "status": "missing",
            "reason": None,
            "file": None,
            "mask_source": None,
            "regions_count": 0,
            "disabled": False,
            "input_sig": sigs["input_sig"],
        }
    disabled = bool(meta.get("disabled"))
    png_name = str(meta.get("png") or "")
    has_png = False
    if is_valid_plate_file(image, png_name):
        if dir_names is not None:
            has_png = png_name in dir_names
        else:
            has_png = (root / DEPTH_FOLDER / png_name).is_file()

    if disabled:
        return {
            "status": "disabled",
            "reason": None,
            "file": None,
            "mask_source": meta.get("mask_source"),
            "regions_count": int(meta.get("regions_count") or 0),
            "disabled": True,
            "input_sig": sigs["input_sig"],
        }
    if not has_png:
        return {
            "status": "missing",
            "reason": None,
            "file": None,
            "mask_source": meta.get("mask_source"),
            "regions_count": int(meta.get("regions_count") or 0),
            "disabled": False,
            "input_sig": sigs["input_sig"],
        }

    reason = None
    manifest_ver = int(meta.get("version") or 0)
    if manifest_ver == 1:
        # v1 manifests hashed filesystem mtime_ns; validate transfer-invariant fields instead.
        if meta.get("depth_file") != sigs["depth_file"]:
            reason = "depth_changed"
        elif (meta.get("normal_file") or None) != sigs["normal_file"]:
            reason = "normal_changed"
        elif meta.get("model_sig") != sigs["model_sig"]:
            reason = "model_changed"
        elif int(meta.get("regions_count") or 0) != sigs["regions_count"]:
            prev_count = int(meta.get("regions_count") or 0)
            reason = "segments_added" if (prev_count == 0 and sigs["regions_count"] > 0) else "segments_changed"
    elif meta.get("still_sig") != sigs["still_sig"]:
        reason = "still_changed"
    elif meta.get("depth_file") != sigs["depth_file"]:
        reason = "depth_changed"
    elif meta.get("regions_sig") != sigs["regions_sig"]:
        prev_count = int(meta.get("regions_count") or 0)
        reason = "segments_added" if (prev_count == 0 and sigs["regions_count"] > 0) else "segments_changed"
    elif (meta.get("normal_file") or None) != sigs["normal_file"]:
        reason = "normal_changed"
    elif meta.get("model_sig") != sigs["model_sig"]:
        reason = "model_changed"

    if reason is not None:
        serveable = png_name if reason in _SERVEABLE_OUTDATED_REASONS else None
        return {
            "status": "outdated",
            "reason": reason,
            "file": serveable,
            "mask_source": meta.get("mask_source"),
            "regions_count": int(meta.get("regions_count") or 0),
            "disabled": False,
            "input_sig": sigs["input_sig"],
        }

    return {
        "status": "ready",
        "reason": None,
        "file": png_name,
        "mask_source": meta.get("mask_source"),
        "regions_count": int(meta.get("regions_count") or 0),
        "disabled": False,
        "input_sig": sigs["input_sig"],
    }


def prepare(services) -> None:
    if services is None:
        raise H3Error("Open Soundstage in Studio to generate Moebius 3D backgrounds.")
    info = services.execution.object_info()
    if MOEBIUS_NODE not in info:
        raise H3Error(f"Update ComfyUI and the bundled H3 nodes for Moebius ({MOEBIUS_NODE} missing).")
    services.models.ensure_model_keys((SOUNDSTAGE_MOEBIUS_MODEL_KEY, SOUNDSTAGE_MOEBIUS_VAE_KEY))


def _decode_normal_map(normal: Image.Image | None, size: tuple[int, int]):
    """Return (unit_xyz float32[H,W,3], valid bool[H,W]) or (None, None)."""
    if normal is None:
        return None, None
    import numpy as np

    rgba = np.asarray(normal.convert("RGBA").resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    valid = rgba[..., 3] > 128.0
    xyz = np.empty((*rgba.shape[:2], 3), dtype=np.float32)
    xyz[..., 0] = rgba[..., 0] / 255.0 * 2.0 - 1.0
    xyz[..., 1] = rgba[..., 1] / 255.0 * 2.0 - 1.0
    xyz[..., 2] = -np.maximum(1e-3, rgba[..., 2] / 255.0)
    norms = np.linalg.norm(xyz, axis=-1, keepdims=True)
    xyz = xyz / np.maximum(norms, 1e-5)
    return xyz, valid


def _depth_normal_cliffs(d, normal_xyz, normal_valid):
    """Detect near-side pixels adjacent to sharp inverse-depth (and optional normal) discontinuities."""
    import numpy as np
    from scipy import ndimage

    d_max = ndimage.maximum_filter(d, size=5)
    d_min = ndimage.minimum_filter(d, size=5)
    jump = d_max - d_min
    is_cliff = jump >= 0.14
    near_side = is_cliff & (d >= d_min + jump * 0.55)
    if normal_xyz is not None and normal_valid is not None and near_side.any():
        # Verify surface normal discontinuity where both sides have valid MoGe-3 normals.
        n_avg = np.stack([ndimage.uniform_filter(normal_xyz[..., c], size=5) for c in range(3)], axis=-1)
        n_len = np.linalg.norm(n_avg, axis=-1, keepdims=True)
        n_avg = n_avg / np.maximum(n_len, 1e-5)
        cos_sim = np.sum(normal_xyz * n_avg, axis=-1)
        both_valid = normal_valid & ndimage.minimum_filter(normal_valid.astype(np.uint8), size=5).astype(bool)
        # Keep very strong depth cliffs (>= 0.24) unconditionally; moderate cliffs (0.14..0.24) require normal break.
        strong = jump >= 0.24
        normal_break = (1.0 - cos_sim) >= 0.04
        near_side &= strong | (~both_valid) | normal_break
    return near_side


def build_occluder_mask(
    still: Image.Image,
    depth: Image.Image,
    *,
    normal: Image.Image | None = None,
    regions: Sequence[dict] | None = None,
    mask_dir: Path | None = None,
):
    """Build ``(raw_occluder_bool, dilated_bool, mask_source, used_region_ids)`` at working resolution."""
    import numpy as np
    from scipy import ndimage

    scale = min(1.0, _PLATE_MAX_LONG_EDGE / max(1, max(still.size)))
    w, h = (max(1, round(dim * scale)) for dim in still.size)
    if min(w, h) < 32:
        raise UnsuitableBackground("The still is too narrow for AI reconstruction.")

    packed = np.asarray(depth.convert("RGB"), dtype=np.float32)
    inverse = (packed[..., 0] * 256.0 + packed[..., 1]) / 65535.0
    d = np.asarray(Image.fromarray(inverse).resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
    normal_xyz, normal_valid = _decode_normal_map(normal, (w, h))

    # Load SAM 3.1 masks if provided.
    sam_candidates: list[tuple[str, str, str, object]] = []
    excluded_union = np.zeros((h, w), dtype=bool)
    if regions and mask_dir is not None:
        m_root = Path(mask_dir)
        for region in regions:
            if not isinstance(region, dict):
                continue
            m_name = str(region.get("mask") or "")
            if not m_name:
                continue
            m_path = m_root / m_name
            if not m_path.is_file():
                continue
            try:
                with Image.open(m_path) as m_img:
                    alpha = m_img.getchannel("A") if "A" in m_img.getbands() else m_img.convert("L")
                    mask_arr = np.asarray(alpha.resize((w, h), Image.Resampling.NEAREST), dtype=np.uint8) >= 128
            except OSError:
                continue
            if not mask_arr.any():
                continue
            role = str(region.get("role") or "") or classify_region_role(region.get("label"))
            if role in _EXCLUDED_ROLES:
                excluded_union |= mask_arr
                continue
            sam_candidates.append((str(region.get("id") or ""), role, str(region.get("depth_band") or ""), mask_arr))

    raw_occluder = np.zeros((h, w), dtype=bool)
    used_ids: list[str] = []
    dilate_radius = max(9, round(max(w, h) * 0.018))

    if sam_candidates:
        prepared: list[tuple[str, str, str, object, float, float]] = []
        for rid, role, depth_band, mask_arr in sam_candidates:
            area_frac = float(mask_arr.mean())
            if area_frac < 0.001 or area_frac > 0.72:
                continue
            d_in = float(np.median(d[mask_arr]))
            prepared.append((rid, role, depth_band, mask_arr, area_frac, d_in))

        ring_outer = max(14, round(max(w, h) * 0.024))
        ring_inner = max(3, round(max(w, h) * 0.004))
        for idx, (rid, role, depth_band, mask_arr, _area_frac, d_in) in enumerate(prepared):
            blockers = np.zeros((h, w), dtype=bool)
            for j, (_orid, _orole, _oband, other_mask, _oarea, d_other) in enumerate(prepared):
                if j == idx or d_other >= d_in - 0.03:
                    blockers |= other_mask
            dist = ndimage.distance_transform_edt(~mask_arr)
            ring = (dist > ring_inner) & (dist <= ring_outer) & (~blockers)
            if not ring.any():
                ring = (dist > 0) & (dist <= ring_outer) & (~blockers)
            if not ring.any():
                ring = (dist > 0) & (dist <= ring_outer)
            if not ring.any():
                continue
            d_ring_far = float(np.percentile(d[ring], 25))
            jump_abs = d_in - d_ring_far
            jump_rel = jump_abs / max(d_in, 1e-4)
            if (
                jump_abs >= 0.06
                or (depth_band == "foreground" and jump_abs >= 0.035)
                or (role in {"character", "object"} and jump_abs >= 0.02 and jump_rel >= 0.35)
            ):
                raw_occluder |= mask_arr
                used_ids.append(rid)

        cliffs = _depth_normal_cliffs(d, normal_xyz, normal_valid)
        cliffs &= (~excluded_union)
        # Keep only unsegmented cliff islands that have meaningful area so noise specks don't spawn extra crops.
        labels, num = ndimage.label(cliffs)
        if num:
            counts = np.bincount(labels.ravel())
            min_island = max(32, round(w * h * 0.0005))
            raw_occluder |= (labels > 0) & (counts[labels] >= min_island)
        mask_source = "sam+depth+normal"
    else:
        hist = np.bincount(np.rint(np.clip(d, 0.0, 1.0) * 255.0).astype(int).ravel(), minlength=256)
        mass = hist.cumsum() / d.size
        moment = (hist * np.arange(256)).cumsum() / d.size
        score = (moment[-1] * mass - moment) ** 2 / np.maximum(mass * (1.0 - mass), 1e-9)
        near = d > (int(score.argmax()) + 0.5) / 255.0
        if not 0.005 <= near.mean() <= 0.68 or d[near].mean() - d[~near].mean() < 0.08:
            raise UnsuitableBackground("No distinct foreground to reconstruct. Use the standard 3D Look fill.")
        labels, _ = ndimage.label(near)
        min_island = max(32, round(w * h * 0.0006))
        near &= np.bincount(labels.ravel())[labels] >= min_island
        raw_occluder = near
        mask_source = "depth+normal"

    if not raw_occluder.any():
        raise UnsuitableBackground("No foreground occluder found to reconstruct. Use the standard 3D Look fill.")

    # Halo-safe exact circular dilation via Euclidean distance transform.
    dilated = _dilate_circle_exact(raw_occluder, dilate_radius)
    if float(dilated.mean()) > 0.80:
        raise UnsuitableBackground("Insufficient visible background for Moebius. Use the standard 3D Look fill.")

    return raw_occluder, dilated, mask_source, used_ids


def _merge_boxes(boxes: list[tuple[int, int, int, int]], pad: int) -> list[tuple[int, int, int, int]]:
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        out: list[tuple[int, int, int, int]] = []
        while merged:
            ax0, ay0, ax1, ay1 = merged.pop(0)
            i = 0
            while i < len(merged):
                bx0, by0, bx1, by1 = merged[i]
                if not (ax1 + pad < bx0 or bx1 + pad < ax0 or ay1 + pad < by0 or by1 + pad < ay0):
                    ax0, ay0 = min(ax0, bx0), min(ay0, by0)
                    ax1, ay1 = max(ax1, bx1), max(ay1, by1)
                    merged.pop(i)
                    changed = True
                    continue
                i += 1
            out.append((ax0, ay0, ax1, ay1))
        merged = out
    return merged


def plan_inpaint_crops(dilated_mask) -> list[dict]:
    """Plan square context crops covering every connected region of ``dilated_mask``.

    Each entry is ``{"box": (x0, y0, x1, y1), "padded": bool}`` where ``padded=True``
    means the whole frame is mirror-padded to a square (for very large foregrounds).
    """
    import numpy as np
    from scipy import ndimage

    h, w = dilated_mask.shape
    min_side = min(w, h)
    labels, num = ndimage.label(dilated_mask)
    if num == 0:
        return []
    slices = ndimage.find_objects(labels)
    raw_boxes: list[tuple[int, int, int, int]] = []
    for slc in slices:
        if slc is None:
            continue
        sy, sx = slc
        raw_boxes.append((sx.start, sy.start, sx.stop, sy.stop))
    boxes = _merge_boxes(raw_boxes, pad=max(16, round(max(w, h) * 0.02)))

    crops: list[dict] = []
    for x0, y0, x1, y1 in boxes:
        bw, bh = x1 - x0, y1 - y0
        if max(bw, bh) > min_side * 0.85:
            return [{"box": (0, 0, w, h), "padded": True}]
        side = int(max(min(min_side, max(256, round(max(bw, bh) * 2.0))), max(bw, bh)))
        cx = (x0 + x1) // 2
        cy = (y0 + y1) // 2
        sx0 = max(0, min(w - side, cx - side // 2))
        sy0 = max(0, min(h - side, cy - side // 2))
        crop_mask = dilated_mask[sy0:sy0 + side, sx0:sx0 + side]
        if float(crop_mask.mean()) > 0.65:
            return [{"box": (0, 0, w, h), "padded": True}]
        crops.append({"box": (sx0, sy0, sx0 + side, sy0 + side), "padded": False})
    return crops


def _color_compensate(original_rgb, fill_rgb, mask_bool):
    """Gently match the inpainted region's mean/std to the surrounding unmasked context."""
    import numpy as np

    unmasked = ~mask_bool
    if not mask_bool.any() or unmasked.sum() < 32:
        return fill_rgb
    out = fill_rgb.astype(np.float32, copy=True)
    for c in range(3):
        orig_ctx = original_rgb[..., c][unmasked]
        fill_ctx = fill_rgb[..., c][unmasked]
        src_std = float(fill_ctx.std())
        dst_std = float(orig_ctx.std())
        if src_std < 1e-3 or dst_std < 1e-3:
            shift = float(orig_ctx.mean() - fill_ctx.mean())
            out[..., c] = out[..., c] + np.clip(shift, -24.0, 24.0)
            continue
        gain = float(np.clip(dst_std / src_std, 0.85, 1.18))
        out[..., c] = (out[..., c] - float(fill_ctx.mean())) * gain + float(orig_ctx.mean())
    return np.clip(out, 0.0, 255.0)


def _run_moebius_crops(
    crop_images: list[Image.Image],
    crop_masks: list[Image.Image],
    services,
    runtime,
    *,
    steps: int = _DEFAULT_STEPS,
    cfg: float = _DEFAULT_CFG,
    seed: int = 0,
) -> list[Image.Image]:
    """Execute one batched ComfyUI ``H3InpaintMoebius`` prompt using solid RGB white-on-black masks."""
    if not crop_images:
        return []
    client = uuid4().hex
    output_folder = Path(runtime.output_dir) / "h3" / "soundstage_moebius" / client
    with TemporaryDirectory() as stage_tmp:
        scratch = Path(stage_tmp)
        staged_imgs = []
        staged_masks = []
        for idx, (c_img, c_msk) in enumerate(zip(crop_images, crop_masks, strict=True)):
            img_path = scratch / f"img_{idx:03d}.png"
            msk_path = scratch / f"msk_{idx:03d}.png"
            c_img.convert("RGB").save(img_path, format="PNG")
            c_msk.convert("L").convert("RGB").save(msk_path, format="PNG")
            staged_imgs.append(services.media.stage_file(str(img_path), "soundstage_moebius", reuse=False))
            staged_masks.append(services.media.stage_file(str(msk_path), "soundstage_moebius", reuse=False))

        graph = Graph()
        img_node = graph.add("LoadImage", image=staged_imgs[0])
        msk_node = graph.add("LoadImage", image=staged_masks[0])
        for s_img in staged_imgs[1:]:
            nxt = graph.add("LoadImage", image=s_img)
            img_node = graph.add("ImageBatch", image1=Graph.out(img_node), image2=Graph.out(nxt))
        for s_msk in staged_masks[1:]:
            nxt = graph.add("LoadImage", image=s_msk)
            msk_node = graph.add("ImageBatch", image1=Graph.out(msk_node), image2=Graph.out(nxt))
        mask_tensor = graph.add("ImageToMask", image=Graph.out(msk_node), channel="red")
        node = graph.add(
            MOEBIUS_NODE,
            image=Graph.out(img_node),
            mask=Graph.out(mask_tensor),
            model_name=MODEL_SPECS[SOUNDSTAGE_MOEBIUS_MODEL_KEY].local_name,
            vae_name=MODEL_SPECS[SOUNDSTAGE_MOEBIUS_VAE_KEY].local_name,
            steps=int(steps),
            cfg=float(cfg),
            seed=int(seed),
            filename_prefix=f"h3/soundstage_moebius/{client}/crop",
        )
        try:
            prompt = services.execution.submit_prompt(graph.nodes, client)
            for _ in services.execution.poll_comfy_progress(prompt, graph.nodes):
                check_cancelled()
            history = services.execution.wait_for_history(prompt)
            outputs = (history.get("outputs", {}).get(node) or {}).get("images", [])
            if len(outputs) != len(crop_images):
                raise H3Error("Moebius returned an unexpected number of crop images.")
            results: list[Image.Image] = []
            for entry in outputs:
                out_path = output_folder / Path(entry["filename"]).name
                if not out_path.is_file():
                    raise H3Error("Moebius output file was missing.")
                with Image.open(out_path) as out_im:
                    results.append(out_im.convert("RGB").copy())
            return results
        finally:
            if output_folder.is_dir():
                for asset in output_folder.glob("*.png"):
                    asset.unlink(missing_ok=True)
                try:
                    output_folder.rmdir()
                except OSError:
                    pass


def reconstruct(
    still: Image.Image,
    depth: Image.Image,
    *,
    normal: Image.Image | None = None,
    regions: Sequence[dict] | None = None,
    mask_dir: Path | None = None,
    services=None,
    runtime=None,
    inpaint_fn: Callable[[list[Image.Image], list[Image.Image]], list[Image.Image]] | None = None,
    steps: int = _DEFAULT_STEPS,
    cfg: float = _DEFAULT_CFG,
    seed: int = 0,
) -> tuple[Image.Image, str, list[str]]:
    """Reconstruct a full-aspect RGBA clean background plate via crop-tiled Moebius.

    Returns ``(plate_rgba, mask_source, used_region_ids)``.
    """
    import numpy as np
    from scipy import ndimage

    raw_occluder, dilated, mask_source, used_ids = build_occluder_mask(
        still, depth, normal=normal, regions=regions, mask_dir=mask_dir
    )
    h, w = dilated.shape
    base_rgb = np.asarray(still.convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32)
    crops = plan_inpaint_crops(dilated)
    if not crops:
        raise UnsuitableBackground("No occluder region found for Moebius reconstruction.")

    crop_images: list[Image.Image] = []
    crop_masks: list[Image.Image] = []
    crop_meta: list[dict] = []
    for spec in crops:
        x0, y0, x1, y1 = spec["box"]
        if spec["padded"]:
            cw, ch = w, h
            side = max(cw, ch)
            px = (side - cw) // 2
            py = (side - ch) // 2
            pad = ((py, side - py - ch), (px, side - px - cw))
            c_rgb = np.pad(base_rgb, (*pad, (0, 0)), mode="reflect").clip(0, 255).astype(np.uint8)
            c_msk = np.pad(dilated, pad, mode="reflect").astype(np.uint8) * 255
            crop_meta.append({**spec, "side": side, "px": px, "py": py, "cw": cw, "ch": ch})
        else:
            c_rgb = base_rgb[y0:y1, x0:x1].clip(0, 255).astype(np.uint8)
            c_msk = dilated[y0:y1, x0:x1].astype(np.uint8) * 255
            crop_meta.append({**spec, "side": x1 - x0})
        crop_images.append(Image.fromarray(c_rgb, mode="RGB").resize((_MOEBIUS_CROP_SIZE, _MOEBIUS_CROP_SIZE), Image.Resampling.LANCZOS))
        crop_masks.append(Image.fromarray(c_msk, mode="L").resize((_MOEBIUS_CROP_SIZE, _MOEBIUS_CROP_SIZE), Image.Resampling.NEAREST))

    if inpaint_fn is not None:
        fills = inpaint_fn(crop_images, crop_masks)
    else:
        if services is None or runtime is None:
            raise H3Error("Moebius background reconstruction requires GPU Studio services.")
        fills = _run_moebius_crops(crop_images, crop_masks, services, runtime, steps=steps, cfg=cfg, seed=seed)

    if len(fills) != len(crop_meta):
        raise H3Error("Moebius returned an unexpected number of crop images.")

    plate_rgb = base_rgb.copy()
    for meta, fill_im in zip(crop_meta, fills, strict=True):
        x0, y0, x1, y1 = meta["box"]
        if meta["padded"]:
            side, px, py, cw, ch = meta["side"], meta["px"], meta["py"], meta["cw"], meta["ch"]
            full_fill = np.asarray(fill_im.convert("RGB").resize((side, side), Image.Resampling.LANCZOS), dtype=np.float32)
            crop_fill = full_fill[py:py + ch, px:px + cw]
            crop_orig = base_rgb
            crop_mask = dilated
        else:
            side = meta["side"]
            crop_fill = np.asarray(fill_im.convert("RGB").resize((side, side), Image.Resampling.LANCZOS), dtype=np.float32)
            crop_orig = base_rgb[y0:y1, x0:x1]
            crop_mask = dilated[y0:y1, x0:x1]
        comp = _color_compensate(crop_orig, crop_fill, crop_mask)
        blend_alpha = ndimage.gaussian_filter(crop_mask.astype(np.float32), sigma=1.5)[..., None]
        plate_rgb[y0:y1, x0:x1] = plate_rgb[y0:y1, x0:x1] * (1.0 - blend_alpha) + comp * blend_alpha

    # Soft validity matte in alpha (slightly wider than raw occluder so edges blend seamlessly).
    alpha_r = max(5, round(max(w, h) * 0.012))
    alpha_matte = ndimage.gaussian_filter(_dilate_circle_exact(raw_occluder, alpha_r).astype(np.float32), sigma=2.0)

    out = Image.fromarray(np.clip(plate_rgb, 0.0, 255.0).round().astype(np.uint8), mode="RGB")
    out.putalpha(Image.fromarray(np.clip(alpha_matte * 255.0, 0.0, 255.0).round().astype(np.uint8), mode="L"))
    return out, mask_source, used_ids


def _cleanup_old_plates(folder: Path, image: str, keep_name: str) -> None:
    depth_dir = folder / DEPTH_FOLDER
    for path in depth_dir.glob(f"{image}.*{PLATE_SUFFIX}"):
        if path.name != keep_name and is_valid_plate_file(image, path.name):
            path.unlink(missing_ok=True)


def set_enabled(
    folder: Path | str,
    image: str,
    depth_file: str,
    enabled: bool,
    stopped,
    *,
    services=None,
    runtime=None,
    normal_file: str | None = None,
    regions: Sequence[dict] | None = None,
    force: bool = False,
    prepared: bool = False,
    inpaint_fn=None,
) -> dict:
    """Enable, disable, or regenerate a still's Moebius background plate."""
    root = Path(folder)
    if not _STILL_RE.fullmatch(str(image or "")) or not str(depth_file or "").endswith(".depth.png"):
        raise H3Error("Invalid depth map for this still.")
    if stopped():
        return inspect_plate(root, image, depth_file, normal_file=normal_file, regions=regions)

    meta = _read_manifest(root, image)
    sigs = plate_input_signature(root, image, depth_file, normal_file=normal_file, regions=regions)
    if not enabled:
        if meta is not None:
            meta["disabled"] = True
            _write_manifest(root, image, meta)
        else:
            _write_manifest(root, image, {
                "version": PLATE_VERSION,
                "engine": PLATE_ENGINE,
                "png": "",
                **sigs,
                "mask_source": None,
                "region_ids": [],
                "disabled": True,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })
        return inspect_plate(root, image, depth_file, normal_file=normal_file, regions=regions)

    # Fast re-enable path when an existing plate is still up to date (no GPU required).
    if not force and meta is not None and meta.get("disabled") and meta.get("input_sig") == sigs["input_sig"]:
        png_name = str(meta.get("png") or "")
        if is_valid_plate_file(image, png_name) and (root / DEPTH_FOLDER / png_name).is_file():
            meta["disabled"] = False
            _write_manifest(root, image, meta)
            return inspect_plate(root, image, depth_file, normal_file=normal_file, regions=regions)

    if not force:
        current = inspect_plate(root, image, depth_file, normal_file=normal_file, regions=regions)
        if current["status"] == "ready":
            return current

    if inpaint_fn is None and not prepared:
        prepare(services)

    normal_path = (root / ".effect-normals" / normal_file) if normal_file else None
    with Image.open(root / image) as still, Image.open(root / DEPTH_FOLDER / depth_file) as depth:
        normal_im = None
        try:
            if normal_path is not None and normal_path.is_file():
                normal_im = Image.open(normal_path)
            plate, mask_source, used_ids = reconstruct(
                still,
                depth,
                normal=normal_im,
                regions=regions,
                mask_dir=root / MASK_FOLDER,
                services=services,
                runtime=runtime,
                inpaint_fn=inpaint_fn,
            )
        finally:
            if normal_im is not None:
                normal_im.close()

    if stopped():
        return inspect_plate(root, image, depth_file, normal_file=normal_file, regions=regions)

    dest_name = plate_filename(image, sigs["input_sig"])
    dest = root / DEPTH_FOLDER / dest_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(f".{uuid4().hex[:8]}.tmp")
    try:
        plate.save(temp, format="PNG", compress_level=1)
        if not stopped():
            temp.replace(dest)
            _write_manifest(root, image, {
                "version": PLATE_VERSION,
                "engine": PLATE_ENGINE,
                "png": dest_name,
                **sigs,
                "mask_source": mask_source,
                "region_ids": used_ids,
                "disabled": False,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })
            _cleanup_old_plates(root, image, dest_name)
    finally:
        temp.unlink(missing_ok=True)

    return inspect_plate(root, image, depth_file, normal_file=normal_file, regions=regions)


def generate_batch(
    folder: Path | str,
    items: Sequence[dict],
    services,
    runtime,
    run,
    *,
    mode: str = "missing_and_outdated",
    include_disabled: bool = False,
    inpaint_fn=None,
) -> dict:
    """Generate or refresh Moebius background plates for unique stills matching ``mode``.

    ``mode`` must be one of ``"missing_and_outdated"``, ``"outdated"``, ``"missing"``, or ``"all"``.
    """
    if mode not in VALID_BATCH_MODES:
        raise H3Error(f"Unsupported background batch mode: {mode}")
    root = Path(folder)
    targets: dict[tuple[str, str, str], dict] = {}
    for item in items:
        depth = item.get("depth_file")
        image = item.get("image")
        if not depth or not image or item.get("mode") == "motion":
            continue
        normal = item.get("normal_file")
        regions = item.get("regions")
        status_info = inspect_plate(root, image, depth, normal_file=normal, regions=regions)
        st = status_info["status"]
        if st == "disabled" and not include_disabled:
            continue
        should_run = (
            mode == "all"
            or (mode == "missing" and st == "missing")
            or (mode == "outdated" and st == "outdated")
            or (mode == "missing_and_outdated" and st in ("missing", "outdated"))
        )
        if not should_run:
            continue
        key = (image, depth, status_info["input_sig"] or "")
        targets.setdefault(key, {
            "image": image,
            "depth_file": depth,
            "normal_file": normal,
            "regions": regions,
            "was_outdated": st == "outdated",
        })

    if not targets:
        msg = "All 3D backgrounds are already up to date." if mode == "outdated" else "No 3D backgrounds need updating."
        if run is not None:
            run.status = msg
        return {"ready": 0, "refreshed": 0, "skipped": 0, "total": 0}

    if inpaint_fn is None:
        prepare(services)

    ready = refreshed = skipped = 0
    total = len(targets)
    for idx, spec in enumerate(targets.values(), 1):
        if run is not None and run.stop_requested:
            break
        if run is not None:
            verb = "Refreshing" if spec["was_outdated"] else "Reconstructing"
            run.status = f"{verb} 3D background {idx} of {total} (Moebius)…"
        try:
            set_enabled(
                root,
                spec["image"],
                spec["depth_file"],
                True,
                (lambda: run.stop_requested) if run is not None else (lambda: False),
                services=services,
                runtime=runtime,
                normal_file=spec["normal_file"],
                regions=spec["regions"],
                force=True,
                prepared=True,
                inpaint_fn=inpaint_fn,
            )
        except UnsuitableBackground:
            skipped += 1
            continue
        if run is None or not run.stop_requested:
            if spec["was_outdated"]:
                refreshed += 1
            else:
                ready += 1

    parts = []
    if ready:
        parts.append(f"Generated {ready} 3D background{'s' if ready != 1 else ''}")
    if refreshed:
        parts.append(f"Refreshed {refreshed} outdated background{'s' if refreshed != 1 else ''}")
    if not parts:
        parts.append("No 3D backgrounds were generated")
    summary = ". ".join(parts) + "."
    if skipped:
        summary += f" Kept standard fill on {skipped} still{'s' if skipped != 1 else ''} with insufficient depth or context."
    if run is not None and run.stop_requested:
        summary = "Interrupted. " + summary
    if run is not None:
        run.status = summary
    return {"ready": ready, "refreshed": refreshed, "skipped": skipped, "total": total}
