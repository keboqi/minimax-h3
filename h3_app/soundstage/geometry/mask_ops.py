"""Shared depth/mask loading, atomic JSON persistence, and connected-foreground ops.

Used by both ``layers.py`` (2.5D WebP depth-layer splitting) and ``segment_audit.py``
(geometric truncation/spill auditing & deterministic depth-guided refinement) so both
modules apply identical thresholds, ledge exclusion, and runaway-bridge guards.

Heavy imports (``numpy``, ``scipy``) stay lazy inside functions so importing this
module remains instant in lightweight runtimes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

from PIL import Image

from h3_app.imaging import edge_matte as _matte
from .depth import DEPTH_FOLDER


def atomic_write_json(target: Path | str, payload: dict, *, indent: int = 2, ensure_ascii: bool = True) -> Path:
    dest = Path(target)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=indent, ensure_ascii=ensure_ascii), encoding="utf-8")
        os.replace(tmp, dest)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dest


def load_depth_norm(folder: Path | str, depth_file: str | None, size_wh: tuple[int, int]):
    """Load a 16-bit RG-packed or 8-bit depth PNG as float32 ``[0, 1]`` resized to ``size_wh``."""
    import numpy as np

    if not depth_file:
        return None
    dpath = Path(folder) / DEPTH_FOLDER / str(depth_file)
    if not dpath.is_file():
        return None
    W, H = size_wh
    with Image.open(dpath) as im:
        da = np.array(im)
    if da.ndim == 3 and da.shape[2] >= 2:
        d_norm = (da[..., 0].astype(np.float32) * 256.0 + da[..., 1].astype(np.float32)) / 65535.0
    else:
        d_norm = da.astype(np.float32) / 255.0
    if d_norm.shape != (H, W):
        d_norm = np.array(
            Image.fromarray((np.clip(d_norm, 0.0, 1.0) * 65535.0).astype(np.uint16)).resize((W, H), Image.BILINEAR),
            dtype=np.float32,
        ) / 65535.0
    return np.clip(d_norm, 0.0, 1.0).astype(np.float32)


def load_mask_bool(mask_path: Path | str, size_wh: tuple[int, int], *, threshold: int = 128):
    """Load an RGBA/L/RGB mask PNG as a boolean array ``>= threshold`` resized to ``size_wh``."""
    import numpy as np

    W, H = size_wh
    with Image.open(mask_path) as im:
        arr = np.array(im)
    a = arr[..., 3] if (arr.ndim == 3 and arr.shape[2] == 4) else (arr if arr.ndim == 2 else arr[..., 0])
    if a.shape != (H, W):
        a = np.array(Image.fromarray(a).resize((W, H), Image.BILINEAR))
    return a >= int(threshold)


def find_bottom_ledges(d_norm, hero_ref_d: float, total_px: float, height: int, *, exclude_mask=None):
    """Detect disconnected ultra-near bottom-frame ledges (e.g. balconies, podiums, desks)."""
    import numpy as np
    from scipy import ndimage

    ledge_thresh = max(float(hero_ref_d) + 0.20, 0.56)
    ultra_near = d_norm > ledge_thresh
    if exclude_mask is not None:
        ultra_near = ultra_near & (~exclude_mask)
    ledges = np.zeros(d_norm.shape, dtype=bool)
    reasons: list[str] = []
    if ultra_near.sum() < total_px * 0.015:
        return ledges, reasons
    lbl, n = ndimage.label(ultra_near)
    for idx in range(1, n + 1):
        comp = lbl == idx
        if comp.sum() < total_px * 0.015:
            continue
        ys, _ = np.where(comp)
        if ys.mean() >= height * 0.68:
            ledges |= comp
            reasons.append(f"ledge(>{ledge_thresh:.2f},cov={comp.mean():.3f})")
    return ledges, reasons


def expand_connected_foreground(
    d_norm,
    seed_mask,
    *,
    exclude_mask,
    thresh: float,
    tight_thresh: float,
    total_px: float,
    max_halo_px: int = 96,
    cv2=None,
):
    """Grow ``seed_mask`` through 4-connected ``d_norm > thresh`` pixels with runaway-bridge guards."""
    import numpy as np
    from scipy import ndimage

    def _grow(t: float, cap=None):
        cand = (d_norm > t) & (~exclude_mask)
        if cap is not None:
            cand &= cap
        cand |= seed_mask & (~exclude_mask)
        lbl, _ = ndimage.label(cand)
        keep = set(np.unique(lbl[seed_mask & cand])) - {0}
        return np.isin(lbl, list(keep)) | seed_mask

    seed_px = float(seed_mask.sum())
    max_px = max(seed_px * 2.5, seed_px + total_px * 0.16)
    grown = _grow(thresh)
    if grown.mean() > 0.85 or grown.sum() > max_px:
        t_tight = max(float(thresh), float(tight_thresh))
        grown = _grow(t_tight)
        if grown.mean() > 0.85 or grown.sum() > max_px:
            halo = _matte.dilate_ellipse(seed_mask, max_halo_px, cv2)
            grown = _grow(t_tight, cap=halo)
    return grown
