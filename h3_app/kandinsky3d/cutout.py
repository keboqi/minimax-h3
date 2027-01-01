"""Pure-CPU foreground inspection, clean/checkerboard RGBA matting, and SAM 3.1 mask merging."""

from __future__ import annotations

import base64
from collections import deque
from io import BytesIO
from pathlib import Path
from typing import Any

from h3_app.errors import H3Error


def pil_has_meaningful_alpha(img) -> bool:
    import numpy as np

    if img.mode not in ("RGBA", "LA", "PA") and "transparency" not in img.info:
        return False
    alpha = np.asarray(img.convert("RGBA").getchannel("A"), dtype=np.uint8)
    return bool(alpha.size > 0 and alpha.min() < 250 and alpha.max() > 5)


def image_has_alpha(image_path: Path) -> bool:
    from PIL import Image

    with Image.open(image_path) as im:
        return pil_has_meaningful_alpha(im)


def load_mask_bytes(mask_path: Path | str | None, mask_bytes: bytes | None) -> bytes | None:
    if mask_bytes is not None:
        return mask_bytes
    if mask_path is None:
        return None
    mp = Path(mask_path).resolve()
    if not mp.is_file():
        raise H3Error(f"Mask image not found: {mp}")
    return mp.read_bytes()


def _flood_fill_border(bg_cand) -> Any:
    """Return boolean mask of pixels in `bg_cand` 4-connected to the image perimeter."""
    import numpy as np

    try:
        from scipy import ndimage

        labeled, _ = ndimage.label(bg_cand)
        border_labels = np.unique(np.concatenate([labeled[0, :], labeled[-1, :], labeled[:, 0], labeled[:, -1]]))
        border_labels = border_labels[border_labels > 0]
        return np.isin(labeled, border_labels) if border_labels.size else np.zeros_like(bg_cand, dtype=bool)
    except Exception:
        pass

    h, w = bg_cand.shape
    bg_conn = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    seeds = [(0, x) for x in range(w)] + [(h - 1, x) for x in range(w)] + [(y, 0) for y in range(h)] + [(y, w - 1) for y in range(h)]
    for sy, sx in seeds:
        if bg_cand[sy, sx] and not bg_conn[sy, sx]:
            bg_conn[sy, sx] = True
            q.append((sy, sx))
    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and bg_cand[ny, nx] and not bg_conn[ny, nx]:
                bg_conn[ny, nx] = True
                q.append((ny, nx))
    return bg_conn


def _fit_checkerboard_axis(strips_is_c1) -> tuple[float, float, float] | None:
    """Fit `(accuracy, tile_period, phase_offset)` for a 1D checkerboard border strip."""
    import numpy as np

    runs: list[int] = []
    for strip in strips_is_c1:
        changes = np.flatnonzero(strip[1:] != strip[:-1]) + 1
        pts = np.concatenate(([0], changes, [len(strip)]))
        lengths = np.diff(pts)
        if len(lengths) > 2:
            runs.extend(int(x) for x in lengths[1:-1])
    if not runs:
        return None
    med_tile = float(np.median(runs))
    max_tile = max(96.0, float(max(len(s) for s in strips_is_c1)) * 0.12)
    if med_tile < 2.0 or med_tile > max_tile:
        return None

    ref = strips_is_c1[0]
    coords = np.arange(len(ref), dtype=np.float32)
    best = (-1.0, med_tile, 0.0)
    for period in np.linspace(max(2.0, med_tile - 1.5), med_tile + 1.5, 49):
        for off in np.linspace(0.0, 2.0 * period, 32, endpoint=False):
            pred = (np.floor((coords + off) / period).astype(np.int64) & 1) == 0
            acc = float((pred == ref).mean())
            if acc > best[0]:
                best = (acc, float(period), float(off))
    _, bp, bo = best
    for period in np.linspace(max(2.0, bp - 0.16), bp + 0.16, 49):
        for off in np.linspace(bo - 0.5, bo + 0.5, 33):
            pred = (np.floor((coords + off) / period).astype(np.int64) & 1) == 0
            acc = float((pred == ref).mean())
            if acc > best[0]:
                best = (acc, float(period), float(off))
    return best


def _build_checkerboard_phase_map(is_c1) -> tuple[Any, Any, float] | None:
    """Fit the 2D checkerboard lattice `(phase_map, on_seam_mask, border_accuracy)` from borders."""
    import numpy as np

    h, w = is_c1.shape
    fx = _fit_checkerboard_axis([is_c1[0], is_c1[-1]])
    fy = _fit_checkerboard_axis([is_c1[:, 0], is_c1[:, -1]])
    if fx is None or fy is None or fx[0] < 0.80 or fy[0] < 0.80:
        return None
    _, px, ox = fx
    _, py, oy = fy
    xs = np.arange(w, dtype=np.float32) + ox
    ys = np.arange(h, dtype=np.float32) + oy
    gx = np.floor(xs / px).astype(np.int64)
    gy = np.floor(ys / py).astype(np.int64)
    phase = (gy[:, None] + gx[None, :]) & 1
    b_match = (
        float((is_c1[0] == (phase[0] == 0)).mean())
        + float((is_c1[-1] == (phase[-1] == 0)).mean())
        + float((is_c1[:, 0] == (phase[:, 0] == 0)).mean())
        + float((is_c1[:, -1] == (phase[:, -1] == 0)).mean())
    ) * 0.25
    if b_match < 0.5:
        phase = 1 - phase
        b_match = 1.0 - b_match
    if b_match < 0.82:
        return None
    rem_x = np.mod(xs, px)
    rem_y = np.mod(ys, py)
    seam_wx = min(0.85, px * 0.15)
    seam_wy = min(0.85, py * 0.15)
    seam_x = np.minimum(rem_x, px - rem_x) <= seam_wx
    seam_y = np.minimum(rem_y, py - rem_y) <= seam_wy
    on_seam = seam_x[None, :] | seam_y[:, None]
    return phase, on_seam, b_match


def _remove_trapped_checkerboard_pockets(
    bg_conn,
    bg_cand,
    closer_to_c1,
    *,
    phase_map=None,
    on_seam=None,
    d1_full=None,
    d2_full=None,
    expected_dist=None,
    phase_tol: float | None = None,
) -> Any:
    """Also mark enclosed pockets between hair/limbs that genuinely match the 2-tone checkerboard."""
    enclosed = bg_cand & (~bg_conn)
    if not bool(enclosed.any()):
        return bg_conn
    try:
        from scipy import ndimage

        labeled, count = ndimage.label(enclosed)
    except Exception:
        return bg_conn
    if count <= 0:
        return bg_conn
    out = bg_conn.copy()
    for idx, slc in enumerate(ndimage.find_objects(labeled), start=1):
        if slc is None:
            continue
        comp = labeled[slc] == idx
        area = int(comp.sum())
        if area < 20:
            continue
        if (
            phase_map is not None
            and on_seam is not None
            and d1_full is not None
            and d2_full is not None
            and expected_dist is not None
            and phase_tol is not None
        ):
            # A real checkerboard pocket fills BOTH tile phases contiguously without swiss-cheese
            # gaps (a solid white or shaded garment leaves opposite-phase tiles unmatched).
            filled_comp = ndimage.binary_fill_holes(comp)
            sub_nseam_filled = filled_comp & (~on_seam[slc])
            if not bool(sub_nseam_filled.any()):
                continue
            if float((expected_dist[slc][sub_nseam_filled] <= phase_tol).mean()) < 0.80:
                continue
            sub_p = phase_map[slc]
            sub_nseam = (~on_seam[slc]) & comp
            p0 = sub_nseam & (sub_p == 0)
            p1 = sub_nseam & (sub_p == 1)
            n0, n1 = int(p0.sum()), int(p1.sum())
            if n0 >= 6 and n1 >= 6 and 0.15 <= (n0 / float(n0 + n1)) <= 0.85:
                acc0 = float((d1_full[slc][p0] < d2_full[slc][p0]).mean())
                acc1 = float((d2_full[slc][p1] < d1_full[slc][p1]).mean())
                if acc0 >= 0.85 and acc1 >= 0.85:
                    out[slc] |= comp
            continue
        sub_c1 = closer_to_c1[slc]
        if not (0.18 <= float((sub_c1 & comp).sum()) / float(area) <= 0.82):
            continue
        h_pairs = comp[:, 1:] & comp[:, :-1]
        v_pairs = comp[1:, :] & comp[:-1, :]
        transitions = int((h_pairs & (sub_c1[:, 1:] != sub_c1[:, :-1])).sum()) + int(
            (v_pairs & (sub_c1[1:, :] != sub_c1[:-1, :])).sum()
        )
        if transitions >= 4:
            out[slc] |= comp
    return out


def _drop_checkerboard_dust_specks(bg_conn, arr, c1, c2) -> Any:
    """Absorb tiny isolated JPEG ringing specks (`<= 24 px`) floating in removed checkerboard background."""
    import numpy as np

    try:
        from scipy import ndimage

        fg = ~bg_conn
        labeled, count = ndimage.label(fg)
    except Exception:
        return bg_conn
    if count <= 1:
        return bg_conn
    out = bg_conn.copy()
    seg = c2 - c1
    seg_len2 = float(np.dot(seg, seg)) + 1e-6
    for idx, slc in enumerate(ndimage.find_objects(labeled), start=1):
        if slc is None:
            continue
        comp = labeled[slc] == idx
        area = int(comp.sum())
        if area > 24:
            continue
        px = arr[slc][comp]
        t_proj = np.clip(np.sum((px - c1[None, :]) * seg[None, :], axis=-1) / seg_len2, 0.0, 1.0)
        seg_dist = np.linalg.norm(px - (c1[None, :] + t_proj[:, None] * seg[None, :]), axis=-1)
        if area <= 4 or float(seg_dist.mean()) <= 38.0:
            out[slc] |= comp
    return out


def _remove_trapped_solid_pockets(bg_conn, arr, dist_map, tol_solid: float) -> Any:
    """Clear enclosed uniform studio-backdrop loops (e.g. mug handles, arm/spear/cape gaps)
    while preserving shaded light-colored clothing, fur, eyes, and specular armor highlights."""
    import numpy as np

    cand = dist_map <= (tol_solid + 2.0)
    enclosed = cand & (~bg_conn)
    if not bool(enclosed.any()):
        return bg_conn
    try:
        from scipy import ndimage

        labeled, count = ndimage.label(enclosed)
    except Exception:
        return bg_conn
    if count <= 0:
        return bg_conn

    h, w = bg_conn.shape
    max_med_dist = min(11.0, max(5.0, tol_solid * 0.38))
    max_p90_dist = min(16.0, max(8.0, tol_solid * 0.52))
    min_ring_contrast = tol_solid + 12.0
    out = bg_conn.copy()

    for idx, slc in enumerate(ndimage.find_objects(labeled), start=1):
        if slc is None:
            continue
        # Pad slice by 3px so erosion/dilation have clean boundary context
        y0 = max(0, slc[0].start - 3)
        y1 = min(h, slc[0].stop + 3)
        x0 = max(0, slc[1].start - 3)
        x1 = min(w, slc[1].stop + 3)
        pad_slc = (slice(y0, y1), slice(x0, x1))
        comp = labeled[pad_slc] == idx
        if int(comp.sum()) < 96:
            continue
        core = ndimage.binary_erosion(comp, iterations=2)
        if int(core.sum()) < 64:
            continue
        core_dists = dist_map[pad_slc][core]
        if float(np.median(core_dists)) > max_med_dist or float(np.percentile(core_dists, 90)) > max_p90_dist:
            continue
        core_rgb = arr[pad_slc][core]
        if float(core_rgb.std(axis=0).max()) > 4.5:
            continue
        # Require a sharp foreground contrast step around the pocket (rejects gradual shading roll-off on garments)
        ring = ndimage.binary_dilation(comp, iterations=3) & (~ndimage.binary_dilation(comp, iterations=1))
        ring &= ~out[pad_slc]
        if int(ring.sum()) < 16:
            continue
        if float(np.median(dist_map[pad_slc][ring])) < min_ring_contrast:
            continue
        out[pad_slc] |= comp
    return out


def extract_clean_background_mask(
    image_path: Path | str,
    *,
    tolerance: float | None = None,
) -> tuple[bytes | None, str]:
    """Extract a foreground mask from either a 2-tone checkerboard or a 1-color solid background.

    Returns ``(mask_png_bytes, kind)`` where ``kind`` is ``"checkerboard"`` or ``"solid"``, or
    ``(None, "scene")`` when the image does not have a clean removable background.
    """
    import numpy as np
    from PIL import Image, ImageOps

    src = Path(image_path).resolve()
    with Image.open(src) as im:
        rgb_img = ImageOps.exif_transpose(im).convert("RGB")
        orig_w, orig_h = rgb_img.size
        if orig_w < 8 or orig_h < 8:
            return None, "scene"
        max_dim = max(orig_w, orig_h)
        # Keep native pixels up to 1536px so fine checkerboard grids never suffer bilinear Moiré
        # and silhouette edges stay razor-sharp without upscaling blur.
        work_limit = 1536
        work_img = (
            rgb_img.resize(
                (
                    max(8, int(round(orig_w * float(work_limit) / max_dim))),
                    max(8, int(round(orig_h * float(work_limit) / max_dim))),
                ),
                Image.Resampling.BILINEAR,
            )
            if max_dim > work_limit
            else rgb_img
        )
        arr = np.asarray(work_img, dtype=np.float32)

    border = np.concatenate([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0)
    tol_solid = max(8.0, min(80.0, float(tolerance) if tolerance is not None else 32.0))

    kind = "scene"
    bg_conn = None
    dist_map = None
    fringe_lo = 24.0
    fringe_span = 24.0

    # 1) Detect 2-tone neutral checkerboard (e.g. baked grey/white transparency grid) first
    lum = border.mean(axis=-1)
    lo_mask = lum <= float(np.median(lum))
    if bool(lo_mask.any()) and bool((~lo_mask).any()):
        c1, c2 = border[lo_mask].mean(axis=0), border[~lo_mask].mean(axis=0)
        for _ in range(6):
            m1 = np.linalg.norm(border - c1[None, :], axis=-1) <= np.linalg.norm(border - c2[None, :], axis=-1)
            if bool(m1.any()):
                c1 = border[m1].mean(axis=0)
            if bool((~m1).any()):
                c2 = border[~m1].mean(axis=0)
        pair_dist = float(np.linalg.norm(c1 - c2))
        bd1 = np.linalg.norm(border - c1[None, :], axis=-1)
        bd2 = np.linalg.norm(border - c2[None, :], axis=-1)
        tol_cb = max(8.0, min(60.0, float(tolerance) if tolerance is not None else min(24.0, max(14.0, pair_dist * 0.65))))
        top_side = np.linalg.norm(arr[0] - c1[None, :], axis=-1) <= np.linalg.norm(arr[0] - c2[None, :], axis=-1)
        left_side = np.linalg.norm(arr[:, 0] - c1[None, :], axis=-1) <= np.linalg.norm(arr[:, 0] - c2[None, :], axis=-1)
        if (
            float(c1.max() - c1.min()) <= 18.0
            and float(c2.max() - c2.min()) <= 18.0
            and pair_dist >= 14.0
            and float((np.minimum(bd1, bd2) <= tol_cb).mean()) >= 0.82
            and 0.20 <= float((bd1 <= bd2).mean()) <= 0.80
            and (int(np.sum(top_side[1:] != top_side[:-1])) >= 6 or int(np.sum(left_side[1:] != left_side[:-1])) >= 6)
        ):
            d1_full = np.linalg.norm(arr - c1[None, None, :], axis=-1)
            d2_full = np.linalg.norm(arr - c2[None, None, :], axis=-1)
            is_c1 = d1_full <= d2_full
            grid = _build_checkerboard_phase_map(is_c1)
            if grid is not None:
                phase_map, on_seam, _ = grid
                expected_dist = np.where(phase_map == 0, d1_full, d2_full)
                seg = c2 - c1
                seg_len2 = float(np.dot(seg, seg)) + 1e-6
                t_proj = np.clip(
                    np.sum((arr - c1[None, None, :]) * seg[None, None, :], axis=-1) / seg_len2, 0.0, 1.0
                )
                seam_dist = np.linalg.norm(arr - (c1[None, None, :] + t_proj[..., None] * seg[None, None, :]), axis=-1)
                dist_map = np.where(on_seam, np.minimum(expected_dist, seam_dist), expected_dist)
                phase_tol = max(8.0, min(60.0, float(tolerance) if tolerance is not None else min(24.0, max(16.0, pair_dist * 0.50))))
                bg_cand = dist_map <= phase_tol
                bg_conn = _remove_trapped_checkerboard_pockets(
                    _flood_fill_border(bg_cand),
                    bg_cand,
                    is_c1,
                    phase_map=phase_map,
                    on_seam=on_seam,
                    d1_full=d1_full,
                    d2_full=d2_full,
                    expected_dist=expected_dist,
                    phase_tol=phase_tol,
                )
                bg_conn = _drop_checkerboard_dust_specks(bg_conn, arr, c1, c2)
                tol_cb = phase_tol
            else:
                dist_map = np.minimum(d1_full, d2_full)
                bg_cand = dist_map <= tol_cb
                bg_conn = _remove_trapped_checkerboard_pockets(_flood_fill_border(bg_cand), bg_cand, is_c1)
            kind = "checkerboard"
            fringe_lo = max(8.0, tol_cb * 0.75)
            fringe_span = max(12.0, tol_cb * 0.75)

    # 2) Otherwise detect a 1-color uniform solid / studio backdrop
    if bg_conn is None:
        bg_rgb = np.median(border, axis=0)
        border_dists = np.linalg.norm(border - bg_rgb[None, :], axis=-1)
        if float((border_dists <= tol_solid).mean()) < 0.78:
            return None, "scene"
        dist_map = np.linalg.norm(arr - bg_rgb[None, None, :], axis=-1)
        if tolerance is None:
            # Calibrate flood tolerance to actual backdrop noise/vignette and block flood-fill
            # from chewing into high-texture light foreground (white fur, blonde hair, brushed silver).
            inliers = border_dists[border_dists <= tol_solid]
            b_p90 = float(np.percentile(inliers, 90)) if inliers.size else 4.0
            core_tol = max(10.0, min(22.0, b_p90 * 1.4 + 6.0))
            outer_tol = max(15.0, min(32.0, b_p90 * 2.0 + 10.0))
            try:
                from scipy import ndimage

                local_span = (
                    ndimage.maximum_filter(arr, size=(3, 3, 1))
                    - ndimage.minimum_filter(arr, size=(3, 3, 1))
                ).max(axis=-1)
                bg_cand = (dist_map <= core_tol) | ((dist_map <= outer_tol) & (local_span <= 10.0))
            except Exception:
                bg_cand = dist_map <= outer_tol
            eff_tol = outer_tol
        else:
            eff_tol = tol_solid
            bg_cand = dist_map <= (tol_solid + 2.0)
        bg_conn = _flood_fill_border(bg_cand)
        bg_conn = _remove_trapped_solid_pockets(bg_conn, arr, dist_map, eff_tol)
        kind = "solid"
        fringe_lo = max(8.0, eff_tol * 0.72)
        fringe_span = max(12.0, eff_tol * 0.75)

    fg = ~bg_conn
    if not (0.015 <= float(fg.mean()) <= 0.965):
        return None, "scene"

    # Soften 1-pixel anti-aliased fringe along the background boundary
    padded_bg = np.pad(bg_conn, 1, mode="constant", constant_values=True)
    adj_bg = padded_bg[:-2, 1:-1] | padded_bg[2:, 1:-1] | padded_bg[1:-1, :-2] | padded_bg[1:-1, 2:]
    alpha = np.where(fg, 255.0, 0.0)
    fringe = fg & adj_bg & (dist_map < (fringe_lo + fringe_span))
    alpha[fringe] = np.clip((dist_map[fringe] - fringe_lo) / fringe_span, 0.0, 1.0) * 255.0

    mask_img = Image.fromarray(alpha.astype(np.uint8), mode="L")
    if mask_img.size != (orig_w, orig_h):
        mask_img = mask_img.resize((orig_w, orig_h), Image.Resampling.BILINEAR)
    buf = BytesIO()
    mask_img.save(buf, format="PNG")
    return buf.getvalue(), kind


def apply_mask_to_rgba_png(image_path: Path | str, mask_bytes: bytes | None = None) -> tuple[bytes, float]:
    """Composite `mask_bytes` (or existing alpha) into a clean RGBA PNG with zeroed transparent RGB."""
    import numpy as np
    from PIL import Image, ImageOps

    src = Path(image_path).resolve()
    with Image.open(src) as im:
        rgba = ImageOps.exif_transpose(im).convert("RGBA")
    if mask_bytes is not None:
        with Image.open(BytesIO(mask_bytes)) as m_im:
            alpha_im = m_im.convert("L")
            if alpha_im.size != rgba.size:
                alpha_im = alpha_im.resize(rgba.size, Image.Resampling.BILINEAR)
            rgba.putalpha(alpha_im)
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    alpha = arr[:, :, 3]
    arr[alpha == 0, :3] = 0
    fg_coverage = float((alpha > 127).mean()) if alpha.size else 0.0
    buf = BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG", compress_level=1)
    return buf.getvalue(), fg_coverage


def inspect_conditioning_source(image_path: Path | str, *, tolerance: float | None = None) -> dict[str, Any]:
    """Fast CPU inspection of an image's readiness for Kandinsky3D (no GPU or SAM 3.1 invoked)."""
    import numpy as np
    from PIL import Image, ImageOps

    src = Path(image_path).resolve()
    if not src.is_file():
        raise H3Error(f"Source image not found: {src}")
    with Image.open(src) as im:
        img = ImageOps.exif_transpose(im)
        width, height = img.size
        mode = img.mode
        if pil_has_meaningful_alpha(img):
            alpha = np.asarray(img.convert("RGBA").getchannel("A"), dtype=np.uint8)
            fg_cov = round(float((alpha > 127).mean()), 4)
            return {
                "width": width,
                "height": height,
                "mode": mode,
                "has_alpha": True,
                "background_kind": "alpha",
                "recommended_mode": "alpha",
                "fg_coverage": fg_cov,
                "needs_confirmation": False,
                "summary": (
                    f"Transparent RGBA ready ({int(round(fg_cov * 100))}% foreground) — uses existing "
                    "alpha directly with zero background removal."
                ),
            }

    mask_bytes, bg_kind = extract_clean_background_mask(src, tolerance=tolerance)
    if mask_bytes is not None and bg_kind in {"checkerboard", "solid"}:
        with Image.open(BytesIO(mask_bytes)) as m_im:
            fg_cov = round(float((np.asarray(m_im.convert("L")) > 127).mean()), 4)
        pct = int(round(fg_cov * 100))
        summary = (
            f"Baked checkerboard background detected (opaque {mode}, not true alpha) — "
            f"Clean BG removal isolates {pct}% foreground instantly on CPU without SAM 3.1."
            if bg_kind == "checkerboard"
            else f"Clean solid studio background detected — Clean BG removal isolates {pct}% foreground instantly on CPU without SAM 3.1."
        )
        return {
            "width": width,
            "height": height,
            "mode": mode,
            "has_alpha": False,
            "background_kind": bg_kind,
            "recommended_mode": "clean_bg",
            "fg_coverage": fg_cov,
            "needs_confirmation": False,
            "summary": summary,
        }

    return {
        "width": width,
        "height": height,
        "mode": mode,
        "has_alpha": False,
        "background_kind": "scene",
        "recommended_mode": "sam31",
        "fg_coverage": None,
        "needs_confirmation": True,
        "summary": (
            f"Complex scene background (opaque {mode}) — describe what to keep in Subject prompt and "
            "click Preview cutout to confirm the silhouette before generating 3D."
        ),
    }


def _decode_sam31_mask_arrays(data: dict[str, Any]) -> list[Any]:
    """Decode each result entry from `POST /v1/vision/segment` into a uint8 (H, W) mask or None."""
    import numpy as np
    from PIL import Image

    out: list[Any] = []
    for res in data.get("results") or []:
        if not isinstance(res, dict):
            out.append(None)
            continue
        raw_b64 = next((m for m in (res.get("masks_png_base64") or ()) if m), None) or res.get("combined_mask_base64") or res.get("mask_base64")
        if not raw_b64:
            out.append(None)
            continue
        try:
            with Image.open(BytesIO(base64.b64decode(raw_b64))) as im:
                out.append(np.asarray(im.convert("L"), dtype=np.uint8))
        except Exception:
            out.append(None)
    return out


def _merge_sam31_subject_masks(masks: list[Any]) -> bytes | None:
    """Merge multi-query SAM 3.1 masks (character + object + subject), dropping degenerate masks."""
    import numpy as np
    from PIL import Image

    def _valid(arr) -> bool:
        return arr is not None and getattr(arr, "size", 0) > 0 and 0.005 <= float((arr > 127).mean()) <= 0.96

    valid = [arr if _valid(arr) else None for arr in masks]
    char_mask = valid[0] if valid else None
    others = [arr for arr in valid[1:] if arr is not None]

    merged = char_mask.copy() if char_mask is not None else None
    for other in others:
        if merged is None:
            merged = other.copy()
        elif other.shape == merged.shape and (char_mask is None or bool(((char_mask > 127) & (other > 127)).any())):
            cand = np.maximum(merged, other)
            if float((cand > 127).mean()) <= 0.95:
                merged = cand
    if merged is None:
        return None
    buf = BytesIO()
    Image.fromarray(merged.astype(np.uint8), mode="L").save(buf, format="PNG")
    return buf.getvalue()
