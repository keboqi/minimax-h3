"""Transform aligned portrait layers into a puppet archive and thumbnail."""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
import zipfile

import numpy as np
from PIL import Image

from h3_app.errors import H3Error
from .prompts import AVATAR_STYLES


# RGB palette centroids matching PARTMAP_PROMPT
_PART_PALETTE: list[tuple[str, tuple[int, int, int]]] = [
    ("front_hair", (255, 0, 0)),
    ("side_hair", (255, 0, 255)),
    ("back_hair", (0, 0, 255)),
    ("face", (255, 255, 0)),
    ("ears", (255, 128, 192)),
    ("neck", (255, 128, 0)),
    ("brows", (128, 0, 255)),
    ("sclera", (255, 255, 255)),
    ("iris", (0, 255, 255)),
    ("lashes", (0, 0, 0)),
    ("mouth", (128, 0, 0)),
    ("clothes", (128, 128, 128)),
    ("bg", (0, 177, 64)),
]
_PART_NAMES = [p[0] for p in _PART_PALETTE]


def _chroma_key_rgba(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Border-connected green-screen chroma key + edge despill -> (despilled_rgb, alpha_uint8).

    Only keys background pixels reachable from the image borders (so green eyes/clothes inside
    the character are never punched out), and despills green fringe along the silhouette edge.
    """
    from collections import deque

    h, w, _ = rgb.shape
    pad = max(4, min(20, w // 40))
    corners = np.concatenate(
        [
            rgb[:pad, :pad].reshape(-1, 3),
            rgb[:pad, -pad:].reshape(-1, 3),
            rgb[-pad:, :pad].reshape(-1, 3),
            rgb[-pad:, -pad:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg = np.median(corners, axis=0).astype(np.float32)
    f = rgb.astype(np.float32)
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    diff = f - bg
    dist = np.sqrt(np.sum(diff * diff, axis=2))

    # Candidate background: close to corner color OR strong chroma-green vignette/shadow when bg is green.
    # Keep thresholds tight enough that dark/forest/olive green clothing touching the bottom border
    # is never misclassified as background, and seed the border flood-fill only from true background pixels.
    bg_is_green = bool(bg[1] > max(bg[0], bg[2]) + 25.0)
    green_dom = g - np.maximum(r, b)
    cand = dist < (62.0 if bg_is_green else 82.0)
    if bg_is_green:
        cand = cand | ((green_dom > 35.0) & (g > 45.0) & (dist < 140.0))
    border_seed = cand & (dist < 48.0) if bg_is_green else cand

    # Flood-fill connected background starting from border seed pixels (C-fast via scipy if available).
    try:
        from scipy import ndimage

        labeled, _ = ndimage.label(cand)
        b_top = labeled[0, :][border_seed[0, :]]
        b_bot = labeled[h - 1, :][border_seed[h - 1, :]]
        b_left = labeled[:, 0][border_seed[:, 0]]
        b_right = labeled[:, w - 1][border_seed[:, w - 1]]
        border_labels = np.unique(np.concatenate([b_top, b_bot, b_left, b_right]))
        border_labels = border_labels[border_labels > 0]
        if not len(border_labels):
            border_labels = np.unique(
                np.concatenate([labeled[0, :], labeled[h - 1, :], labeled[:, 0], labeled[:, w - 1]])
            )
            border_labels = border_labels[border_labels > 0]
        bg_mask = np.isin(labeled, border_labels) if len(border_labels) else np.zeros((h, w), dtype=bool)
    except Exception:
        bg_mask = np.zeros((h, w), dtype=bool)
        q: deque[tuple[int, int]] = deque()
        for x in range(w):
            if border_seed[0, x] and not bg_mask[0, x]:
                bg_mask[0, x] = True
                q.append((0, x))
            if border_seed[h - 1, x] and not bg_mask[h - 1, x]:
                bg_mask[h - 1, x] = True
                q.append((h - 1, x))
        for y in range(1, h - 1):
            if border_seed[y, 0] and not bg_mask[y, 0]:
                bg_mask[y, 0] = True
                q.append((y, 0))
            if border_seed[y, w - 1] and not bg_mask[y, w - 1]:
                bg_mask[y, w - 1] = True
                q.append((y, w - 1))
        while q:
            cy, cx = q.popleft()
            if cy > 0 and cand[cy - 1, cx] and not bg_mask[cy - 1, cx]:
                bg_mask[cy - 1, cx] = True
                q.append((cy - 1, cx))
            if cy + 1 < h and cand[cy + 1, cx] and not bg_mask[cy + 1, cx]:
                bg_mask[cy + 1, cx] = True
                q.append((cy + 1, cx))
            if cx > 0 and cand[cy, cx - 1] and not bg_mask[cy, cx - 1]:
                bg_mask[cy, cx - 1] = True
                q.append((cy, cx - 1))
            if cx + 1 < w and cand[cy, cx + 1] and not bg_mask[cy, cx + 1]:
                bg_mask[cy, cx + 1] = True
                q.append((cy, cx + 1))

    # Also key enclosed chroma-key green pockets trapped between hair locks, ears, jawline, and shoulders.
    # Match any `cand` component that contains at least one strong chroma-green core pixel so shaded green
    # edges inside the pocket are removed cleanly while natural green eyes/clothing stay solid.
    if bg_is_green:
        enclosed_core = (dist < 28.0) & (green_dom > 85.0) & (g > 145.0) & (r < 22.0)
        if np.any(enclosed_core):
            try:
                from scipy import ndimage

                labeled_c, _ = ndimage.label(cand)
                pocket_labels = np.unique(labeled_c[enclosed_core])
                pocket_labels = pocket_labels[pocket_labels > 0]
                if len(pocket_labels):
                    bg_mask = bg_mask | np.isin(labeled_c, pocket_labels)
            except Exception:
                bg_mask = bg_mask | enclosed_core

    # Soft anti-aliased edge ramp on the border around bg_mask + thorough green halo despill.
    fg_mask = ~bg_mask
    alpha_f = fg_mask.astype(np.float32)
    edge_band = fg_mask & _dilate_mask(bg_mask, size=9)
    if bg_is_green and np.any(edge_band):
        spill = np.clip((green_dom - 4.0) / 34.0, 0.0, 1.0)
        alpha_f[edge_band] = np.clip(1.0 - spill[edge_band], 0.0, 1.0)
        # Drop near-zero wispy green fringe cleanly to 0
        alpha_f[edge_band & (alpha_f < 0.12)] = 0.0
    alpha = (alpha_f * 255.0).astype(np.uint8)

    out_rgb = rgb.copy()
    if bg_is_green:
        despill_band = _dilate_mask(bg_mask, size=11) & (green_dom > 2.0)
        if np.any(despill_band):
            rb_cap = np.maximum(r[despill_band], b[despill_band])
            out_rgb[despill_band, 1] = np.minimum(out_rgb[despill_band, 1], rb_cap.astype(np.uint8))
    return out_rgb, alpha


def _chroma_key_alpha(rgb: np.ndarray) -> np.ndarray:
    """Compute foreground alpha in [0, 255] via border-connected chroma key."""
    return _chroma_key_rgba(rgb)[1]


class LayerQualityError(H3Error):
    """Identify the source edits that need fresh samples on the next build."""

    def __init__(self, message: str, *layers: str):
        super().__init__(message)
        self.layers = layers


def validate_partmap(image: Image.Image) -> None:
    """Reject blank maps and ordinary portraits before spending more generation calls."""
    image.thumbnail((384, 384), Image.Resampling.NEAREST)
    r, g, b = np.asarray(image.convert("RGB")).transpose(2, 0, 1)
    # Check actual palette proximity. Nearest-label classification alone assigns
    # every pixel a body part even when the provider returned the original art.
    skin = (r >= 190) & (g >= 190) & (b <= 70)
    iris = (r <= 70) & (g >= 180) & (b >= 180)
    mouth = (r >= 75) & (r <= 180) & (g <= 55) & (b <= 55)
    if skin.sum() < max(8, skin.size * 0.0001) or not np.any(iris | mouth):
        raise LayerQualityError(
            "The partmap lacks a yellow face or recognizable eye and lip labels. "
            "Retry Build with the same portrait or choose a different edit model.", "partmap",
        )


def _classify_partmap(partmap_rgb: np.ndarray, fg_mask: np.ndarray) -> dict[str, np.ndarray]:
    """Assign each foreground pixel to its nearest color-coded anatomical part."""
    # Compare one centroid at a time in cache-sized blocks. Strict comparison
    # preserves argmin's first-match rule on palette boundaries.
    labels = np.zeros(fg_mask.shape, dtype=np.uint8)
    for start in range(0, len(labels), 128):
        block = labels[start:start + 128]
        r, g, b = partmap_rgb[start:start + 128].transpose(2, 0, 1).astype(np.int32, order="C")
        best = np.full(block.shape, 3 * 255**2 + 1, dtype=np.int32)
        for idx, (_, (cr, cg, cb)) in enumerate(_PART_PALETTE):
            distance = (r - cr)**2 + (g - cg)**2 + (b - cb)**2
            np.copyto(block, idx, where=distance < best)
            np.minimum(best, distance, out=best)
    out: dict[str, np.ndarray] = {}
    for idx, name in enumerate(_PART_NAMES):
        out[name] = fg_mask & (labels == idx)
    return out


def _bbox_of(mask: np.ndarray, pad: int = 4) -> tuple[int, int, int, int] | None:
    xs = np.flatnonzero(mask.any(axis=0))
    ys = np.flatnonzero(mask.any(axis=1))
    if len(xs) == 0:
        return None
    h, w = mask.shape
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1 - x0, y1 - y0)


def _crop_rgba_png(rgb: np.ndarray, alpha: np.ndarray, bbox: tuple[int, int, int, int]) -> bytes:
    x, y, w, h = bbox
    rgba = np.dstack([rgb[y : y + h, x : x + w], alpha[y : y + h, x : x + w]])
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _feather_mask(mask_bool: np.ndarray, radius: int = 2) -> np.ndarray:
    """Soften binary mask edges slightly using Pillow box blur."""
    if radius <= 0:
        return (mask_bool.astype(np.uint8) * 255)
    from PIL import ImageFilter

    im = Image.fromarray((mask_bool.astype(np.uint8) * 255), mode="L")
    return np.asarray(im.filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.uint8)


def _dilate_mask(mask_bool: np.ndarray, size: int = 5) -> np.ndarray:
    k = max(1, int(size) | 1)
    if k <= 1 or not np.any(mask_bool):
        return mask_bool.copy()
    try:
        import cv2

        # Separable SIMD rectangular dilation is bit-identical to PIL MaxFilter(k) and ~10,000x faster for large k.
        kernel = np.ones((k, k), dtype=np.uint8)
        return cv2.dilate(mask_bool.astype(np.uint8), kernel, borderType=cv2.BORDER_REPLICATE) > 0
    except Exception:
        pass
    try:
        from scipy import ndimage

        tmp = ndimage.maximum_filter1d(mask_bool, size=k, axis=1, mode="nearest")
        return ndimage.maximum_filter1d(tmp, size=k, axis=0, mode="nearest")
    except Exception:
        from PIL import ImageFilter

        im = Image.fromarray((mask_bool.astype(np.uint8) * 255), mode="L")
        return np.asarray(im.filter(ImageFilter.MaxFilter(size=k)), dtype=np.uint8) > 127


def _largest_component(mask_bool: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component of a binary mask (filters stray partmap noise)."""
    if not np.any(mask_bool):
        return mask_bool
    try:
        from scipy import ndimage

        labeled, count = ndimage.label(mask_bool)
        if count <= 1:
            return mask_bool
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        best = int(np.argmax(sizes))
        return labeled == best
    except Exception:
        return mask_bool


def _filter_small_components(mask_bool: np.ndarray, min_area: int) -> np.ndarray:
    """Drop isolated components smaller than `min_area`, falling back if all would be dropped."""
    if min_area <= 1 or not np.any(mask_bool):
        return mask_bool
    try:
        from scipy import ndimage

        labeled, count = ndimage.label(mask_bool)
        if count <= 1:
            return mask_bool
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        keep = sizes >= min_area
        return keep[labeled] if np.any(keep) else mask_bool
    except Exception:
        return mask_bool


def _components_touching_seed(raw_mask: np.ndarray, seed_mask: np.ndarray, *, bridge_size: int = 9) -> np.ndarray:
    """Keep components of `raw_mask` (after bridging small gaps) that overlap `seed_mask`."""
    if not np.any(raw_mask):
        return raw_mask
    bridged = _dilate_mask(raw_mask, size=bridge_size)
    try:
        from scipy import ndimage

        labeled, count = ndimage.label(bridged)
        if count <= 1:
            return raw_mask
        touched = np.unique(labeled[seed_mask & (labeled > 0)])
        if touched.size:
            return raw_mask & np.isin(labeled, touched)
        return raw_mask & _largest_component(bridged)
    except Exception:
        return raw_mask


def _inpaint_skin_region(rgb: np.ndarray, hole_mask: np.ndarray, skin_mask: np.ndarray) -> np.ndarray:
    """Fill `hole_mask` (e.g. eyes or mouth on face.png) with smooth local skin sampled from its border ring."""
    if not np.any(hole_mask):
        return rgb
    ring = _dilate_mask(hole_mask, size=15) & (~hole_mask) & skin_mask
    if not np.any(ring):
        ring = skin_mask & (~hole_mask)
    if not np.any(ring):
        return rgb
    skin_col = np.median(rgb[ring], axis=0).astype(np.float32)
    blend = _feather_mask(_dilate_mask(hole_mask, size=5), radius=3).astype(np.float32) / 255.0
    out = rgb.astype(np.float32)
    out = out * (1.0 - blend[:, :, None]) + skin_col[None, None, :] * blend[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def _has_green_fringe(rgb: np.ndarray, foreground: np.ndarray) -> bool:
    """Look only along the keyed silhouette, ignoring green eyes and interior details."""
    edge = foreground & _dilate_mask(~foreground, size=7)
    pixels = rgb[edge].astype(np.int16)
    green = pixels[:, 1] - np.maximum(pixels[:, 0], pixels[:, 2])
    return np.count_nonzero(green > 32) >= max(12, len(pixels) * 0.04)


def _warp_rgba_premultiplied(rgba: np.ndarray, matrix: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Warp an RGBA uint8 array using premultiplied float32 alpha to avoid dark edge halos."""
    import cv2

    arr = rgba.astype(np.float32)
    alpha = arr[..., 3:4] / 255.0
    premul = np.empty_like(arr)
    premul[..., :3] = arr[..., :3] * alpha
    premul[..., 3:4] = arr[..., 3:4]
    warped = cv2.warpAffine(
        premul,
        matrix,
        size,
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0, 0.0, 0.0, 0.0),
    )
    out_a = np.clip(warped[..., 3:4], 0.0, 255.0)
    out_a_u8 = np.rint(out_a).astype(np.uint8)
    valid = out_a_u8 > 0
    scale = np.where(valid, 255.0 / np.maximum(out_a, 0.5), 0.0)
    out_rgb_u8 = np.rint(np.clip(warped[..., :3] * scale, 0.0, 255.0)).astype(np.uint8)
    return np.concatenate([out_rgb_u8, out_a_u8], axis=-1)


def estimate_sift_similarity(
    src_gray: np.ndarray,
    ref_gray: np.ndarray,
    *,
    src_mask: np.ndarray | None = None,
    ref_mask: np.ndarray | None = None,
    min_inliers: int = 10,
    scale_bounds: tuple[float, float] = (0.25, 4.0),
    nfeatures: int = 4000,
) -> tuple[np.ndarray | None, int, float]:
    """Estimate a 2x3 similarity transform (src -> ref) via SIFT + Lowe ratio + RANSAC."""
    try:
        import cv2
    except Exception:
        return None, 0, 1.0
    try:
        sift = cv2.SIFT_create(nfeatures=nfeatures)
    except Exception:
        return None, 0, 1.0
    kp1, des1 = sift.detectAndCompute(src_gray, src_mask)
    kp2, des2 = sift.detectAndCompute(ref_gray, ref_mask)
    if des1 is None or des2 is None or len(kp1) < min_inliers or len(kp2) < min_inliers:
        return None, 0, 1.0
    pairs = cv2.BFMatcher().knnMatch(des1, des2, k=2)
    good = [m for pair in pairs if len(pair) == 2 for m, n in (pair,) if m.distance < 0.75 * n.distance]
    if len(good) < min_inliers:
        return None, len(good), 1.0
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good])
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good])
    matrix, inliers = cv2.estimateAffinePartial2D(
        src_pts,
        dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=4000,
    )
    n_inliers = int(inliers.sum()) if inliers is not None else 0
    if matrix is None or n_inliers < min_inliers:
        return None, n_inliers, 1.0
    scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
    if not (scale_bounds[0] < scale < scale_bounds[1]):
        return None, n_inliers, scale
    return matrix, n_inliers, scale


def register_rgba_similarity(
    layer_rgba: np.ndarray,
    ref_rgb: np.ndarray,
    *,
    fallback_matrix: np.ndarray | None = None,
    scale_bounds: tuple[float, float] = (0.25, 4.0),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Register a transparent RGBA layer onto `ref_rgb` using SIFT + RANSAC premultiplied warp."""
    h, w = ref_rgb.shape[:2]
    if layer_rgba.shape[:2] != (h, w):
        layer_rgba = np.asarray(
            Image.fromarray(layer_rgba, mode="RGBA").resize((w, h), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
    alpha = layer_rgba[..., 3]
    if int(np.count_nonzero(alpha > 128)) < 250:
        matrix = fallback_matrix
        used = "fallback" if matrix is not None else "none"
        inliers = 0
        scale = float(np.hypot(matrix[0, 0], matrix[1, 0])) if matrix is not None else 1.0
    else:
        try:
            import cv2

            src_gray = cv2.cvtColor(np.ascontiguousarray(layer_rgba[..., :3]), cv2.COLOR_RGB2GRAY)
            ref_gray = cv2.cvtColor(np.ascontiguousarray(ref_rgb), cv2.COLOR_RGB2GRAY)
            src_mask = cv2.erode((alpha > 128).astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
            matrix, inliers, scale = estimate_sift_similarity(
                src_gray,
                ref_gray,
                src_mask=src_mask,
                scale_bounds=scale_bounds,
            )
            used = "sift"
            if matrix is None and fallback_matrix is not None:
                matrix = fallback_matrix
                scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
                used = "fallback"
        except Exception:
            matrix = fallback_matrix
            inliers = 0
            scale = float(np.hypot(matrix[0, 0], matrix[1, 0])) if matrix is not None else 1.0
            used = "fallback" if matrix is not None else "none"

    if matrix is None:
        return layer_rgba, {"fix": "none", "inliers": inliers}
    dx = float(matrix[0, 2])
    dy = float(matrix[1, 2])
    if abs(scale - 1.0) < 0.006 and abs(dx) < 2.0 and abs(dy) < 2.0:
        return layer_rgba, {"fix": "aligned", "inliers": inliers}
    warped = _warp_rgba_premultiplied(layer_rgba, matrix, (w, h))
    return warped, {
        "fix": used,
        "scale": round(scale, 4),
        "dx": round(dx, 1),
        "dy": round(dy, 1),
        "inliers": inliers,
    }


def _edit_aligner(base: np.ndarray, face: np.ndarray, *, use_sift: bool = True):
    """Measure translation/scale/rotation drift using stationary features outside the edited face.

    Uses SIFT + RANSAC similarity registration when OpenCV is available and finds enough stationary
    keypoints, falling back seamlessly to integer edge translation matching on simple/flat artwork.
    """
    height, width = face.shape
    radius = min(12, max(3, min(width, height) // 80))
    gray_u8 = np.asarray(Image.fromarray(base).convert("L"), dtype=np.uint8)
    gray = gray_u8.astype(np.int16)
    stationary_mask = (~_dilate_mask(face, 9)).astype(np.uint8) * 255

    # Sample both sides of every edge so a shift into a flat area cannot tie
    # with a genuinely aligned contour.
    edges = np.zeros_like(face)
    for axis in (0, 1):
        boundary = np.abs(gray - np.roll(gray, 1, axis=axis)) > 16
        edges |= boundary | np.roll(boundary, -1, axis=axis)
    edges &= stationary_mask > 0
    edges[:radius] = edges[-radius:] = False
    edges[:, :radius] = edges[:, -radius:] = False
    y, x = np.nonzero(edges)
    stride = max(1, len(x) // 2048)
    y, x = y[::stride], x[::stride]
    reference = gray[y, x]

    sift_ref = None
    if use_sift:
        try:
            import cv2

            sift = cv2.SIFT_create(nfeatures=3000)
            rkp, rdes = sift.detectAndCompute(gray_u8, stationary_mask)
            if rdes is not None and len(rkp) >= 12:
                sift_ref = (cv2, sift, rkp, rdes)
        except Exception:
            sift_ref = None

    def align(edit: np.ndarray) -> np.ndarray:
        sample_u8 = np.asarray(Image.fromarray(edit).convert("L"), dtype=np.uint8)
        sample = sample_u8.astype(np.int16)

        int_candidate: np.ndarray | None = None
        int_score = float("inf")
        initial = float("inf")
        if len(x) >= 64:
            def error(dx: int, dy: int) -> float:
                return float(np.minimum(np.abs(sample[y + dy, x + dx] - reference), 80).mean())

            initial = error(0, 0)
            if initial < 4:
                return edit
            score, _, dx_i, dy_i = min(
                (error(i, j), abs(i) + abs(j), i, j)
                for i in range(-radius, radius + 1) for j in range(-radius, radius + 1)
            )
            if score <= initial * 0.55:
                int_score = score
                aligned = base.copy()
                x0, x1 = max(0, -dx_i), min(width, width - dx_i)
                y0, y1 = max(0, -dy_i), min(height, height - dy_i)
                aligned[y0:y1, x0:x1] = edit[y0 + dy_i:y1 + dy_i, x0 + dx_i:x1 + dx_i]
                int_candidate = aligned
                # Exact/near-exact integer translation: keep crisp un-resampled pixels.
                if int_score < 2.5:
                    return int_candidate

        # Run SIFT + RANSAC similarity registration for zoom, rotation, or larger shifts.
        if sift_ref is not None:
            cv2, sift, rkp, rdes = sift_ref
            kp, des = sift.detectAndCompute(sample_u8, stationary_mask)
            if des is not None and len(kp) >= 12:
                pairs = cv2.BFMatcher().knnMatch(des, rdes, k=2)
                good = [m for pair in pairs if len(pair) == 2 for m, n in (pair,) if m.distance < 0.75 * n.distance]
                if len(good) >= 10:
                    src_pts = np.float32([kp[m.queryIdx].pt for m in good])
                    dst_pts = np.float32([rkp[m.trainIdx].pt for m in good])
                    matrix, inliers = cv2.estimateAffinePartial2D(
                        src_pts,
                        dst_pts,
                        method=cv2.RANSAC,
                        ransacReprojThreshold=3.0,
                        maxIters=3000,
                    )
                    n_inl = int(inliers.sum()) if inliers is not None else 0
                    if matrix is not None and n_inl >= 10:
                        scale = float(np.hypot(matrix[0, 0], matrix[1, 0]))
                        rot = abs(float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))))
                        dx = float(matrix[0, 2])
                        dy = float(matrix[1, 2])
                        if 0.65 < scale < 1.5 and rot < 12.0:
                            if abs(scale - 1.0) < 0.004 and rot < 0.3 and abs(dx) < 1.2 and abs(dy) < 1.2:
                                return int_candidate if int_candidate is not None else edit
                            warped = cv2.warpAffine(
                                edit,
                                matrix,
                                (width, height),
                                flags=cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REPLICATE,
                            )
                            if len(x) >= 64:
                                w_gray = np.asarray(Image.fromarray(warped).convert("L"), dtype=np.int16)
                                after_err = float(np.minimum(np.abs(w_gray[y, x] - reference), 80).mean())
                                best_prev = min(initial, int_score)
                                if after_err < best_prev * 0.85:
                                    return warped
                            else:
                                return warped

        return int_candidate if int_candidate is not None else edit

    return align


def _synthesize_half_mouth(
    base_rgb: np.ndarray,
    open_rgb: np.ndarray,
    open_mouth_mask: np.ndarray,
    closed_mouth_mask: np.ndarray,
    face_skin_mask: np.ndarray,
    face_core_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Synthesize a smooth half-open mouth by compressing ONLY the open-mouth mask onto clean skin.

    Warping strictly within the tight open-mouth mask inside the eroded face interior keeps
    chin/jawline contours 100% stationary.
    """
    lip_mask = _largest_component(_dilate_mask(open_mouth_mask, size=5)) & open_mouth_mask
    if not np.any(lip_mask):
        lip_mask = _largest_component(open_mouth_mask)
    if not np.any(lip_mask):
        return open_rgb
    # Slightly pad the lip contour so lip shading blends smoothly, without reaching chin/jawline edges.
    lip_padded = _dilate_mask(lip_mask, size=5)
    if face_core_mask is not None and np.any(face_core_mask):
        safe_interior = face_core_mask & (~_dilate_mask(~face_core_mask, size=7))
        if np.any(lip_padded & safe_interior):
            lip_padded = lip_padded & safe_interior
    box = _bbox_of(lip_padded, pad=2)
    if not box:
        return open_rgb
    x0, y0, w, h = box
    x1, y1 = x0 + w, y0 + h
    if h < 4 or w < 4:
        return open_rgb

    # Erase the closed-mouth line plus its soft anti-aliased lip border so it never ghosts beneath the compressed lip.
    erase_closed = closed_mouth_mask | (_dilate_mask(closed_mouth_mask, size=7) & face_skin_mask)
    clean_bg = _inpaint_skin_region(base_rgb, erase_closed, face_skin_mask)

    scale_y = 0.58
    cbox = _bbox_of(closed_mouth_mask, pad=0)
    anchor_y = (
        float(np.clip(cbox[1] + cbox[3] * 0.5, y0 + h * 0.20, y0 + h * 0.55))
        if cbox else float(y0 + h * 0.35)
    )
    yy = np.arange(y0, y1, dtype=np.float32)
    src_y = anchor_y + (yy - anchor_y) / scale_y
    in_bounds = (src_y >= y0) & (src_y <= y1 - 1)
    src_y_clamped = np.clip(src_y, y0, y1 - 1)
    y_lo = np.floor(src_y_clamped).astype(np.int32)
    y_hi = np.minimum(y_lo + 1, y1 - 1)
    frac = (src_y_clamped - y_lo)[:, None]

    # Warp both open_rgb and the feathered lip alpha together so only mouth pixels move.
    src_alpha = _feather_mask(lip_padded, radius=2).astype(np.float32) / 255.0
    warped_rgb = (
        open_rgb[y_lo, x0:x1].astype(np.float32) * (1.0 - frac[:, :, None])
        + open_rgb[y_hi, x0:x1].astype(np.float32) * frac[:, :, None]
    )
    warped_a = (
        src_alpha[y_lo, x0:x1] * (1.0 - frac)
        + src_alpha[y_hi, x0:x1] * frac
    )
    warped_a = np.where(in_bounds[:, None], warped_a, 0.0)

    out = clean_bg.copy()
    bg_patch = clean_bg[y0:y1, x0:x1].astype(np.float32)
    blended = bg_patch * (1.0 - warped_a[:, :, None]) + warped_rgb * warped_a[:, :, None]
    out[y0:y1, x0:x1] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return out


def slice_and_pack_bcpuppet(
    *,
    name: str,
    style: str,
    base_path: Path,
    partmap_path: Path,
    bald_path: Path,
    lids_path: Path,
    mouth_paths: dict[str, Path],
    expression_paths: dict[str, Path] | None = None,
    mux_expressions: set[str] | frozenset[str] | None = None,
    procedural_expressions: tuple[str, ...] = (),
    synthesize_half_mouth: bool = False,
    pipeline: str = "classic",
) -> tuple[bytes, bytes]:
    """Slice pixel-aligned base + partmap + edits into a valid `.bcpuppet` ZIP + `.webp` thumbnail."""
    with Image.open(base_path) as base_im:
        cw, ch = base_im.size
        raw_portrait = np.asarray(base_im.convert("RGB"), dtype=np.uint8)
    warnings: list[str] = []
    stretched: list[str] = []

    def _load_aligned(p: Path, *, categorical: bool = False) -> np.ndarray:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
            if rgb.size != (cw, ch):
                if abs(rgb.width * ch / (rgb.height * cw) - 1) > 0.03:
                    stretched.append(p.stem)
                # Interpolation invents palette labels and can isolate the mouth from the face.
                rgb = rgb.resize((cw, ch), Image.Resampling.NEAREST if categorical else Image.Resampling.LANCZOS)
            return np.asarray(rgb, dtype=np.uint8)

    part_rgb = _load_aligned(partmap_path, categorical=True)
    bald_rgb = _load_aligned(bald_path)

    base_rgb, fg_alpha = _chroma_key_rgba(raw_portrait)
    fg_mask = fg_alpha > 20
    if np.count_nonzero(fg_mask) < max(64, cw * ch * 0.001):
        raise H3Error("No usable foreground remains after background removal. Choose a clearer base portrait.")
    if _has_green_fringe(base_rgb, fg_mask):
        warnings.append("Possible green outline. Check the base portrait against a dark background.")
    bald_rgb, bald_alpha = _chroma_key_rgba(bald_rgb)

    parts = _classify_partmap(part_rgb, fg_mask)

    # Core regions
    front_hair_m = parts["front_hair"]
    side_hair_m = parts["side_hair"]
    back_hair_m = parts["back_hair"]
    face_skin_m = parts["face"] | parts["ears"]
    brows_m = parts["brows"]
    sclera_m = parts["sclera"]
    iris_m = parts["iris"]
    lashes_m = parts["lashes"]
    eyes_all_m = sclera_m | iris_m | lashes_m
    mouth_m = parts["mouth"]

    # Head & anchor geometry (filter stray single-pixel noise so anchors stay tight & accurate!)
    # Exclude black outlines (`lashes_m`) so black coat/collar/hair outlines never bridge into the torso,
    # while bridging across thin glasses frames that can split the forehead, eyes, and cheeks into
    # separate yellow/white/cyan islands.
    face_parts = face_skin_m | sclera_m | iris_m | mouth_m
    bridge_size = max(19, (cw // 36) | 1)
    face_bridge = _largest_component(_dilate_mask(face_parts, size=bridge_size))
    face_core_m = face_parts & face_bridge
    seed_box = _bbox_of(face_core_m, pad=0)
    if seed_box:
        sx, sy, sw, sh = seed_box
        yy_s = np.arange(ch)[:, None]
        xx_s = np.arange(cw)[None, :]
        in_face_box = (xx_s >= sx) & (xx_s < sx + sw) & (yy_s >= sy) & (yy_s < sy + sh)
        face_core_m = face_core_m | (parts["clothes"] & in_face_box & (yy_s < int(sy + sh * 0.78)))
    try:
        from scipy import ndimage

        face_core_m = ndimage.binary_fill_holes(face_core_m)
    except Exception:
        pass
    face_pixels = int(np.count_nonzero(face_core_m))
    if np.count_nonzero(face_core_m & parts["face"]) < max(16, cw * ch * 0.0001):
        raise LayerQualityError("No usable face in the segmentation map. Retry Build to replace the partmap.", "partmap")
    head_union = face_core_m | brows_m | front_hair_m
    head_box = _bbox_of(head_union, pad=0) or (int(cw * 0.25), int(ch * 0.1), int(cw * 0.5), int(ch * 0.4))
    face_box = _bbox_of(face_core_m, pad=4) or head_box
    hx, hy, hw, hh = face_box
    head_cx = hx + hw * 0.5
    head_cy = hy + hh * 0.48
    head_rx = max(40.0, hw * 0.5)
    head_ry = max(50.0, hh * 0.52)
    neck_y = float(hy + hh)

    yy = np.arange(ch)[:, None]
    xx = np.arange(cw)[None, :]
    # Hats/caps/headbands classified as `clothes` above neck_y move with the head (`front_hair`).
    # Also discard anti-aliased red+yellow=orange (`neck`) and white+black=grey (`clothes`) specks
    # above the chin line (art.md §5: ignore stray orange pixels along the bangs/face boundary).
    below_chin = yy >= int(neck_y - max(24.0, hh * 0.08))
    headwear_m = parts["clothes"] & (yy < int(hy + hh * 0.25)) & (~face_core_m)
    if np.any(headwear_m):
        front_hair_m = front_hair_m | headwear_m
    hair_all_m = front_hair_m | side_hair_m | back_hair_m
    body_m = ((parts["clothes"] & (~headwear_m)) | parts["neck"]) & below_chin

    fg_box = _bbox_of(fg_mask, pad=0) or (0, 0, cw, ch)
    top_y = float(fg_box[1])
    bottom_y = float(fg_box[1] + fg_box[3] - 1)
    chest_box = _bbox_of(body_m, pad=0) or (int(cw * 0.15), int(neck_y), int(cw * 0.7), int(ch - neck_y))
    chest_cx = chest_box[0] + chest_box[2] * 0.5
    chest_cy = chest_box[1] + chest_box[3] * 0.45

    textures: dict[str, bytes] = {}
    layers: list[dict[str, Any]] = []

    def _add_layer(
        lid: str,
        tex_name: str,
        rgb_src: np.ndarray,
        alpha_src: np.ndarray,
        bbox: tuple[int, int, int, int],
        *,
        group: str,
        depth: float = 0.0,
        extra: dict[str, Any] | None = None,
    ) -> None:
        textures[tex_name] = _crop_rgba_png(rgb_src, alpha_src, bbox)
        entry: dict[str, Any] = {
            "id": lid,
            "texture": tex_name,
            "x": bbox[0],
            "y": bbox[1],
            "w": bbox[2],
            "h": bbox[3],
            "group": group,
            "depth": depth,
        }
        if extra:
            entry.update(extra)
        layers.append(entry)

    # 1. Back hair (hanging hair behind neck/shoulders — never steals temple/crown hair from head!)
    hanging_back_hair_m = back_hair_m & (yy >= int(head_cy)) & (~face_core_m)
    bh_box = _bbox_of(hanging_back_hair_m, pad=4)
    if bh_box:
        bh_a = np.minimum(fg_alpha, _feather_mask(hanging_back_hair_m, 1))
        _add_layer("back_hair", "textures/back_hair.png", base_rgb, bh_a, bh_box, group="hair_back", depth=-0.35)

    # 2. Body (below neck_y + overlap behind lower neck; uses bald_rgb ONLY where hanging hair covered shoulders)
    neck_overlap = max(24, int(head_ry * 0.18))
    body_region = body_m | ((bald_alpha > 20) & (yy >= int(neck_y - neck_overlap)) & (~face_core_m))
    body_box = _bbox_of(body_region, pad=4)
    if body_box:
        body_rgb_comp = np.where(hair_all_m[:, :, None], bald_rgb, base_rgb)
        body_a = np.where(hair_all_m, bald_alpha, fg_alpha)
        body_a = np.minimum(body_a, _feather_mask(body_region, 1))
        _add_layer("body", "textures/body.png", body_rgb_comp, body_a, body_box, group="body", depth=0.0)

    # 3. Keep the portrait intact except under independently animated brow pixels.
    # Fill only the pixels restored by the opaque brow cut at rest.
    head_full_m = (fg_mask & (yy <= int(neck_y + 6)) & (~body_m) & (~hanging_back_hair_m)) | face_core_m | front_hair_m | side_hair_m
    face_box_full = _bbox_of(head_full_m, pad=4) or face_box
    face_a = np.minimum(fg_alpha, _feather_mask(head_full_m, 1))
    face_rgb = base_rgb.copy()
    moving_brows = np.zeros_like(brows_m)
    moving_brows_cut = np.zeros_like(brows_m)
    # Derive the left/right face midline from the true midpoint between both eyes (not `head_cx`,
    # which includes ears and shifts sideways whenever one ear is hidden behind hair or the head turns slightly,
    # otherwise slicing the inner tip of one eyebrow off onto face.png!).
    brow_split = int(round(head_cx))
    try:
        from scipy import ndimage

        eye_blobs = (sclera_m | iris_m) & face_core_m
        if np.any(eye_blobs):
            labeled_e, n_e = ndimage.label(_dilate_mask(eye_blobs, size=5))
            if n_e >= 2:
                sizes_e = np.bincount(labeled_e.ravel())
                sizes_e[0] = 0
                top2 = np.argsort(sizes_e)[-2:]
                if sizes_e[top2[0]] >= max(16, int(sizes_e[top2[1]] * 0.18)):
                    b0 = _bbox_of((labeled_e == top2[0]) & eye_blobs, pad=0)
                    b1 = _bbox_of((labeled_e == top2[1]) & eye_blobs, pad=0)
                    if b0 and b1:
                        c0 = b0[0] + b0[2] * 0.5
                        c1 = b1[0] + b1[2] * 0.5
                        if abs(c1 - c0) >= hw * 0.12:
                            brow_split = int(round((c0 + c1) * 0.5))
    except Exception:
        pass
    for half in (xx < brow_split, xx >= brow_split):
        # Anchor on sclera+iris (ignoring stray black lash/hair outline specks inside face_core_m).
        eye_seed = _largest_component((sclera_m | iris_m) & face_core_m & half)
        if not np.any(eye_seed):
            eye_seed = _largest_component(eyes_all_m & face_core_m & half)
        eye = _bbox_of(eye_seed, pad=0)
        if not eye:
            continue
        x, y, w, h = eye
        gate = (
            half
            & (xx >= x - w * 0.45)
            & (xx < x + w * 1.45)
            & (yy < y + max(2, int(h * 0.1)))
            & (yy >= y - max(w * 1.15, h * 1.4))
        )
        raw_brow = brows_m & gate & head_full_m
        main_brow = _largest_component(raw_brow)
        main_box = _bbox_of(main_brow, pad=0)
        if not main_box:
            continue
        # Keep sibling brow pieces in the same horizontal band when a bangs strand splits an eyebrow into 2+ parts.
        band_pad = max(8, int(h * 0.28))
        brow_band = (yy >= main_box[1] - band_pad) & (yy < main_box[1] + main_box[3] + band_pad)
        main_area = int(np.count_nonzero(main_brow))
        band_brow = _filter_small_components(raw_brow & brow_band, max(6, int(main_area * 0.08)))
        brow = main_brow | _components_touching_seed(
            band_brow, main_brow, bridge_size=max(15, int(w * 0.45) | 1)
        )
        box = _bbox_of(brow, pad=0)
        if not box or box[2] < w * 0.25 or box[3] > max(w * 0.65, h * 0.85):
            continue
        # Sample surrounding forehead skin first so we can also capture any painted brow inner/outer tips
        # that the partmap ended slightly short of (preventing floating brow stumps on face.png!).
        init_ring = _dilate_mask(brow, 15) & (~brow) & face_skin_m & face_core_m & (~eyes_all_m) & (~hair_all_m)
        if np.any(init_ring):
            init_skin = np.median(base_rgb[init_ring], axis=0).astype(np.float32)
            brow_col = np.median(base_rgb[brow], axis=0).astype(np.float32)
            brow_contrast = float(np.abs(brow_col - init_skin).mean())
            if brow_contrast >= 14.0:
                bx0, by0, bw0, bh0 = box
                pad_x = max(18, int(round(w * 0.35)))
                pad_y = max(4, int(round(bh0 * 0.45)))
                ex0, ex1 = max(0, bx0 - pad_x), min(cw, bx0 + bw0 + pad_x)
                ey0 = max(0, by0 - pad_y)
                ey1 = min(ch, min(y - max(2, int(h * 0.08)), by0 + bh0 + pad_y))
                if ey1 > ey0 and ex1 > ex0:
                    sub_rgb = base_rgb[ey0:ey1, ex0:ex1].astype(np.float32)
                    sub_brow = brow[ey0:ey1, ex0:ex1]
                    sub_hair = hair_all_m[ey0:ey1, ex0:ex1]
                    sub_hair_fringe = _dilate_mask(sub_hair, 3) & (~sub_brow)
                    sub_allow = (
                        gate[ey0:ey1, ex0:ex1]
                        & face_core_m[ey0:ey1, ex0:ex1]
                        & (~eyes_all_m[ey0:ey1, ex0:ex1])
                        & (~sub_hair)
                        & (~sub_hair_fringe)
                    )
                    dist_skin = np.abs(sub_rgb - init_skin[None, None, :]).mean(axis=2)
                    dist_brow = np.abs(sub_rgb - brow_col[None, None, :]).mean(axis=2)
                    color_match = (
                        sub_allow
                        & (dist_skin > max(14.0, brow_contrast * 0.32))
                        & (dist_brow <= dist_skin * 1.15)
                    )
                    if np.any(color_match):
                        extra_tips = _components_touching_seed(
                            color_match, _dilate_mask(sub_brow, 5), bridge_size=9
                        )
                        brow[ey0:ey1, ex0:ex1] |= extra_tips
        # Keep 100% of `brow` intact even when bangs touch its top edge (where `brows_m` lies outside `face_core_m`),
        # and pad only into safe adjacent forehead skin so anti-aliased shadows erase cleanly from face.png.
        brow_pad = (brow | (_dilate_mask(brow, 5) & face_skin_m & face_core_m)) & (~eyes_all_m) & (~hair_all_m)
        ring = _dilate_mask(brow_pad, 13) & (~brow_pad) & face_skin_m & face_core_m
        if not np.any(ring):
            ring = _dilate_mask(brow, 9) & face_skin_m & face_core_m
        if np.any(ring):
            skin_col = np.median(base_rgb[ring], axis=0).astype(np.float32)
            # Blend strictly inside the tight brow bbox instead of copying the full canvas to float32.
            pad_box = _bbox_of(brow_pad, pad=4)
            if pad_box:
                bx, by, bw, bh = pad_box
                sub_pad = brow_pad[by : by + bh, bx : bx + bw]
                sub_brow = brow[by : by + bh, bx : bx + bw]
                sub_safe = (~eyes_all_m[by : by + bh, bx : bx + bw]) & (~hair_all_m[by : by + bh, bx : bx + bw])
                erase_a = _feather_mask(sub_pad, radius=1).astype(np.float32) / 255.0
                erase_a = np.where(sub_brow, 1.0, erase_a)
                erase_a = np.where(sub_safe, erase_a, 0.0)
                sub_face = face_rgb[by : by + bh, bx : bx + bw].astype(np.float32)
                blended = sub_face * (1.0 - erase_a[:, :, None]) + skin_col[None, None, :] * erase_a[:, :, None]
                face_rgb[by : by + bh, bx : bx + bw] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
            moving_brows |= brow
            moving_brows_cut |= brow_pad
    _add_layer("face", "textures/face.png", face_rgb, face_a, face_box_full, group="head", depth=0.0)

    # 4. Left & Right Eyes (strictly anchored to each eye's iris + Snapback diff(base, lids) so stray
    #    black outline pixels on hair/ears/chin NEVER blow up eye_L/eye_R boxes!)
    # Provider edits still contain the green screen. Match against the raw
    # portrait before despill, which changes even stationary silhouette edges.
    align_edit = _edit_aligner(raw_portrait, face_core_m | brows_m)
    aligned_edit_cache: dict[Path, np.ndarray] = {}
    diff_edit_cache: dict[int, np.ndarray] = {}

    def _get_aligned_edit(path: Path) -> np.ndarray:
        key = Path(path).resolve()
        cached = aligned_edit_cache.get(key)
        if cached is None:
            cached = align_edit(_load_aligned(key))
            aligned_edit_cache[key] = cached
        return cached

    def _mean_change(rgb: np.ndarray) -> np.ndarray:
        obj_id = id(rgb)
        cached = diff_edit_cache.get(obj_id)
        if cached is not None:
            return cached
        # Sum channels explicitly to avoid full floating-point RGB copies.
        delta = np.subtract(rgb, base_rgb, dtype=np.int16)
        np.abs(delta, out=delta)
        res = (delta[..., 0] + delta[..., 1] + delta[..., 2]).astype(np.float32) / 3
        diff_edit_cache[obj_id] = res
        return res

    lids_rgb = _get_aligned_edit(lids_path)
    lids_diff = _mean_change(lids_rgb)
    upper_face_gate = face_core_m & (yy >= int(hy - 8)) & (yy <= int(head_cy + head_ry * 0.45))
    lids_changed_all = (lids_diff > 16.0) & upper_face_gate
    eye_areas: list[int] = []

    for side, side_mask in (("L", xx < brow_split), ("R", xx >= brow_split)):
        ir_seed = _largest_component(iris_m & side_mask & face_core_m)
        diff_eye_m = _largest_component(lids_changed_all & side_mask)
        # Build a tight anatomical search window around this eye's iris (or blink diff)
        anchor_m = ir_seed if int(ir_seed.sum()) >= 25 else diff_eye_m
        if not np.any(anchor_m):
            anchor_m = _largest_component((sclera_m | iris_m) & side_mask & upper_face_gate)
        if not np.any(anchor_m):
            continue
        ab = _bbox_of(anchor_m, pad=0)
        if not ab:
            continue
        ax, ay, aw, ah = ab
        pad_x = max(24, int(aw * 0.65))
        pad_y = max(20, int(ah * 0.55))
        eye_gate = (
            side_mask
            & (xx >= max(0, ax - pad_x))
            & (xx < min(cw, ax + aw + pad_x))
            & (yy >= max(0, ay - pad_y))
            & (yy < min(ch, ay + ah + pad_y))
        )
        eye_core = _largest_component((sclera_m | iris_m) & eye_gate)
        if not np.any(eye_core):
            eye_core = (sclera_m | iris_m) & eye_gate
        if np.any(eye_core):
            # Keep only lash/eyelid outlines directly attached to this eye's sclera/iris within a tight margin
            # so disconnected cartoon nose-bridge, nostril, or muzzle lines never inflate the eye cut.
            eye_lashes = _components_touching_seed(lashes_m & eye_gate, _dilate_mask(eye_core, 5), bridge_size=3)
            ec_box = _bbox_of(eye_core, pad=0)
            if ec_box:
                ecx, ecy, ecw, ech = ec_box
                tight_lash_win = (
                    (xx >= ecx - max(6, int(ecw * 0.24)))
                    & (xx < ecx + ecw + max(6, int(ecw * 0.24)))
                    & (yy >= ecy - max(6, int(ech * 0.24)))
                    & (yy < ecy + ech + max(3, int(ech * 0.12)))
                )
                eye_lashes &= tight_lash_win
            pm_eye_m = eye_core | eye_lashes
        else:
            pm_eye_m = (sclera_m | iris_m | lashes_m) & eye_gate
        # Clip blink diff to a tight window around pm_eye_m (upper lid closes down to the lower rim,
        # never below it!) so muzzle/nose/cheek motion in multiplexed edits never inflates eye_closed downward.
        pm_box = _bbox_of(pm_eye_m, pad=0)
        if pm_box:
            px0, py0, pw0, ph0 = pm_box
            tight_lid_win = (
                side_mask
                & (xx >= max(0, px0 - max(4, int(pw0 * 0.16))))
                & (xx < min(cw, px0 + pw0 + max(4, int(pw0 * 0.16))))
                & (yy >= max(0, py0 - max(4, int(ph0 * 0.16))))
                & (yy < min(ch, py0 + ph0 + max(2, int(ph0 * 0.06))))
            )
            e_m = (diff_eye_m & tight_lid_win) if int((diff_eye_m & tight_lid_win).sum()) >= 36 else pm_eye_m
            eye_pad = max(5, min(10, int(round(min(pw0, ph0) * 0.12))))
        else:
            e_m = (diff_eye_m & eye_gate) if int((diff_eye_m & eye_gate).sum()) >= 36 else pm_eye_m
            eye_pad = 10
        if not np.any(e_m):
            e_m = pm_eye_m
        e_box = _bbox_of(e_m | pm_eye_m, pad=eye_pad)
        if not e_box:
            continue
        ex, ey, ew, eh = e_box
        piv = [round(ex + ew * 0.5, 1), round(ey + eh * 0.55, 1)]
        # Closed eyelid layer directly from Snapback `lids_rgb` with smooth elliptical feather covering
        # the full eye box so no faint open-eye outline ring peeks out when blinking!
        gy_e, gx_e = np.ogrid[:eh, :ew]
        ell_e = ((gx_e - ew * 0.5) / max(1.0, ew * 0.49)) ** 2 + ((gy_e - eh * 0.5) / max(1.0, eh * 0.49)) ** 2
        lid_patch_a = (np.clip((1.0 - ell_e) / 0.25, 0.0, 1.0) * 255.0).astype(np.uint8)
        lid_a = np.zeros((ch, cw), dtype=np.uint8)
        lid_a[ey : ey + eh, ex : ex + ew] = lid_patch_a
        lid_a = np.minimum(lid_a, fg_alpha)
        _add_layer(
            f"eye_{side}_closed",
            f"textures/eye_{side}_closed.png",
            lids_rgb,
            lid_a,
            e_box,
            group="head",
            depth=0.0,
            extra={"role": f"lid_{side}"},
        )
        # Open eye sclera + lashes + iris (keep base_rgb exact at neutral gaze; fill catchlights inside iris)
        scl_m = sclera_m & eye_gate
        ir_m = ir_seed.copy()
        try:
            from scipy import ndimage

            ir_m = ndimage.binary_fill_holes(ir_m) & (~lashes_m) & eye_gate
        except Exception:
            pass
        scl_color = np.median(base_rgb[scl_m], axis=0).astype(np.uint8) if np.any(scl_m) else np.array([248, 248, 250], dtype=np.uint8)
        eye_base_rgb = base_rgb.copy()
        if np.any(ir_m):
            eye_base_rgb[ir_m] = scl_color
        eye_a = np.minimum(_feather_mask(_dilate_mask(pm_eye_m, 5), 2), fg_alpha)
        mask_tex = f"textures/eye_{side}_mask.png"
        scl_opening = _feather_mask((scl_m | ir_m) & (~lashes_m), 1)
        opening = scl_opening > 127
        eye_areas.append(int(np.count_nonzero(opening)))
        if not np.any(opening & lids_changed_all):
            warnings.append(f"Eye {side} shows no blink change inside its mask. Inspect lids and partmap.")
        textures[mask_tex] = _crop_rgba_png(np.full_like(base_rgb, 255), scl_opening, e_box)
        _add_layer(
            f"eye_{side}",
            f"textures/eye_{side}.png",
            eye_base_rgb,
            eye_a,
            e_box,
            group="head",
            depth=0.0,
            extra={"role": f"eye_{side}", "mask": mask_tex, "pivot": piv},
        )
        # Iris layer
        ir_box = _bbox_of(ir_m, pad=2)
        if ir_box:
            ir_a = _feather_mask(ir_m, 1)
            # Measure the opening, excluding texture padding and blink-edit spill.
            aperture = _bbox_of(opening & eye_gate, pad=0) or ir_box
            iris_bounds = _bbox_of(ir_m, pad=0) or ir_box
            travel = [round(min(aperture[i] * factor, iris_bounds[i] * 0.45), 2)
                      for i, factor in ((2, 0.18), (3, 0.12))]
            _add_layer(
                f"iris_{side}",
                f"textures/iris_{side}.png",
                base_rgb,
                ir_a,
                ir_box,
                group="head",
                depth=0.0,
                extra={
                    "role": f"iris_{side}",
                    "pivot": piv,
                    "clip": f"eye_{side}",
                    "range": travel,
                },
            )

    if len(eye_areas) < 2 or min(eye_areas) < max(4, face_pixels * 0.0005):
        warnings.append("An eye mask is missing or nearly empty. Inspect the partmap before using eye motion.")
    elif min(eye_areas) < max(eye_areas) * 0.25:
        warnings.append("Eye masks differ greatly in size. Check both eyes in the partmap.")

    # 5. Mouth frames (closed + half + open + round + wide)
    #    Locate from Snapback `diff(base, mouth_edits)` inside the tight lower-center mouth gate.
    #    Crop all 5 visemes with the exact same soft feathered skin mask: at rest (`closed`), 100% identical
    #    to `base.png`; when speaking, Snapback's skin-locked edits blend seamlessly with zero double-mouth!
    viseme_order = ["closed", "half", "open", "round", "wide"]
    loaded_mouths: dict[str, np.ndarray] = {"closed": base_rgb}
    for vname in viseme_order[1:]:
        if vname in mouth_paths and Path(mouth_paths[vname]).is_file():
            loaded_mouths[vname] = _get_aligned_edit(Path(mouth_paths[vname]))

    # Locate the mouth strictly inside the lower-center face (excluding ears, eyes, and red-hair
    # anti-aliasing along the temple/ear boundary which can otherwise classify as dark-red `mouth`).
    lower_center_face = (
        face_core_m
        & (~parts["ears"])
        & (~eyes_all_m)
        & (~_dilate_mask(hair_all_m, size=5))
        & (np.abs(xx - head_cx) <= hw * 0.28)
        & (yy > int(hy + hh * 0.45))
        & (yy < int(hy + hh * 0.97))
    )
    m_seed_m = _largest_component(mouth_m & lower_center_face)
    if not np.any(m_seed_m):
        # Tiny chibi closed mouths can be missed by the partmap; recover exact mouth location
        # from the actual speaking edits (`open`, `round`, `wide`, `half`) inside lower_center_face.
        edit_union = np.zeros((ch, cw), dtype=bool)
        for vname, m_rgb in loaded_mouths.items():
            if vname == "closed":
                continue
            d_edit = _mean_change(m_rgb)
            lc_vals = d_edit[lower_center_face]
            lc_noise = float(np.median(lc_vals)) if lc_vals.size else 0.0
            edit_union |= (d_edit > max(20.0, lc_noise + 14.0)) & lower_center_face
        recovered = _largest_component(edit_union)
        if int(np.count_nonzero(recovered)) >= max(4, face_pixels * 0.00015):
            m_seed_m = recovered
    if not np.any(m_seed_m):
        m_seed_m = _largest_component(mouth_m & face_core_m & (~parts["ears"]))
    if not np.any(m_seed_m):
        warnings.append("Mouth position was estimated. Check lip alignment and the partmap.")
        m_seed_m = np.zeros((ch, cw), dtype=bool)
        m_seed_m[int(head_cy + head_ry * 0.45) : int(head_cy + head_ry * 0.68), int(head_cx - head_rx * 0.20) : int(head_cx + head_rx * 0.20)] = True

    seed_box = _bbox_of(m_seed_m, pad=0)
    m_cx = (seed_box[0] + seed_box[2] * 0.5) if seed_box else head_cx
    m_cy = (seed_box[1] + seed_box[3] * 0.5) if seed_box else (head_cy + head_ry * 0.56)
    if abs(m_cx - head_cx) > hw * 0.28 or not hy + hh * 0.45 < m_cy < hy + hh * 0.97:
        warnings.append("Mouth appears outside the lower center of the face. Check the partmap.")

    face_interior = face_core_m & (~body_m) & (~hair_all_m) & (~parts["ears"])
    safe_mouth_interior = face_interior & (~_dilate_mask(~face_interior, size=7))
    mouth_surface = safe_mouth_interior if np.any(safe_mouth_interior & _dilate_mask(m_seed_m, size=9)) else face_interior
    mouth_gate = (
        mouth_surface
        & (~eyes_all_m)
        & (np.abs(xx - m_cx) <= max(44.0, head_rx * 0.42))
        & (yy >= int(m_cy - max(18.0, head_ry * 0.14)))
        & (yy <= int(min(neck_y - 4.0, m_cy + max(28.0, head_ry * 0.24))))
    )
    # Detect the actual painted closed-mouth stroke on base_rgb around m_seed_m so:
    # 1) the shared mouth oval always fully covers the closed mouth line on face.png,
    # 2) _synthesize_half_mouth erases the full closed-mouth stroke cleanly (no ghost line underneath), and
    # 3) any speaking edit (e.g. a compact 'oh/oo' round mouth) that leaves unchanged horizontal corners
    #    of the base closed mouth ('─o─') has those leftover corners smoothly skin-inpainted out.
    mouth_skin_cand = face_skin_m & face_core_m & (~m_seed_m) & (~eyes_all_m) & (~hair_all_m)
    skin_ring = _dilate_mask(m_seed_m, size=max(19, int(round(head_rx * 0.22)) | 1)) & mouth_skin_cand & mouth_gate
    if not np.any(skin_ring):
        skin_ring = mouth_skin_cand & mouth_gate
    base_mouth_stroke = np.zeros((ch, cw), dtype=bool)
    if np.any(skin_ring) and seed_box:
        skin_med = np.median(base_rgb[skin_ring], axis=0).astype(np.float32)
        skin_luma = float(0.299 * skin_med[0] + 0.587 * skin_med[1] + 0.114 * skin_med[2])
        sx0, sy0, sw0, sh0 = seed_box
        pad_x = max(14, int(round(max(sw0 * 0.55, head_rx * 0.18))))
        pad_y = max(5, int(round(max(sh0 * 0.45, head_ry * 0.04))))
        closed_search = (
            mouth_gate
            & (xx >= sx0 - pad_x)
            & (xx < sx0 + sw0 + pad_x)
            & (yy >= sy0 - pad_y)
            & (yy < sy0 + sh0 + pad_y)
        )
        cb = _bbox_of(closed_search, pad=0)
        if cb:
            cx0, cy0, cw0, ch0 = cb
            sub_rgb = base_rgb[cy0 : cy0 + ch0, cx0 : cx0 + cw0].astype(np.float32)
            sub_luma = 0.299 * sub_rgb[..., 0] + 0.587 * sub_rgb[..., 1] + 0.114 * sub_rgb[..., 2]
            sub_dist = np.abs(sub_rgb - skin_med[None, None, :]).mean(axis=2)
            stroke = ((skin_luma - sub_luma > 8.0) | (sub_dist > 12.0)) & closed_search[cy0 : cy0 + ch0, cx0 : cx0 + cw0]
            if np.any(stroke):
                # Bridge across the center skin gap of anime broken-line closed mouths ('-   -').
                mouth_bridge = max(19, int(round(head_rx * 0.22)) | 1)
                sub_seed = _dilate_mask(m_seed_m[cy0 : cy0 + ch0, cx0 : cx0 + cw0], size=mouth_bridge)
                base_mouth_stroke[cy0 : cy0 + ch0, cx0 : cx0 + cw0] = _components_touching_seed(
                    stroke, sub_seed, bridge_size=mouth_bridge
                )

    m_union_m = m_seed_m | base_mouth_stroke
    motion: dict[str, int] = {}
    changed_by_viseme: dict[str, np.ndarray] = {}
    min_motion = max(4, face_pixels * 0.0002)
    drifting: list[str] = []
    # Exclude eye/brow zones when measuring surrounding face drift so multiplexed eye+mouth edits
    # do not trigger false drift warnings on the mouth pass.
    surrounding_face = face_core_m & ~mouth_gate & ~_dilate_mask(eyes_all_m | moving_brows | brows_m, size=15)
    mouth_seed_zone = _dilate_mask(m_seed_m | base_mouth_stroke, size=max(21, int(round(head_rx * 0.25)) | 1))
    for vname, m_rgb in list(loaded_mouths.items()):
        if vname == "closed":
            continue
        diff_base = _mean_change(m_rgb)
        # A whole-image exposure shift is not lip motion. Compare against
        # the surrounding face before including pixels in the shared crop.
        surroundings = diff_base[surrounding_face]
        noise = float(np.median(surroundings)) if surroundings.size else 0.0
        raw_changed = (diff_base > max(16.0, noise + 12.0)) & mouth_gate
        # Keep only lip motion clustered around the mouth so stray cheek/chin jitter cannot bloat the crop.
        changed_mouth = _components_touching_seed(raw_changed, mouth_seed_zone, bridge_size=9)
        # Erase unchanged horizontal corners of the base closed mouth ('─o─') sticking strictly OUTSIDE the
        # horizontal span [nx0, nx0 + nw) of a narrower new mouth shape (so full upper/lower lips on wide/open
        # mouths whose lip color matches base_rgb are NEVER erased!).
        if np.any(base_mouth_stroke) and np.any(changed_mouth):
            nbox = _bbox_of(changed_mouth, pad=0)
            if nbox:
                nx0, _ny0, nw, _nh = nbox
                outside_new_x = (xx < nx0) | (xx >= nx0 + nw)
                new_lip_guard = _dilate_mask(changed_mouth, size=3)
                try:
                    from scipy import ndimage

                    new_lip_guard = ndimage.binary_fill_holes(new_lip_guard)
                except Exception:
                    pass
                leftover_raw = base_mouth_stroke & outside_new_x & (diff_base <= max(20.0, noise + 14.0)) & (~new_lip_guard)
                if np.any(leftover_raw):
                    erase_leftover = _dilate_mask(leftover_raw, size=5) & outside_new_x & (~new_lip_guard) & mouth_gate
                    if np.any(erase_leftover):
                        clean_skin = face_skin_m & face_core_m & (~base_mouth_stroke) & (~changed_mouth) & (~erase_leftover)
                        m_rgb = _inpaint_skin_region(m_rgb, erase_leftover, clean_skin)
                        loaded_mouths[vname] = m_rgb
        changed_by_viseme[vname] = changed_mouth
        motion[vname] = int(np.count_nonzero(changed_mouth))
        if np.count_nonzero(surroundings > 32) > face_pixels * 0.15:
            drifting.append(vname)
        if motion[vname] >= min_motion:
            m_union_m |= changed_mouth

    if (
        synthesize_half_mouth
        and "half" not in loaded_mouths
        and "open" in loaded_mouths
        and motion.get("open", 0) >= min_motion
    ):
        half_rgb = _synthesize_half_mouth(
            base_rgb,
            loaded_mouths["open"],
            changed_by_viseme["open"],
            m_seed_m | base_mouth_stroke,
            face_skin_m & face_core_m & (~base_mouth_stroke),
            face_core_m,
        )
        loaded_mouths["half"] = half_rgb
        diff_half = _mean_change(half_rgb)
        changed_half = (diff_half > 16.0) & mouth_gate
        motion["half"] = int(np.count_nonzero(changed_half))
        if motion["half"] >= min_motion:
            m_union_m |= changed_half

    if max(motion.values(), default=0) < min_motion:
        raise LayerQualityError(
            "No visible mouth movement. Retry Build to replace only the speech poses.",
            *(f"mouth_{name}" for name in motion),
        )
    weak = [v for v in viseme_order[1:] if motion.get(v, 0) < min_motion]
    if weak:
        warnings.append(f"Missing or nearly static mouth frames ({', '.join(weak)}). Using other speech poses.")
    if drifting:
        warnings.append(f"Mouth edits also changed much of the face ({', '.join(drifting)}). Check for visible seams.")

    m_box_base = _bbox_of(m_union_m, pad=12)
    if m_box_base:
        mx, my, mw, mh = m_box_base
        gy, gx = np.ogrid[:mh, :mw]
        cy_m, cx_m = mh * 0.5, mw * 0.5
        ell = ((gx - cx_m) / max(1.0, mw * 0.49)) ** 2 + ((gy - cy_m) / max(1.0, mh * 0.49)) ** 2
        m_alpha_patch = (np.clip((1.0 - ell) / 0.30, 0.0, 1.0) * 255.0).astype(np.uint8)
        m_alpha_full = np.zeros((ch, cw), dtype=np.uint8)
        m_alpha_full[my : my + mh, mx : mx + mw] = m_alpha_patch
        # Clip strictly inside the face interior so chibi mouth cuts never spill across the chin onto the neck.
        mouth_clip_a = _feather_mask(face_interior, radius=2)
        m_alpha_full = np.minimum(m_alpha_full, np.minimum(fg_alpha, mouth_clip_a))

        frame_files: list[str] = []
        viseme_names: list[str] = []
        for vname in viseme_order:
            src_rgb = loaded_mouths.get(vname)
            if src_rgb is None or vname in weak:
                continue
            fname = f"textures/mouth_{vname}.png"
            textures[fname] = _crop_rgba_png(src_rgb, m_alpha_full, m_box_base)
            frame_files.append(fname)
            viseme_names.append(vname)
        if len(frame_files) > 2 and len({textures[f] for f in frame_files[1:]}) == 1:
            warnings.append("All speaking poses are identical. Regenerate individual mouth layers for more natural speech.")
        if frame_files:
            layers.append({
                "id": "mouth",
                "texture": frame_files[0],
                "frames": frame_files,
                "visemes": viseme_names,
                "x": mx,
                "y": my,
                "w": mw,
                "h": mh,
                "group": "head",
                "depth": 0.0,
                "role": "mouth",
                "pivot": [round(mx + mw * 0.5, 1), round(my + mh * 0.42, 1)],
            })

    # 6. Expression overlays (optional)
    #    Inset face_core_m slightly from the outer contour so subtle jawline/cheek shifts in an expression edit
    #    never paint double-chins or green background slivers along the face outline.
    # Keep brows below expression patches so unchanged brows remain visible.
    brow_cut_mask = moving_brows_cut if np.any(moving_brows_cut) else moving_brows
    br_box = _bbox_of(brow_cut_mask, pad=3)
    if br_box:
        brow_a = np.where(moving_brows, fg_alpha, np.minimum(_feather_mask(_dilate_mask(brow_cut_mask, 3), radius=1), fg_alpha))
        _add_layer("brows", "textures/brows.png", base_rgb, brow_a,
                   br_box, group="head", extra={"split_x": brow_split})
    # Exclude ears from expression patches so subtle ear-contour shifts never leak into smile/surprised cuts.
    # Preserve upper-forehead/brow pixels meeting front bangs so erosion only trims outer cheek/jaw/ear contours.
    ears_guard = _dilate_mask(parts["ears"], size=5)
    expression_face = (face_core_m & (~parts["ears"])) | moving_brows
    expr_face_gate = expression_face & (~hair_all_m) & (~ears_guard)
    try:
        from scipy import ndimage

        erode_source = expression_face | (front_hair_m & (yy < int(head_cy)))
        eroded_face = ndimage.binary_erosion(erode_source, iterations=5)
        if int(eroded_face.sum()) >= 200:
            expr_face_gate = (eroded_face | brow_cut_mask) & (~hair_all_m) & (~ears_guard)
    except Exception:
        pass

    expressions_meta: list[dict[str, Any]] = []
    mux_expr_set = set(mux_expressions or ())
    expr_items = expression_paths or {}
    upper_expr_cut = int(m_cy - max(14.0, head_ry * 0.14))
    min_expr_blob = max(16, int(face_pixels * 0.00015))
    for eid, epath in expr_items.items():
        if not Path(epath).is_file():
            continue
        er_rgb = _get_aligned_edit(Path(epath))
        er_green_dom = er_rgb[:, :, 1].astype(np.int16) - np.maximum(er_rgb[:, :, 0], er_rgb[:, :, 2]).astype(np.int16)
        diff = _mean_change(er_rgb)
        gate = expr_face_gate & (yy < upper_expr_cut) if eid in mux_expr_set else expr_face_gate
        changed = (diff > 14.0) & gate & (er_green_dom < 28)
        if not np.any(changed):
            warnings.append(f"Expression '{eid}' has no visible facial changes. Regenerate its source layer.")
            continue
        changed = _filter_small_components(changed, min_expr_blob)
        # If an expression altered a brow region, cover the entire resting brow footprint solidly
        # so the resting brow (from brows.png or face.png) can never peek underneath the raised brow.
        covers_brows = False
        for half in (xx < brow_split, xx >= brow_split):
            side_brow = (brow_cut_mask | brows_m) & half & gate
            if np.any(side_brow) and np.any(changed & _dilate_mask(side_brow, 21)):
                changed |= _dilate_mask(side_brow, 7) & gate
                covers_brows = True
        # Close transparent pupil/iris pinholes inside any eye region that the expression visibly altered,
        # without filling unrelated nose/cheek areas outside the eyes.
        try:
            from scipy import ndimage

            eye_filled = ndimage.binary_fill_holes(_dilate_mask(changed, 5)) & _dilate_mask(eyes_all_m, 7) & gate
            if np.any(eye_filled):
                changed |= eye_filled
        except Exception:
            pass
        ebox = _bbox_of(changed, pad=8) or face_box
        patch_a = np.minimum(_feather_mask(_dilate_mask(changed, 7), 3), fg_alpha)
        tex_main = f"textures/expr_{eid}.png"
        textures[tex_main] = _crop_rgba_png(er_rgb, patch_a, ebox)
        # Talk variant blanks out BOTH the neutral mouth box AND any wider expression mouth corners
        # (per BaoCut puppet-format-spec.md §2.3: when an expression draws a wider mouth than neutral,
        # the entire expression mouth must be blanked in `talk` so speaking visemes never collide with smile corners).
        talk_a = patch_a.copy()
        if m_box_base and eid not in mux_expr_set:
            mx, my, mw, mh = m_box_base
            expr_mouth_zone = (
                (np.abs(xx - m_cx) <= max(mw * 0.95, head_rx * 0.55))
                & (yy >= int(m_cy - max(mh * 0.65, head_ry * 0.16)))
                & (yy <= int(min(neck_y - 2.0, m_cy + max(mh * 0.85, head_ry * 0.24))))
            )
            blank_mask = np.zeros((ch, cw), dtype=bool)
            blank_mask[my : my + mh, mx : mx + mw] = True
            blank_mask = blank_mask | (changed & expr_mouth_zone)
            blank_a = _feather_mask(_dilate_mask(blank_mask, size=17), radius=3)
            talk_a = np.round(talk_a.astype(np.float32) * (1.0 - blank_a.astype(np.float32) / 255.0)).astype(np.uint8)
        tex_talk = f"textures/expr_{eid}_talk.png"
        textures[tex_talk] = _crop_rgba_png(er_rgb, talk_a, ebox)
        expr_entry: dict[str, Any] = {
            "id": f"expr_{eid}",
            "texture": tex_main,
            "talk": tex_talk,
            "x": ebox[0],
            "y": ebox[1],
            "w": ebox[2],
            "h": ebox[3],
            "group": "head",
            "depth": 0.0,
            "role": "expr",
            "expression": eid,
        }
        if covers_brows:
            expr_entry["covers_brows"] = True
        layers.append(expr_entry)
        expressions_meta.append({"id": eid, "label": {"en": eid.title()}})

    existing_expr_ids = {item["id"] for item in expressions_meta}
    proc_list: list[str] = []
    for peid in procedural_expressions or ():
        clean_p = str(peid or "").strip().lower()
        if clean_p and clean_p not in existing_expr_ids and clean_p not in proc_list:
            proc_list.append(clean_p)
            expressions_meta.append({"id": clean_p, "label": {"en": clean_p.title()}, "mode": "procedural"})

    # 7. Front hair / side hair (kept cleanly synced with base_rgb head; no bald scalp exposed underneath)
    sh_box = _bbox_of(side_hair_m & (~face_core_m), pad=4)
    if sh_box:
        sh_a = np.minimum(fg_alpha, _feather_mask(side_hair_m & (~face_core_m), 1))
        _add_layer("side_hair", "textures/side_hair.png", base_rgb, sh_a, sh_box, group="hair_side", depth=0.06)

    fh_box = _bbox_of(front_hair_m, pad=4)
    if fh_box:
        fh_a = np.minimum(fg_alpha, _feather_mask(front_hair_m, 1))
        _add_layer("front_hair", "textures/front_hair.png", base_rgb, fh_a, fh_box, group="hair_front", depth=0.03)

    if stretched:
        warnings.append(f"Aspect ratio changed during alignment. Inspect {', '.join(stretched)} for distortion.")
    profile_id = (AVATAR_STYLES.get(style) or AVATAR_STYLES["anime"])["profile_id"]
    model = {
        "format": "baocut-puppet",
        "version": 1,
        "name": name,
        "canvas": [cw, ch],
        "profile": {"id": profile_id, "facing": "front", "glasses": False},
        "anchors": {
            "head": {"cx": round(head_cx, 1), "cy": round(head_cy, 1), "rx": round(head_rx, 1), "ry": round(head_ry, 1)},
            "face": [face_box[0], face_box[1], face_box[0] + face_box[2], face_box[1] + face_box[3]],
            "neck_y": round(neck_y, 1),
            "collar_y": round(min(ch - 1, neck_y + head_ry * 0.25), 1),
            "top_y": round(top_y, 1),
            "bottom_y": round(bottom_y, 1),
            "chest": {
                "cx": round(chest_cx, 1),
                "cy": round(chest_cy, 1),
                "rx": round(chest_box[2] * 0.4, 1),
                "ry": round(chest_box[3] * 0.3, 1),
            },
        },
        "rig": {
            "neck": {"twist": 0.5},
            "pipeline": pipeline,
            **({"procedural_expressions": proc_list} if proc_list else {}),
        },
        "quality": {"warnings": warnings, "eye_mask_pixels": eye_areas, "mouth_change_pixels": motion},
        "expressions": expressions_meta,
        "layers": layers,
    }

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("model.json", json.dumps(model, ensure_ascii=False, indent=1))
        for tname, tbytes in textures.items():
            zf.writestr(tname, tbytes)
    puppet_bytes = zbuf.getvalue()

    # Build 256x384 transparent WebP thumbnail from keyed base portrait
    thumb_rgba = Image.fromarray(np.dstack([base_rgb, fg_alpha]), mode="RGBA")
    thumb_rgba.thumbnail((256, 384), Image.Resampling.LANCZOS)
    tbuf = io.BytesIO()
    thumb_rgba.save(tbuf, format="WEBP", quality=88)
    return puppet_bytes, tbuf.getvalue()
