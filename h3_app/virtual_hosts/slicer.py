"""Transform aligned portrait layers into a puppet archive and thumbnail."""
from __future__ import annotations

from dataclasses import dataclass, replace as dc_replace
import io
import json
from pathlib import Path
from typing import Any, Mapping
import zipfile

import numpy as np
from PIL import Image

from h3_app.errors import H3Error
from .prompts import AVATAR_STYLES


@dataclass(frozen=True)
class SlicerTuning:
    """Parameterized post-processing knobs for smart CPU re-slicing & auto-adjustment."""

    chroma_mode: str = "balanced"            # "balanced" | "tight_green" | "aggressive_despill"
    align_partmap: bool = False              # Silhouette nearest-neighbor alignment of partmap onto base
    brow_mode: str = "standard"              # "standard" | "expand_snap" | "tight_hair_guard" | "bake_into_face"
    lid_pad_scale: float = 1.0               # 0.65..1.55 scaling of closed-eyelid crop window & pad
    lid_feather: float = 0.25                # 0.08..0.45 feather width of closed-eyelid ellipse
    clip_lids_below_brows: bool = False      # Mask closed-eyelid alpha cleanly below brows
    iris_erase_dilate: int = 2               # Extra dilation (0..7) when erasing iris onto open sclera
    eye_mask_pad: int = 0                    # Extra dilation (0..6) on open sclera/iris mask to avoid iris clipping
    mouth_wing_cleanup: str = "standard"     # "standard" | "aggressive" | "off"
    mouth_color_match: bool = False          # Match mouth-patch skin ring RGB to base portrait
    mouth_box_pad: int = 12                  # 6..24 padding around union mouth bounding box
    half_mouth_scale_y: float = 0.58         # 0.40..0.78 vertical compression for synthetic half mouth
    expr_erode_iters: int = 5                # 0..12 inward erosion of expression face gate
    expr_diff_thresh: float = 14.0           # 8.0..28.0 pixel change threshold for expression patches
    force_covers_brows: tuple[str, ...] = () # Expression IDs forced to solidly cover resting brows
    expr_mouth_blank_dilate: int = 17        # 9..35 dilation for talk-mode mouth blanking

    def with_patch(self, patch: Mapping[str, Any] | None) -> "SlicerTuning":
        if not patch:
            return self
        updates: dict[str, Any] = {}
        if "chroma_mode" in patch and str(patch["chroma_mode"]) in ("balanced", "tight_green", "aggressive_despill"):
            updates["chroma_mode"] = str(patch["chroma_mode"])
        if "align_partmap" in patch:
            updates["align_partmap"] = bool(patch["align_partmap"])
        if "brow_mode" in patch and str(patch["brow_mode"]) in ("standard", "expand_snap", "tight_hair_guard", "bake_into_face"):
            updates["brow_mode"] = str(patch["brow_mode"])
        if "lid_pad_scale" in patch:
            updates["lid_pad_scale"] = float(np.clip(float(patch["lid_pad_scale"]), 0.65, 1.55))
        if "lid_feather" in patch:
            updates["lid_feather"] = float(np.clip(float(patch["lid_feather"]), 0.08, 0.45))
        if "clip_lids_below_brows" in patch:
            updates["clip_lids_below_brows"] = bool(patch["clip_lids_below_brows"])
        if "iris_erase_dilate" in patch:
            updates["iris_erase_dilate"] = int(np.clip(int(patch["iris_erase_dilate"]), 0, 7))
        if "eye_mask_pad" in patch:
            updates["eye_mask_pad"] = int(np.clip(int(patch["eye_mask_pad"]), 0, 6))
        if "mouth_wing_cleanup" in patch and str(patch["mouth_wing_cleanup"]) in ("standard", "aggressive", "off"):
            updates["mouth_wing_cleanup"] = str(patch["mouth_wing_cleanup"])
        if "mouth_color_match" in patch:
            updates["mouth_color_match"] = bool(patch["mouth_color_match"])
        if "mouth_box_pad" in patch:
            updates["mouth_box_pad"] = int(np.clip(int(patch["mouth_box_pad"]), 6, 24))
        if "half_mouth_scale_y" in patch:
            updates["half_mouth_scale_y"] = float(np.clip(float(patch["half_mouth_scale_y"]), 0.40, 0.78))
        if "expr_erode_iters" in patch:
            updates["expr_erode_iters"] = int(np.clip(int(patch["expr_erode_iters"]), 0, 12))
        if "expr_diff_thresh" in patch:
            updates["expr_diff_thresh"] = float(np.clip(float(patch["expr_diff_thresh"]), 8.0, 28.0))
        if "force_covers_brows" in patch:
            raw_fb = patch["force_covers_brows"]
            merged = list(self.force_covers_brows)
            if isinstance(raw_fb, (list, tuple, set)):
                for item in raw_fb:
                    s = str(item or "").strip().lower()
                    if s and s not in merged:
                        merged.append(s)
            updates["force_covers_brows"] = tuple(merged)
        if "expr_mouth_blank_dilate" in patch:
            updates["expr_mouth_blank_dilate"] = int(np.clip(int(patch["expr_mouth_blank_dilate"]), 9, 35))
        return dc_replace(self, **updates) if updates else self

    def non_default_dict(self) -> dict[str, Any]:
        default = SlicerTuning()
        out: dict[str, Any] = {}
        for fld in self.__dataclass_fields__:
            val = getattr(self, fld)
            if val != getattr(default, fld):
                out[fld] = list(val) if isinstance(val, tuple) else val
        return out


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


def _chroma_key_rgba(rgb: np.ndarray, *, mode: str = "balanced") -> tuple[np.ndarray, np.ndarray]:
    """Border-connected green-screen chroma key + edge despill -> (despilled_rgb, alpha_uint8).

    Only keys background pixels reachable from the image borders (so green eyes/clothes inside
    the character are never punched out), and despills green fringe along the silhouette edge.
    ``mode`` supports ``"balanced"`` (default), ``"tight_green"`` (protects dark/teal green
    clothing), and ``"aggressive_despill"`` (scrubs wispy green hair halos & trapped pockets).
    """
    from collections import deque

    clean_mode = mode if mode in ("balanced", "tight_green", "aggressive_despill") else "balanced"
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
    if clean_mode == "tight_green":
        dist_green_lim, gdom_lim, g_floor, dist_dom_lim, seed_lim = 46.0, 55.0, 82.0, 110.0, 36.0
        pocket_dist, pocket_gdom, pocket_g, pocket_r = 24.0, 92.0, 150.0, 18.0
        edge_sz, spill_off, spill_div, despill_sz = 7, 10.0, 40.0, 9
    elif clean_mode == "aggressive_despill":
        dist_green_lim, gdom_lim, g_floor, dist_dom_lim, seed_lim = 72.0, 26.0, 40.0, 155.0, 56.0
        pocket_dist, pocket_gdom, pocket_g, pocket_r = 42.0, 65.0, 125.0, 32.0
        edge_sz, spill_off, spill_div, despill_sz = 13, 1.0, 24.0, 15
    else:
        dist_green_lim, gdom_lim, g_floor, dist_dom_lim, seed_lim = 62.0, 35.0, 45.0, 140.0, 48.0
        pocket_dist, pocket_gdom, pocket_g, pocket_r = 28.0, 85.0, 145.0, 22.0
        edge_sz, spill_off, spill_div, despill_sz = 9, 4.0, 34.0, 11

    cand = dist < (dist_green_lim if bg_is_green else 82.0)
    if bg_is_green:
        cand = cand | ((green_dom > gdom_lim) & (g > g_floor) & (dist < dist_dom_lim))
    border_seed = cand & (dist < seed_lim) if bg_is_green else cand

    # Flood-fill connected background starting from border seed pixels (OpenCV SIMD fast path + SciPy fallback).
    try:
        import cv2

        _cnt, labeled = cv2.connectedComponents(cand.astype(np.uint8), connectivity=4)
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
        if len(border_labels):
            lut = np.zeros(_cnt, dtype=bool)
            lut[border_labels] = True
            bg_mask = lut[labeled]
        else:
            bg_mask = np.zeros((h, w), dtype=bool)
    except Exception:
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
        enclosed_core = (dist < pocket_dist) & (green_dom > pocket_gdom) & (g > pocket_g) & (r < pocket_r)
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

        # Also key narrow shaded/anti-aliased chroma-green slits & enclosed hair-strand pockets
        # (e.g. between twin-tails, ears, and neck), capped by component area so green clothing stays intact.
        if clean_mode == "tight_green":
            slit_gdom, slit_g, slit_r_mul, slit_b_mul, border_reach = 42.0, 85.0, 1.45, 1.35, 45
            max_slit_frac = 0.015
        elif clean_mode == "aggressive_despill":
            slit_gdom, slit_g, slit_r_mul, slit_b_mul, border_reach = 18.0, 45.0, 1.25, 1.20, 59
            max_slit_frac = 0.025
        else:
            slit_gdom, slit_g, slit_r_mul, slit_b_mul, border_reach = 26.0, 58.0, 1.38, 1.30, 45
            max_slit_frac = 0.018
        near_border = _dilate_mask(bg_mask, size=border_reach) & (~bg_mask)
        slit_cand = (
            near_border
            & (green_dom >= slit_gdom)
            & (g >= slit_g)
            & (g > r * slit_r_mul)
            & (g > b * slit_b_mul)
        )
        if np.any(slit_cand):
            max_slit_px = max(1, int(h * w * max_slit_frac))
            try:
                from scipy import ndimage

                slit_lbl, slit_n = ndimage.label(slit_cand)
                if slit_n > 0:
                    slit_sizes = ndimage.sum(slit_cand, slit_lbl, range(1, slit_n + 1))
                    keep_slit = [i + 1 for i, sz in enumerate(slit_sizes) if sz < max_slit_px]
                    if keep_slit:
                        slit_mask = np.isin(slit_lbl, keep_slit)
                        # Absorb adjacent `cand` fringe pixels connected to accepted narrow hair slits.
                        near_cand = near_border & cand
                        nc_lbl, _ = ndimage.label(near_cand | slit_mask)
                        nc_ids = np.unique(nc_lbl[slit_mask])
                        nc_ids = nc_ids[nc_ids > 0]
                        if len(nc_ids):
                            nc_sizes = ndimage.sum(near_cand | slit_mask, nc_lbl, nc_ids)
                            keep_nc = [int(cid) for cid, sz in zip(nc_ids, nc_sizes) if sz < max_slit_px]
                            if keep_nc:
                                slit_mask = slit_mask | np.isin(nc_lbl, keep_nc)
                        bg_mask = bg_mask | slit_mask
            except Exception:
                if int(np.count_nonzero(slit_cand)) < max_slit_px:
                    bg_mask = bg_mask | slit_cand

    # Ink-preserving RGB-guided sub-pixel alpha + algebraic unmixing + strict alpha<=0.05 RGB bleed.
    fg_mask = ~bg_mask
    rgb_f = rgb.astype(np.float32) / 255.0
    from h3_app.imaging import edge_matte

    cv2_mod = edge_matte.load_cv2()
    alpha_f, band_mask = edge_matte.build_soft_alpha(
        rgb_f, fg_mask, band_radius=1, gf_r=2, gf_eps=3e-4, cv2=cv2_mod
    )
    edge_band = fg_mask & _dilate_mask(bg_mask, size=edge_sz)
    if bg_is_green and np.any(edge_band):
        spill = np.clip((green_dom - spill_off) / spill_div, 0.0, 1.0)
        spill_alpha = np.clip(1.0 - spill, 0.0, 1.0)
        # Intersect guided alpha cleanly with green-spill drop so wispy chroma fringe vanishes.
        alpha_f[edge_band] = np.minimum(alpha_f[edge_band], spill_alpha[edge_band])
        drop_floor = 0.18 if clean_mode == "aggressive_despill" else 0.12
        alpha_f[edge_band & (alpha_f < drop_floor)] = 0.0
        band_mask = band_mask | (edge_band & (alpha_f > 0.05) & (alpha_f < 0.85))
    # Preserve solid foreground & dark ink lines (alpha >= 0.85) bit-exact while unmixing fringe.
    unmixed_f = edge_matte.unmix_foreground(
        rgb_f, alpha_f, band_mask, radius=4, bg_color=(bg / 255.0), cv2=cv2_mod
    )
    out_rgb_f = np.where((alpha_f >= 0.85)[..., None], rgb_f, unmixed_f)
    solid_green_rim = np.zeros((h, w), dtype=bool)
    if bg_is_green:
        # Despill both semi-transparent fringe and strongly green-tinted solid rim pixels near bg_mask,
        # while keeping non-green dark ink lines (green_dom <= 8.0) bit-exact.
        near_despill = _dilate_mask(bg_mask, size=despill_sz)
        solid_green_rim = near_despill & (alpha_f >= 0.85) & (green_dom > 8.0)
        despill_band = near_despill & (green_dom > 2.0) & ((alpha_f < 0.85) | (green_dom > 8.0))
        if np.any(despill_band):
            rb_cap = np.maximum(out_rgb_f[despill_band, 0], out_rgb_f[despill_band, 2])
            if clean_mode == "aggressive_despill":
                rb_cap = rb_cap * 0.96
            out_rgb_f[despill_band, 1] = np.minimum(out_rgb_f[despill_band, 1], rb_cap)
    # Bleed foreground RGB into transparent pixels (alpha <= 0.05) so bilinear filtering never pulls green/black.
    out_rgb_f = edge_matte.bleed_transparent_rgb(out_rgb_f, alpha_f, alpha_thresh=0.05)
    alpha = np.clip(np.round(alpha_f * 255.0), 0, 255).astype(np.uint8)
    keep_exact = (alpha_f >= 0.85) & (~solid_green_rim)
    out_rgb = np.where(keep_exact[..., None], rgb, np.clip(np.round(out_rgb_f * 255.0), 0, 255).astype(np.uint8))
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


def _align_partmap_to_foreground(
    part_rgb: np.ndarray,
    base_fg_mask: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Align a shifted/scaled partmap onto ``base_fg_mask`` using nearest-neighbor silhouette warp.

    Never blurs categorical palette labels; only commits when foreground IoU genuinely improves.
    """
    h, w = base_fg_mask.shape
    if part_rgb.shape[:2] != (h, w) or not np.any(base_fg_mask):
        return part_rgb, {"applied": False}
    all_parts = _classify_partmap(part_rgb, np.ones((h, w), dtype=bool))
    part_fg = ~all_parts["bg"]
    if int(np.count_nonzero(part_fg)) < max(64, h * w * 0.002):
        return part_rgb, {"applied": False}

    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        inter = int(np.count_nonzero(a & b))
        union = int(np.count_nonzero(a | b))
        return (inter / float(union)) if union > 0 else 0.0

    orig_iou = _iou(part_fg, base_fg_mask)
    if orig_iou >= 0.965:
        return part_rgb, {"applied": False, "iou_before": round(orig_iou, 4)}

    pbox = _bbox_of(part_fg, pad=0)
    bbox = _bbox_of(base_fg_mask, pad=0)
    if not pbox or not bbox:
        return part_rgb, {"applied": False, "iou_before": round(orig_iou, 4)}

    px, py, pw, ph = pbox
    bx, by, bw, bh = bbox
    scale = float(np.clip(((bw / max(1.0, float(pw))) + (bh / max(1.0, float(ph)))) * 0.5, 0.78, 1.28))
    pcx, pcy = px + pw * 0.5, py + ph * 0.5
    bcx, bcy = bx + bw * 0.5, by + bh * 0.5
    tx = bcx - scale * pcx
    ty = bcy - scale * pcy
    if abs(tx) > w * 0.14 or abs(ty) > h * 0.14:
        return part_rgb, {"applied": False, "iou_before": round(orig_iou, 4)}
    matrix = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)

    try:
        import cv2

        # Refine scale/shift via ECC on blurred float32 silhouettes (immune to interior colors).
        ref_f = cv2.GaussianBlur(base_fg_mask.astype(np.float32), (15, 15), 0)
        src_f = cv2.GaussianBlur(part_fg.astype(np.float32), (15, 15), 0)
        warp_inv = cv2.invertAffineTransform(matrix)
        try:
            _, ecc_m = cv2.findTransformECC(
                ref_f,
                src_f,
                warp_inv.astype(np.float32),
                cv2.MOTION_EUCLIDEAN if abs(scale - 1.0) < 0.02 else cv2.MOTION_AFFINE,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-3),
            )
            cand_m = cv2.invertAffineTransform(ecc_m)
            cand_scale = float(np.hypot(cand_m[0, 0], cand_m[1, 0]))
            cand_rot = abs(float(np.degrees(np.arctan2(cand_m[1, 0], cand_m[0, 0]))))
            if 0.78 <= cand_scale <= 1.28 and cand_rot <= 7.0:
                matrix = cand_m.astype(np.float32)
        except Exception:
            pass
        warped_fg = cv2.warpAffine(
            part_fg.astype(np.uint8),
            matrix,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        ) > 0
        after_iou = _iou(warped_fg, base_fg_mask)
        if after_iou <= orig_iou + 0.015:
            return part_rgb, {"applied": False, "iou_before": round(orig_iou, 4), "iou_after": round(after_iou, 4)}
        warped_rgb = cv2.warpAffine(
            part_rgb,
            matrix,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 177, 64),
        )
        return warped_rgb, {
            "applied": True,
            "iou_before": round(orig_iou, 4),
            "iou_after": round(after_iou, 4),
            "scale": round(float(np.hypot(matrix[0, 0], matrix[1, 0])), 4),
            "dx": round(float(matrix[0, 2]), 1),
            "dy": round(float(matrix[1, 2]), 1),
        }
    except Exception:
        # Pure-PIL nearest-neighbor fallback when OpenCV is unavailable.
        inv_s = 1.0 / max(1e-4, scale)
        coeffs = (inv_s, 0.0, -tx * inv_s, 0.0, inv_s, -ty * inv_s)
        warped_im = Image.fromarray(part_rgb, mode="RGB").transform(
            (w, h), Image.Transform.AFFINE, coeffs, resample=Image.Resampling.NEAREST, fillcolor=(0, 177, 64)
        )
        warped_rgb = np.asarray(warped_im, dtype=np.uint8)
        warped_fg = ~_classify_partmap(warped_rgb, np.ones((h, w), dtype=bool))["bg"]
        after_iou = _iou(warped_fg, base_fg_mask)
        if after_iou <= orig_iou + 0.015:
            return part_rgb, {"applied": False, "iou_before": round(orig_iou, 4), "iou_after": round(after_iou, 4)}
        return warped_rgb, {
            "applied": True,
            "iou_before": round(orig_iou, 4),
            "iou_after": round(after_iou, 4),
            "scale": round(scale, 4),
            "dx": round(tx, 1),
            "dy": round(ty, 1),
        }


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


def _crop_rgba_png(
    rgb: np.ndarray,
    alpha: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    texture_format: str = "png",
) -> bytes:
    x, y, w, h = bbox
    crop_rgb = rgb[y : y + h, x : x + w]
    crop_a = alpha[y : y + h, x : x + w]
    if np.any(crop_a > 12) and np.any(crop_a <= 12):
        from h3_app.imaging import edge_matte

        crop_rgb = edge_matte.bleed_transparent_rgb(crop_rgb, crop_a, alpha_thresh=12.0 / 255.0)
    rgba = np.dstack([crop_rgb, crop_a])
    buf = io.BytesIO()
    if texture_format == "webp":
        Image.fromarray(rgba, mode="RGBA").save(buf, format="WEBP", quality=94, alpha_quality=100, method=4)
    else:
        Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _feather_mask(mask_bool: np.ndarray, radius: int = 2) -> np.ndarray:
    """Soften binary mask edges using OpenCV SIMD GaussianBlur (with Pillow fallback)."""
    if radius <= 0:
        return mask_bool.astype(np.uint8) * 255
    mask_u8 = mask_bool.astype(np.uint8) * 255
    try:
        import cv2

        return cv2.GaussianBlur(
            mask_u8, (0, 0), sigmaX=float(radius), sigmaY=float(radius), borderType=cv2.BORDER_REPLICATE
        )
    except Exception:
        from PIL import ImageFilter

        return np.asarray(Image.fromarray(mask_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=radius)), dtype=np.uint8)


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
    """Keep only the largest connected component of a binary mask (OpenCV fast path + SciPy fallback)."""
    if not np.any(mask_bool):
        return mask_bool
    try:
        import cv2

        count, labeled, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=4)
        if count <= 2:
            return mask_bool
        best = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        return labeled == best
    except Exception:
        pass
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
        import cv2

        count, labeled, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=4)
        if count <= 2:
            return mask_bool
        keep = np.zeros(count, dtype=bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
        return keep[labeled] if np.any(keep) else mask_bool
    except Exception:
        pass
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


def _fill_holes(mask_bool: np.ndarray) -> np.ndarray:
    """Fill enclosed interior holes of a binary mask (OpenCV floodFill fast path + SciPy fallback)."""
    if not np.any(mask_bool):
        return mask_bool
    try:
        import cv2

        h, w = mask_bool.shape
        padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
        padded[1:-1, 1:-1] = mask_bool.astype(np.uint8)
        ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
        cv2.floodFill(padded, ff_mask, (0, 0), 2, flags=4)
        return padded[1:-1, 1:-1] != 2
    except Exception:
        pass
    try:
        from scipy import ndimage

        return ndimage.binary_fill_holes(mask_bool)
    except Exception:
        return mask_bool


def _erode_mask(mask_bool: np.ndarray, iterations: int = 1) -> np.ndarray:
    """Erode a binary mask by `iterations` 4-connected steps (OpenCV fast path + SciPy fallback)."""
    if iterations <= 0 or not np.any(mask_bool):
        return mask_bool.copy()
    try:
        import cv2

        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        return cv2.erode(
            mask_bool.astype(np.uint8), kernel, iterations=iterations,
            borderType=cv2.BORDER_CONSTANT, borderValue=0,
        ) > 0
    except Exception:
        pass
    try:
        from scipy import ndimage

        return ndimage.binary_erosion(mask_bool, iterations=iterations)
    except Exception:
        return mask_bool


def _close_disk(mask_bool: np.ndarray, radius: int) -> np.ndarray:
    """Morphological closing with an elliptical/disk kernel of `radius` pixels."""
    r = max(0, int(radius))
    if r <= 0 or not np.any(mask_bool):
        return mask_bool.copy()
    k = r * 2 + 1
    try:
        import cv2

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        return cv2.morphologyEx(
            mask_bool.astype(np.uint8),
            cv2.MORPH_CLOSE,
            kernel,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        ) > 0
    except Exception:
        pass
    try:
        from scipy import ndimage

        yg, xg = np.ogrid[-r:r + 1, -r:r + 1]
        disk = (xg * xg + yg * yg) <= (r * r)
        return ndimage.binary_closing(mask_bool, structure=disk)
    except Exception:
        return mask_bool


def _recover_iris_outline_ring(
    scl_m: np.ndarray,
    ir_raw: np.ndarray,
    eye_gate: np.ndarray,
    exclude_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Recover thin AI-drawn `#000000` (and AA fringe) rings trapped between iris and sclera.

    Morphological closing of `scl_m | ir_raw` fills narrow interior gaps between the
    painted iris and sclera without touching exterior upper/lower lash lines.
    """
    if not np.any(scl_m) or not np.any(ir_raw):
        return np.zeros_like(ir_raw, dtype=bool)
    ir_box = _bbox_of(ir_raw, pad=0)
    if not ir_box:
        return np.zeros_like(ir_raw, dtype=bool)
    ring_r = max(3, min(6, int(round(min(ir_box[2], ir_box[3]) * 0.065))))
    closed_eye = _fill_holes(_close_disk(scl_m | ir_raw, ring_r))
    ring = closed_eye & (~(scl_m | ir_raw)) & _dilate_mask(ir_raw, size=ring_r * 2 + 1) & eye_gate
    if exclude_mask is not None:
        ring = ring & (~exclude_mask)
    return ring


def _padded_box_mask(
    xx: np.ndarray,
    yy: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    pad_x: int,
    pad_top: int,
    pad_bottom: int | None = None,
) -> np.ndarray:
    """Boolean rectangle mask expanding `box = (x, y, w, h)` by asymmetric pixel margins."""
    x, y, w, h = box
    pb = pad_top if pad_bottom is None else pad_bottom
    return (xx >= x - pad_x) & (xx < x + w + pad_x) & (yy >= y - pad_top) & (yy < y + h + pb)


def _ellipse_alpha_mask(shape: tuple[int, int], bbox: tuple[int, int, int, int], *, feather: float = 0.25) -> np.ndarray:
    """Build a full-canvas soft feathered elliptical alpha patch covering `bbox`."""
    ch, cw = shape
    x, y, w, h = bbox
    gy, gx = np.ogrid[:h, :w]
    ell = ((gx - w * 0.5) / max(1.0, w * 0.49)) ** 2 + ((gy - h * 0.5) / max(1.0, h * 0.49)) ** 2
    patch = (np.clip((1.0 - ell) / max(0.05, feather), 0.0, 1.0) * 255.0).astype(np.uint8)
    full = np.zeros((ch, cw), dtype=np.uint8)
    full[y : y + h, x : x + w] = patch
    return full


def _find_face_midline(
    sclera_m: np.ndarray,
    iris_m: np.ndarray,
    face_core_m: np.ndarray,
    *,
    fallback_x: float,
    face_w: int,
) -> int:
    """Compute the true horizontal midline between both eyes (immune to asymmetric ears or hair)."""
    midline = int(round(fallback_x))
    eye_blobs = (sclera_m | iris_m) & face_core_m
    if not np.any(eye_blobs):
        return midline
    try:
        from scipy import ndimage

        labeled, count = ndimage.label(_dilate_mask(eye_blobs, size=5))
        if count < 2:
            return midline
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0
        top2 = np.argsort(sizes)[-2:]
        if sizes[top2[0]] < max(16, int(sizes[top2[1]] * 0.18)):
            return midline
        b0 = _bbox_of((labeled == top2[0]) & eye_blobs, pad=0)
        b1 = _bbox_of((labeled == top2[1]) & eye_blobs, pad=0)
        if b0 and b1:
            c0, c1 = b0[0] + b0[2] * 0.5, b1[0] + b1[2] * 0.5
            if abs(c1 - c0) >= face_w * 0.12:
                return int(round((c0 + c1) * 0.5))
    except Exception:
        pass
    return midline


def _snap_stroke_to_rgb(
    base_rgb: np.ndarray,
    seed: np.ndarray,
    allow_mask: np.ndarray,
    skin_mask: np.ndarray,
    *,
    pad_x: int,
    pad_y: int,
    bridge_size: int = 9,
    seed_dilate: int = 5,
    match_seed_color: bool = False,
    max_y: int | None = None,
    contrast_floor: float = 14.0,
    contrast_ratio: float = 0.32,
    seed_ratio: float = 1.15,
) -> np.ndarray:
    """Snap a coarse partmap seed on bare facial skin to connected painted stroke pixels on `base_rgb`."""
    ch, cw = seed.shape
    box = _bbox_of(seed, pad=0)
    if not box:
        return np.zeros_like(seed)
    ring = _dilate_mask(seed, max(15, bridge_size)) & (~seed) & skin_mask
    if not np.any(ring):
        ring = skin_mask & (~seed)
    if not np.any(ring):
        return np.zeros_like(seed)

    skin_col = np.median(base_rgb[ring], axis=0).astype(np.float32)
    bx, by, bw, bh = box
    x0, x1 = max(0, bx - pad_x), min(cw, bx + bw + pad_x)
    y0 = max(0, by - pad_y)
    y1 = min(ch, by + bh + pad_y)
    if max_y is not None:
        y1 = min(y1, max_y)
    if y1 <= y0 or x1 <= x0:
        return np.zeros_like(seed)

    sub_rgb = base_rgb[y0:y1, x0:x1].astype(np.float32)
    sub_allow = allow_mask[y0:y1, x0:x1]
    dist_skin = np.abs(sub_rgb - skin_col[None, None, :]).mean(axis=2)
    if match_seed_color:
        seed_col = np.median(base_rgb[seed], axis=0).astype(np.float32)
        contrast = float(np.abs(seed_col - skin_col).mean())
        if contrast < contrast_floor:
            return np.zeros_like(seed)
        dist_seed = np.abs(sub_rgb - seed_col[None, None, :]).mean(axis=2)
        cand = sub_allow & (dist_skin > max(contrast_floor, contrast * contrast_ratio)) & (dist_seed <= dist_skin * seed_ratio)
    else:
        skin_luma = float(0.299 * skin_col[0] + 0.587 * skin_col[1] + 0.114 * skin_col[2])
        sub_luma = 0.299 * sub_rgb[..., 0] + 0.587 * sub_rgb[..., 1] + 0.114 * sub_rgb[..., 2]
        cand = sub_allow & ((skin_luma - sub_luma > 8.0) | (dist_skin > 12.0))

    out = np.zeros_like(seed)
    if np.any(cand):
        sub_seed = _dilate_mask(seed[y0:y1, x0:x1], size=seed_dilate)
        out[y0:y1, x0:x1] = _components_touching_seed(cand, sub_seed, bridge_size=bridge_size)
    return out


def _clean_outside_mouth_wings(
    m_rgb: np.ndarray,
    diff_base: np.ndarray,
    changed_mouth: np.ndarray,
    base_mouth_stroke: np.ndarray,
    mouth_gate: np.ndarray,
    skin_mask: np.ndarray,
    xx: np.ndarray,
    *,
    noise: float,
    mode: str = "standard",
) -> np.ndarray:
    """Erase untouched or faintly smudged closed-mouth wings sticking horizontally outside a narrower speaking mouth."""
    if mode == "off" or not (np.any(base_mouth_stroke) and np.any(changed_mouth)) or not np.any(mouth_gate):
        return m_rgb

    # Crop all morphology and float32 color math to the padded mouth_gate ROI (50x faster on 2K+ canvases).
    h, w = mouth_gate.shape
    g_box = _bbox_of(mouth_gate | base_mouth_stroke, pad=20)
    if not g_box:
        return m_rgb
    gx, gy, gw, gh = g_box
    ys, xs = slice(gy, min(h, gy + gh)), slice(gx, min(w, gx + gw))
    sub_rgb = m_rgb[ys, xs]
    sub_diff = diff_base[ys, xs]
    sub_changed = changed_mouth[ys, xs]
    sub_stroke = base_mouth_stroke[ys, xs]
    sub_gate = mouth_gate[ys, xs]
    sub_skin = skin_mask[ys, xs]
    sub_xx = xx[:, xs]

    stroke_band = _dilate_mask(sub_stroke, size=5)
    skin_ref = sub_skin & sub_gate & (~_dilate_mask(sub_stroke, size=7)) & (~sub_changed)
    if int(np.count_nonzero(skin_ref)) < 24:
        skin_ref = sub_skin & (~stroke_band)
    if not np.any(skin_ref):
        return m_rgb

    skin_col = np.median(sub_rgb[skin_ref], axis=0).astype(np.float32)
    skin_luma = float(0.299 * skin_col[0] + 0.587 * skin_col[1] + 0.114 * skin_col[2])
    m_f = sub_rgb.astype(np.float32)
    dist_skin = np.abs(m_f - skin_col[None, None, :]).mean(axis=2)
    luma_drop = skin_luma - (0.299 * m_f[..., 0] + 0.587 * m_f[..., 1] + 0.114 * m_f[..., 2])
    drawn = sub_gate & ((dist_skin > 18.0) | (luma_drop > 14.0))

    vert_body = _components_touching_seed(
        drawn & (~stroke_band),
        _dilate_mask(sub_stroke, size=15),
        bridge_size=7,
    )
    vbox = _bbox_of(vert_body, pad=0)
    if vbox:
        vx0, _vy0, vw, _vh = vbox
        lip_pad = max(2, min(5, int(round(vw * 0.08))))
        abs_vx0 = gx + vx0
        outside_x = (sub_xx < abs_vx0 - lip_pad) | (sub_xx >= abs_vx0 + vw + lip_pad)
        lip_guard = _fill_holes(_dilate_mask(vert_body, size=1 if mode == "aggressive" else 3)) & (~outside_x)
        wing_band = _dilate_mask(sub_stroke, size=7 if mode == "aggressive" else 5) & outside_x & (~lip_guard) & sub_gate
        diff_lim = max(42.0, noise + 30.0) if mode == "aggressive" else max(22.0, noise + 14.0)
        wing_smudge = (dist_skin > (5.0 if mode == "aggressive" else 7.0)) | (luma_drop > (4.0 if mode == "aggressive" else 5.5))
        leftover = wing_band & ((sub_diff <= diff_lim) | wing_smudge)
        erase = _dilate_mask(leftover, size=9 if mode == "aggressive" else 5) & outside_x & (~lip_guard) & sub_gate if np.any(leftover) else np.zeros_like(sub_gate)
    else:
        nbox = _bbox_of(sub_changed, pad=0)
        if not nbox:
            return m_rgb
        nx0, _ny0, nw, _nh = nbox
        abs_nx0 = gx + nx0
        outside_x = (sub_xx < abs_nx0) | (sub_xx >= abs_nx0 + nw)
        lip_guard = _fill_holes(_dilate_mask(sub_changed, size=1 if mode == "aggressive" else 3))
        diff_lim = max(42.0, noise + 30.0) if mode == "aggressive" else max(20.0, noise + 14.0)
        leftover = _dilate_mask(sub_stroke, size=5 if mode == "aggressive" else 1) & outside_x & (sub_diff <= diff_lim) & (~lip_guard)
        erase = _dilate_mask(leftover, size=11 if mode == "aggressive" else 5) & outside_x & (~lip_guard) & sub_gate if np.any(leftover) else np.zeros_like(sub_gate)

    if not np.any(erase):
        return m_rgb
    clean_skin = sub_skin & (~stroke_band) & (~drawn) & (~erase)
    if not np.any(clean_skin):
        clean_skin = sub_skin & (~sub_stroke) & (~erase)
    repaired = _inpaint_skin_region(sub_rgb, erase, clean_skin)
    out = m_rgb.copy()
    out[ys, xs] = repaired
    return out


def _color_match_mouth_patch(
    src_rgb: np.ndarray,
    base_rgb: np.ndarray,
    bbox: tuple[int, int, int, int],
    exclude_mask: np.ndarray,
    face_skin_mask: np.ndarray,
) -> np.ndarray:
    """Match skin-ring luminance/chroma inside a mouth crop to ``base_rgb`` to eliminate oval seams."""
    ch, cw = base_rgb.shape[:2]
    x, y, w, h = bbox
    x0, y0 = max(0, x - 4), max(0, y - 4)
    x1, y1 = min(cw, x + w + 4), min(ch, y + h + 4)
    if x1 <= x0 or y1 <= y0:
        return src_rgb
    sub_skin = face_skin_mask[y0:y1, x0:x1]
    sub_excl = _dilate_mask(exclude_mask[y0:y1, x0:x1], size=5)
    ring = sub_skin & (~sub_excl)
    if int(np.count_nonzero(ring)) < 36:
        return src_rgb
    med_base = np.median(base_rgb[y0:y1, x0:x1][ring], axis=0).astype(np.float32)
    med_src = np.median(src_rgb[y0:y1, x0:x1][ring], axis=0).astype(np.float32)
    delta = np.clip(med_base - med_src, -28.0, 28.0)
    if float(np.abs(delta).max()) < 1.5:
        return src_rgb
    out = src_rgb.copy()
    patch = out[y0:y1, x0:x1].astype(np.float32) + delta[None, None, :]
    out[y0:y1, x0:x1] = np.clip(np.rint(patch), 0, 255).astype(np.uint8)
    return out


def _components_touching_seed(raw_mask: np.ndarray, seed_mask: np.ndarray, *, bridge_size: int = 9) -> np.ndarray:
    """Keep components of `raw_mask` (after bridging small gaps) that overlap `seed_mask`."""
    if not np.any(raw_mask):
        return raw_mask
    bridged = _dilate_mask(raw_mask, size=bridge_size)
    try:
        import cv2

        count, labeled = cv2.connectedComponents(bridged.astype(np.uint8), connectivity=4)
        if count <= 2:
            return raw_mask
        touched = np.unique(labeled[seed_mask & (labeled > 0)])
        if touched.size:
            lut = np.zeros(count, dtype=bool)
            lut[touched] = True
            return raw_mask & lut[labeled]
        return raw_mask & _largest_component(bridged)
    except Exception:
        pass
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
    """Fill `hole_mask` (e.g. brows, eyes, mouth on face.png) via narrow-band INPAINT_NS seeded from skin."""
    if not np.any(hole_mask):
        return rgb
    seed_mask = skin_mask & (~hole_mask)
    if not np.any(seed_mask):
        return rgb
    from h3_app.imaging import edge_matte

    h, w = hole_mask.shape
    ys, xs = np.nonzero(hole_mask)
    pad = 32
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad)
    sub_seed = seed_mask[y0:y1, x0:x1]
    if np.any(sub_seed):
        sub_rgb = rgb[y0:y1, x0:x1]
        sub_fill = _dilate_mask(hole_mask[y0:y1, x0:x1], size=5)
        filled = edge_matte.inpaint_narrow_band(
            sub_rgb, sub_fill, valid_seed_mask=sub_seed, inpaint_radius=7
        )
        blend = _feather_mask(sub_fill, radius=3).astype(np.float32) / 255.0
        blended = sub_rgb.astype(np.float32) * (1.0 - blend[:, :, None]) + filled.astype(np.float32) * blend[:, :, None]
        out = rgb.copy()
        out[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
        return out

    fill_mask = _dilate_mask(hole_mask, size=5)
    filled = edge_matte.inpaint_narrow_band(
        rgb, fill_mask, valid_seed_mask=seed_mask, inpaint_radius=7
    )
    blend = _feather_mask(fill_mask, radius=3).astype(np.float32) / 255.0
    out = rgb.astype(np.float32) * (1.0 - blend[:, :, None]) + filled.astype(np.float32) * blend[:, :, None]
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
    ref_features: tuple[Any, np.ndarray | None] | None = None,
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
    kp2, des2 = ref_features if ref_features is not None else sift.detectAndCompute(ref_gray, ref_mask)
    if des2 is None or len(kp2) < min_inliers:
        return None, 0, 1.0
    kp1, des1 = sift.detectAndCompute(src_gray, src_mask)
    if des1 is None or len(kp1) < min_inliers:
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
    ref_features: tuple[Any, np.ndarray | None] | None = None,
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
                ref_features=ref_features,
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
    sift_max_side = 1536
    sift_scale = min(1.0, sift_max_side / float(max(height, width)))
    if use_sift:
        try:
            import cv2

            if sift_scale < 1.0:
                sw = max(16, int(round(width * sift_scale)))
                sh = max(16, int(round(height * sift_scale)))
                ref_u8 = cv2.resize(gray_u8, (sw, sh), interpolation=cv2.INTER_AREA)
                ref_mask = cv2.resize(stationary_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
            else:
                ref_u8 = gray_u8
                ref_mask = stationary_mask
            sift = cv2.SIFT_create(nfeatures=3000)
            rkp, rdes = sift.detectAndCompute(ref_u8, ref_mask)
            if rdes is not None and len(rkp) >= 12:
                sift_ref = (cv2, rkp, rdes, ref_mask)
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
            cv2, rkp, rdes, ref_mask = sift_ref
            if sift_scale < 1.0:
                sw = max(16, int(round(width * sift_scale)))
                sh = max(16, int(round(height * sift_scale)))
                det_u8 = cv2.resize(sample_u8, (sw, sh), interpolation=cv2.INTER_AREA)
            else:
                det_u8 = sample_u8
            # Create per-call SIFT instance so parallel edit alignments are thread-safe.
            kp, des = cv2.SIFT_create(nfeatures=3000).detectAndCompute(det_u8, ref_mask)
            if des is not None and len(kp) >= 12:
                pairs = cv2.BFMatcher().knnMatch(des, rdes, k=2)
                good = [m for pair in pairs if len(pair) == 2 for m, n in (pair,) if m.distance < 0.75 * n.distance]
                if len(good) >= 10:
                    inv_scale = 1.0 / sift_scale
                    src_pts = np.float32([kp[m.queryIdx].pt for m in good]) * inv_scale
                    dst_pts = np.float32([rkp[m.trainIdx].pt for m in good]) * inv_scale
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
    *,
    scale_y: float = 0.58,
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

    scale_y = float(np.clip(scale_y, 0.40, 0.78))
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


def patch_bcpuppet_quality(
    puppet_bytes: bytes,
    *,
    decision_report: Mapping[str, Any] | None = None,
    extra_warnings: tuple[str, ...] | list[str] = (),
) -> bytes:
    """Return a copy of `.bcpuppet` ZIP bytes with `model.json['quality']` updated."""
    if not decision_report and not extra_warnings:
        return puppet_bytes
    src_buf = io.BytesIO(puppet_bytes)
    out_buf = io.BytesIO()
    with zipfile.ZipFile(src_buf, "r") as zin, zipfile.ZipFile(out_buf, "w", compression=zipfile.ZIP_STORED) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "model.json":
                model = json.loads(data.decode("utf-8"))
                quality = dict(model.get("quality") or {})
                warns = list(quality.get("warnings") or [])
                for w in extra_warnings:
                    msg = str(w or "").strip()
                    if msg and msg not in warns:
                        warns.append(msg)
                quality["warnings"] = warns
                if decision_report is not None:
                    quality["decision"] = dict(decision_report)
                model["quality"] = quality
                data = json.dumps(model, ensure_ascii=False, indent=1).encode("utf-8")
            zout.writestr(info.filename, data)
    return out_buf.getvalue()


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
    tuning: SlicerTuning | None = None,
    quality_extra: Mapping[str, Any] | None = None,
    _prep_cache: dict[str, Any] | None = None,
) -> tuple[bytes, bytes]:
    """Slice pixel-aligned base + partmap + edits into a valid `.bcpuppet` ZIP + `.webp` thumbnail."""
    cfg = tuning if isinstance(tuning, SlicerTuning) else SlicerTuning()
    cache = _prep_cache if isinstance(_prep_cache, dict) else None
    if cache is not None and "raw_portrait" in cache:
        raw_portrait = cache["raw_portrait"]
        ch, cw = raw_portrait.shape[:2]
    else:
        with Image.open(base_path) as base_im:
            cw, ch = base_im.size
            raw_portrait = np.asarray(base_im.convert("RGB"), dtype=np.uint8)
        if cache is not None:
            cache["raw_portrait"] = raw_portrait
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

    from concurrent.futures import ThreadPoolExecutor
    import os

    if cache is not None and "part_rgb" in cache and "bald_rgb_raw" in cache:
        part_rgb = cache["part_rgb"]
        bald_rgb_raw = cache["bald_rgb_raw"]
    else:
        part_rgb = _load_aligned(partmap_path, categorical=True)
        bald_rgb_raw = _load_aligned(bald_path)
        if cache is not None:
            cache["part_rgb"] = part_rgb
            cache["bald_rgb_raw"] = bald_rgb_raw

    worker_count = max(2, min(8, os.cpu_count() or 4))
    pool = ThreadPoolExecutor(max_workers=worker_count)
    chroma_cache_key = f"chroma:{cfg.chroma_mode}"
    try:
        if cache is not None and chroma_cache_key in cache:
            base_rgb, fg_alpha, bald_rgb, bald_alpha = cache[chroma_cache_key]
        else:
            base_key_fut = pool.submit(_chroma_key_rgba, raw_portrait, mode=cfg.chroma_mode)
            bald_key_fut = pool.submit(_chroma_key_rgba, bald_rgb_raw, mode=cfg.chroma_mode)
            base_rgb, fg_alpha = base_key_fut.result()
            bald_rgb, bald_alpha = bald_key_fut.result()
            if cache is not None:
                cache[chroma_cache_key] = (base_rgb, fg_alpha, bald_rgb, bald_alpha)
        fg_mask = fg_alpha > 20
        if np.count_nonzero(fg_mask) < max(64, cw * ch * 0.001):
            raise H3Error("No usable foreground remains after background removal. Choose a clearer base portrait.")
        if _has_green_fringe(base_rgb, fg_mask):
            warnings.append("Possible green outline. Check the base portrait against a dark background.")
    except BaseException:
        pool.shutdown(wait=False)
        raise

    partmap_align_info: dict[str, Any] | None = None
    if cfg.align_partmap:
        part_rgb, partmap_align_info = _align_partmap_to_foreground(part_rgb, fg_mask)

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
    face_core_m = _fill_holes(face_core_m)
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
    # Strip anti-aliased dark-red+yellow (`mouth`+`face`) specks in the lower face that classify as
    # `front_hair`/`side_hair`/`back_hair` while being completely enclosed inside `face_core_m`.
    # Otherwise they leak onto `front_hair.png` over the mouth and punch holes in `face_interior`/`mouth_gate`.
    def _strip_lower_face_islands(mask: np.ndarray) -> np.ndarray:
        if not np.any(mask):
            return mask
        try:
            from scipy import ndimage

            labeled, count = ndimage.label(mask)
            if count == 0:
                return mask
            outside_or_upper = (~face_core_m) | (yy < int(head_cy))
            keep_labels = np.unique(labeled[outside_or_upper & (labeled > 0)])
            if keep_labels.size == count:
                return mask
            return np.isin(labeled, keep_labels) if keep_labels.size else np.zeros_like(mask)
        except Exception:
            return mask

    front_hair_m = _strip_lower_face_islands(front_hair_m)
    side_hair_m = _strip_lower_face_islands(side_hair_m)
    back_hair_m = _strip_lower_face_islands(back_hair_m)
    hair_all_m = front_hair_m | side_hair_m | back_hair_m
    body_m = ((parts["clothes"] & (~headwear_m)) | parts["neck"]) & below_chin

    fg_box = _bbox_of(fg_mask, pad=0) or (0, 0, cw, ch)
    top_y = float(fg_box[1])
    bottom_y = float(fg_box[1] + fg_box[3] - 1)
    chest_box = _bbox_of(body_m, pad=0) or (int(cw * 0.15), int(neck_y), int(cw * 0.7), int(ch - neck_y))
    chest_cx = chest_box[0] + chest_box[2] * 0.5
    chest_cy = chest_box[1] + chest_box[3] * 0.45

    textures: dict[str, bytes] = {}
    texture_futures: dict[str, Any] = {}
    layers: list[dict[str, Any]] = []

    def _queue_texture(
        tex_name: str,
        rgb_src: np.ndarray,
        alpha_src: np.ndarray,
        bbox: tuple[int, int, int, int],
    ) -> None:
        x, y, w, h = bbox
        # Copy cropped slice so later in-place mutations on parent buffers cannot race.
        crop_rgb = np.ascontiguousarray(rgb_src[y : y + h, x : x + w])
        crop_a = np.ascontiguousarray(alpha_src[y : y + h, x : x + w])
        texture_futures[tex_name] = pool.submit(_crop_rgba_png, crop_rgb, crop_a, (0, 0, w, h))

    def _resolve_texture(tex_name: str) -> bytes:
        if tex_name not in textures:
            textures[tex_name] = texture_futures.pop(tex_name).result()
        return textures[tex_name]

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
        _queue_texture(tex_name, rgb_src, alpha_src, bbox)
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
    # Default pixel constants are calibrated for <=1024px-wide canvases (544x640, 1024x1536);
    # only scale them up for 2K+ upscaled hosts (e.g. 2176x2560) so existing <=1K rigs stay untouched.
    res_scale = max(1.0, cw / 1024.0)
    def _px(n: int, *, odd: bool = False) -> int:
        val = max(1, int(round(n * res_scale)))
        return (val | 1) if odd else val

    brow_split = _find_face_midline(sclera_m, iris_m, face_core_m, fallback_x=head_cx, face_w=hw)
    hair_fringe_sz = _px(7, odd=True) if cfg.brow_mode == "tight_hair_guard" else _px(3, odd=True)
    hair_fringe_m = _dilate_mask(hair_all_m, size=hair_fringe_sz)
    if cfg.brow_mode != "bake_into_face":
        for half in (xx < brow_split, xx >= brow_split):
            eye_seed = _largest_component((sclera_m | iris_m) & face_core_m & half)
            if not np.any(eye_seed):
                eye_seed = _largest_component(eyes_all_m & face_core_m & half)
            eye = _bbox_of(eye_seed, pad=0)
            if not eye:
                continue
            x, y, w, h = eye
            gate_px_mult = 0.55 if cfg.brow_mode == "expand_snap" else 0.45
            gate = half & _padded_box_mask(
                xx, yy, eye, pad_x=int(w * gate_px_mult), pad_top=int(max(w * 1.15, h * 1.4)), pad_bottom=max(2, int(h * 0.1)) - h,
            )
            raw_brow = brows_m & gate & head_full_m
            main_brow = _largest_component(raw_brow)
            main_box = _bbox_of(main_brow, pad=0)
            if not main_box:
                continue
            # Bridge brow pieces split by bangs/hair strands in the same horizontal band.
            band_pad = max(8, int(h * 0.28))
            brow_band = (yy >= main_box[1] - band_pad) & (yy < main_box[1] + main_box[3] + band_pad)
            band_brow = _filter_small_components(raw_brow & brow_band, max(6, int(np.count_nonzero(main_brow) * 0.08)))
            brow = main_brow | _components_touching_seed(band_brow, main_brow, bridge_size=max(15, int(w * 0.45) | 1))
            box = _bbox_of(brow, pad=0)
            if not box or box[2] < w * 0.25 or box[3] > max(w * 0.65, h * 0.85):
                continue
            # Snap partmap brow to connected painted brow tips on base_rgb (preventing floating brow stumps on face.png).
            if cfg.brow_mode == "tight_hair_guard":
                brow_allow = gate & face_core_m & (~eyes_all_m) & (~hair_fringe_m) & (~hair_all_m)
                snap_px = max(12, int(round(w * 0.22)))
                snap_py = max(3, int(round(box[3] * 0.30)))
                snap_bridge, c_floor, c_ratio, s_ratio = 7, 18.0, 0.42, 0.95
            elif cfg.brow_mode == "expand_snap":
                brow_allow = gate & face_core_m & (~eyes_all_m) & ((~hair_fringe_m) | brow) & (~hair_all_m)
                snap_px = max(26, int(round(w * 0.52)))
                snap_py = max(6, int(round(box[3] * 0.60)))
                snap_bridge, c_floor, c_ratio, s_ratio = 13, 10.0, 0.22, 1.30
            else:
                brow_allow = gate & face_core_m & (~eyes_all_m) & ((~hair_fringe_m) | brow) & (~hair_all_m)
                snap_px = max(18, int(round(w * 0.35)))
                snap_py = max(4, int(round(box[3] * 0.45)))
                snap_bridge, c_floor, c_ratio, s_ratio = 9, 14.0, 0.32, 1.15
            brow |= _snap_stroke_to_rgb(
                base_rgb, brow, brow_allow, face_skin_m & face_core_m & (~eyes_all_m) & (~hair_all_m),
                pad_x=snap_px, pad_y=snap_py,
                bridge_size=snap_bridge, seed_dilate=5, match_seed_color=True, max_y=y - max(2, int(h * 0.08)),
                contrast_floor=c_floor, contrast_ratio=c_ratio, seed_ratio=s_ratio,
            )
            if cfg.brow_mode == "tight_hair_guard":
                brow = brow & (~hair_fringe_m)
            # Keep full `brow` intact even when touching bangs (outside `face_core_m`), padding only into forehead skin.
            pad_sz = 7 if cfg.brow_mode == "expand_snap" else (3 if cfg.brow_mode == "tight_hair_guard" else 5)
            brow_pad = (brow | (_dilate_mask(brow, pad_sz) & face_skin_m & face_core_m)) & (~eyes_all_m) & (~hair_all_m)
            ring = _dilate_mask(brow_pad, 13) & (~brow_pad) & face_skin_m & face_core_m
            if not np.any(ring):
                ring = _dilate_mask(brow, 9) & face_skin_m & face_core_m
            if np.any(ring):
                skin_col = np.median(base_rgb[ring], axis=0).astype(np.float32)
                pad_box = _bbox_of(brow_pad, pad=4)
                if pad_box:
                    bx, by, bw, bh = pad_box
                    sub_safe = (~eyes_all_m[by : by + bh, bx : bx + bw]) & (~hair_all_m[by : by + bh, bx : bx + bw])
                    erase_a = _feather_mask(brow_pad[by : by + bh, bx : bx + bw], radius=1).astype(np.float32) / 255.0
                    erase_a = np.where(brow[by : by + bh, bx : bx + bw], 1.0, erase_a)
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
    aligned_edit_cache: dict[Path, np.ndarray] = cache.setdefault("aligned_edits", {}) if cache is not None else {}
    diff_edit_cache: dict[int, np.ndarray] = {}

    # Pre-load and align all distinct edit images in parallel (GIL-free OpenCV/PIL work).
    unique_edit_paths: list[Path] = []
    seen_edit_paths: set[Path] = set()
    for candidate in (lids_path, *(mouth_paths or {}).values(), *(expression_paths or {}).values()):
        if candidate is None:
            continue
        resolved = Path(candidate).resolve()
        if resolved not in seen_edit_paths and resolved not in aligned_edit_cache and resolved.is_file():
            seen_edit_paths.add(resolved)
            unique_edit_paths.append(resolved)
    align_edit = _edit_aligner(raw_portrait, face_core_m | brows_m) if unique_edit_paths else None
    if len(unique_edit_paths) > 1 and align_edit is not None:
        futs = {p: pool.submit(lambda path=p: align_edit(_load_aligned(path))) for p in unique_edit_paths}
        for p, fut in futs.items():
            aligned_edit_cache[p] = fut.result()
    elif len(unique_edit_paths) == 1 and align_edit is not None:
        p = unique_edit_paths[0]
        aligned_edit_cache[p] = align_edit(_load_aligned(p))

    def _get_aligned_edit(path: Path) -> np.ndarray:
        nonlocal align_edit
        key = Path(path).resolve()
        cached = aligned_edit_cache.get(key)
        if cached is None:
            if align_edit is None:
                align_edit = _edit_aligner(raw_portrait, face_core_m | brows_m)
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
        eye_gate = side_mask & _padded_box_mask(
            xx, yy, ab, pad_x=max(24, int(ab[2] * 0.65)), pad_top=max(20, int(ab[3] * 0.55)),
        )
        scl_m = sclera_m & eye_gate
        ir_filled = _fill_holes(ir_seed) & eye_gate
        pupil_holes = ir_filled & (~ir_seed)
        eye_lashes_raw = lashes_m & (~pupil_holes)
        ir_raw = ir_filled & (~eye_lashes_raw)
        iris_ring = _recover_iris_outline_ring(scl_m, ir_raw, eye_gate, hair_all_m | brows_m)
        ir_m = _fill_holes(ir_raw | iris_ring) & eye_gate
        eye_lashes_pool = eye_lashes_raw & (~iris_ring)
        eye_core = _largest_component((scl_m | ir_m) & eye_gate)
        if not np.any(eye_core):
            eye_core = (scl_m | ir_m) & eye_gate
        if np.any(eye_core):
            # Attach only lashes directly touching sclera/iris within a tight margin (excludes nose/muzzle lineart).
            ec_box = _bbox_of(eye_core, pad=0)
            eye_lashes = _components_touching_seed(eye_lashes_pool & eye_gate, _dilate_mask(eye_core, 5), bridge_size=3)
            if ec_box:
                eye_lashes &= _padded_box_mask(
                    xx, yy, ec_box,
                    pad_x=max(6, int(ec_box[2] * 0.24)),
                    pad_top=max(6, int(ec_box[3] * 0.24)),
                    pad_bottom=max(3, int(ec_box[3] * 0.12)),
                )
            pm_eye_m = eye_core | eye_lashes
        else:
            pm_eye_m = (scl_m | ir_m | eye_lashes_pool) & eye_gate
        # Clip blink diff tightly around pm_eye_m (upper lid closes down to the lower rim, never below it).
        pm_box = _bbox_of(pm_eye_m, pad=0)
        if pm_box:
            lid_win = side_mask & _padded_box_mask(
                xx, yy, pm_box,
                pad_x=max(3, int(round(pm_box[2] * 0.16 * cfg.lid_pad_scale))),
                pad_top=max(3, int(round(pm_box[3] * 0.16 * cfg.lid_pad_scale))),
                pad_bottom=max(2, int(round(pm_box[3] * 0.06 * cfg.lid_pad_scale))),
            )
            if cfg.clip_lids_below_brows and np.any((moving_brows | brows_m) & side_mask):
                lid_win = lid_win & (~_dilate_mask((moving_brows | brows_m) & side_mask, size=5))
            e_m = (diff_eye_m & lid_win) if int((diff_eye_m & lid_win).sum()) >= 36 else pm_eye_m
            base_eye_pad = max(5, min(10, int(round(min(pm_box[2], pm_box[3]) * 0.12))))
            eye_pad = max(3, min(18, int(round(base_eye_pad * cfg.lid_pad_scale))))
        else:
            e_m = (diff_eye_m & eye_gate) if int((diff_eye_m & eye_gate).sum()) >= 36 else pm_eye_m
            eye_pad = max(4, min(18, int(round(10 * cfg.lid_pad_scale))))
        if not np.any(e_m):
            e_m = pm_eye_m
        e_box = _bbox_of(e_m | pm_eye_m, pad=eye_pad)
        if not e_box:
            continue
        ex, ey, ew, eh = e_box
        piv = [round(ex + ew * 0.5, 1), round(ey + eh * 0.55, 1)]
        lid_a = np.minimum(_ellipse_alpha_mask((ch, cw), e_box, feather=cfg.lid_feather), fg_alpha)
        if cfg.clip_lids_below_brows and np.any((moving_brows | brows_m) & side_mask):
            brow_guard = _feather_mask(_dilate_mask((moving_brows | brows_m) & side_mask, size=5), radius=2)
            lid_a = np.round(lid_a.astype(np.float32) * (1.0 - brow_guard.astype(np.float32) / 255.0)).astype(np.uint8)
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
        # Open eye sclera + lashes + iris (keep base_rgb exact at neutral gaze; fill catchlights inside iris).
        # Always preserve ir_m inside scl_opening_bool so dark iris edges never get clipped by lashes.
        scl_opening_bool = _fill_holes((scl_m & (~eye_lashes_pool)) | ir_m) & eye_gate
        if cfg.eye_mask_pad > 0 and np.any(scl_opening_bool):
            pad_px = _px(cfg.eye_mask_pad)
            scl_opening_bool = (
                (_dilate_mask(scl_opening_bool, size=(pad_px * 2 + 1)) & eye_gate & (~eye_lashes_pool))
                | ir_m
            )
        if res_scale >= 1.6 and np.any(scl_opening_bool):
            # Smooth 2x/4x nearest-neighbor partmap stair-steps on upscaled hosts.
            smooth_r = max(1, min(3, int(round(res_scale * 0.75))))
            scl_opening_bool = (_feather_mask(scl_opening_bool, radius=smooth_r) > 127) | ir_m
        # Sample away from the iris rim so its antialiasing cannot tint the fill.
        clean_white = scl_m & ~_dilate_mask(ir_m, _px(5, odd=True))
        samples = base_rgb[clean_white if clean_white.sum() >= 8 else scl_m]
        scl_color = np.median(samples, axis=0).astype(np.uint8) if len(samples) else np.array([248, 248, 250], dtype=np.uint8)
        eye_base_rgb = base_rgb.copy()
        if np.any(ir_m):
            if cfg.iris_erase_dilate > 0:
                erase_px = _px(cfg.iris_erase_dilate)
                erase_ir = _dilate_mask(ir_m, size=(erase_px * 2 + 1)) & scl_opening_bool
            else:
                erase_ir = ir_m & scl_opening_bool
            eye_base_rgb[erase_ir] = scl_color
        eye_a = np.minimum(_feather_mask(_dilate_mask(pm_eye_m, _px(5, odd=True)), _px(2)), fg_alpha)
        mask_tex = f"textures/eye_{side}_mask.png"
        scl_opening = _feather_mask(scl_opening_bool, max(1, min(2, int(round(res_scale * 0.5)))))
        opening = scl_opening > 127
        eye_areas.append(int(np.count_nonzero(opening)))
        if not np.any(opening & lids_changed_all):
            warnings.append(f"Eye {side} shows no blink change inside its mask. Inspect lids and partmap.")
        _queue_texture(mask_tex, np.full_like(base_rgb, 255), scl_opening, e_box)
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
        ir_box = _bbox_of(ir_m, pad=_px(2))
        if ir_box:
            ir_smooth = (_feather_mask(ir_m, radius=max(1, min(2, int(round(res_scale * 0.5))))) > 127) if res_scale >= 1.6 else ir_m
            ir_a = _feather_mask(ir_smooth, max(1, min(2, int(round(res_scale * 0.5)))))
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

    # Locate the mouth strictly inside the lower-center face (excluding ears, eyes + eyelid blink
    # margins, and red-hair anti-aliasing along the temple/ear boundary which can otherwise classify
    # as dark-red `mouth`). On chibi proportions, big eyes sit below `hy + hh * 0.45`, so also clamp
    # below the detected iris/sclera bottom so eyelid changes can never hijack the mouth seed.
    eye_bottom_floor = int(hy + hh * 0.45)
    eye_core = (sclera_m | iris_m) & face_core_m
    if np.any(eye_core):
        eye_ys = np.nonzero(eye_core)[0]
        # 95th percentile ignores stray single-pixel sclera specks on the chin.
        iris_floor = int(np.percentile(eye_ys, 95))
        if iris_floor < int(hy + hh * 0.85):
            eye_bottom_floor = max(eye_bottom_floor, iris_floor)
    eye_excl = _dilate_mask(eyes_all_m, size=max(11, (cw // 48) | 1))
    lower_center_face = (
        face_core_m
        & (~parts["ears"])
        & (~eye_excl)
        & (~_dilate_mask(hair_all_m, size=5))
        & (np.abs(xx - head_cx) <= hw * 0.28)
        & (yy > eye_bottom_floor)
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

    face_interior = _fill_holes(face_core_m & (~body_m) & (~hair_all_m) & (~parts["ears"]))
    safe_mouth_interior = face_interior & (~_dilate_mask(~face_interior, size=7))
    mouth_surface = safe_mouth_interior if np.any(safe_mouth_interior & _dilate_mask(m_seed_m, size=9)) else face_interior
    mouth_gate = (
        mouth_surface
        & (~eyes_all_m)
        & (np.abs(xx - m_cx) <= max(44.0, head_rx * 0.42))
        & (yy >= int(m_cy - max(18.0, head_ry * 0.14)))
        & (yy <= int(min(neck_y - 4.0, m_cy + max(28.0, head_ry * 0.24))))
    )
    # Snap closed-mouth seed to the actual painted closed-mouth stroke on base_rgb (including broken-line mouths).
    mouth_skin = face_skin_m & face_core_m & (~eyes_all_m) & (~hair_all_m)
    mouth_bridge = max(19, int(round(head_rx * 0.22)) | 1)
    base_mouth_stroke = (
        _snap_stroke_to_rgb(
            base_rgb, m_seed_m, mouth_gate, mouth_skin & mouth_gate,
            pad_x=max(14, int(round(max(seed_box[2] * 0.55, head_rx * 0.18)))),
            pad_y=max(5, int(round(max(seed_box[3] * 0.45, head_ry * 0.04)))),
            bridge_size=mouth_bridge, seed_dilate=mouth_bridge,
        )
        if seed_box else np.zeros((ch, cw), dtype=bool)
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
        surroundings = diff_base[surrounding_face]
        noise = float(np.median(surroundings)) if surroundings.size else 0.0
        raw_changed = (diff_base > max(16.0, noise + 12.0)) & mouth_gate
        changed_mouth = _components_touching_seed(raw_changed, mouth_seed_zone, bridge_size=9)
        loaded_mouths[vname] = _clean_outside_mouth_wings(
            m_rgb, diff_base, changed_mouth, base_mouth_stroke, mouth_gate,
            face_skin_m & face_core_m, xx, noise=noise, mode=cfg.mouth_wing_cleanup,
        )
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
            scale_y=cfg.half_mouth_scale_y,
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

    m_box_base = _bbox_of(m_union_m, pad=_px(cfg.mouth_box_pad))
    if m_box_base:
        mx, my, mw, mh = m_box_base
        m_alpha_full = _ellipse_alpha_mask((ch, cw), m_box_base, feather=0.30)
        # Clip strictly inside the face interior so mouth cuts never spill across the chin onto the neck.
        mouth_clip_a = _feather_mask(face_interior, radius=2)
        m_alpha_full = np.minimum(m_alpha_full, np.minimum(fg_alpha, mouth_clip_a))

        frame_files: list[str] = []
        viseme_names: list[str] = []
        for vname in viseme_order:
            src_rgb = loaded_mouths.get(vname)
            if src_rgb is None or vname in weak:
                continue
            if cfg.mouth_color_match and vname != "closed":
                excl = changed_by_viseme.get(vname, m_union_m) | base_mouth_stroke
                src_rgb = _color_match_mouth_patch(src_rgb, base_rgb, m_box_base, excl, face_skin_m & face_core_m)
            fname = f"textures/mouth_{vname}.png"
            _queue_texture(fname, src_rgb, m_alpha_full, m_box_base)
            frame_files.append(fname)
            viseme_names.append(vname)
        if len(frame_files) > 2 and len({_resolve_texture(f) for f in frame_files[1:]}) == 1:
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
        # Feathering expands past the guarded cut. Never move bangs or lashes with the brows.
        brow_a[hair_all_m | eyes_all_m] = 0
        _add_layer("brows", "textures/brows.png", base_rgb, brow_a,
                   br_box, group="head", extra={"split_x": brow_split})
    # Exclude ears from expression patches, preserve upper-forehead/brow pixels meeting bangs, and
    # keep only the main connected face component so disconnected hairpins/ornaments painted yellow
    # in the partmap can never leak into expression overlays.
    ears_guard = _dilate_mask(parts["ears"], size=5)
    expression_face = (face_core_m & (~parts["ears"]) & (~hair_all_m)) | moving_brows
    main_expr_face = _largest_component(expression_face)
    if np.any(main_expr_face):
        expression_face = main_expr_face | (moving_brows & _dilate_mask(main_expr_face, size=max(11, (cw // 48) | 1)))
    eroded_face = _erode_mask(
        expression_face | (front_hair_m & (yy < int(head_cy))),
        iterations=_px(cfg.expr_erode_iters),
    )
    expr_face_gate = ((eroded_face | brow_cut_mask) if int(eroded_face.sum()) >= 200 else expression_face) & (~hair_all_m) & (~ears_guard)
    expr_face_gate = expr_face_gate & (expression_face | brow_cut_mask)

    expressions_meta: list[dict[str, Any]] = []
    mux_expr_set = set(mux_expressions or ())
    forced_brow_exprs = {e.lower() for e in cfg.force_covers_brows}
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
        changed = (diff > cfg.expr_diff_thresh) & gate & (er_green_dom < 28)
        if not np.any(changed):
            warnings.append(f"Expression '{eid}' has no visible facial changes. Regenerate its source layer.")
            continue
        changed = _filter_small_components(changed, min_expr_blob)
        # If an expression altered a brow region, cover the entire resting brow footprint solidly
        # so the resting brow (from brows.png or face.png) can never peek underneath the raised brow.
        covers_brows = str(eid).lower() in forced_brow_exprs
        for half in (xx < brow_split, xx >= brow_split):
            side_brow = (brow_cut_mask | brows_m) & half & gate
            if np.any(side_brow) and (covers_brows or np.any(changed & _dilate_mask(side_brow, 21))):
                changed |= _dilate_mask(side_brow, 11 if str(eid).lower() in forced_brow_exprs else 7) & gate
                covers_brows = True
        # Close transparent pupil/iris pinholes inside altered expression eyes without touching cheeks/nose.
        changed |= _fill_holes(_dilate_mask(changed, 5)) & _dilate_mask(eyes_all_m, 7) & gate
        ebox = _bbox_of(changed, pad=8) or face_box
        patch_a = np.minimum(_feather_mask(_dilate_mask(changed, 7), 3), fg_alpha)
        tex_main = f"textures/expr_{eid}.png"
        _queue_texture(tex_main, er_rgb, patch_a, ebox)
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
            blank_a = _feather_mask(_dilate_mask(blank_mask, size=_px(cfg.expr_mouth_blank_dilate, odd=True)), radius=_px(3))
            talk_a = np.round(talk_a.astype(np.float32) * (1.0 - blank_a.astype(np.float32) / 255.0)).astype(np.uint8)
        tex_talk = f"textures/expr_{eid}_talk.png"
        _queue_texture(tex_talk, er_rgb, talk_a, ebox)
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
    quality_payload: dict[str, Any] = {
        "warnings": warnings,
        "eye_mask_pixels": eye_areas,
        "mouth_change_pixels": motion,
    }
    non_def = cfg.non_default_dict()
    if non_def:
        quality_payload["tuning"] = non_def
    if partmap_align_info is not None and partmap_align_info.get("applied"):
        quality_payload["partmap_align"] = partmap_align_info
    if quality_extra:
        quality_payload.update(dict(quality_extra))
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
        "quality": quality_payload,
        "expressions": expressions_meta,
        "layers": layers,
    }

    try:
        for tname in list(texture_futures):
            _resolve_texture(tname)
    finally:
        pool.shutdown(wait=True)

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
