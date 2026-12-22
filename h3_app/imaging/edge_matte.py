"""Shared ink-preserving edge-matting, algebraic unmixing, RGB bleed, and Navier-Stokes inpainting.

Extracted from Soundstage's verified 2.5D depth-layer pipeline so both Soundstage
and Virtual Host (`.bcpuppet` v1 slicer & v2 WebGL2 native-RGBA packer) share
identical battle-tested matting primitives with zero extra model downloads.

All heavy imports (`numpy`, `scipy`, `cv2`) are lazy so importing this module
stays instant in lightweight runtimes.
"""
from __future__ import annotations


def load_cv2():
    try:
        import cv2
        return cv2
    except ImportError:
        return None


def box_filter(arr, r: int, cv2=None):
    if cv2 is not None:
        return cv2.boxFilter(arr, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT_101)
    from scipy import ndimage
    return ndimage.uniform_filter(arr, size=2 * r + 1, mode="reflect")


def dilate_ellipse(mask_bool, radius: int, cv2=None):
    import numpy as np

    if radius <= 0 or not mask_bool.any():
        return mask_bool.copy()
    if cv2 is not None:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        return cv2.dilate(mask_bool.astype(np.uint8), k) > 0
    from scipy import ndimage
    return ndimage.distance_transform_edt(~mask_bool) <= float(radius)


def erode_ellipse(mask_bool, radius: int, cv2=None):
    import numpy as np

    if radius <= 0 or mask_bool.all() or not mask_bool.any():
        return mask_bool.copy()
    if cv2 is not None:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        return cv2.erode(mask_bool.astype(np.uint8), k) > 0
    from scipy import ndimage
    return ndimage.distance_transform_edt(mask_bool) > float(radius)


def gaussian_blur(arr, sigma: float, cv2=None):
    if cv2 is not None:
        return cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, sigmaY=sigma)
    from scipy import ndimage
    return ndimage.gaussian_filter(arr, sigma=sigma, mode="reflect")


def nearest_value_fill(arr, valid_mask):
    import numpy as np
    from scipy import ndimage

    if valid_mask.all():
        return arr.copy()
    if not valid_mask.any():
        return np.zeros_like(arr)
    _, indices = ndimage.distance_transform_edt(~valid_mask, return_indices=True)
    return arr[tuple(indices)]


def color_guided_filter(I_rgb, p, r: int = 2, eps: float = 3e-4, cv2=None):
    """He et al. 2013 RGB color guided filter (float32, ``I_rgb`` and ``p`` in ``[0, 1]``)."""
    import numpy as np

    I = I_rgb.astype(np.float32)
    p = p.astype(np.float32)
    Ir, Ig, Ib = I[..., 0], I[..., 1], I[..., 2]

    mean_Ir = box_filter(Ir, r, cv2)
    mean_Ig = box_filter(Ig, r, cv2)
    mean_Ib = box_filter(Ib, r, cv2)
    mean_p = box_filter(p, r, cv2)

    cov_rp = box_filter(Ir * p, r, cv2) - mean_Ir * mean_p
    cov_gp = box_filter(Ig * p, r, cv2) - mean_Ig * mean_p
    cov_bp = box_filter(Ib * p, r, cv2) - mean_Ib * mean_p

    rr = box_filter(Ir * Ir, r, cv2) - mean_Ir * mean_Ir + eps
    rg = box_filter(Ir * Ig, r, cv2) - mean_Ir * mean_Ig
    rb = box_filter(Ir * Ib, r, cv2) - mean_Ir * mean_Ib
    gg = box_filter(Ig * Ig, r, cv2) - mean_Ig * mean_Ig + eps
    gb = box_filter(Ig * Ib, r, cv2) - mean_Ig * mean_Ib
    bb = box_filter(Ib * Ib, r, cv2) - mean_Ib * mean_Ib + eps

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

    q = box_filter(ar, r, cv2) * Ir + box_filter(ag, r, cv2) * Ig + box_filter(ab, r, cv2) * Ib + box_filter(b, r, cv2)
    return np.clip(q, 0.0, 1.0)


def build_soft_alpha(rgb, hard_mask, band_radius: int = 1, gf_r: int = 2, gf_eps: float = 3e-4, cv2=None):
    """Tight ink-preserving RGB-guided sub-pixel alpha strictly inside a narrow boundary band."""
    import numpy as np

    dil = dilate_ellipse(hard_mask, band_radius, cv2)
    ero = erode_ellipse(hard_mask, band_radius, cv2)
    band = dil & (~ero)
    if not band.any():
        return hard_mask.astype(np.float32), band
    raw = hard_mask.astype(np.float32)
    ys, xs = np.nonzero(dil)
    h, w = hard_mask.shape
    pad = gf_r + 2
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad)
    q_sub = color_guided_filter(rgb[y0:y1, x0:x1], raw[y0:y1, x0:x1], r=gf_r, eps=gf_eps, cv2=cv2)
    q_sharp = np.clip((q_sub - 0.15) / 0.70, 0.0, 1.0)
    alpha = hard_mask.astype(np.float32)
    alpha[y0:y1, x0:x1] = np.where(
        ero[y0:y1, x0:x1], 1.0, np.where(dil[y0:y1, x0:x1], q_sharp, 0.0)
    ).astype(np.float32)
    return alpha, band


def unmix_foreground(rgb, alpha, band_mask, radius: int = 4, bg_color=None, cv2=None):
    """Ink-preserving foreground unmixing strictly on semi-transparent edge pixels.

    Pixels with ``alpha >= 0.85`` (solid interior & dark ink lines) stay 100% original RGB.
    Pixels with ``0.05 < alpha < 0.85`` inside ``band_mask`` undergo algebraic foreground
    unmixing against either ``bg_color`` (float32 RGB in ``[0, 1]`` for chroma-keying)
    or the local background estimate.
    """
    import numpy as np

    rgb_f = rgb.astype(np.float32, copy=False)
    alpha_f = alpha.astype(np.float32, copy=False)
    F_out = rgb_f.copy()
    semi = band_mask & (alpha_f > 0.05) & (alpha_f < 0.85)
    if not semi.any():
        return F_out
    fg_sure = alpha_f >= 0.88
    if not fg_sure.any():
        return F_out

    w_fg = fg_sure.astype(np.float32)
    den_fg = box_filter(w_fg, radius, cv2)
    F_est = np.empty_like(rgb_f)
    for c in range(3):
        F_est[..., c] = box_filter(rgb_f[..., c] * w_fg, radius, cv2) / np.maximum(den_fg, 1e-4)
    need_near = semi & (den_fg <= 0.05)
    if need_near.any():
        F_near = nearest_value_fill(rgb_f, fg_sure)
        F_est = np.where((den_fg > 0.05)[..., None], F_est, F_near)

    if bg_color is not None:
        bg_vec = np.asarray(bg_color, dtype=np.float32).reshape(1, 1, 3)
        B_est = np.broadcast_to(bg_vec, rgb_f.shape)
    else:
        bg_sure = alpha_f <= 0.08
        if not bg_sure.any():
            return F_out
        w_bg = bg_sure.astype(np.float32)
        den_bg = box_filter(w_bg, radius, cv2)
        B_est = np.empty_like(rgb_f)
        for c in range(3):
            B_est[..., c] = box_filter(rgb_f[..., c] * w_bg, radius, cv2) / np.maximum(den_bg, 1e-4)
        B_near = nearest_value_fill(rgb_f, bg_sure)
        B_est = np.where((den_bg > 0.05)[..., None], B_est, B_near)

    diff_b = np.abs(rgb_f - B_est).max(axis=2)
    active = semi & (diff_b > 0.04)
    if not active.any():
        return F_out

    a = alpha_f[..., None]
    unmixed = np.clip((rgb_f - (1.0 - a) * B_est) / np.maximum(a, 0.25), 0.0, 1.0)
    conf = np.clip((alpha_f - 0.10) / 0.50, 0.0, 1.0)
    w_unmix = np.clip((0.85 - alpha_f) / 0.35, 0.0, 1.0)
    F_band = conf[..., None] * unmixed + (1.0 - conf[..., None]) * F_est
    F_blend = F_band * w_unmix[..., None] + rgb_f * (1.0 - w_unmix[..., None])
    return np.where(active[..., None], F_blend, F_out)


def bleed_transparent_rgb(rgb, alpha, alpha_thresh: float = 0.05):
    """Fill transparent pixels (``alpha <= alpha_thresh``) from the nearest foreground RGB.

    Prevents WebGL2 / WebGPU / Canvas2D bilinear filtering from pulling black or chroma-green
    RGB out of transparent pixels along anti-aliased or mesh-warped borders.
    Works for both float32 ``[0, 1]`` and uint8 ``[0, 255]`` arrays.
    """
    import numpy as np

    is_u8 = (rgb.dtype == np.uint8)
    alpha_f = (alpha.astype(np.float32) / 255.0) if (alpha.dtype == np.uint8) else alpha.astype(np.float32, copy=False)
    valid = alpha_f > float(alpha_thresh)
    if valid.all() or not valid.any():
        return rgb.copy()
    filled = nearest_value_fill(rgb, valid)
    out = np.where(valid[..., None], rgb, filled)
    return out.astype(np.uint8) if is_u8 else out.astype(rgb.dtype, copy=False)


def inpaint_narrow_band(canvas_rgb, hole_bool, *, valid_seed_mask=None, inpaint_radius: int = 7, cv2=None):
    """Fill ``hole_bool`` via narrow-band Navier-Stokes (``cv2.INPAINT_NS``) with SciPy fallback.

    When ``valid_seed_mask`` is provided, non-valid exterior pixels are temporarily replaced by
    the local valid border median before calling ``cv2.inpaint`` so dark hair, lashes, or clothing
    adjacent to a facial hole can never bleed into the inpainted skin gradient.
    """
    import numpy as np
    from scipy import ndimage

    if not hole_bool.any():
        return canvas_rgb.copy()

    is_u8 = (canvas_rgb.dtype == np.uint8)
    rgb_f = (canvas_rgb.astype(np.float32) / 255.0) if is_u8 else canvas_rgb.astype(np.float32, copy=False)
    work_f = rgb_f.copy()

    if valid_seed_mask is not None:
        valid = valid_seed_mask & (~hole_bool)
        if not valid.any():
            return canvas_rgb.copy()
        ring = dilate_ellipse(hole_bool, 12, cv2=cv2) & valid
        seed_col = np.median(work_f[ring if ring.any() else valid], axis=0).astype(np.float32)
        non_valid = (~valid) & (~hole_bool)
        if non_valid.any():
            work_f[non_valid] = seed_col

    if cv2 is None:
        cv2 = load_cv2()

    if cv2 is not None:
        rgb_u8 = np.clip(np.round(work_f * 255.0), 0, 255).astype(np.uint8)
        hole_u8 = hole_bool.astype(np.uint8) * 255
        filled_u8 = cv2.inpaint(rgb_u8, hole_u8, inpaintRadius=int(inpaint_radius), flags=cv2.INPAINT_NS)
        if is_u8:
            out = canvas_rgb.copy()
            out[hole_bool] = filled_u8[hole_bool]
            return out
        out = rgb_f.copy()
        out[hole_bool] = filled_u8[hole_bool].astype(np.float32) / 255.0
        return out

    valid_src = (valid_seed_mask & (~hole_bool)) if valid_seed_mask is not None else (~hole_bool)
    filled = nearest_value_fill(work_f, valid_src)
    soft = np.stack([ndimage.gaussian_filter(filled[..., c], sigma=2.5, mode="reflect") for c in range(3)], axis=2)
    out = rgb_f.copy()
    out[hole_bool] = soft[hole_bool]
    if is_u8:
        return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    return out
