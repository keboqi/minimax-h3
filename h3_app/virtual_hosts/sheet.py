"""Single-image 6-panel contact sheet generation, splitting, and alignment for fast virtual hosts."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import numpy as np
from PIL import Image

from h3_app.errors import H3Error
from .prompts import (
    AVATAR_STYLES,
    DEFAULT_AVATAR_STYLE,
    MOUTH_PROMPTS,
    resolve_avatar_style,
)
from .slicer import (
    _align_partmap_to_foreground,
    _chroma_key_rgba,
    _edit_aligner,
    validate_partmap,
)

# Canonical row-major order of the 6 panels on a Fast 6-in-1 contact sheet.
SHEET_PANEL_KEYS: tuple[str, ...] = (
    "base",
    "partmap",
    "bald",
    "mux_lids_open",
    "mux_smile_wide",
    "mux_surprised_round",
)

FAST_SHEET_MODELS: dict[str, dict[str, Any]] = {
    "gpt_image_sunburst": {
        "id": "gpt_image_sunburst",
        "label": "GPT Image 2.5 Sunburst · Medium (2×3 · 1088×1920)",
        "short_label": "GPT Image 2.5 Sunburst (Medium)",
        "family": "gpt_image",
        "provider": "gpt_image",
        "model": "gpt-image-2.5-sunburst",
        "models": ("gpt-image-2.5-sunburst", "gpt-image-2.5-flare"),
        "quality": "medium",
        "width": 1088,
        "height": 1920,
        "cols": 2,
        "rows": 3,
        "requires_gpu": False,
        "supports_i2i": True,
    },
    "nano_banana_2k": {
        "id": "nano_banana_2k",
        "label": "Nano Banana 3 · 2K (3×2 · 2048×2048)",
        "short_label": "Nano Banana 3 · 2K",
        "family": "nano_banana",
        "provider": "nano_banana",
        "model": "gemini-nano-banana-3",
        "resolution": "2K",
        "aspect_ratio": "1:1",
        "width": 2048,
        "height": 2048,
        "cols": 3,
        "rows": 2,
        "requires_gpu": False,
        "supports_i2i": True,
    },
}
DEFAULT_FAST_SHEET_MODEL = "gpt_image_sunburst"

_CHROMA_GREEN = (0, 177, 64)


def normalize_fast_sheet_model(raw: str | None) -> str:
    clean = str(raw or "").strip().lower()
    return clean if clean in FAST_SHEET_MODELS else DEFAULT_FAST_SHEET_MODEL


def _slot_labels(cols: int, rows: int) -> tuple[str, ...]:
    if cols == 2 and rows == 3:
        return (
            "Row 1 Left (Panel 1)",
            "Row 1 Right (Panel 2)",
            "Row 2 Left (Panel 3)",
            "Row 2 Right (Panel 4)",
            "Row 3 Left (Panel 5)",
            "Row 3 Right (Panel 6)",
        )
    if cols == 3 and rows == 2:
        return (
            "Top-Left (Row 1, Col 1)",
            "Top-Center (Row 1, Col 2)",
            "Top-Right (Row 1, Col 3)",
            "Bottom-Left (Row 2, Col 1)",
            "Bottom-Center (Row 2, Col 2)",
            "Bottom-Right (Row 2, Col 3)",
        )
    return tuple(f"Panel {i + 1}" for i in range(cols * rows))


def build_fast_sheet_prompt(
    user_prompt: str = "",
    *,
    style: str = DEFAULT_AVATAR_STYLE,
    custom_style: str = "",
    sheet_model: str = DEFAULT_FAST_SHEET_MODEL,
    has_reference: bool = False,
    from_base_draft: bool = False,
) -> str:
    """Build a strict 6-panel borderless contact-sheet prompt for single-call avatar generation."""
    model_key = normalize_fast_sheet_model(sheet_model)
    spec = FAST_SHEET_MODELS[model_key]
    cols, rows = int(spec["cols"]), int(spec["rows"])
    slots = _slot_labels(cols, rows)
    _style_key, st = resolve_avatar_style(style, custom_style=custom_style)
    desc = " ".join(str(user_prompt or "").split()).strip()

    layout_line = (
        f"Create ONE single borderless {cols}-column by {rows}-row sprite-sheet grid ({cols * rows} strictly equal-sized portrait cells "
        f"arranged edge-to-edge filling 100% of the canvas with ZERO outer margin, ZERO divider lines, ZERO borders, ZERO frames, "
        f"ZERO text, ZERO numbers, and ZERO labels anywhere). "
        f"Fill the entire background of every single cell with the exact same flat solid chroma-key green (#00B140). "
        f"All 6 cells MUST show the EXACT SAME character at the EXACT SAME pixel scale, head position, eye height, shoulder position, "
        f"camera framing, lighting, and solid #00B140 green background so that overlaying any cell onto Panel 1 aligns pixel-for-pixel."
    )

    if from_base_draft:
        subject_line = (
            "Use the attached front-facing character portrait as the exact character anchor for all 6 cells. "
            "Preserve the character's exact identity, art style, line weight, colours, outfit, proportions, and straight-on front-facing pose."
        )
        p1_desc = (
            f"{slots[0]} — BASE PORTRAIT: Exact faithful copy of the attached reference portrait, centered in the cell "
            "with generous solid #00B140 green headroom above the head/hat, both eyes open looking straight ahead, and the original closed neutral mouth."
        )
    else:
        parts: list[str] = []
        if has_reference:
            parts.append(st["i2i_lead"])
            parts.append(
                "Preserve the reference subject's original identity, recognizable features, colours, headwear, accessories, outfit, and vibe, "
                "re-posed into a strictly straight-on symmetrical front-facing bust view with ZERO head tilt and ZERO 3/4 turn."
            )
        parts.append(st["style_prompt"])
        if desc:
            parts.append(f"Character details: {desc}.")
        elif not has_reference:
            parts.append("Character details: friendly podcast host in casual studio attire.")
        subject_line = " ".join(parts)
        p1_desc = (
            f"{slots[0]} — BASE PORTRAIT: Strictly straight-on symmetrical front-facing chest-up bust portrait, head perfectly level and centered "
            "with generous #00B140 green headroom above hair/hat, both eyes open looking straight at camera with clear white sclera around irises, "
            "brows separated from upper lashes, bangs above brows, hands below frame, and a small short closed neutral horizontal mouth line."
        )

    p2_desc = (
        f"{slots[1]} — PART SEGMENTATION MAP: Flat colour-coded segmentation mask of {slots[0]} at the EXACT same pixel position, outline, and hair silhouette "
        "(pure flat solid colours, NO shading, NO gradients, NO outlines, NO legend, NO labels): "
        "front bangs/top hair pure red #FF0000; side hair locks pure magenta #FF00FF; back hair behind head/neck pure blue #0000FF; "
        "face skin/nose pure yellow #FFFF00; ears pink #FF80C0; neck skin orange #FF8000; eyebrows purple #8000FF; "
        "eye whites (sclera) pure white #FFFFFF; irises/pupils cyan #00FFFF touching white sclera directly; "
        "eyelashes/eyelid rims pure black #000000; lips/mouth line dark red #800000; clothing/collar/accessories mid grey #808080; "
        "background flat solid #00B140 green."
    )
    p3_desc = (
        f"{slots[2]} — BALD HEAD INPAINT: Identical to {slots[0]} EXCEPT all head hair, bangs, and any hat are completely removed so the top of the head "
        "is a smooth bare round skull in the exact same face skin colour and shading; cleanly complete ears, neck, and shoulders/collar where hair covered them, "
        "and fill former hair silhouettes with solid #00B140 green. Keep face, eyes, brows, closed mouth, and clothing identical."
    )
    p4_desc = (
        f"{slots[3]} — BLINK + OPEN MOUTH: Identical to {slots[0]} EXCEPT change ONLY eyes and mouth: "
        "(a) both eyes fully closed in a relaxed blink—each eye is a single lowered eyelid line curving gently downward like a shallow 'u' "
        "(not smiling '^ ^' arcs); "
        f"(b) replace the closed mouth completely with {MOUTH_PROMPTS['open']}."
    )
    p5_desc = (
        f"{slots[4]} — SMILE + WIDE MOUTH: Identical to {slots[0]} EXCEPT change ONLY eyes/brows and mouth: "
        "(a) clearly readable joyful smile—lower eyelids visibly curve upward in a warm smiling squint with subtle rosy cheek lift "
        "and noticeably lifted, softly arched happy eyebrows (keep eye centers locked); "
        f"(b) replace the closed mouth completely with {MOUTH_PROMPTS['wide']}."
    )
    p6_desc = (
        f"{slots[5]} — SURPRISED + ROUND MOUTH: Identical to {slots[0]} EXCEPT change ONLY eyes/brows and mouth: "
        "(a) unmistakable surprised expression—eyebrows clearly raised high into surprised arches with visibly widened upper eyelids "
        "showing extra white sclera above the irises (keep eye centers locked); "
        f"(b) completely erase the closed mouth line and replace it with {MOUTH_PROMPTS['round']}."
    )

    return "\n".join([
        layout_line,
        subject_line,
        "Exact contents of the 6 cells:",
        f"1. {p1_desc}",
        f"2. {p2_desc}",
        f"3. {p3_desc}",
        f"4. {p4_desc}",
        f"5. {p5_desc}",
        f"6. {p6_desc}",
    ])


def _is_chroma_green_row_or_col(strip_rgb: np.ndarray) -> np.ndarray:
    """Return boolean mask of pixels in a 1D/2D RGB array that are close to #00B140 chroma green."""
    f = strip_rgb.astype(np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    gdom = g - np.maximum(r, b)
    dist = np.sqrt((r - 0.0) ** 2 + (g - 177.0) ** 2 + (b - 64.0) ** 2)
    return (dist < 78.0) | ((gdom > 32.0) & (g > 70.0) & (dist < 145.0))


def _scrub_cell_divider_borders(cell_rgb: np.ndarray, *, max_trim: int = 8) -> np.ndarray:
    """Replace any thin non-green divider/frame lines along the 4 edges of a cell with solid #00B140."""
    h, w, _ = cell_rgb.shape
    lim = max(1, min(max_trim, min(h, w) // 40))
    out = cell_rgb.copy()

    def _is_border_line(line: np.ndarray) -> bool:
        # A grid divider line spans almost the entire edge with uniform non-green pixels.
        green_frac = float(np.mean(_is_chroma_green_row_or_col(line)))
        if green_frac >= 0.45:
            return False
        std_val = float(np.std(line.astype(np.float32), axis=0).mean())
        return std_val < 38.0

    # Top & bottom edges
    for y in range(lim):
        if _is_border_line(out[y, :]):
            out[y, :] = _CHROMA_GREEN
        else:
            break
    for y in range(h - 1, h - 1 - lim, -1):
        if _is_border_line(out[y, :]):
            out[y, :] = _CHROMA_GREEN
        else:
            break
    # Left & right edges
    for x in range(lim):
        if _is_border_line(out[:, x]):
            out[:, x] = _CHROMA_GREEN
        else:
            break
    for x in range(w - 1, w - 1 - lim, -1):
        if _is_border_line(out[:, x]):
            out[:, x] = _CHROMA_GREEN
        else:
            break
    return out


def split_contact_sheet(
    sheet: Image.Image,
    *,
    cols: int,
    rows: int,
) -> dict[str, Image.Image]:
    """Slice a borderless 6-panel contact sheet into uniform RGB panel images."""
    if cols * rows != len(SHEET_PANEL_KEYS):
        raise H3Error(f"Unsupported contact sheet layout {cols}x{rows} (expected 6 panels).")
    rgb_im = sheet.convert("RGB")
    w, h = rgb_im.size
    if w < cols * 64 or h < rows * 64:
        raise H3Error(f"Generated contact sheet is too small ({w}x{h}) to slice into {cols}x{rows} panels.")

    cell_w = w // cols
    cell_h = h // rows
    arr = np.asarray(rgb_im, dtype=np.uint8)
    panels: dict[str, Image.Image] = {}
    idx = 0
    for r in range(rows):
        y0 = int(round(r * h / rows))
        y1 = min(h, y0 + cell_h)
        for c in range(cols):
            x0 = int(round(c * w / cols))
            x1 = min(w, x0 + cell_w)
            crop = arr[y0:y1, x0:x1]
            if crop.shape[0] != cell_h or crop.shape[1] != cell_w:
                crop = np.asarray(
                    Image.fromarray(crop, mode="RGB").resize((cell_w, cell_h), Image.Resampling.LANCZOS),
                    dtype=np.uint8,
                )
            cleaned = _scrub_cell_divider_borders(crop)
            panels[SHEET_PANEL_KEYS[idx]] = Image.fromarray(cleaned, mode="RGB")
            idx += 1
    return panels


def _sheet_face_exclusion_mask(h: int, w: int) -> np.ndarray:
    """Conservative central face oval exclusion mask so SIFT locks onto hair/shoulders/collar."""
    yy, xx = np.ogrid[:h, :w]
    return (
        ((xx - w * 0.5) / max(1.0, w * 0.24)) ** 2
        + ((yy - h * 0.38) / max(1.0, h * 0.16)) ** 2
    ) <= 1.0


def _align_panel_to_base(
    panel_rgb: np.ndarray,
    base_rgb: np.ndarray,
    base_fg_mask: np.ndarray,
    *,
    aligner: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Align a sheet edit panel onto `base_rgb` using SIFT/translation outside the face center."""
    del base_fg_mask
    h, w = base_rgb.shape[:2]
    if panel_rgb.shape[:2] != (h, w):
        panel_rgb = np.asarray(
            Image.fromarray(panel_rgb, mode="RGB").resize((w, h), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
    if aligner is None:
        aligner = _edit_aligner(base_rgb, _sheet_face_exclusion_mask(h, w), use_sift=True)
    return aligner(panel_rgb)


def align_sheet_panels(
    panels: dict[str, Image.Image],
    *,
    reference_base: Image.Image | None = None,
) -> dict[str, Image.Image]:
    """Validate and register the 6 extracted sheet panels onto a common base canvas."""
    if "base" not in panels or "partmap" not in panels:
        raise H3Error("Contact sheet did not contain required base and partmap panels.")

    base_im = reference_base.convert("RGB") if reference_base is not None else panels["base"].convert("RGB")
    bw, bh = base_im.size
    base_rgb = np.asarray(base_im, dtype=np.uint8)
    _, base_alpha = _chroma_key_rgba(base_rgb)
    base_fg = base_alpha > 24

    # Validate partmap before spending time aligning everything else.
    pm_raw = panels["partmap"].convert("RGB")
    if pm_raw.size != (bw, bh):
        pm_raw = pm_raw.resize((bw, bh), Image.Resampling.NEAREST)
    validate_partmap(pm_raw.copy())
    pm_rgb = np.asarray(pm_raw, dtype=np.uint8)
    pm_aligned, _ = _align_partmap_to_foreground(pm_rgb, base_fg)

    out: dict[str, Image.Image] = {
        "base": base_im,
        "partmap": Image.fromarray(pm_aligned, mode="RGB"),
    }
    edit_keys = ("bald", "mux_lids_open", "mux_smile_wide", "mux_surprised_round")
    for key in edit_keys:
        if key not in panels:
            raise H3Error(f"Contact sheet is missing panel '{key}'.")

    # Precompute SIFT keypoints/descriptors on base_rgb once and align the 4 edit panels in parallel.
    shared_aligner = _edit_aligner(base_rgb, _sheet_face_exclusion_mask(bh, bw), use_sift=True)

    def _align_one(key: str) -> tuple[str, Image.Image]:
        p_im = panels[key].convert("RGB")
        if p_im.size != (bw, bh):
            p_im = p_im.resize((bw, bh), Image.Resampling.LANCZOS)
        p_rgb = np.asarray(p_im, dtype=np.uint8)
        aligned = _align_panel_to_base(p_rgb, base_rgb, base_fg, aligner=shared_aligner)
        return key, Image.fromarray(aligned, mode="RGB")

    with ThreadPoolExecutor(max_workers=len(edit_keys)) as pool:
        for key, aligned_im in pool.map(_align_one, edit_keys):
            out[key] = aligned_im
    return out
