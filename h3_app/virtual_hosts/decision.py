"""Gemini Decision (`gemini-decision-2`) smart post-processing, slice auto-adjust, and single-retry QC for Virtual Hosts.

Turns the open-loop `.bcpuppet` slicing and parts generation flow into a closed-loop visual supervisor:

1. **Smart CPU Post-Processing (Zero extra image cost)**
   - Renders compact zoomed diagnostic composites that mirror what `avatar.js` actually draws on stage
     (keyed silhouette on dark checkerboard, `face.png` without brows, lifted brows, simulated blink,
     simulated gaze shift, 5 mouth visemes, and raster expressions at rest + while talking).
   - Evaluates all panels in a single batched `gemini-decision-2` call (~150 ms) and maps detected
     slice artifacts directly into parameterized `SlicerTuning` overrides (chroma preset, CPU nearest-
     neighbor partmap alignment, brow snap/hair-guard/bake fallback, lid padding/brow clipping, iris
     erase dilation, mouth wing cleanup, boundary skin-ring color match, expression erosion/brow-cover/
     talk-blanking). Re-slices once on CPU and keeps whichever slice scored higher.
2. **Optional Single Auto-Regenerate Retry (`auto_regenerate=True`)**
   - When a defect originates in the generated source artwork itself (not fixable by CPU masking),
     regenerates only the failing source layer(s) **at most once** with a defect-specific repair prompt,
     re-slices, and monotonically keeps whichever attempt scored higher (best-of-2).
3. **Explicit Flagging for Manual Regeneration**
   - Any layer that still fails after CPU auto-adjust + optional single retry is persisted in
     `model.json["quality"]["decision"]["flagged_layers"]` with its exact `source_key`, affected `cut_ids`,
     human-readable reason, and `suggested_note` so Layer Workbench highlights it for one-click repair.
4. **Next-Gen WebGL2 (`nextgen.py`) Smart Post-Processing**
   - Per-pass NB3 semantic audit + free slot-swap recovery, crop-box framing verification, CPU candidate
     tournaments for `split_nose_and_mouth` / `split_open_mouth_kit`, side-hair tail leak guard, and
     final composite QC.

All Decision checks are gracefully optional: when `H3_DECISION=0` or no Gemini API key is configured,
every function returns `None` and the pipeline falls back cleanly to deterministic slicing.
"""

from __future__ import annotations

from contextlib import ExitStack
import io
import json
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from h3_app.llm import decisions
from .slicer import SlicerTuning, patch_bcpuppet_quality, slice_and_pack_bcpuppet

PASS_SCORE = 68
AREA_FLAG_SCORE = 58
DEFECT_PROB_THRESHOLD = 0.52
SOURCE_DEFECT_PROB_THRESHOLD = 0.58
MAX_AUTO_REGEN_LAYERS = 3

QUALITY_LABELS = ("Needs repair", "Weak rig", "Usable rig", "Good rig", "Studio rig")

# ---------------------------------------------------------------------------
# Calibrated 5-level rubrics (lowest level first)
# ---------------------------------------------------------------------------

PARTMAP_LEVELS = (
    "Broken map: wrong image, heavy shading/legend, or missing face and eyes.",
    "Poor map: misaligned silhouette, missing brows/mouth, or scrambled hair parts.",
    "Fair map: main regions recognizable with noticeable edge drift or minor omissions.",
    "Good map: clean flat solid palette colors closely aligned to portrait parts.",
    "Exact map: crisp flat solid colors pixel-locked to every facial feature and hair region.",
)

CUTOUT_LEVELS = (
    "Broken cutout: large chunks of character missing, solid green box, or corrupted shoulders.",
    "Weak cutout: heavy green fringe halo, punched green clothing, or obvious bald-shoulder seam.",
    "Fair cutout: silhouette mostly clean with mild green edge spill or minor shoulder rough spots.",
    "Good cutout: clean transparent silhouette with tidy shoulder splice and minimal fringe.",
    "Studio cutout: razor-clean alpha edges, zero green halo, and seamless shoulder completion.",
)

BROWS_LEVELS = (
    "Broken brows: huge hair chunks stuck to brows, severed brow halves, or glaring face blotches.",
    "Weak brows: visible floating brow stumps left on bare face or noticeable hair bleed when lifted.",
    "Fair brows: brows animate cleanly overall with small residual tips or slight patchiness.",
    "Good brows: clean bare forehead under brows and intact lifted brow strokes.",
    "Studio brows: invisible forehead inpaint and crisp, hair-free independent eyebrows.",
)

BLINK_LEVELS = (
    "Broken blink: eyes stay open, distorted anatomy, or blink patch swallows brows/nose.",
    "Weak blink: open iris/lashes visibly ghost under closed lids, or wrong upward '^ ^' smile arcs.",
    "Fair blink: eyes close recognizably with minor seam, slight asymmetry, or mild edge bleed.",
    "Good blink: both eyes cleanly closed downward in a natural relaxed blink with clean edges.",
    "Studio blink: seamless, symmetrical downward blink curves matching original line weight.",
)

GAZE_LEVELS = (
    "Broken gaze: missing irises, severe eye-mask tearing, or iris floating outside the eye.",
    "Weak gaze: glaring colored iris ring left behind on sclera or heavily clipped irises.",
    "Fair gaze: irises shift cleanly with a faint edge halo or slightly tight eye aperture.",
    "Good gaze: clean white sclera under shifted irises and well-clipped eye motion.",
    "Studio gaze: smooth, artifact-free iris tracking with crisp sclera and lashes.",
)

MOUTH_LEVELS = (
    "Broken mouths: static closed mouth across frames, grotesque warping, or severe chin/neck tearing.",
    "Weak mouths: obvious leftover closed-mouth wings ('-o-'), erased lips, harsh oval seam, or wrong vowels.",
    "Fair mouths: distinct speaking poses with minor skin-tone seam, slight wing residue, or stiff half-open.",
    "Good mouths: clean natural vowel shapes (half/open/round/wide) blending smoothly on the face.",
    "Studio mouths: expressive, proportional, seamless visemes matching original art style.",
)

EXPR_LEVELS = (
    "Broken expression: double eyebrows, double mouth while talking, heavy ear/cheek seam, or distorted face.",
    "Weak expression: barely visible change, faint ghost brow underneath, or distracting patch edge.",
    "Fair expression: readable emotion with minor blending seam or slight overlap during speech.",
    "Good expression: clear expressive brows/eyes with clean talk-mode transition and zero ghosting.",
    "Studio expression: seamless, natural emotional overlay at rest and during speech.",
)

NEXTGEN_PASS_LEVELS = (
    "Broken pass: wrong anatomy, swapped/missing layers, opaque box, or heavy cross-layer contamination.",
    "Weak pass: noticeable leftover features (ghost eyes/mouth on bare face, skin on mouth, hair leaks).",
    "Fair pass: usable layers with minor edge contamination or slight registration drift.",
    "Good pass: clean transparent layers matching requested roles with tidy hidden-surface completion.",
    "Studio pass: crisp native-RGBA layers with exact registration and seamless hidden surfaces.",
)

# ---------------------------------------------------------------------------
# Defect -> Repair Hint & Reason Maps (used for auto-retry + Workbench flags)
# ---------------------------------------------------------------------------

_DEFECT_META: dict[str, dict[str, tuple[str, str]]] = {
    "partmap": {
        "shifted_or_scaled": (
            "Partmap silhouette is shifted or scaled relative to the base portrait.",
            "Keep every part in the exact pixel position and scale of the base portrait without zooming or shifting.",
        ),
        "shaded_or_legend": (
            "Partmap contains shading, gradients, labels, or original artwork bleed instead of flat solid colors.",
            "Paint strictly flat unshaded solid RGB palette colors only; NO shading, NO text legend, NO borders.",
        ),
        "missing_eyes_or_brows": (
            "Partmap is missing clear eye (white sclera + cyan iris) or purple eyebrow segmentation.",
            "Clearly segment BOTH eyes with pure white #FFFFFF sclera, cyan #00FFFF irises, black lashes, and purple #8000FF eyebrows.",
        ),
        "missing_mouth": (
            "Partmap missed or misplaced the dark-red mouth label.",
            "Clearly paint the closed mouth line in solid dark red #800000 at the exact lip position on the lower face.",
        ),
        "hair_misclassified": (
            "Front bangs, side hair locks, and rear hair are scrambled in the partmap.",
            "Separate front bangs (#FF0000), side locks (#FF00FF), and rear hair behind shoulders (#0000FF) cleanly.",
        ),
        "major_corruption": (
            "Partmap is corrupted or does not match the portrait.",
            "Return one clean full-canvas flat color-coded segmentation map pixel-locked to the base portrait.",
        ),
    },
    "cutout": {
        "green_halo": (
            "Visible green chroma-key fringe remains around silhouette edges.",
            "Keep a crisp clean silhouette with zero green rim lighting or green edge spill.",
        ),
        "green_clothes_punched": (
            "Green clothing or details were partially keyed out as background.",
            "Use a distinct non-chroma shade for clothing so it separates cleanly from #00B140 background.",
        ),
        "bald_shoulder_artifact": (
            "Hair was not cleanly removed or shoulders/collar look broken on the bald layer.",
            "Remove ALL head and hanging hair cleanly and complete the collar, neck, and shoulders seamlessly.",
        ),
    },
    "brows": {
        "brow_stumps_on_face": (
            "Leftover brow tips/stumps remain painted on bare face.png.",
            "Segment the full width of both eyebrows from inner tip to outer tail in solid purple #8000FF.",
        ),
        "hair_stuck_to_brows": (
            "Adjacent bangs or hair strands bled into the extracted eyebrow cut.",
            "Keep pure red #FF0000 bangs strictly separated from purple #8000FF eyebrows.",
        ),
        "half_cut_brows": (
            "One or both eyebrows are partially cut off or missing.",
            "Segment both left and right eyebrows completely in solid purple #8000FF.",
        ),
    },
    "blink": {
        "open_eye_ghosting": (
            "Open eye iris or lashes peek out beneath the closed eyelid cut.",
            "Close both eyes completely with clean skin covering the entire open-eye area.",
        ),
        "blink_swallows_brow_or_nose": (
            "Closed eyelid cut spills upward into eyebrows or downward into the nose/muzzle.",
            "Change ONLY the eyes inside the eye sockets; keep eyebrows, nose, and cheeks pixel-identical.",
        ),
        "eyes_still_open": (
            "One or both eyes remain open instead of blinking closed.",
            "Make BOTH eyes fully closed in a relaxed blink—zero open iris or sclera remaining.",
        ),
        "upward_smile_arcs": (
            "Closed eyelids curve upward like smiling '^ ^' arcs instead of a relaxed downward blink.",
            "Draw each closed eye as a lowered upper eyelid curving gently DOWNWARD like a shallow 'u', NOT upward '^ ^' smiling arcs.",
        ),
        "distorted_lids": (
            "Closed eyelids look distorted, asymmetric, or mismatched in line style.",
            "Draw neat, symmetrical relaxed closed eyelid lines matching the exact original line weight and color.",
        ),
    },
    "gaze": {
        "iris_ghost_ring": (
            "Colored iris edge ghosting remains on the sclera during eye gaze movement.",
            "Paint the full cyan #00FFFF iris cleanly inside pure white #FFFFFF sclera on the partmap.",
        ),
        "eye_mask_broken": (
            "Eye mask is misshapen or cuts off part of the iris.",
            "Trace both eyes cleanly in the partmap with full white #FFFFFF sclera and centered cyan #00FFFF irises.",
        ),
    },
    "mouth": {
        "leftover_closed_wings": (
            "Original closed-mouth horizontal line tips stick out beside the speaking mouth ('-o-').",
            "Completely erase the original horizontal closed-mouth line and outer corners so zero side ticks remain.",
        ),
        "lower_lip_erased": (
            "Lower lip shading was accidentally erased to skin color.",
            "Preserve full natural lip shape and color cleanly.",
        ),
        "skin_color_seam": (
            "Visible oval brightness or skin-color seam around the mouth patch.",
            "Keep surrounding cheek and chin skin color and lighting pixel-identical to the base portrait.",
        ),
        "mouth_clipped": (
            "Speaking mouth is clipped at the edge of the mouth crop or spills across the chin.",
            "Keep the speaking mouth compact and centered inside the lower face well above the chin line.",
        ),
        "half_mouth_chin_pull": (
            "Half-open mouth looks smeared or pulls the chin contour upward.",
            "Draw a neat moderate half-open speaking mouth strictly centered at the lip line without moving the chin.",
        ),
        "unchanged_closed": (
            "Speaking mouth frame stayed closed or barely moved from the base pose.",
            "Clearly open the lips into the requested speaking vowel shape while keeping the rest of the face identical.",
        ),
        "wrong_vowel_shape": (
            "Speaking mouth does not match the requested vowel shape (Ah / Oh / Ee).",
            "Match the requested vowel silhouette distinctly: rounded oval for 'ah', compact circular 'o' for 'oh', slim wide 'ee' for 'wide'.",
        ),
        "oversized_or_distorted": (
            "Mouth is oversized, crooked, or distorts the jaw/chin.",
            "Keep the speaking mouth compact, centered, and proportional to the face without shifting the chin or jaw.",
        ),
    },
    "expression": {
        "double_brows": (
            "Resting eyebrows peek out underneath the expression's altered eyebrows.",
            "Cleanly erase the resting eyebrows to forehead skin before drawing the new expressive eyebrow positions.",
        ),
        "double_mouth_while_talking": (
            "Expression mouth corners remain visible beside the speaking mouth in talk mode.",
            "Keep expression mouth corners compact near the neutral mouth center so speech visemes replace them cleanly.",
        ),
        "outer_cheek_or_ear_seam": (
            "Expression edit shifted the jawline, cheeks, or ears creating a visible seam.",
            "Keep the face outline, jawline, chin, cheeks, and ears 100% pixel-identical to the base portrait.",
        ),
        "no_expression_change": (
            "Expression layer shows almost no visible brow or eye emotion change.",
            "Make the requested eyebrow and upper-eyelid expression clearly readable while keeping eye centers locked.",
        ),
        "distorted_face": (
            "Expression edit distorted eyes, brows, or facial identity.",
            "Preserve exact character identity, eye centers, and line style while adjusting only brows and eyelids.",
        ),
    },
    "nextgen": {
        "face_not_bare": (
            "Face base layer still has ghost eyes, brows, or mouth baked onto the skin.",
            "Paint face_base as completely bare clean skin with ZERO eyes, eyebrows, nose, or mouth remnants.",
        ),
        "layer_contamination": (
            "Pass layers contain cross-layer bleed (e.g. skin on mouth or hair on body).",
            "Keep every layer strictly isolated on a fully transparent RGBA background with zero pixels from other layers.",
        ),
        "bad_blink_or_mouth": (
            "Closed eyelids or open/pout mouths are missing, opaque, or misaligned.",
            "Draw clean transparent downward blink lines and skin-free open/pout mouths locked to Layer 0 coordinates.",
        ),
        "broken_pass": (
            "Multi-layer split pass returned corrupted or unusable anatomy.",
            "Preserve exact original artwork, scale, and alignment across all transparent RGBA layers.",
        ),
    },
}


def available(api_key: str = "") -> bool:
    """True when Gemini Decision is enabled (`H3_DECISION!=0`) and a Gemini API key is available."""
    return decisions.key_or_none(api_key) is not None


def _label_for(score_pct: int) -> str:
    frac = max(0.0, min(1.0, float(score_pct) / 100.0))
    idx = min(len(QUALITY_LABELS) - 1, int(round(frac * (len(QUALITY_LABELS) - 1))))
    return QUALITY_LABELS[idx]


def _defect_info(area: str, defect: str) -> tuple[str, str]:
    table = _DEFECT_META.get(area) or {}
    if defect in table:
        return table[defect]
    return (
        f"Visual defect '{defect}' detected in {area}.",
        f"Fix {defect.replace('_', ' ')} while keeping all untouched pixels identical to the base portrait.",
    )


def _source_key_for_issue(
    area: str,
    *,
    pipeline: str,
    viseme: str = "",
    expr_id: str = "",
    has_mux_expr: bool = True,
) -> str:
    """Map an audited area/viseme/expression back to the exact editable source layer key."""
    if area == "partmap":
        return "partmap"
    if area == "cutout":
        return "bald"
    if area in ("brows", "gaze"):
        return "partmap"
    is_mux = pipeline in ("compact", "fast_sheet")
    if area == "blink":
        return "mux_lids_open" if is_mux else "lids"
    if area == "mouth":
        if is_mux:
            if viseme in ("open", "half"):
                return "mux_lids_open"
            if viseme == "wide":
                return "mux_smile_wide" if has_mux_expr else "mouth_wide"
            if viseme == "round":
                return "mux_surprised_round" if has_mux_expr else "mouth_round"
            return "mux_lids_open"
        return f"mouth_{viseme}" if viseme in ("half", "open", "round", "wide") else "mouth_open"
    if area == "expression":
        if is_mux and has_mux_expr:
            if expr_id == "smile":
                return "mux_smile_wide"
            if expr_id == "surprised":
                return "mux_surprised_round"
        return f"expr_{expr_id}" if expr_id else "partmap"
    return "partmap"


# ---------------------------------------------------------------------------
# Pure-PIL Diagnostic Renderers (mirroring avatar.js compositing)
# ---------------------------------------------------------------------------

def _make_checker(size: tuple[int, int], cell: int = 12) -> Image.Image:
    w, h = size
    yy = (np.arange(h)[:, None] // cell) & 1
    xx = (np.arange(w)[None, :] // cell) & 1
    dark = (xx ^ yy) == 0
    rgb = np.empty((h, w, 3), dtype=np.uint8)
    rgb[dark] = (24, 30, 34)
    rgb[~dark] = (46, 54, 60)
    return Image.fromarray(rgb, mode="RGB")


def _labeled_panel(
    im: Image.Image,
    title: str,
    *,
    panel_size: tuple[int, int] = (256, 256),
    checker: bool = False,
) -> Image.Image:
    pw, ph = panel_size
    bar_h = 22
    inner_h = max(32, ph - bar_h)
    canvas = Image.new("RGB", (pw, ph), (18, 22, 26))
    body = _make_checker((pw, inner_h)) if checker else Image.new("RGB", (pw, inner_h), (26, 30, 36))

    rgba = im.convert("RGBA")
    scale = min(pw / max(1, rgba.width), inner_h / max(1, rgba.height))
    nw = max(1, int(round(rgba.width * scale)))
    nh = max(1, int(round(rgba.height * scale)))
    resized = rgba.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = (pw - nw) // 2
    oy = (inner_h - nh) // 2
    body_rgba = body.convert("RGBA")
    body_rgba.alpha_composite(resized, (ox, oy))
    canvas.paste(body_rgba.convert("RGB"), (0, bar_h))

    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, pw - 1, bar_h - 1], fill=(12, 16, 20))
    draw.text((6, 5), str(title)[:34], fill=(240, 246, 250))
    draw.rectangle([0, 0, pw - 1, ph - 1], outline=(72, 84, 96), width=1)
    return canvas


def _pack_grid(panels: Sequence[Image.Image], *, cols: int, gap: int = 6) -> Image.Image:
    if not panels:
        return Image.new("RGB", (64, 64), (18, 22, 26))
    pw, ph = panels[0].size
    cols = max(1, min(cols, len(panels)))
    rows = (len(panels) + cols - 1) // cols
    out = Image.new("RGB", (cols * pw + (cols - 1) * gap, rows * ph + (rows - 1) * gap), (10, 12, 16))
    for idx, p in enumerate(panels):
        r, c = divmod(idx, cols)
        out.paste(p, (c * (pw + gap), r * (ph + gap)))
    return out


def _crop_pad(im: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    cw, ch = im.size
    x0, y0, x1, y1 = box
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(cw, max(x0 + 8, int(x1))), min(ch, max(y0 + 8, int(y1)))
    return im.crop((x0, y0, x1, y1))


def render_partmap_overlay_strip(base_im: Image.Image, part_im: Image.Image) -> Image.Image:
    """Render 3-panel `[BASE | PARTMAP | 50% OVERLAY]` strip for Decision 2 alignment & palette check."""
    b_rgb = base_im.convert("RGB")
    p_rgb = part_im.convert("RGB").resize(b_rgb.size, Image.Resampling.NEAREST)
    overlay = Image.blend(b_rgb, p_rgb, alpha=0.50)
    aspect = b_rgb.width / max(1, b_rgb.height)
    ph = 360
    pw = max(180, min(360, int(round(ph * aspect))))
    return _pack_grid(
        [
            _labeled_panel(b_rgb, "BASE PORTRAIT", panel_size=(pw, ph)),
            _labeled_panel(p_rgb, "PARTMAP", panel_size=(pw, ph)),
            _labeled_panel(overlay, "50% OVERLAY", panel_size=(pw, ph)),
        ],
        cols=3,
    )


def _unpack_puppet_textures(puppet_bytes: bytes) -> tuple[dict[str, Any], dict[str, Image.Image]]:
    with zipfile.ZipFile(io.BytesIO(puppet_bytes), "r") as zf:
        model = json.loads(zf.read("model.json").decode("utf-8"))
        textures: dict[str, Image.Image] = {}
        for name in zf.namelist():
            if name.startswith("textures/") and name.lower().endswith((".png", ".webp")):
                with Image.open(io.BytesIO(zf.read(name))) as im:
                    textures[name] = im.convert("RGBA")
    return model, textures


def _composite_layers(
    canvas_size: tuple[int, int],
    layer_ops: Sequence[tuple[Image.Image, int, int]],
) -> Image.Image:
    canvas = Image.new("RGBA", canvas_size, (0, 0, 0, 0))
    for im, x, y in layer_ops:
        canvas.alpha_composite(im, (int(x), int(y)))
    return canvas


def render_sliced_diagnostic_grids(
    puppet_bytes: bytes,
) -> tuple[Image.Image, Image.Image, dict[str, Any]]:
    """Render zoomed diagnostic pose simulations directly from a packed v1 `.bcpuppet` archive.

    Returns ``(upper_grid, lower_and_expr_grid, meta)`` mirroring the Canvas2D renderer in ``avatar.js``.
    """
    model, textures = _unpack_puppet_textures(puppet_bytes)
    cw, ch = int(model["canvas"][0]), int(model["canvas"][1])
    layers = model.get("layers") or []
    by_id = {str(l.get("id") or ""): l for l in layers if isinstance(l, dict)}
    by_role = {str(l.get("role") or ""): l for l in layers if isinstance(l, dict) and l.get("role")}
    anchors = model.get("anchors") or {}
    head = anchors.get("head") or {"cx": cw * 0.5, "cy": ch * 0.30, "rx": cw * 0.22, "ry": ch * 0.18}
    hcx, hcy = float(head["cx"]), float(head["cy"])
    hrx, hry = max(32.0, float(head["rx"])), max(36.0, float(head["ry"]))

    def _limg(layer: Mapping[str, Any] | None, key: str = "texture") -> Image.Image | None:
        if not layer:
            return None
        tex = layer.get(key)
        return textures.get(str(tex)) if tex else None

    def _put(ops: list[tuple[Image.Image, int, int]], layer: Mapping[str, Any] | None, *, key: str = "texture", dx: int = 0, dy: int = 0) -> None:
        im = _limg(layer, key=key)
        if im is not None and layer is not None:
            ops.append((im, int(layer["x"]) + dx, int(layer["y"]) + dy))

    # 1. Full cutout silhouette (back_hair + body + face + brows + side_hair + front_hair)
    cutout_ops: list[tuple[Image.Image, int, int]] = []
    for lid in ("back_hair", "body", "face", "brows", "side_hair", "front_hair"):
        _put(cutout_ops, by_id.get(lid))
    full_cutout = _composite_layers((cw, ch), cutout_ops)

    # Anatomical crop boxes
    upper_face_box = (
        int(hcx - hrx * 1.15),
        int(hcy - hry * 1.10),
        int(hcx + hrx * 1.15),
        int(hcy + hry * 0.45),
    )
    eye_box = (
        int(hcx - hrx * 1.05),
        int(hcy - hry * 0.72),
        int(hcx + hrx * 1.05),
        int(hcy + hry * 0.52),
    )
    mouth_layer = by_role.get("mouth") or by_id.get("mouth")
    if mouth_layer:
        mx, my, mw, mh = int(mouth_layer["x"]), int(mouth_layer["y"]), int(mouth_layer["w"]), int(mouth_layer["h"])
        mcx, mcy = mx + mw * 0.5, my + mh * 0.5
        half_w = max(mw * 1.15, hrx * 0.72)
        half_h = max(mh * 1.35, hry * 0.52)
        lower_face_box = (int(mcx - half_w), int(mcy - half_h * 0.85), int(mcx + half_w), int(mcy + half_h * 1.15))
    else:
        lower_face_box = (
            int(hcx - hrx * 0.80),
            int(hcy + hry * 0.08),
            int(hcx + hrx * 0.80),
            int(hcy + hry * 1.12),
        )
    full_face_box = (
        int(hcx - hrx * 1.25),
        int(hcy - hry * 1.05),
        int(hcx + hrx * 1.25),
        int(hcy + hry * 1.12),
    )

    # 2. Bare face without brows (catches floating brow stumps & forehead patches)
    face_only_ops: list[tuple[Image.Image, int, int]] = []
    _put(face_only_ops, by_id.get("face"))
    face_only_im = _crop_pad(_composite_layers((cw, ch), face_only_ops), upper_face_box)

    # 3. Lifted brows (catches hair chunks stuck to brows & half-cut brows)
    brows_layer = by_id.get("brows")
    lift_px = max(6, int(round(hry * 0.13)))
    brow_ops: list[tuple[Image.Image, int, int]] = []
    _put(brow_ops, by_id.get("face"))
    _put(brow_ops, brows_layer, dy=-lift_px)
    _put(brow_ops, by_id.get("front_hair"))
    brows_lifted_im = _crop_pad(_composite_layers((cw, ch), brow_ops), upper_face_box)

    # 4. Simulated blink (catches open-eye ghosting, upward '^ ^' arcs, nose/brow bleed)
    blink_ops: list[tuple[Image.Image, int, int]] = []
    _put(blink_ops, by_id.get("face"))
    _put(blink_ops, brows_layer)
    _put(blink_ops, by_role.get("lid_L") or by_id.get("eye_L_closed"))
    _put(blink_ops, by_role.get("lid_R") or by_id.get("eye_R_closed"))
    _put(blink_ops, by_id.get("front_hair"))
    sim_blink_im = _crop_pad(_composite_layers((cw, ch), blink_ops), eye_box)

    # 5. Simulated gaze shift (catches iris ghost rings on sclera)
    gaze_canvas = _composite_layers((cw, ch), [
        op for op in (
            (_limg(by_id.get("face")), int(by_id["face"]["x"]), int(by_id["face"]["y"])) if "face" in by_id and _limg(by_id["face"]) else None,
            (_limg(brows_layer), int(brows_layer["x"]), int(brows_layer["y"])) if brows_layer and _limg(brows_layer) else None,
        ) if op is not None
    ])
    has_irises = False
    for side in ("L", "R"):
        eye_l = by_role.get(f"eye_{side}") or by_id.get(f"eye_{side}")
        iris_l = by_role.get(f"iris_{side}") or by_id.get(f"iris_{side}")
        if eye_l and _limg(eye_l):
            eye_im = _limg(eye_l)
            assert eye_im is not None
            gaze_canvas.alpha_composite(eye_im, (int(eye_l["x"]), int(eye_l["y"])))
            if iris_l and _limg(iris_l):
                has_irises = True
                iris_im = _limg(iris_l)
                assert iris_im is not None
                travel = iris_l.get("range") or [4.0, 2.0]
                shift_x = max(2, int(round(float(travel[0]) * 0.95)))
                mask_im = _limg(eye_l, key="mask")
                if mask_im is not None:
                    # Clip shifted iris strictly to sclera mask just like avatar.js _drawMaskedEye
                    eye_box_im = Image.new("RGBA", eye_im.size, (0, 0, 0, 0))
                    ix = int(iris_l["x"]) + shift_x - int(eye_l["x"])
                    iy = int(iris_l["y"]) - int(eye_l["y"])
                    eye_box_im.alpha_composite(iris_im, (ix, iy))
                    m_arr = np.asarray(mask_im.resize(eye_im.size, Image.Resampling.BILINEAR), dtype=np.uint8)[..., 3].astype(np.float32) / 255.0
                    e_arr = np.asarray(eye_box_im, dtype=np.uint8).copy()
                    e_arr[..., 3] = np.clip(np.rint(e_arr[..., 3].astype(np.float32) * m_arr), 0, 255).astype(np.uint8)
                    gaze_canvas.alpha_composite(Image.fromarray(e_arr, mode="RGBA"), (int(eye_l["x"]), int(eye_l["y"])))
                else:
                    gaze_canvas.alpha_composite(iris_im, (int(iris_l["x"]) + shift_x, int(iris_l["y"])))
    if "front_hair" in by_id and _limg(by_id["front_hair"]):
        fh_im = _limg(by_id["front_hair"])
        assert fh_im is not None
        gaze_canvas.alpha_composite(fh_im, (int(by_id["front_hair"]["x"]), int(by_id["front_hair"]["y"])))
    sim_gaze_im = _crop_pad(gaze_canvas, eye_box)

    upper_panels = [
        _labeled_panel(full_cutout, "1. CUTOUT (DARK CHECKER)", panel_size=(256, 300), checker=True),
        _labeled_panel(face_only_im, "2. FACE WITHOUT BROWS", panel_size=(256, 300)),
        _labeled_panel(brows_lifted_im, "3. BROWS LIFTED UP", panel_size=(256, 300)),
        _labeled_panel(sim_blink_im, "4. SIMULATED BLINK", panel_size=(256, 300)),
        _labeled_panel(sim_gaze_im, "5. SIMULATED GAZE SHIFT", panel_size=(256, 300)),
    ]
    upper_grid = _pack_grid(upper_panels, cols=5)

    # Grid B: Mouth visemes + Raster Expressions (Rest & Talk)
    lower_panels: list[Image.Image] = []
    present_visemes: list[str] = []
    open_mouth_tex: tuple[Image.Image, int, int] | None = None
    if mouth_layer:
        frames = mouth_layer.get("frames") or [mouth_layer.get("texture")]
        visemes = mouth_layer.get("visemes") or []
        for idx, ftex in enumerate(frames):
            vname = str(visemes[idx]) if idx < len(visemes) else f"v{idx}"
            mim = textures.get(str(ftex))
            if mim is None:
                continue
            present_visemes.append(vname)
            if vname == "open" or (open_mouth_tex is None and vname != "closed"):
                open_mouth_tex = (mim, int(mouth_layer["x"]), int(mouth_layer["y"]))
            m_ops: list[tuple[Image.Image, int, int]] = []
            _put(m_ops, by_id.get("face"))
            m_ops.append((mim, int(mouth_layer["x"]), int(mouth_layer["y"])))
            _put(m_ops, by_id.get("front_hair"))
            crop_m = _crop_pad(_composite_layers((cw, ch), m_ops), lower_face_box)
            lower_panels.append(_labeled_panel(crop_m, f"MOUTH: {vname.upper()}", panel_size=(220, 220)))

    present_exprs: list[str] = []
    for layer in layers:
        if not isinstance(layer, dict) or layer.get("role") != "expr":
            continue
        eid = str(layer.get("expression") or "").strip().lower()
        if not eid:
            continue
        eim = _limg(layer, key="texture")
        if eim is None:
            continue
        present_exprs.append(eid)
        covers_brows = bool(layer.get("covers_brows"))
        # Rest pose
        rest_ops: list[tuple[Image.Image, int, int]] = []
        _put(rest_ops, by_id.get("face"))
        if not covers_brows:
            _put(rest_ops, brows_layer)
        rest_ops.append((eim, int(layer["x"]), int(layer["y"])))
        _put(rest_ops, by_id.get("front_hair"))
        lower_panels.append(
            _labeled_panel(_crop_pad(_composite_layers((cw, ch), rest_ops), full_face_box), f"EXPR {eid.upper()} REST", panel_size=(220, 220))
        )
        # Talk pose (expr_talk + open mouth)
        talk_im = _limg(layer, key="talk") or eim
        talk_ops: list[tuple[Image.Image, int, int]] = []
        _put(talk_ops, by_id.get("face"))
        if not covers_brows:
            _put(talk_ops, brows_layer)
        talk_ops.append((talk_im, int(layer["x"]), int(layer["y"])))
        if open_mouth_tex is not None:
            talk_ops.append(open_mouth_tex)
        _put(talk_ops, by_id.get("front_hair"))
        lower_panels.append(
            _labeled_panel(_crop_pad(_composite_layers((cw, ch), talk_ops), full_face_box), f"EXPR {eid.upper()} TALK", panel_size=(220, 220))
        )

    cols_b = max(1, min(5, len(lower_panels)))
    lower_grid = _pack_grid(lower_panels, cols=cols_b) if lower_panels else Image.new("RGB", (220, 220), (18, 22, 26))

    meta = {
        "has_brows": brows_layer is not None and _limg(brows_layer) is not None,
        "has_irises": has_irises,
        "visemes": present_visemes,
        "expressions": present_exprs,
        "has_mux_expr": bool(present_exprs),
    }
    return upper_grid, lower_grid, meta


# ---------------------------------------------------------------------------
# Classic & Compact Decision 2 Audits
# ---------------------------------------------------------------------------

def audit_partmap(
    base_path: str | Path,
    partmap_path: str | Path,
    *,
    api_key: str = "",
) -> dict[str, Any] | None:
    """Audit partmap pixel alignment and flat palette accuracy via a 3-panel overlay strip."""
    key = decisions.key_or_none(api_key)
    bp, pp = Path(base_path), Path(partmap_path)
    if key is None or not bp.is_file() or not pp.is_file():
        return None
    try:
        with Image.open(bp) as bim, Image.open(pp) as pim:
            strip = render_partmap_overlay_strip(bim, pim)
        with ExitStack() as stack:
            tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="vh-dec-pm-")))
            strip_path = tmp_dir / "partmap_overlay.png"
            strip.save(strip_path, format="PNG")
            raw_items = [
                decisions.text(
                    "Inspect the 3-panel avatar segmentation check: BASE PORTRAIT, PARTMAP, and 50% OVERLAY.\n"
                    "Expected flat colors: bangs=red, side hair=magenta, back hair=blue, face=yellow, ears=pink, "
                    "neck=orange, brows=purple, sclera=white, iris=cyan, lashes=black, mouth=dark red, clothes=grey, bg=green.\n"
                    "Bangs/hair partially covering an eyebrow, or a monocle/glasses/eyepatch over one eye, is normal character styling—do NOT choose missing_eyes_or_brows for covered features when visible eyes/brows are segmented."
                ),
                decisions.media_spec(strip_path, resolution="high"),
            ]
            questions = {
                "quality": decisions.score(
                    "Overall, how accurate, flat-colored, and pixel-aligned to the BASE PORTRAIT is the PARTMAP in the 50% OVERLAY?",
                    PARTMAP_LEVELS,
                ),
                "defect": decisions.choice(
                    "What is the primary defect (if any) in the PARTMAP compared to BASE PORTRAIT?",
                    {
                        "clean": "Clean flat palette colors aligned tightly to face, eyes, brows, mouth, and hair.",
                        "shifted_or_scaled": "Colors and parts are mostly right, but the map is visibly shifted, zoomed, or misaligned in the 50% OVERLAY.",
                        "shaded_or_legend": "Contains shading, gradients, text legend, panel borders, or original portrait bleed.",
                        "missing_eyes_or_brows": "Missing or fused white sclera / cyan irises or missing purple eyebrows.",
                        "missing_mouth": "Dark-red mouth label is missing or placed far outside the lips.",
                        "hair_misclassified": "Front/side/back hair colors are heavily scrambled or missing.",
                        "major_corruption": "Severely corrupted, blank, or unrecognizable segmentation.",
                    },
                ),
            }
            blocks = decisions.prepare_input_blocks(raw_items, key=key, stack=stack, default_resolution="high")
            answers = decisions.decide(questions, blocks, key=key, timeout=45)

        score_val = decisions.score_pct(answers.get("quality"))
        if score_val is None:
            return None
        defect, defect_prob, _margin, conf = decisions.choice_result(answers.get("defect"))
        defect = defect or "clean"
        if defect != "clean" and defect_prob < DEFECT_PROB_THRESHOLD and score_val >= PASS_SCORE:
            defect = "clean"
        align_recommended = defect == "shifted_or_scaled" and defect_prob >= DEFECT_PROB_THRESHOLD
        source_failed = defect not in ("clean", "shifted_or_scaled") and (
            defect == "major_corruption"
            or (
                score_val < 76
                and (score_val < AREA_FLAG_SCORE or defect_prob >= SOURCE_DEFECT_PROB_THRESHOLD)
            )
        )
        reason, note = _defect_info("partmap", defect) if defect != "clean" else ("Partmap looks clean.", "")
        return {
            "model": decisions.MODEL,
            "score": score_val,
            "pass": score_val >= PASS_SCORE and not source_failed and not align_recommended,
            "defect": defect,
            "defect_prob": round(defect_prob, 3),
            "confidence": round(conf, 3),
            "align_recommended": align_recommended,
            "source_failed": source_failed,
            "reason": reason,
            "suggested_note": note,
        }
    except Exception:
        return None


def audit_sliced_puppet(
    puppet_bytes: bytes,
    *,
    pipeline: str = "classic",
    partmap_audit: Mapping[str, Any] | None = None,
    api_key: str = "",
) -> dict[str, Any] | None:
    """Evaluate a packed v1 `.bcpuppet` via simulated pose grids in ONE batched Decision 2 call."""
    key = decisions.key_or_none(api_key)
    if key is None:
        return None
    try:
        upper_grid, lower_grid, meta = render_sliced_diagnostic_grids(puppet_bytes)
        visemes = [v for v in meta["visemes"] if v != "closed"]
        exprs = list(meta["expressions"])
        has_brows = bool(meta["has_brows"])
        has_irises = bool(meta["has_irises"])
        has_mux_expr = bool(meta["has_mux_expr"])

        with ExitStack() as stack:
            tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="vh-dec-slice-")))
            upper_path = tmp_dir / "grid_upper.png"
            lower_path = tmp_dir / "grid_lower.png"
            upper_grid.save(upper_path, format="PNG")
            lower_grid.save(lower_path, format="PNG")

            raw_items: list[Any] = [
                decisions.text(
                    "Audit a sliced 2D virtual host puppet across two diagnostic grids.\n"
                    "Image 1 (Upper Face & Cutout): 1. CUTOUT (DARK CHECKER), 2. FACE WITHOUT BROWS, "
                    "3. BROWS LIFTED UP, 4. SIMULATED BLINK, 5. SIMULATED GAZE SHIFT.\n"
                    "Image 2 (Mouths & Expressions): MOUTH frames (CLOSED/HALF/OPEN/ROUND/WIDE) and "
                    "EXPR <NAME> REST vs TALK composites.\n"
                    "If the character wears a monocle, glasses, eyepatch, or heavy bangs covering one brow/eye, treat that accessory or hair occlusion as intentional character design rather than a broken mask or missing brow."
                ),
                decisions.text("Image 1 — Upper Face & Cutout:"),
                decisions.media_spec(upper_path, resolution="high"),
                decisions.text("Image 2 — Mouth Visemes & Expressions:"),
                decisions.media_spec(lower_path, resolution="high"),
            ]

            questions: dict[str, dict[str, Any]] = {
                "cutout_score": decisions.score(
                    "In Image 1 panel '1. CUTOUT (DARK CHECKER)', how clean are the silhouette alpha edges, green-screen removal, and shoulders?",
                    CUTOUT_LEVELS,
                ),
                "cutout_defect": decisions.choice(
                    "In Image 1 panel '1. CUTOUT (DARK CHECKER)', what is the main cutout/shoulder defect (if any)?",
                    {
                        "clean": "Clean silhouette edges, zero green halo, solid clothing, and clean shoulders.",
                        "green_halo": "Visible bright green fringe or trapped green pockets along hair/silhouette edges.",
                        "green_clothes_punched": "Parts of green clothing or interior character pixels were keyed transparent.",
                        "bald_shoulder_artifact": "Hanging hair was not cleanly removed or shoulders/collar behind hair look corrupted.",
                    },
                ),
                "blink_score": decisions.score(
                    "In Image 1 panel '4. SIMULATED BLINK', how clean, symmetrical, and natural are the closed blinking eyelids?",
                    BLINK_LEVELS,
                ),
                "blink_defect": decisions.choice(
                    "In Image 1 panel '4. SIMULATED BLINK', what is the main blink defect (if any)?",
                    {
                        "clean": "Both eyes cleanly closed downward in a natural relaxed blink without seams or ghosting.",
                        "open_eye_ghosting": "Parts of the open iris, sclera, or lashes visibly peek underneath the closed lid cut.",
                        "blink_swallows_brow_or_nose": "The closed-eyelid patch clips or smears into the eyebrows or nose/muzzle.",
                        "eyes_still_open": "One or both eyes are still open instead of closed.",
                        "upward_smile_arcs": "Closed eyelids curve upward like happy '^ ^' arcs instead of downward relaxed lids.",
                        "distorted_lids": "Closed eyelids look distorted, double-lined, or mismatched to the art style.",
                    },
                ),
                "mouth_score": decisions.score(
                    "In Image 2 MOUTH panels (compared to MOUTH: CLOSED), how clean, natural, and artifact-free are the speaking mouth visemes?",
                    MOUTH_LEVELS,
                ),
                "mouth_slice_defect": decisions.choice(
                    "Across the MOUTH panels in Image 2, what is the main slicing/compositing artifact (if any)?",
                    {
                        "clean": "All mouth frames blend seamlessly onto the face with clean lip edges.",
                        "leftover_closed_wings": "Untouched horizontal closed-mouth line tips stick out beside a narrower open/round mouth ('-o-').",
                        "lower_lip_erased": "The natural lower lip looks accidentally erased to flat skin color.",
                        "skin_color_seam": "A visible oval brightness or skin-tone patch edge surrounds the mouth.",
                        "mouth_clipped": "The speaking mouth is cut off at the crop edge or spills onto the chin/neck.",
                        "half_mouth_chin_pull": "MOUTH: HALF looks smeared or pulls the chin contour upward.",
                    },
                ),
            }

            if has_brows:
                questions["brows_score"] = decisions.score(
                    "Compare Image 1 panels '2. FACE WITHOUT BROWS' and '3. BROWS LIFTED UP': how cleanly were the eyebrows separated?",
                    BROWS_LEVELS,
                )
                questions["brows_defect"] = decisions.choice(
                    "Compare Image 1 panels '2. FACE WITHOUT BROWS' and '3. BROWS LIFTED UP': what is the main eyebrow slicing defect (if any)?",
                    {
                        "clean": "Clean bare forehead skin in panel 2 and crisp intact eyebrows in panel 3.",
                        "brow_stumps_on_face": "Leftover brow tips or dark brow stumps remain visible on the forehead in panel 2.",
                        "hair_stuck_to_brows": "Chunks of bangs or hair strands moved upward with the lifted eyebrows in panel 3.",
                        "half_cut_brows": "One or both eyebrows are visibly severed or missing in panel 3.",
                    },
                )

            if has_irises:
                questions["gaze_score"] = decisions.score(
                    "In Image 1 panel '5. SIMULATED GAZE SHIFT', how clean are the shifted irises and underlying white sclera?",
                    GAZE_LEVELS,
                )
                questions["gaze_defect"] = decisions.choice(
                    "In Image 1 panel '5. SIMULATED GAZE SHIFT', what is the main gaze defect (if any)?",
                    {
                        "clean": "Shifted irises stay neatly clipped inside clean white sclera.",
                        "iris_ghost_ring": "A colored iris outline or dark ring remains painted on the sclera behind the shifted iris.",
                        "eye_mask_broken": "The eye mask is torn, missing, or clips off a large chunk of the iris.",
                    },
                )

            for vname in visemes:
                questions[f"viseme_{vname}"] = decisions.choice(
                    f"Inspect panel 'MOUTH: {vname.upper()}' in Image 2 compared to 'MOUTH: CLOSED': is the generated mouth art usable?",
                    {
                        "clean": f"Clean, proportional, clearly readable '{vname}' speaking mouth.",
                        "unchanged_closed": f"Panel 'MOUTH: {vname.upper()}' stayed closed or nearly identical to CLOSED.",
                        "wrong_vowel_shape": f"Mouth shape contradicts '{vname}' (e.g. wide grin for round or tiny dot for open).",
                        "oversized_or_distorted": "Mouth is grotesquely oversized, crooked, or distorts teeth/jaw.",
                    },
                )

            expr_rest_note = (
                " (Note: EXPR REST is an upper-face-only overlay—eyes, brows, and cheeks; the mouth stays neutral at rest because speaking visemes animate separately, so a subtle/relaxed brow or eye smile is clean.)"
                if has_mux_expr
                else ""
            )
            for eid in exprs:
                questions[f"expr_{eid}_score"] = decisions.score(
                    f"Inspect panels 'EXPR {eid.upper()} REST' and 'EXPR {eid.upper()} TALK' in Image 2: how clean and natural is the '{eid}' expression?{expr_rest_note}",
                    EXPR_LEVELS,
                )
                questions[f"expr_{eid}_defect"] = decisions.choice(
                    f"Inspect panels 'EXPR {eid.upper()} REST' and 'EXPR {eid.upper()} TALK' in Image 2: what is the main defect (if any)?{expr_rest_note}",
                    {
                        "clean": "Clean expressive emotion at rest and seamless speaking mouth in TALK.",
                        "double_brows": "Two stacked sets of eyebrows (resting brows peeking beneath expression brows).",
                        "double_mouth_while_talking": "Expression mouth corners collide with or double up beside the speaking mouth in TALK.",
                        "outer_cheek_or_ear_seam": "Visible seam or ghost contour along the outer cheek, jaw, or ears.",
                        "no_expression_change": "Almost no visible emotional change from the neutral face.",
                        "distorted_face": "Expression distorts eyes, brows, or character identity.",
                    },
                )

            blocks = decisions.prepare_input_blocks(raw_items, key=key, stack=stack, default_resolution="high")
            answers = decisions.decide(questions, blocks, key=key, timeout=60)

        scores: dict[str, int] = {}
        defects: dict[str, str] = {}
        slicer_patch: dict[str, Any] = {}
        source_issues: list[dict[str, Any]] = []
        slice_issues: list[dict[str, Any]] = []

        def _read_choice(qkey: str, area_score: int | None) -> tuple[str, float]:
            picked, prob, _margin, _conf = decisions.choice_result(answers.get(qkey))
            if not picked or picked == "clean":
                return "clean", prob
            if prob < DEFECT_PROB_THRESHOLD and (area_score is None or area_score >= PASS_SCORE):
                return "clean", prob
            return picked, prob

        # Cutout
        cut_s = decisions.score_pct(answers.get("cutout_score"))
        if cut_s is not None:
            scores["cutout"] = cut_s
        cut_d, cut_p = _read_choice("cutout_defect", cut_s)
        defects["cutout"] = cut_d
        if cut_d == "green_halo":
            slicer_patch["chroma_mode"] = "aggressive_despill"
            slice_issues.append(_issue_entry("cutout", cut_d, "partmap", ["face", "body"], cut_s, cut_p))
        elif cut_d == "green_clothes_punched":
            slicer_patch["chroma_mode"] = "tight_green"
            slice_issues.append(_issue_entry("cutout", cut_d, "partmap", ["body"], cut_s, cut_p))
        elif cut_d == "bald_shoulder_artifact" and (cut_p >= SOURCE_DEFECT_PROB_THRESHOLD or (cut_s is not None and cut_s < AREA_FLAG_SCORE)):
            source_issues.append(_issue_entry("cutout", cut_d, "bald", ["body"], cut_s, cut_p))

        # Brows
        if has_brows:
            br_s = decisions.score_pct(answers.get("brows_score"))
            if br_s is not None:
                scores["brows"] = br_s
            br_d, br_p = _read_choice("brows_defect", br_s)
            defects["brows"] = br_d
            if br_d == "brow_stumps_on_face":
                slicer_patch["brow_mode"] = "expand_snap"
                slice_issues.append(_issue_entry("brows", br_d, "partmap", ["brows", "face"], br_s, br_p))
            elif br_d == "hair_stuck_to_brows":
                slicer_patch["brow_mode"] = "tight_hair_guard"
                slice_issues.append(_issue_entry("brows", br_d, "partmap", ["brows", "face"], br_s, br_p))
            elif br_d == "half_cut_brows":
                slicer_patch["brow_mode"] = "expand_snap"
                if br_p >= SOURCE_DEFECT_PROB_THRESHOLD or (br_s is not None and br_s < AREA_FLAG_SCORE):
                    source_issues.append(_issue_entry("brows", br_d, "partmap", ["brows"], br_s, br_p))

        # Blink
        bl_s = decisions.score_pct(answers.get("blink_score"))
        if bl_s is not None:
            scores["blink"] = bl_s
        bl_d, bl_p = _read_choice("blink_defect", bl_s)
        defects["blink"] = bl_d
        blink_src = _source_key_for_issue("blink", pipeline=pipeline, has_mux_expr=has_mux_expr)
        if bl_d == "open_eye_ghosting":
            slicer_patch["lid_pad_scale"] = 1.32
            slicer_patch["lid_feather"] = 0.14
            slice_issues.append(_issue_entry("blink", bl_d, blink_src, ["eye_L_closed", "eye_R_closed"], bl_s, bl_p))
        elif bl_d == "blink_swallows_brow_or_nose":
            slicer_patch["lid_pad_scale"] = 0.74
            slicer_patch["clip_lids_below_brows"] = True
            slice_issues.append(_issue_entry("blink", bl_d, blink_src, ["eye_L_closed", "eye_R_closed"], bl_s, bl_p))
        elif bl_d in ("eyes_still_open", "upward_smile_arcs", "distorted_lids"):
            if bl_p >= SOURCE_DEFECT_PROB_THRESHOLD or (bl_s is not None and bl_s < AREA_FLAG_SCORE):
                source_issues.append(_issue_entry("blink", bl_d, blink_src, ["eye_L_closed", "eye_R_closed"], bl_s, bl_p))

        # Gaze
        if has_irises:
            gz_s = decisions.score_pct(answers.get("gaze_score"))
            if gz_s is not None:
                scores["gaze"] = gz_s
            gz_d, gz_p = _read_choice("gaze_defect", gz_s)
            defects["gaze"] = gz_d
            if gz_d == "iris_ghost_ring":
                slicer_patch["iris_erase_dilate"] = 3
                slice_issues.append(_issue_entry("gaze", gz_d, "partmap", ["eye_L", "eye_R", "iris_L", "iris_R"], gz_s, gz_p))
            elif gz_d == "eye_mask_broken":
                slicer_patch["align_partmap"] = True
                slicer_patch["eye_mask_pad"] = 2
                if gz_p >= SOURCE_DEFECT_PROB_THRESHOLD or (gz_s is not None and gz_s < AREA_FLAG_SCORE):
                    source_issues.append(_issue_entry("gaze", gz_d, "partmap", ["eye_L", "eye_R"], gz_s, gz_p))

        # Mouth slice + per-viseme source checks
        mo_s = decisions.score_pct(answers.get("mouth_score"))
        if mo_s is not None:
            scores["mouth"] = mo_s
        mo_d, mo_p = _read_choice("mouth_slice_defect", mo_s)
        defects["mouth_slice"] = mo_d
        if mo_d == "leftover_closed_wings":
            slicer_patch["mouth_wing_cleanup"] = "aggressive"
            slice_issues.append(_issue_entry("mouth", mo_d, _source_key_for_issue("mouth", pipeline=pipeline, viseme="round", has_mux_expr=has_mux_expr), ["mouth_round", "mouth_half"], mo_s, mo_p))
        elif mo_d == "lower_lip_erased":
            slicer_patch["mouth_wing_cleanup"] = "off"
            slice_issues.append(_issue_entry("mouth", mo_d, _source_key_for_issue("mouth", pipeline=pipeline, viseme="wide", has_mux_expr=has_mux_expr), ["mouth_wide", "mouth_open"], mo_s, mo_p))
        elif mo_d == "skin_color_seam":
            slicer_patch["mouth_color_match"] = True
            slice_issues.append(_issue_entry("mouth", mo_d, _source_key_for_issue("mouth", pipeline=pipeline, viseme="open", has_mux_expr=has_mux_expr), [f"mouth_{v}" for v in visemes], mo_s, mo_p))
        elif mo_d == "mouth_clipped":
            slicer_patch["mouth_box_pad"] = 18
            slice_issues.append(_issue_entry("mouth", mo_d, _source_key_for_issue("mouth", pipeline=pipeline, viseme="open", has_mux_expr=has_mux_expr), [f"mouth_{v}" for v in visemes], mo_s, mo_p))
        elif mo_d == "half_mouth_chin_pull":
            slicer_patch["half_mouth_scale_y"] = 0.68
            slice_issues.append(_issue_entry("mouth", mo_d, _source_key_for_issue("mouth", pipeline=pipeline, viseme="half", has_mux_expr=has_mux_expr), ["mouth_half"], mo_s, mo_p))

        for vname in visemes:
            vd, vp = _read_choice(f"viseme_{vname}", mo_s)
            defects[f"mouth_{vname}"] = vd
            if vd in ("unchanged_closed", "wrong_vowel_shape", "oversized_or_distorted"):
                if vp >= SOURCE_DEFECT_PROB_THRESHOLD or (mo_s is not None and mo_s < AREA_FLAG_SCORE):
                    vsrc = _source_key_for_issue("mouth", pipeline=pipeline, viseme=vname, has_mux_expr=has_mux_expr)
                    source_issues.append(_issue_entry("mouth", vd, vsrc, [f"mouth_{vname}"], mo_s, vp, detail_tag=vname))

        # Expressions
        expr_scores: list[int] = []
        forced_brows: list[str] = []
        for eid in exprs:
            es = decisions.score_pct(answers.get(f"expr_{eid}_score"))
            if es is not None:
                expr_scores.append(es)
            ed, ep = _read_choice(f"expr_{eid}_defect", es)
            defects[f"expr_{eid}"] = ed
            esrc = _source_key_for_issue("expression", pipeline=pipeline, expr_id=eid, has_mux_expr=has_mux_expr)
            if ed == "double_brows":
                forced_brows.append(eid)
                slice_issues.append(_issue_entry("expression", ed, esrc, [f"expr_{eid}"], es, ep, detail_tag=eid))
            elif ed == "double_mouth_while_talking":
                slicer_patch["expr_mouth_blank_dilate"] = 27
                slice_issues.append(_issue_entry("expression", ed, esrc, [f"expr_{eid}_talk"], es, ep, detail_tag=eid))
            elif ed == "outer_cheek_or_ear_seam":
                slicer_patch["expr_erode_iters"] = 9
                slicer_patch["expr_diff_thresh"] = 20.0
                slice_issues.append(_issue_entry("expression", ed, esrc, [f"expr_{eid}"], es, ep, detail_tag=eid))
            elif ed == "distorted_face":
                if ep >= SOURCE_DEFECT_PROB_THRESHOLD or (es is not None and es < AREA_FLAG_SCORE):
                    source_issues.append(_issue_entry("expression", ed, esrc, [f"expr_{eid}"], es, ep, detail_tag=eid))
            elif ed == "no_expression_change":
                # Try lowering the expression diff threshold on CPU before flagging for regeneration.
                if "expr_diff_thresh" not in slicer_patch:
                    slicer_patch["expr_diff_thresh"] = 9.0
                if (es is not None and es < AREA_FLAG_SCORE) or (ep >= 0.78 and (es is None or es < PASS_SCORE)):
                    source_issues.append(_issue_entry("expression", ed, esrc, [f"expr_{eid}"], es, ep, detail_tag=eid))
        if forced_brows:
            slicer_patch["force_covers_brows"] = forced_brows
        if expr_scores:
            scores["expressions"] = int(round(sum(expr_scores) / len(expr_scores)))

        # Include partmap score/issue if audited
        if isinstance(partmap_audit, Mapping):
            pm_s = partmap_audit.get("score")
            if isinstance(pm_s, int):
                scores["partmap"] = pm_s
            if partmap_audit.get("source_failed"):
                pm_d = str(partmap_audit.get("defect") or "major_corruption")
                mouth_recovered = (
                    pm_d == "missing_mouth"
                    and scores.get("mouth", 0) >= PASS_SCORE
                    and defects.get("mouth_slice") == "clean"
                )
                eyes_brows_clean = (
                    pm_d == "missing_eyes_or_brows"
                    and scores.get("brows", PASS_SCORE) >= PASS_SCORE
                    and scores.get("gaze", PASS_SCORE) >= PASS_SCORE
                    and scores.get("blink", PASS_SCORE) >= PASS_SCORE
                    and defects.get("brows", "clean") == "clean"
                    and defects.get("gaze", "clean") == "clean"
                )
                if mouth_recovered or eyes_brows_clean:
                    defects["partmap"] = "clean"
                else:
                    defects["partmap"] = pm_d
                    source_issues.append(_issue_entry("partmap", pm_d, "partmap", ["face", "eye_L", "eye_R", "brows", "mouth"], pm_s, float(partmap_audit.get("defect_prob") or 0.8)))

        if not scores:
            return None
        # Weighted overall score prioritizing blink, mouth, cutout, and brows
        weights = {"cutout": 1.1, "brows": 1.0, "blink": 1.3, "gaze": 0.9, "mouth": 1.4, "expressions": 1.0, "partmap": 1.0}
        w_sum = sum(weights.get(k, 1.0) for k in scores)
        overall = int(round(sum(v * weights.get(k, 1.0) for k, v in scores.items()) / max(1e-5, w_sum)))
        if source_issues:
            overall = min(overall, max(35, min((i["score"] for i in source_issues if isinstance(i.get("score"), int)), default=55) + 12))

        flagged = _consolidate_flagged_layers(source_issues, slice_issues)
        passed = overall >= PASS_SCORE and not source_issues and all(v >= AREA_FLAG_SCORE for v in scores.values())
        return {
            "model": decisions.MODEL,
            "score": overall,
            "label": _label_for(overall),
            "pass": passed,
            "scores": scores,
            "defects": defects,
            "slicer_patch": slicer_patch,
            "source_issues": source_issues,
            "slice_issues": slice_issues,
            "flagged_layers": flagged,
            "finished": int(time.time()),
        }
    except Exception:
        return None


def _issue_entry(
    area: str,
    defect: str,
    source_key: str,
    cut_ids: Sequence[str],
    score: int | None,
    prob: float,
    *,
    detail_tag: str = "",
) -> dict[str, Any]:
    reason, note = _defect_info(area, defect)
    label_area = f"{area}:{detail_tag}" if detail_tag else area
    return {
        "area": label_area,
        "defect": defect,
        "source_key": source_key,
        "cut_ids": list(cut_ids),
        "score": int(score) if isinstance(score, (int, float)) else None,
        "prob": round(float(prob), 3),
        "reason": reason,
        "suggested_note": note,
    }


def _consolidate_flagged_layers(
    source_issues: Sequence[Mapping[str, Any]],
    slice_issues: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build deduplicated list of flagged layers (all source_issues + any severe slice issues < AREA_FLAG_SCORE)."""
    by_key: dict[str, dict[str, Any]] = {}
    items: list[tuple[Mapping[str, Any], bool]] = [(i, True) for i in source_issues]
    for si in slice_issues:
        sc = si.get("score")
        if isinstance(sc, int) and sc < AREA_FLAG_SCORE:
            items.append((si, False))
    for item, is_source in items:
        skey = str(item.get("source_key") or "partmap")
        cur = by_key.get(skey)
        if cur is None:
            by_key[skey] = {
                "source_key": skey,
                "cut_ids": list(dict.fromkeys(str(c) for c in (item.get("cut_ids") or []))),
                "areas": [str(item.get("area") or "")],
                "defects": [str(item.get("defect") or "")],
                "score": item.get("score"),
                "severity": "source" if is_source else "slice",
                "reason": str(item.get("reason") or ""),
                "suggested_note": str(item.get("suggested_note") or ""),
            }
        else:
            for c in item.get("cut_ids") or []:
                cs = str(c)
                if cs not in cur["cut_ids"]:
                    cur["cut_ids"].append(cs)
            area_s = str(item.get("area") or "")
            if area_s and area_s not in cur["areas"]:
                cur["areas"].append(area_s)
            def_s = str(item.get("defect") or "")
            if def_s and def_s not in cur["defects"]:
                cur["defects"].append(def_s)
            if isinstance(item.get("score"), int):
                cur["score"] = min(cur["score"], item["score"]) if isinstance(cur.get("score"), int) else item["score"]
            if is_source:
                cur["severity"] = "source"
            r_new = str(item.get("reason") or "")
            if r_new and r_new not in cur["reason"]:
                cur["reason"] = f"{cur['reason']} {r_new}".strip()
            n_new = str(item.get("suggested_note") or "")
            if n_new and n_new not in cur["suggested_note"]:
                cur["suggested_note"] = f"{cur['suggested_note']} {n_new}".strip()[:360]
    return sorted(by_key.values(), key=lambda x: (x["score"] if isinstance(x.get("score"), int) else 50))


def _describe_tuning_patch(patch: Mapping[str, Any]) -> list[str]:
    msgs: list[str] = []
    if patch.get("align_partmap"):
        msgs.append("Aligned shifted partmap to base silhouette (nearest-neighbor)")
    if patch.get("chroma_mode") == "aggressive_despill":
        msgs.append("Switched chroma-key to aggressive green-halo despill")
    elif patch.get("chroma_mode") == "tight_green":
        msgs.append("Switched chroma-key to tight mode to preserve green clothing")
    if patch.get("brow_mode") == "expand_snap":
        msgs.append("Expanded eyebrow RGB stroke snapping to clear forehead brow stumps")
    elif patch.get("brow_mode") == "tight_hair_guard":
        msgs.append("Tightened brow hair guard to prevent bangs bleeding onto brows")
    elif patch.get("brow_mode") == "bake_into_face":
        msgs.append("Kept occluded eyebrows baked on face for cleaner forehead")
    if "lid_pad_scale" in patch:
        val = float(patch["lid_pad_scale"])
        msgs.append("Expanded closed-eyelid cover to prevent open-eye ghosting" if val > 1.0 else "Tightened closed-eyelid window to prevent brow/nose bleed")
    if patch.get("iris_erase_dilate"):
        msgs.append("Dilated sclera iris fill to remove colored gaze rings")
    if patch.get("eye_mask_pad"):
        msgs.append("Expanded eye opening mask to prevent iris clipping")
    if patch.get("mouth_wing_cleanup") == "aggressive":
        msgs.append("Enabled aggressive cleanup of leftover closed-mouth wings")
    elif patch.get("mouth_wing_cleanup") == "off":
        msgs.append("Disabled mouth-wing erasure to preserve full lower lip")
    if patch.get("mouth_color_match"):
        msgs.append("Applied skin-ring color matching to remove mouth patch seam")
    if patch.get("mouth_box_pad", 12) > 12:
        msgs.append("Expanded mouth crop padding to avoid lip clipping")
    if "half_mouth_scale_y" in patch:
        msgs.append(f"Adjusted synthetic half-mouth vertical scale ({patch['half_mouth_scale_y']:.2f})")
    if patch.get("force_covers_brows"):
        msgs.append(f"Forced resting-brow cover on expressions ({', '.join(patch['force_covers_brows'])})")
    if patch.get("expr_mouth_blank_dilate", 17) > 17:
        msgs.append("Widened talk-mode expression mouth blanking to prevent double corners")
    if patch.get("expr_erode_iters", 5) > 5:
        msgs.append("Increased expression inward face erosion to remove outer cheek/ear seams")
    if "expr_diff_thresh" in patch and float(patch["expr_diff_thresh"]) < 14.0:
        msgs.append(f"Lowered expression sensitivity threshold ({float(patch['expr_diff_thresh']):g}) to capture subtle brow/eye emotion")
    return msgs


def _is_better_audit(cand: Mapping[str, Any], base: Mapping[str, Any]) -> bool:
    c_score = int(cand.get("score") or 0)
    b_score = int(base.get("score") or 0)
    c_src = len(cand.get("source_issues") or [])
    b_src = len(base.get("source_issues") or [])
    c_flag = len(cand.get("flagged_layers") or [])
    b_flag = len(base.get("flagged_layers") or [])
    c_slice = len(cand.get("slice_issues") or [])
    b_slice = len(base.get("slice_issues") or [])
    if c_score > b_score:
        return True
    if c_score >= b_score - 2 and (c_src < b_src or c_flag < b_flag or c_slice < b_slice):
        return True
    # When an unrelated source_issue caps overall score identically on both runs,
    # still keep CPU slice fixes that meaningfully improve average area scores.
    if c_score >= b_score - 1 and c_src <= b_src and c_flag <= b_flag:
        c_vals = [int(v) for v in (cand.get("scores") or {}).values() if isinstance(v, (int, float))]
        b_vals = [int(v) for v in (base.get("scores") or {}).values() if isinstance(v, (int, float))]
        if c_vals and b_vals and (sum(c_vals) / len(c_vals)) >= (sum(b_vals) / len(b_vals)) + 2.5:
            return True
    return False


def _compose_retry_note(
    source_key: str,
    issues: Sequence[Mapping[str, Any]],
    *,
    pipeline: str,
) -> str:
    notes: list[str] = []
    for item in issues:
        txt = str(item.get("suggested_note") or "").strip()
        if txt and txt not in notes:
            notes.append(txt)
    if pipeline in ("compact", "fast_sheet") and source_key.startswith("mux_"):
        areas = {str(i.get("area") or "").split(":", 1)[0] for i in issues}
        if source_key == "mux_lids_open":
            if "blink" in areas and "mouth" not in areas:
                notes.append("Keep the natural open 'ah' mouth intact while fixing the closed eyelids.")
            elif "mouth" in areas and "blink" not in areas:
                notes.append("Keep both relaxed downward closed eyelids intact while fixing the open 'ah' mouth.")
        elif source_key == "mux_smile_wide":
            if "expression" in areas and "mouth" not in areas:
                notes.append("Keep the slim wide 'ee' mouth intact while clarifying the smiling eyes/brows.")
            elif "mouth" in areas and "expression" not in areas:
                notes.append("Keep the smiling eyes/brows intact while fixing the wide 'ee' mouth.")
        elif source_key == "mux_surprised_round":
            if "expression" in areas and "mouth" not in areas:
                notes.append("Keep the compact round 'oh' mouth intact while clarifying the raised surprised brows.")
            elif "mouth" in areas and "expression" not in areas:
                notes.append("Keep the raised surprised brows intact while fixing the compact round 'oh' mouth.")
    return " ".join(notes)[:420]


def smart_slice_and_pack(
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
    auto_regenerate: bool = False,
    regenerate_fn: Callable[[str, str], Path | None] | None = None,
    source_paths_by_key: Mapping[str, Path] | None = None,
    slice_fn: Callable[..., tuple[bytes, bytes]] = slice_and_pack_bcpuppet,
    api_key: str = "",
    report: Callable[[str], None] = lambda _m: None,
) -> tuple[bytes, bytes, dict[str, Any] | None]:
    """Run smart Decision-2-guided slicing with CPU auto-adjust, optional 1x auto-regenerate, and flagging."""

    prep_cache: dict[str, Any] = {}

    def _do_slice(tuning: SlicerTuning) -> tuple[bytes, bytes]:
        kwargs: dict[str, Any] = {
            "name": name,
            "style": style,
            "base_path": base_path,
            "partmap_path": partmap_path,
            "bald_path": bald_path,
            "lids_path": lids_path,
            "mouth_paths": mouth_paths,
            "expression_paths": expression_paths,
            "mux_expressions": mux_expressions,
            "procedural_expressions": procedural_expressions,
            "synthesize_half_mouth": synthesize_half_mouth,
            "pipeline": pipeline,
        }
        if slice_fn is slice_and_pack_bcpuppet or tuning != SlicerTuning():
            kwargs["tuning"] = tuning
        if slice_fn is slice_and_pack_bcpuppet:
            kwargs["_prep_cache"] = prep_cache
        return slice_fn(**kwargs)

    if not available(api_key):
        puppet_bytes, thumb_webp = _do_slice(SlicerTuning())
        return puppet_bytes, thumb_webp, None

    auto_fixes: list[str] = []
    retried_layers: list[str] = []
    tuning = SlicerTuning()

    # 1. Pre-slice Partmap Overlay Check (align on CPU if shifted, or retry once if corrupted)
    report("Smart QC (Decision 2): Checking partmap alignment…")
    pm_audit = audit_partmap(base_path, partmap_path, api_key=api_key)
    if pm_audit is not None:
        if pm_audit.get("align_recommended"):
            tuning = tuning.with_patch({"align_partmap": True})
            auto_fixes.append("Aligned shifted partmap to base silhouette (nearest-neighbor)")
        elif pm_audit.get("source_failed") and auto_regenerate and regenerate_fn is not None:
            report("Smart QC: Partmap defect detected — auto-regenerating partmap (1/1)…")
            with tempfile.TemporaryDirectory(prefix="vh-pm-bak-") as bak_dir:
                bak_pm = Path(bak_dir) / "partmap.png"
                shutil.copy2(partmap_path, bak_pm)
                retried_layers.append("partmap")
                try:
                    regenerate_fn("partmap", str(pm_audit.get("suggested_note") or ""))
                    prep_cache.clear()
                    pm_retry = audit_partmap(base_path, partmap_path, api_key=api_key)
                except Exception:
                    pm_retry = None
                if pm_retry is not None and int(pm_retry.get("score") or 0) > int(pm_audit.get("score") or 0):
                    auto_fixes.append(f"Auto-regenerated partmap ({pm_audit['score']} -> {pm_retry['score']})")
                    pm_audit = pm_retry
                    if pm_audit.get("align_recommended"):
                        tuning = tuning.with_patch({"align_partmap": True})
                        auto_fixes.append("Aligned retried partmap to base silhouette (nearest-neighbor)")
                else:
                    shutil.copy2(bak_pm, partmap_path)
                    auto_fixes.append("Retried partmap once but kept original (higher score)")

    # 2. Initial CPU slice + batched Decision 2 pose simulation audit
    # Once a shifted partmap is aligned on CPU, judge alignment through the actual sliced cuts
    # rather than carrying forward the stale pre-alignment partmap score.
    effective_pm_audit = (
        None
        if (pm_audit is not None and tuning.align_partmap and pm_audit.get("align_recommended"))
        else pm_audit
    )
    best_bytes, best_thumb = _do_slice(tuning)
    report("Smart QC (Decision 2): Auditing sliced cuts & simulated poses…")
    best_audit = audit_sliced_puppet(best_bytes, pipeline=pipeline, partmap_audit=effective_pm_audit, api_key=api_key)
    if best_audit is None:
        return best_bytes, best_thumb, None
    best_tuning = tuning

    def _try_cpu_auto_adjust(
        cur_bytes: bytes,
        cur_thumb: bytes,
        cur_audit: dict[str, Any],
        cur_tuning: SlicerTuning,
    ) -> tuple[bytes, bytes, dict[str, Any], SlicerTuning]:
        patch = cur_audit.get("slicer_patch") or {}
        if not patch:
            return cur_bytes, cur_thumb, cur_audit, cur_tuning
        # Escalate persistent defects when a gentler tuning pass already ran.
        eff_patch = dict(patch)
        if eff_patch.get("brow_mode") == "tight_hair_guard" and cur_tuning.brow_mode == "tight_hair_guard":
            eff_patch["brow_mode"] = "bake_into_face"
        if eff_patch.get("eye_mask_pad") == 2 and cur_tuning.eye_mask_pad >= 2:
            eff_patch["eye_mask_pad"] = 4
        cand_tuning = cur_tuning.with_patch(eff_patch)
        if cand_tuning == cur_tuning:
            return cur_bytes, cur_thumb, cur_audit, cur_tuning
        report("Smart Slice: Auto-adjusting CPU slicer parameters & re-checking…")
        try:
            cand_bytes, cand_thumb = _do_slice(cand_tuning)
        except Exception:
            return cur_bytes, cur_thumb, cur_audit, cur_tuning
        cand_audit = audit_sliced_puppet(cand_bytes, pipeline=pipeline, partmap_audit=effective_pm_audit, api_key=api_key)
        if cand_audit is not None and _is_better_audit(cand_audit, cur_audit):
            auto_fixes.extend(_describe_tuning_patch(eff_patch))
            return cand_bytes, cand_thumb, cand_audit, cand_tuning
        return cur_bytes, cur_thumb, cur_audit, cur_tuning

    # 3. Zero-image-cost CPU auto-adjust passes (up to 2 passes so escalations like
    #    tight_hair_guard -> bake_into_face or eye_mask_pad 2 -> 4 can actually run).
    for _pass in range(2):
        prev_tuning = best_tuning
        best_bytes, best_thumb, best_audit, best_tuning = _try_cpu_auto_adjust(
            best_bytes, best_thumb, best_audit, best_tuning,
        )
        if best_tuning == prev_tuning or best_audit.get("pass"):
            break

    # 4. Optional Single Auto-Regenerate Retry for persistent source-art defects (max 1 retry per layer)
    if auto_regenerate and regenerate_fn is not None and best_audit.get("source_issues"):
        issues_by_key: dict[str, list[dict[str, Any]]] = {}
        for iss in best_audit["source_issues"]:
            skey = str(iss.get("source_key") or "")
            if not skey or skey in retried_layers:
                continue
            issues_by_key.setdefault(skey, []).append(iss)
        # Prioritize worst-scoring source keys, capped at MAX_AUTO_REGEN_LAYERS
        ordered_keys = sorted(
            issues_by_key.keys(),
            key=lambda k: min((i["score"] for i in issues_by_key[k] if isinstance(i.get("score"), int)), default=50),
        )[:MAX_AUTO_REGEN_LAYERS]

        if ordered_keys:
            path_lookup = dict(source_paths_by_key or {})
            with tempfile.TemporaryDirectory(prefix="vh-regen-bak-") as bak_dir:
                backups: dict[str, tuple[Path, Path]] = {}
                actually_retried: list[str] = []
                for skey in ordered_keys:
                    target_path = path_lookup.get(skey)
                    if target_path is not None and Path(target_path).is_file():
                        bak_file = Path(bak_dir) / f"{skey}.png"
                        shutil.copy2(target_path, bak_file)
                        backups[skey] = (Path(target_path), bak_file)
                    note = _compose_retry_note(skey, issues_by_key[skey], pipeline=pipeline)
                    report(f"Smart QC: Auto-regenerating '{skey}' once to fix detected defects…")
                    retried_layers.append(skey)
                    try:
                        regenerate_fn(skey, note)
                        prep_cache.clear()
                        actually_retried.append(skey)
                    except Exception:
                        if skey in backups:
                            shutil.copy2(backups[skey][1], backups[skey][0])

                if actually_retried:
                    report("Smart QC: Re-slicing & verifying auto-regenerated layers…")
                    try:
                        retry_bytes, retry_thumb = _do_slice(best_tuning)
                        retry_audit = audit_sliced_puppet(
                            retry_bytes, pipeline=pipeline, partmap_audit=effective_pm_audit, api_key=api_key,
                        )
                        retry_tuning = best_tuning
                        if retry_audit is not None:
                            retry_bytes, retry_thumb, retry_audit, retry_tuning = _try_cpu_auto_adjust(
                                retry_bytes, retry_thumb, retry_audit, retry_tuning,
                            )
                    except Exception:
                        retry_audit = None
                        retry_bytes, retry_thumb, retry_tuning = best_bytes, best_thumb, best_tuning

                    if retry_audit is not None and _is_better_audit(retry_audit, best_audit):
                        auto_fixes.append(
                            f"Auto-regenerated {', '.join(actually_retried)} ({best_audit['score']} -> {retry_audit['score']})"
                        )
                        best_bytes, best_thumb, best_audit, best_tuning = (
                            retry_bytes, retry_thumb, retry_audit, retry_tuning,
                        )
                    else:
                        # Monotonic safety: restore previous better layer files and keep best_bytes!
                        for orig_path, bak_file in backups.values():
                            shutil.copy2(bak_file, orig_path)
                        auto_fixes.append(
                            f"Auto-regenerated {', '.join(actually_retried)} once (kept original; remaining issues flagged)"
                        )

    # 5. Finalize Decision scorecard + flag any layers that still failed
    flagged_layers = list(best_audit.get("flagged_layers") or [])
    final_report: dict[str, Any] = {
        "model": decisions.MODEL,
        "score": int(best_audit.get("score") or 0),
        "label": str(best_audit.get("label") or _label_for(int(best_audit.get("score") or 0))),
        "pass": bool(best_audit.get("pass")) and not flagged_layers,
        "scores": dict(best_audit.get("scores") or {}),
        "defects": dict(best_audit.get("defects") or {}),
        "auto_fixes": list(dict.fromkeys(auto_fixes)),
        "retried_layers": list(dict.fromkeys(retried_layers)),
        "auto_regenerate": bool(auto_regenerate),
        "flagged_layers": flagged_layers,
        "tuning": best_tuning.non_default_dict(),
        "finished": int(time.time()),
    }
    flag_warnings = [
        f"Flagged for regenerate ({item['source_key']}): {item['reason']}"
        for item in flagged_layers
    ]
    final_bytes = patch_bcpuppet_quality(
        best_bytes,
        decision_report=final_report,
        extra_warnings=flag_warnings,
    )
    return final_bytes, best_thumb, final_report


# ---------------------------------------------------------------------------
# Next-Gen WebGL2 (`nextgen.py`) Smart Post-Processing & Pass Gates
# ---------------------------------------------------------------------------

_NEXTGEN_PASS_ROLES: dict[str, dict[str, str]] = {
    "p1_body": {
        "back_hair": "Rear hair behind head, neck, and shoulders.",
        "body_inner": "Neck, torso clothing, collar, and shoulders (no head/hair).",
        "head_whole": "Complete head with face, eyes, brows, mouth, and front/side hair.",
        "headwear": "Head accessories (hat, horns, animal ears, headband, ribbon, or empty transparent layer).",
    },
    "p2_face": {
        "face_base": "Completely bare skin-colored face silhouette with NO eyes, NO brows, NO nose, NO mouth.",
        "brows": "Both eyebrows only on transparent background.",
        "eyes_whole": "Both eyes (sclera, irises, lashes) only on transparent background.",
        "nose_mouth": "Nose and closed mouth line only on transparent background.",
    },
    "p3_hair": {
        "hair_bangs": "Front bangs and crown hair only.",
        "hair_side_R": "Side hair lock on the VIEWER'S LEFT side only.",
        "hair_side_L": "Side hair lock on the VIEWER'S RIGHT side only.",
        "rear_underlay": "Solid opaque dark shadowed rear-hair fill covering the face interior.",
    },
    "p4_eyes": {
        "sclera": "Both eye whites (sclera) only.",
        "iris": "Both full round irises and pupils only (without white specular highlights).",
        "highlights": "Small white eye specular catchlights / highlights only.",
        "lashes_upper": "Both upper eyelash lines and eyelid creases only.",
        "lashes_lower": "Both lower eyelash lines / subtle lower eye rims only.",
    },
    "p5_expr_mouth": {
        "closed_lids": "Both closed blinking eyelid lines only on transparent background.",
        "open_mouth": "Medium-open speaking 'ah' mouth only on transparent background (no skin).",
        "pout_mouth": "Compact rounded 'oh/oo' pout mouth only on transparent background (no skin).",
    },
}

_NEXTGEN_PASS_ORDER: dict[str, tuple[str, ...]] = {
    tag: tuple(roles.keys()) for tag, roles in _NEXTGEN_PASS_ROLES.items()
}


def audit_nextgen_pass(
    pass_tag: str,
    pass_input: Image.Image,
    layers: Sequence[Image.Image],
    *,
    api_key: str = "",
) -> dict[str, Any] | None:
    """Audit an NB3 multi-layer pass, detecting clean slot swaps (for free remapping) and contamination."""
    key = decisions.key_or_none(api_key)
    role_defs = _NEXTGEN_PASS_ROLES.get(pass_tag)
    expected_order = _NEXTGEN_PASS_ORDER.get(pass_tag)
    if key is None or not role_defs or not expected_order or len(layers) < len(expected_order) + 1:
        return None
    try:
        # Build contact sheet: INPUT + Layer 1..N on dark checker + STACKED reconstruction
        panels = [_labeled_panel(pass_input, "PASS INPUT", panel_size=(240, 240))]
        stacked = Image.new("RGBA", pass_input.size, (0, 0, 0, 0))
        for idx in range(1, len(expected_order) + 1):
            lim = layers[idx].convert("RGBA")
            panels.append(_labeled_panel(lim, f"SLOT {idx} (EXP: {expected_order[idx - 1]})", panel_size=(240, 240), checker=True))
            if pass_tag != "p5_expr_mouth" and not (pass_tag == "p3_hair" and idx == 4):
                stacked.alpha_composite(lim.resize(pass_input.size, Image.Resampling.LANCZOS))
        if pass_tag != "p5_expr_mouth":
            panels.append(_labeled_panel(stacked, "STACKED LAYERS", panel_size=(240, 240), checker=True))
        sheet = _pack_grid(panels, cols=min(4, len(panels)))

        with ExitStack() as stack:
            tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=f"vh-ng-{pass_tag}-")))
            sheet_path = tmp_dir / "pass_sheet.png"
            sheet.save(sheet_path, format="PNG")
            raw_items = [
                decisions.text(
                    f"Audit Nano Banana 3 multi-layer split pass '{pass_tag}'. "
                    "Verify whether each numbered SLOT contains its expected isolated transparent part, "
                    "or if two slots were swapped, or if cross-layer contamination occurred."
                ),
                decisions.media_spec(sheet_path, resolution="high"),
            ]
            slot_options = {
                **role_defs,
                "empty_or_mixed": "Empty transparent layer (when unexpected) or heavily mixed/contaminated with wrong body parts.",
            }
            questions: dict[str, dict[str, Any]] = {
                "quality": decisions.score(
                    f"Overall quality and isolation cleanliness of the returned transparent layers in pass '{pass_tag}'?",
                    NEXTGEN_PASS_LEVELS,
                ),
                "defect": decisions.choice(
                    f"What is the primary issue (if any) in pass '{pass_tag}'?",
                    {
                        "clean": "All slots are cleanly isolated, accurate, and aligned.",
                        "face_not_bare": "Bare face layer still shows ghost eyes, eyebrows, or mouth painted onto the skin.",
                        "layer_contamination": "One or more slots contain significant pixels belonging to other layers (e.g. skin ring around mouth, head/hair on body).",
                        "bad_blink_or_mouth": "Closed eyelids or open/pout mouths are missing, wrong shape, or misaligned.",
                        "broken_pass": "Severe corruption, missing main parts, or completely misaligned layers.",
                    },
                ),
            }
            for idx in range(1, len(expected_order) + 1):
                questions[f"slot_{idx}"] = decisions.choice(
                    f"Which anatomical part is ACTUALLY shown in 'SLOT {idx}'?",
                    slot_options,
                )
            blocks = decisions.prepare_input_blocks(raw_items, key=key, stack=stack, default_resolution="high")
            answers = decisions.decide(questions, blocks, key=key, timeout=60)

        score_val = decisions.score_pct(answers.get("quality"))
        if score_val is None:
            return None
        defect, defect_prob, _m, _c = decisions.choice_result(answers.get("defect"))
        defect = defect or "clean"
        if defect != "clean" and defect_prob < SOURCE_DEFECT_PROB_THRESHOLD and score_val >= PASS_SCORE:
            defect = "clean"

        # Check for a clean bijective permutation (free slot-swap recovery!)
        detected_roles: list[tuple[str | None, float]] = []
        for idx in range(1, len(expected_order) + 1):
            role, prob, _m2, _c2 = decisions.choice_result(answers.get(f"slot_{idx}"))
            detected_roles.append((role, prob))
        slot_remap: list[int] | None = None
        if all(r in role_defs and p >= 0.65 for r, p in detected_roles):
            assigned = [r for r, _ in detected_roles]
            if len(set(assigned)) == len(expected_order) and tuple(assigned) != expected_order:
                # Map expected slot order -> source layer index (1-based)
                role_to_src = {r: i + 1 for i, r in enumerate(assigned)}
                slot_remap = [0] + [role_to_src[exp_r] for exp_r in expected_order]

        reason, note = _defect_info("nextgen", defect) if defect != "clean" else ("Pass clean.", "")
        passed = score_val >= PASS_SCORE and defect == "clean"
        return {
            "model": decisions.MODEL,
            "pass_tag": pass_tag,
            "score": score_val,
            "pass": passed,
            "defect": defect,
            "defect_prob": round(defect_prob, 3),
            "slot_remap": slot_remap,
            "reason": reason,
            "suggested_note": note,
        }
    except Exception:
        return None


def verify_nextgen_crop_box(
    src_im: Image.Image,
    crop_box: tuple[int, int, int],
    *,
    target_label: str,
    api_key: str = "",
) -> tuple[int, int, int] | None:
    """Verify a Next-Gen square crop box `(x0, y0, side)` on `src_im` and return an adjusted box if clipped."""
    key = decisions.key_or_none(api_key)
    if key is None:
        return None
    try:
        x0, y0, side = crop_box
        vis = src_im.convert("RGB").copy()
        draw = ImageDraw.Draw(vis)
        bw = max(3, min(vis.width, vis.height) // 160)
        draw.rectangle([x0, y0, x0 + side, y0 + side], outline=(255, 0, 220), width=bw)
        panel = _labeled_panel(vis, f"CROP BOX: {target_label.upper()}", panel_size=(384, 480))
        with ExitStack() as stack:
            tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="vh-ng-crop-")))
            p = tmp_dir / "crop.png"
            panel.save(p, format="PNG")
            blocks = decisions.prepare_input_blocks(
                [
                    decisions.text(f"Inspect the bright magenta square crop box targeting the character's {target_label}."),
                    decisions.media_spec(p, resolution="medium"),
                ],
                key=key,
                stack=stack,
                default_resolution="medium",
            )
            answers = decisions.decide(
                {
                    "framing": decisions.choice(
                        f"Does the magenta square cleanly contain the entire {target_label} with comfortable margin?",
                        {
                            "centered_complete": f"Entire {target_label} fits cleanly inside the magenta square.",
                            "clips_top": f"Top edge of the {target_label} is cut off or tightly pressed against the top border.",
                            "clips_bottom": f"Bottom edge (chin/mouth/lower lashes) is cut off or pressed against the bottom border.",
                            "clips_sides": f"Left or right edge of the {target_label} is cut off by the side borders.",
                            "too_loose": f"Square is way too big; the {target_label} occupies less than 35% of the square.",
                        },
                    )
                },
                blocks,
                key=key,
                timeout=30,
            )
        picked, prob, _m, _c = decisions.choice_result(answers.get("framing"))
        if not picked or picked == "centered_complete" or prob < 0.60:
            return None
        cx = x0 + side * 0.5
        cy = y0 + side * 0.5
        if picked == "clips_top":
            cy -= side * 0.10
            side = int(round(side * 1.15))
        elif picked == "clips_bottom":
            cy += side * 0.10
            side = int(round(side * 1.15))
        elif picked == "clips_sides":
            side = int(round(side * 1.22))
        elif picked == "too_loose":
            side = max(64, int(round(side * 0.78)))
        return (int(round(cx - side * 0.5)), int(round(cy - side * 0.5)), int(side))
    except Exception:
        return None


def pick_nextgen_nose_mouth_split(
    face_im: Image.Image,
    candidates: Mapping[str, tuple[Image.Image, Image.Image]],
    *,
    api_key: str = "",
) -> str | None:
    """CPU candidate tournament: pick the cleanest `(nose, mouth_closed)` separation."""
    key = decisions.key_or_none(api_key)
    if key is None or len(candidates) < 2:
        return None
    try:
        face_arr = np.asarray(face_im.convert("RGBA"), dtype=np.uint8)
        fmask = face_arr[..., 3] > 64
        ys, xs = np.nonzero(fmask)
        if len(xs) < 40:
            return None
        fx0, fx1 = max(0, int(xs.min()) - 8), min(face_im.width, int(xs.max()) + 8)
        fy0, fy1 = max(0, int(ys.min()) - 8), min(face_im.height, int(ys.max()) + 8)
        crop_box = (fx0, fy0, fx1, fy1)

        panels: list[Image.Image] = []
        keys = list(candidates.keys())
        for label in keys:
            nose_im, mouth_im = candidates[label]
            comp = face_im.convert("RGBA").copy()
            n_arr = np.asarray(nose_im.convert("RGBA"), dtype=np.uint8)
            m_arr = np.asarray(mouth_im.convert("RGBA"), dtype=np.uint8)
            tint = np.zeros_like(n_arr)
            tint[n_arr[..., 3] >= 20] = (255, 60, 60, 230)    # Red = nose
            tint[m_arr[..., 3] >= 20] = (40, 170, 255, 230)   # Blue = mouth
            comp.alpha_composite(Image.fromarray(tint, mode="RGBA"))
            panels.append(_labeled_panel(_crop_pad(comp, crop_box), f"OPTION {label.upper()}", panel_size=(220, 220)))

        strip = _pack_grid(panels, cols=len(panels))
        with ExitStack() as stack:
            tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="vh-ng-nm-")))
            p = tmp_dir / "nm_candidates.png"
            strip.save(p, format="PNG")
            blocks = decisions.prepare_input_blocks(
                [
                    decisions.text(
                        "Compare candidate nose-vs-mouth splits on the character's face. "
                        "RED = classified as Nose, BLUE = classified as Closed Mouth."
                    ),
                    decisions.media_spec(p, resolution="high"),
                ],
                key=key,
                stack=stack,
                default_resolution="high",
            )
            options = {k: f"OPTION {k.upper()} cleanly labels nose strokes RED and all closed-mouth strokes BLUE." for k in keys}
            answers = decisions.decide(
                {"best": decisions.choice("Which option most accurately separates nose (RED) from closed mouth (BLUE)?", options)},
                blocks,
                key=key,
                timeout=30,
            )
        picked, prob, _m, _c = decisions.choice_result(answers.get("best"))
        return picked if (picked in candidates and prob >= 0.45) else None
    except Exception:
        return None


def pick_nextgen_mouth_kit_preset(
    open_mouth_im: Image.Image,
    candidates: Mapping[str, Mapping[str, Image.Image]],
    *,
    api_key: str = "",
) -> str | None:
    """CPU candidate tournament: pick the cleanest `(cavity, teeth, tongue, lip_open)` separation."""
    key = decisions.key_or_none(api_key)
    if key is None or len(candidates) < 2:
        return None
    try:
        arr = np.asarray(open_mouth_im.convert("RGBA"), dtype=np.uint8)
        ys, xs = np.nonzero(arr[..., 3] >= 18)
        if len(xs) < 20:
            return None
        pad = 12
        crop_box = (max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad), min(arr.shape[1], int(xs.max()) + pad), min(arr.shape[0], int(ys.max()) + pad))

        keys = list(candidates.keys())
        panels: list[Image.Image] = [
            _labeled_panel(_crop_pad(open_mouth_im, crop_box), "ORIG OPEN MOUTH", panel_size=(200, 180), checker=True),
        ]
        for k in keys:
            kit = candidates[k]
            # Color-code teeth=white, tongue=pink, lip_open=yellow, cavity=maroon
            cav = np.asarray(kit["mouth_cavity"].convert("RGBA"), dtype=np.uint8)
            tea = np.asarray(kit["mouth_teeth"].convert("RGBA"), dtype=np.uint8)
            ton = np.asarray(kit["mouth_tongue"].convert("RGBA"), dtype=np.uint8)
            lip = np.asarray(kit["mouth_lip_open"].convert("RGBA"), dtype=np.uint8)
            vis = np.zeros_like(cav)
            vis[cav[..., 3] >= 18] = (140, 48, 66, 255)
            vis[ton[..., 3] >= 18] = (245, 130, 155, 255)
            vis[tea[..., 3] >= 18] = (252, 252, 252, 255)
            vis[lip[..., 3] >= 18] = (250, 210, 40, 255)
            panels.append(
                _labeled_panel(_crop_pad(Image.fromarray(vis, mode="RGBA"), crop_box), f"PRESET {k.upper()}", panel_size=(200, 180), checker=True)
            )
        strip = _pack_grid(panels, cols=len(panels))
        with ExitStack() as stack:
            tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="vh-ng-mkit-")))
            p = tmp_dir / "mouth_kit.png"
            strip.save(p, format="PNG")
            blocks = decisions.prepare_input_blocks(
                [
                    decisions.text(
                        "Compare open-mouth part splits against ORIG OPEN MOUTH. "
                        "YELLOW = lip outline, WHITE = upper teeth, PINK = tongue, DARK RED = mouth cavity."
                    ),
                    decisions.media_spec(p, resolution="high"),
                ],
                key=key,
                stack=stack,
                default_resolution="high",
            )
            options = {k: f"PRESET {k.upper()} cleanly separates lip outline, upper teeth, tongue, and cavity." for k in keys}
            answers = decisions.decide(
                {"best": decisions.choice("Which preset most accurately splits lip outline, teeth, tongue, and cavity?", options)},
                blocks,
                key=key,
                timeout=30,
            )
        picked, prob, _m, _c = decisions.choice_result(answers.get("best"))
        return picked if (picked in candidates and prob >= 0.45) else None
    except Exception:
        return None


def classify_nextgen_side_hair_tail(
    src_im: Image.Image,
    tail_rgba: np.ndarray,
    *,
    api_key: str = "",
) -> str | None:
    """Classify pixels extending below `head_box` as left/right/both side hair or leaked collar/body."""
    key = decisions.key_or_none(api_key)
    if key is None:
        return None
    try:
        comp = src_im.convert("RGBA").copy()
        tint = np.zeros_like(tail_rgba)
        tint[tail_rgba[..., 3] > 128] = (0, 240, 255, 190)
        comp.alpha_composite(Image.fromarray(tint, mode="RGBA"))
        panel = _labeled_panel(comp, "LOWER HEAD TAIL (CYAN)", panel_size=(360, 440))
        with ExitStack() as stack:
            tmp_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="vh-ng-tail-")))
            p = tmp_dir / "tail.png"
            panel.save(p, format="PNG")
            blocks = decisions.prepare_input_blocks(
                [
                    decisions.text("Inspect the bright CYAN highlighted pixels extending below the head crop."),
                    decisions.media_spec(p, resolution="medium"),
                ],
                key=key,
                stack=stack,
                default_resolution="medium",
            )
            answers = decisions.decide(
                {
                    "tail_role": decisions.choice(
                        "What are the bright CYAN highlighted pixels?",
                        {
                            "both": "Long hanging side hair locks on BOTH sides of the face/shoulders.",
                            "viewer_left_only": "Hanging side hair/braid on the VIEWER'S LEFT side only.",
                            "viewer_right_only": "Hanging side hair/braid on the VIEWER'S RIGHT side only.",
                            "discard": "Mostly clothing, collar, neck, or stray artifacts (not hanging side hair).",
                        },
                    )
                },
                blocks,
                key=key,
                timeout=30,
            )
        picked, prob, _m, _c = decisions.choice_result(answers.get("tail_role"))
        return picked if (picked in ("both", "viewer_left_only", "viewer_right_only", "discard") and prob >= 0.55) else None
    except Exception:
        return None
