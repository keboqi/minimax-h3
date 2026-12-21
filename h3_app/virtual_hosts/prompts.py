"""Portrait styles and edit prompts."""
from __future__ import annotations

from typing import Any


DEFAULT_AVATAR_STYLE = "chibi"

AVATAR_STYLES: dict[str, dict[str, Any]] = {
    "anime": {
        "label": "Soft Anime",
        "profile_id": "anime_half",
        "width": 1024,
        "height": 1536,
        "i2i_lead": (
            "Redraw the exact subject from the attached reference image in a polished modern 2D Japanese anime / Live2D style "
            "(hand-drawn 2D illustration—NOT a photograph), keeping the subject's original identity, anatomy, and traits unchanged."
        ),
        "style_prompt": (
            "Polished modern 2D Japanese anime Live2D bust illustration: crisp variable-weight dark linework, luminous glossy anime eyes "
            "with gradient irises and crisp catchlights, smooth cel-and-soft shading with clean highlights, soft even studio lighting."
        ),
        "framing_prompt": (
            "Vertical 2:3 half-body portrait from above the top of the head down to the chest/waist, head occupying the upper ~40% of the frame, "
            "generous solid green margin above the head/hat."
        ),
    },
    "chibi": {
        "label": "Chibi · Q-Version",
        "profile_id": "chibi",
        "width": 1024,
        "height": 1536,
        "i2i_lead": (
            "Redraw the exact subject from the attached reference image in a cute super-deformed 2D Q-version chibi style "
            "(2D cartoon chibi art—NOT a photograph), keeping the subject's original identity and recognizable traits unchanged."
        ),
        "style_prompt": (
            "Classic 2D chibi / Nendoroid-style illustration: oversized round head, large sparkling eyes, simplified compact facial features, "
            "petite 2-head-tall shoulders and upper torso, clean dark outlines, vibrant cel-and-soft shading."
        ),
        "framing_prompt": (
            "Vertical 2:3 cute chibi portrait: oversized head occupying the upper ~55% of the frame, tiny upper torso below, "
            "generous solid green margin above the top of the head/hat."
        ),
    },
    "editorial": {
        "label": "Editorial Ink",
        "profile_id": "anime_half",
        "width": 1024,
        "height": 1536,
        "i2i_lead": (
            "Illustrate the reference subject as a contemporary editorial ink portrait, "
            "preserving their likeness, age, facial proportions and distinctive traits."
        ),
        "style_prompt": (
            "Sophisticated contemporary magazine portrait in ink and flat color. Natural adult facial proportions, "
            "clearly drawn almond eyes with visible whites, expressive separate brows, tapered dark ink contours, "
            "broad graphic shapes, warm skin tones and two crisp shadow values. Calm, approachable and professional. "
            "No hatching or grain. Keep facial details legible at thumbnail size."
        ),
        "framing_prompt": "Vertical 2:3 chest-up portrait, head about 44% of the canvas height with clear green headroom.",
    },
    "studio3d": {
        "label": "Studio 3D",
        "profile_id": "anime_half",
        "width": 1024,
        "height": 1536,
        "i2i_lead": (
            "Recreate the reference subject as a stylized 3D animated presenter, "
            "preserving their likeness, age, anatomy and distinctive traits."
        ),
        "style_prompt": (
            "Polished stylized 3D animated presenter render. Friendly rounded facial planes, "
            "slightly enlarged expressive eyes with bright catchlights and visible whites, distinct sculpted brows, "
            "soft matte skin, smooth sculpted locks of hair and subtle woven fabric. Broad softbox lighting, "
            "gentle ambient occlusion and crisp silhouette. No ink outlines, plastic doll finish or skin pores."
        ),
        "framing_prompt": "Vertical 2:3 chest-up portrait, head about 44% of the canvas height with clear green headroom.",
    },
    "custom": {
        "label": "Custom Style",
        "profile_id": "anime_half",
        "width": 1024,
        "height": 1536,
        "i2i_lead": (
            "Redraw the exact subject from the attached reference image in the requested custom illustration style "
            "(stylized art—NOT a raw photograph), keeping the subject's original identity, anatomy, and traits unchanged."
        ),
        "style_prompt": "Stylized illustrated bust portrait with clean silhouette, expressive eyes with visible white sclera, and even studio lighting.",
        "framing_prompt": (
            "Centered head-and-shoulders / half-body bust portrait with generous solid green margin above the head/hat."
        ),
    },
}

_STYLE_ALIASES: dict[str, str] = {
    "mascot": "editorial", "comic": "editorial", "pixel": "editorial",
    "flat": "editorial", "cartoon": "editorial", "painterly": "editorial",
    "cartoon3d": "studio3d",
}


AVATAR_ASPECTS: dict[str, dict[str, Any]] = {
    "2:3": {
        "label": "2:3",
        "width": 1024,
        "height": 1536,
        "profile_id": "anime_half",
        "framing_prompt": (
            "Vertical 2:3 half-body bust portrait from above the top of the head down to the chest/waist, head occupying the upper ~42% of the frame, "
            "generous solid green margin above the head/hat."
        ),
    },
}


def resolve_avatar_style(style: str = DEFAULT_AVATAR_STYLE, *, custom_style: str = "", custom_aspect: str = "") -> tuple[str, dict[str, Any]]:
    """Resolve a preset or custom 2:3 portrait style into `(style_key, style_spec)`."""
    raw = str(style or DEFAULT_AVATAR_STYLE).strip().lower()
    key = _STYLE_ALIASES.get(raw, raw)
    if key not in AVATAR_STYLES:
        key = DEFAULT_AVATAR_STYLE
    spec = dict(AVATAR_STYLES[key])
    # Accept legacy aspect arguments while keeping new portraits on the same canvas.
    if key == "custom":
        spec["framing_prompt"] = AVATAR_ASPECTS["2:3"]["framing_prompt"]
        clean_custom = " ".join(str(custom_style or "").split()).strip()
        if clean_custom:
            spec["style_prompt"] = f"Art style: {clean_custom}. Clean readable silhouette and even studio lighting."
            spec["i2i_lead"] = (
                f"Redraw the exact subject from the attached reference image in this exact art style: {clean_custom} "
                "(keeping the subject's original identity, anatomy, and traits unchanged)."
            )
    return key, spec

BASE_RIG_SYSTEM_PROMPT = (
    "One finished portrait of a single podcast host filling the canvas. One view only. "
    "No character sheet, alternate poses, panels, labels, swatches or inset faces. "
    "Strictly straight-on symmetrical front-facing view directly facing the camera: head perfectly centered, level, and upright "
    "with ZERO head tilt, ZERO neck roll, and ZERO 3/4 turn; both eyes and both shoulders horizontally level on the same axis. "
    "Leave clean background margin above the top of the head, hair, or hat so nothing is cropped. "
    "Both eyes fully open looking directly at the viewer with clear white sclera visible around the irises. "
    "Separate the brows from the upper lashes with a visible strip of skin. Keep bangs above the brows, "
    "side locks outside the eyes, hands below the frame and the jaw distinct from the collar. "
    "Neutral relaxed expression with a small, short closed horizontal mouth line (no wide grin or upturned smile corners). "
    "Use solid chroma green (#00B140) only for the background. Keep a crisp silhouette, no green rim light, "
    "cast shadows, text, microphone or props. Use a distinct shade for any green clothing."
)

PARTMAP_PROMPT = (
    "Turn the attached character image into a flat colour-coded segmentation map of its parts, for a puppet rig. "
    "Return one full-canvas mask alone, without a legend, labels, panel borders or original portrait. "
    "Trace both eyes separately, retaining a white area beside each cyan iris. Keep the mouth line continuous. "
    "Keep every part in the exact same pixel position, outline, and size: same head position, same hair silhouette, every hair strand and bang tip in place. "
    "Do not move, zoom, crop, simplify, or redraw any shapes. Only replace the colours. "
    "Paint each part in one flat solid colour, with no shading, no gradients, no outlines, no texture, no anti-aliasing halos: "
    "- bangs and all hair on top of the head and in front of the forehead: pure red #FF0000; "
    "- side hair locks hanging beside the face and in front of the shoulders: pure magenta #FF00FF; "
    "- back hair behind the head, neck, and shoulders: pure blue #0000FF; "
    "- face skin and nose: pure yellow #FFFF00; "
    "- ears: pink #FF80C0; "
    "- neck and bare skin below the chin: orange #FF8000; "
    "- eyebrows: purple #8000FF; "
    "- whites of the eyes (sclera): pure white #FFFFFF; "
    "- irises and pupils (including dark iris outline rings and highlights): cyan #00FFFF touching #FFFFFF sclera directly with NO black ring around the iris; "
    "- eyelashes and upper/lower eyelid rims only (never around the sides of the iris): pure black #000000; "
    "- lips and mouth line: dark red #800000; "
    "- all clothing, collar, and accessories: mid grey #808080; "
    "- background stays the same plain solid green #00B140."
)

BALD_PROMPT = (
    "Edit the attached character image to remove ALL head hair and bangs (and any hat) so the top of the head is smooth and bare. "
    "Keep the face, eyes, eyebrows, nose, closed mouth, clothing, pose, lighting, and solid #00B140 green background pixel-identical. "
    "Draw the bare top of the head in the exact same surface colour and shading as the face, with a natural round skull outline continuing from the temples. "
    "Cleanly complete the ears, neck, and shoulders/collar where long hair used to cover them, and fill everywhere hair stuck out beyond the head with the exact same flat #00B140 green background. "
    "No head hair strands, no stubble, no hat."
)

LIDS_PROMPT = (
    "Edit the attached character image. Change ONLY the eyes. Keep everything else pixel-identical: "
    "same head position and size, same eyebrows, mouth, hair, clothes, colours, outlines, lighting, and solid #00B140 green background. "
    "Do not move, zoom, crop, or redraw anything outside the eyes. Keep the mouth closed as in the original. "
    "New eyes: both eyes fully closed in a relaxed blink—each eye becomes a single lowered upper eyelid line curving gently downward "
    "like a shallow 'u' where the lower half of the open eye was (not upward smiling '^ ^' arcs). "
    "Draw them in the exact same line weight, style, and colours as the original."
)

MOUTH_PROMPTS: dict[str, str] = {
    "half": (
        "a natural, moderate half-open speaking mouth (lips parted slightly into a neat shallow oval gap showing a hint of upper teeth and dark interior, "
        "about the same width as the original closed mouth and about 0.28x as tall as it is wide—proportional to the face, not oversized)"
    ),
    "open": (
        "a natural medium-open 'ah' speaking mouth (neat rounded oval showing a hint of upper teeth and dark interior, "
        "about the same width as the original closed mouth and about 0.55x as tall as it is wide—clearly open for speech but compact and proportional to the face, not oversized)"
    ),
    "round": (
        "a neat compact rounded 'oh / oo' vowel mouth (pursed small circular-oval opening with dark interior, "
        "about 0.65x as wide as the original closed mouth and about as tall as it is wide, "
        "completely erasing the original horizontal closed-mouth line and outer corners so no side ticks remain)"
    ),
    "wide": (
        "a natural 'ee / eh' speaking mouth (slightly wider than the original closed mouth at about 1.1x width, "
        "slim oval opening about 0.25x as tall as it is wide, showing a hint of upper teeth without stretching across the cheeks)"
    ),
}

EXPRESSION_PROMPTS: dict[str, str] = {
    "smile": (
        "a gentle happy smile with subtly upturned mouth corners in the exact same mouth position, "
        "slightly softened happy lower eyelids, and relaxed eyebrows"
    ),
    "surprised": (
        "raised arched eyebrows, slightly wider open eyes, "
        "and a small compact oval surprised mouth in the exact same mouth position"
    ),
    "shy": (
        "slightly softened eyebrows, a small bashful upturned mouth in the exact same mouth position, "
        "and a tiny faint rosy blush directly under each eye"
    ),
    "angry": (
        "furrowed downward-angled eyebrows and a small firm frowned mouth in the exact same mouth position"
    ),
    "sad": (
        "slightly upturned inner eyebrows and a small gentle downturned mouth in the exact same mouth position"
    ),
}

EXPRESSION_PRESETS: dict[str, tuple[str, ...]] = {
    "none": (),
    "standard": ("smile", "surprised"),
    "full": ("smile", "surprised", "shy", "angry", "sad"),
}

PROCEDURAL_EXPRESSIONS: tuple[str, ...] = ("shy", "angry", "sad")

BUILD_PIPELINES: dict[str, dict[str, Any]] = {
    "fast_sheet": {
        "id": "fast_sheet",
        "label": "Fast 6-in-1 Sheet (.bcpuppet · 1 call)",
        "short_label": "Fast 6-in-1 (1 call)",
        "description": "Generates all 6 rig panels (base, partmap, bald, blink+open, smile+wide, surprised+round) on a single sheet using GPT Image 2.5 Sunburst or Nano Banana 3 2K—fastest & lowest cost.",
        "rig_type": "baocut_v1",
        "requires_nano_banana": False,
        "is_fast_sheet": True,
    },
    "compact": {
        "id": "compact",
        "label": "Fast Multiplexed (.bcpuppet · 5 edits)",
        "short_label": "Multiplexed (5 edits)",
        "description": "Cuts builds from 12 to 5 edits via spatially multiplexed eye+mouth passes, procedural blush & brow-angle expressions, and SIFT/RANSAC alignment.",
        "rig_type": "baocut_v1",
        "requires_nano_banana": False,
    },
    "classic": {
        "id": "classic",
        "label": "Classic Safe Base (.bcpuppet · 7–12 edits)",
        "short_label": "Classic (7–12 edits)",
        "description": "Original per-part edit pipeline kept as the safe baseline for maximum compatibility.",
        "rig_type": "baocut_v1",
        "requires_nano_banana": False,
    },
    "nextgen": {
        "id": "nextgen",
        "label": "Next-Gen WebGL2 Rig (NB3 · 5 passes / 25 × 2K layers)",
        "short_label": "Next-Gen WebGL2 (NB3)",
        "description": "Nano Banana 3 native-RGBA multi-layer split (5 calls emitting 25 × 2K layers—slower & higher API cost) with Bézier ArtMesh, Stencil masking, and MultiPendulum physics.",
        "rig_type": "mesh_webgl2",
        "requires_nano_banana": True,
    },
}
DEFAULT_BUILD_PIPELINE = "classic"

MUX_LIDS_OPEN_PROMPT = (
    "Edit ONLY two separate regions of the attached character image—the EYES and the MOUTH—while keeping every other pixel identical "
    "(same head position and scale, same eyebrows, nose, face outline, cheeks, hair, clothes, lighting, and solid #00B140 green background). "
    "Do not move, zoom, crop, or redraw anything outside the eyes and lips. "
    "1) Eyes: both eyes fully closed in a relaxed blink—each eye becomes a single lowered upper eyelid line curving gently downward "
    "like a shallow 'u' where the lower half of the open eye was (not upward smiling '^ ^' arcs). "
    f"2) Mouth: replace the closed line completely with {MOUTH_PROMPTS['open']}. "
    "Keep the lip center fixed and open the gap mostly downward, matching the original line weight and art style."
)

MUX_SMILE_WIDE_PROMPT = (
    "Edit ONLY two separate regions of the attached character image—the UPPER EYES/EYEBROWS and the MOUTH—while keeping every other pixel identical "
    "(same head position, scale, nose, jawline, chin, cheeks, hair, clothes, lighting, and solid #00B140 green background). "
    "Do not move, zoom, crop, or redraw anything outside those features. "
    "1) Eyes & Eyebrows: show a warm gentle smile with softly raised lower eyelids and relaxed slightly lifted eyebrows (keep eye centers fixed). "
    f"2) Mouth: replace the closed line completely with {MOUTH_PROMPTS['wide']}. "
    "Keep the lip center fixed, matching the original drawing style and line weight."
)

MUX_SURPRISED_ROUND_PROMPT = (
    "Edit ONLY two separate regions of the attached character image—the UPPER EYES/EYEBROWS and the MOUTH—while keeping every other pixel identical "
    "(same head position, scale, nose, jawline, chin, cheeks, hair, clothes, lighting, and solid #00B140 green background). "
    "Do not move, zoom, crop, or redraw anything outside those features. "
    "1) Eyes & Eyebrows: show surprise with raised arched eyebrows and slightly wider open eyes (keep eye centers fixed). "
    f"2) Mouth: completely erase the original horizontal closed-mouth line and corners, replacing it with {MOUTH_PROMPTS['round']}. "
    "Keep the lip center fixed, matching the original drawing style and line weight."
)

def build_base_portrait_prompt(
    user_prompt: str,
    *,
    style: str = DEFAULT_AVATAR_STYLE,
    custom_style: str = "",
    custom_aspect: str = "2:3",
    has_reference: bool = False,
) -> str:
    """Put target art style FIRST (especially for I2I style transfer), then framing & rigging constraints."""
    _key, st = resolve_avatar_style(style, custom_style=custom_style, custom_aspect=custom_aspect)
    desc = " ".join(str(user_prompt or "").split()).strip()
    parts: list[str] = []
    if has_reference:
        parts.append(st["i2i_lead"])
        parts.append(
            "Preserve the reference subject's original identity, recognizable features, colours, headwear, accessories, outfit, and vibe in the target art style, "
            "but re-pose the head and shoulders into a strictly straight-on front-facing view with a perfectly level, upright head (remove any head tilt, chin angle, or 3/4 turn from the reference)."
        )
    parts.append(st["style_prompt"])
    if desc:
        parts.append(f"Character details: {desc}")
    elif not has_reference:
        parts.append("Character details: friendly podcast host in casual studio attire.")
    parts.append(st["framing_prompt"])
    parts.append(BASE_RIG_SYSTEM_PROMPT)
    return " ".join(parts)


def _mouth_edit_prompt(desc: str) -> str:
    return (
        f"Edit ONLY the mouth inside the attached character image. Replace the closed line with {desc}. "
        "Erase the original line completely. Keep the lip center fixed and open the gap mostly downward. "
        "Return the full original canvas at the same scale and position, matching the original line weight. "
        "Copy all pixels outside the lips unchanged, including the chin, eyes and #00B140 background."
    )


def _expression_edit_prompt(desc: str) -> str:
    return (
        f"Edit ONLY the eyebrows, eyelids, and mouth inside the attached character image to show {desc}. "
        "Erase and replace only those inner facial strokes in place, keeping the eye centers and mouth center fixed. "
        "Return the full original canvas at the exact same scale, head pose, and face outline, matching the original drawing style and line weight. "
        "Copy all pixels outside these edited features unchanged from the original image, "
        "including the face shape, chin, jawline, nose, skin shading, ears, hair, clothes, and #00B140 background."
    )
