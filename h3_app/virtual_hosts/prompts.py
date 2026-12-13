"""Portrait styles and edit prompts."""
from __future__ import annotations

from typing import Any


AVATAR_STYLES: dict[str, dict[str, Any]] = {
    "anime": {
        "label": "Soft Anime (2:3 · 1024×1536)",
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
        "label": "Chibi · Q-Version (2:3 · 1024×1536)",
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
    "flat": {
        "label": "Flat Vector (1:1 · 1024×1024)",
        "profile_id": "flat_half",
        "width": 1024,
        "height": 1024,
        "i2i_lead": (
            "Redraw the exact subject from the attached reference image in a clean flat 2D editorial vector illustration style "
            "(flat vector art—NOT a photograph, NO photorealistic shading), keeping the subject's original identity and traits unchanged."
        ),
        "style_prompt": (
            "Clean flat 2D vector illustration: uniform bold dark outlines, crisp solid colour fills with at most one cel shadow shade per colour, "
            "simplified expressive eyes and features, cohesive limited palette."
        ),
        "framing_prompt": (
            "Square 1:1 head-and-shoulders bust portrait, head taking about 45% of the image height, cut cleanly below the shoulders, "
            "generous solid green margin above the head/hat."
        ),
    },
    "cartoon": {
        "label": "Bold Cartoon / Cel (1:1 · 1024×1024)",
        "profile_id": "mascot",
        "width": 1024,
        "height": 1024,
        "i2i_lead": (
            "Redraw the exact subject from the attached reference image in a bold 2D Western animation / cel-shaded cartoon style "
            "(crisp inked 2D art—NOT a photograph), keeping the subject's original identity, anatomy, and traits unchanged."
        ),
        "style_prompt": (
            "Bold 2D cel-shaded cartoon illustration: confident tapered black ink outlines, crisp two-tone cel shadows, vibrant saturated colours, "
            "expressive cartoon eyes with clear white sclera, clean graphic shapes, even studio lighting."
        ),
        "framing_prompt": (
            "Square 1:1 head-and-shoulders bust portrait, head taking about 50% of the image height, cut cleanly below the shoulders, "
            "generous solid green margin above the head/hat."
        ),
    },
    "cartoon3d": {
        "label": "3D Stylized Figurine (2:3 · 1024×1536)",
        "profile_id": "anime_half",
        "width": 1024,
        "height": 1536,
        "i2i_lead": (
            "Redraw the exact subject from the attached reference image as a stylized 3D matte-satin vinyl figurine / animated-feature bust, "
            "keeping the subject's original identity, anatomy, and traits unchanged."
        ),
        "style_prompt": (
            "Stylized 3D animated-film / designer vinyl figurine portrait: smooth sculpted matte-satin surfaces, clean readable silhouette, "
            "large glossy expressive eyes with crisp white sclera and bright catchlights, soft rimless studio lighting."
        ),
        "framing_prompt": (
            "Vertical 2:3 half-body portrait from above the top of the head down to the chest/waist, head occupying the upper ~42% of the frame, "
            "generous solid green margin above the head/hat."
        ),
    },
    "painterly": {
        "label": "Storybook Painterly (2:3 · 1024×1536)",
        "profile_id": "painterly",
        "width": 1024,
        "height": 1536,
        "i2i_lead": (
            "Redraw the exact subject from the attached reference image as a hand-painted digital gouache / storybook concept-art portrait, "
            "keeping the subject's original identity, anatomy, and traits unchanged."
        ),
        "style_prompt": (
            "Warm hand-painted digital gouache / storybook illustration: soft textured brushwork with clean readable silhouette edges, "
            "gentle tonal gradients, expressive luminous eyes with visible white sclera, cohesive inviting studio lighting."
        ),
        "framing_prompt": (
            "Vertical 2:3 half-body portrait from above the top of the head down to the chest/waist, head occupying the upper ~42% of the frame, "
            "generous solid green margin above the head/hat."
        ),
    },
    "custom": {
        "label": "Custom Style…",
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
    "mascot": "cartoon",
    "comic": "cartoon",
    "pixel": "flat",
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
    "9:16": {
        "label": "9:16",
        "width": 896,
        "height": 1600,
        "profile_id": "anime_half",
        "framing_prompt": (
            "Tall vertical 9:16 half-body portrait from above the top of the head down to the waist, head occupying the upper ~36% of the frame, "
            "generous solid green margin above the head/hat."
        ),
    },
    "1:1": {
        "label": "1:1",
        "width": 1024,
        "height": 1024,
        "profile_id": "flat_half",
        "framing_prompt": (
            "Square 1:1 head-and-shoulders bust portrait, head taking about 48% of the image height, cut cleanly below the shoulders, "
            "generous solid green margin above the head/hat."
        ),
    },
}


def resolve_avatar_style(style: str = "anime", *, custom_style: str = "", custom_aspect: str = "") -> tuple[str, dict[str, Any]]:
    """Resolve a style preset (or custom style + aspect ratio) into `(style_key, style_spec)`."""
    raw = str(style or "anime").strip().lower()
    key = _STYLE_ALIASES.get(raw, raw)
    if key not in AVATAR_STYLES:
        key = "anime"
    spec = dict(AVATAR_STYLES[key])
    aspect = str(custom_aspect or "").strip()
    if aspect in AVATAR_ASPECTS:
        ar = AVATAR_ASPECTS[aspect]
        spec["width"] = ar["width"]
        spec["height"] = ar["height"]
        if key == "custom":
            spec["profile_id"] = ar["profile_id"]
            spec["framing_prompt"] = ar["framing_prompt"]
        elif aspect == "9:16":
            spec["framing_prompt"] = ar["framing_prompt"]
        elif aspect == "1:1" and spec["width"] != AVATAR_STYLES[key]["width"]:
            spec["framing_prompt"] = ar["framing_prompt"]
    elif key == "custom":
        ar = AVATAR_ASPECTS["2:3"]
        spec["width"] = ar["width"]
        spec["height"] = ar["height"]
        spec["profile_id"] = ar["profile_id"]
        spec["framing_prompt"] = ar["framing_prompt"]
    if key == "custom":
        clean_custom = " ".join(str(custom_style or "").split()).strip()
        if clean_custom:
            spec["style_prompt"] = f"Art style: {clean_custom}. Clean readable silhouette and even studio lighting."
            spec["i2i_lead"] = (
                f"Redraw the exact subject from the attached reference image in this exact art style: {clean_custom} "
                "(keeping the subject's original identity, anatomy, and traits unchanged)."
            )
    return key, spec

BASE_RIG_SYSTEM_PROMPT = (
    "One finished 2D portrait of a single podcast host filling the canvas. One view only. "
    "No character sheet, alternate poses, panels, labels, swatches or inset faces. "
    "Strictly facing the camera straight on, head centered and upright (zero head tilt or 3/4 turn). "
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
    "- irises and pupils (highlights included): cyan #00FFFF; "
    "- eyelashes and upper/lower eye lines: pure black #000000; "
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
        "about 0.65x as wide as the original closed mouth and about as tall as it is wide)"
    ),
    "wide": (
        "a natural 'ee / eh' speaking mouth (slightly wider than the original closed mouth at about 1.1x width, "
        "slim oval opening about 0.25x as tall as it is wide, showing a hint of upper teeth without stretching across the cheeks)"
    ),
}

EXPRESSION_PROMPTS: dict[str, str] = {
    "smile": "gentle happy smile with subtly upturned mouth corners, slightly softened happy lower eyelids, and light rosy inner-cheek blush (keep face contour, cheeks outline, and jawline 100% unchanged)",
    "surprised": "surprised expression with raised eyebrows, slightly widened eyes, and a compact oval surprised mouth (keep face contour and jawline 100% unchanged)",
    "shy": "shy bashful expression with soft rosy blush on the inner cheeks, slightly softened eyebrows, and a small bashful smile (keep face contour and jawline 100% unchanged)",
    "angry": "playfully annoyed/angry expression with furrowed angled eyebrows and a small firm frown (keep face contour and jawline 100% unchanged)",
    "sad": "gentle sad/empathetic expression with slightly upturned inner eyebrows and a soft small downturned mouth (keep face contour and jawline 100% unchanged)",
}

EXPRESSION_PRESETS: dict[str, tuple[str, ...]] = {
    "none": (),
    "standard": ("smile", "surprised"),
    "full": ("smile", "surprised", "shy", "angry", "sad"),
}

def build_base_portrait_prompt(
    user_prompt: str,
    *,
    style: str = "anime",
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
            "Preserve the reference subject's original identity, recognizable features, colours, headwear, accessories, outfit, and vibe in the target art style."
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
        "Edit ONLY the inner facial expression (eyebrows, eyelids/eyes, mouth, and optional subtle inner-cheek blush) inside the attached character image. "
        "Do NOT alter, move, widen, shrink, puff, or reshape the face contour, cheeks outline, chin, jawline, ears, head size, hair, headwear, neck, clothes, "
        "lighting, or solid #00B140 green background—every pixel along the head outline, jawline, ears, hair, and clothing must stay 100% pixel-identical. "
        f"New expression: {desc}. Match the exact drawing style, line weight, and shading of the original."
    )
