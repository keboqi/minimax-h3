"""Create `.bcpuppet` virtual host packages using Ideogram 4.6 Dev (T2I/I2I base + pixel-aligned edits + slicer)."""

from __future__ import annotations

from datetime import datetime, timezone
import io
import json
from pathlib import Path
import shutil
from typing import Any, Callable
import uuid
import zipfile

import numpy as np
from PIL import Image, ImageOps

from h3_app.catalog import QWEN_EDIT_SIZE_MANUAL
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.generation.fibo2 import generate_fibo2
from h3_app.generation.flux3 import generate_flux3
from h3_app.generation.gpt_image import GptImageRequest, generate_gpt_image
from h3_app.generation.hosted_image import generate_hosted_image
from h3_app.generation.ideogram46 import generate_ideogram46
from h3_app.generation.moss_image import generate_moss_image
from h3_app.generation.qwen import generate_qwen_image21
from h3_app.generation.requests import (
    Fibo2Request,
    Flux3Request,
    Ideogram46Request,
    MossImageRequest,
    QwenImage21Request,
)
from h3_app.gpt_image import DEFAULT_GPT_IMAGE_MODEL, GPT_IMAGE_QUALITY, gpt_image_credentials
from h3_app.hosted_image import HOSTED_IMAGE_PROVIDERS, MAI_IMAGE, NANO_BANANA, hosted_image_endpoint
from h3_app.podcast import avatars as podcast_avatars
from h3_app.podcast import haru_serving
from h3_app.podcast.schema import atomic_write_json
from h3_models import QWEN_IMAGE21_MODEL_CHOICES, QWEN_IMAGE21_TEXT_ENCODER_CHOICES

BASE_IMAGE_MODELS: dict[str, dict[str, Any]] = {
    "qwen_image21": {
        "label": "Qwen Image 2.1 (GPU · T2I & I2I)",
        "family": "qwen_image21",
        "supports_i2i": True,
        "requires_gpu": True,
    },
    "flux3": {
        "label": "FLUX 3 Klein (GPU · T2I & I2I)",
        "family": "flux3",
        "supports_i2i": True,
        "requires_gpu": True,
    },
    "ideogram46": {
        "label": "Ideogram 4.6 Dev (GPU · T2I & I2I)",
        "family": "ideogram4",
        "supports_i2i": True,
        "requires_gpu": True,
    },
    "fibo2": {
        "label": "Fibo 2.0 (GPU · T2I & I2I)",
        "family": "fibo2",
        "supports_i2i": True,
        "requires_gpu": True,
    },
    "moss_image": {
        "label": "MOSS-Image (GPU · T2I only)",
        "family": "moss_image",
        "supports_i2i": False,
        "requires_gpu": True,
    },
    "gpt_image": {
        "label": "GPT Image (API · T2I & I2I)",
        "family": "gpt_image",
        "supports_i2i": True,
        "requires_gpu": False,
    },
    "nano_banana": {
        "label": "Nano Banana (Gemini API · T2I & I2I)",
        "family": "nano_banana",
        "supports_i2i": True,
        "requires_gpu": False,
    },
    "mai_image": {
        "label": "MAI-Image (API · T2I & I2I)",
        "family": "mai_image",
        "supports_i2i": True,
        "requires_gpu": False,
    },
}
DEFAULT_BASE_IMAGE_MODEL = "qwen_image21"

EDIT_IMAGE_MODELS: dict[str, dict[str, Any]] = {
    "ideogram46": {
        "label": "Ideogram 4.6 Dev (GPU · Snapback)",
        "family": "ideogram4",
        "requires_gpu": True,
    },
    "nano_banana": {
        "label": "Nano Banana (Gemini API)",
        "family": "nano_banana",
        "requires_gpu": False,
    },
    "gpt_image": {
        "label": "GPT Image (API)",
        "family": "gpt_image",
        "requires_gpu": False,
    },
    "mai_image": {
        "label": "MAI-Image (API)",
        "family": "mai_image",
        "requires_gpu": False,
    },
}
DEFAULT_EDIT_IMAGE_MODEL = "ideogram46"


def image_model_available(model_key: str, *, gpu_available: bool) -> bool:
    """Return True if a base or edit image model can run in the current runtime."""
    spec = BASE_IMAGE_MODELS.get(model_key) or EDIT_IMAGE_MODELS.get(model_key)
    if not spec:
        return False
    if spec.get("requires_gpu", True):
        return bool(gpu_available)
    if model_key == "gpt_image":
        return bool(gpt_image_credentials().endpoints())
    if model_key in (NANO_BANANA, MAI_IMAGE):
        return hosted_image_endpoint(model_key) is not None
    return False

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


def resolve_avatar_style(style: str = "anime", *, custom_style: str = "", custom_aspect: str = "2:3") -> tuple[str, dict[str, Any]]:
    """Resolve a style preset (or custom style + aspect ratio) into `(style_key, style_spec)`."""
    raw = str(style or "anime").strip().lower()
    key = _STYLE_ALIASES.get(raw, raw)
    if key not in AVATAR_STYLES:
        key = "anime"
    spec = dict(AVATAR_STYLES[key])
    if key == "custom":
        aspect = str(custom_aspect or "2:3").strip()
        if aspect == "1:1":
            spec["width"] = 1024
            spec["height"] = 1024
            spec["profile_id"] = "flat_half"
            spec["framing_prompt"] = (
                "Square 1:1 head-and-shoulders bust portrait, head taking about 48% of the image height, cut cleanly below the shoulders, "
                "generous solid green margin above the head/hat."
            )
        else:
            spec["width"] = 1024
            spec["height"] = 1536
            spec["profile_id"] = "anime_half"
            spec["framing_prompt"] = (
                "Vertical 2:3 half-body bust portrait from above the top of the head down to the chest/waist, head occupying the upper ~42% of the frame, "
                "generous solid green margin above the head/hat."
            )
        clean_custom = " ".join(str(custom_style or "").split()).strip()
        if clean_custom:
            spec["style_prompt"] = f"Art style: {clean_custom}. Clean readable silhouette and even studio lighting."
            spec["i2i_lead"] = (
                f"Redraw the exact subject from the attached reference image in this exact art style: {clean_custom} "
                "(keeping the subject's original identity, anatomy, and traits unchanged)."
            )
    return key, spec

BASE_RIG_SYSTEM_PROMPT = (
    "2D virtual podcast host character sheet for Live2D/puppet rigging (NOT a photo). "
    "Strictly facing the camera straight on, head centered and upright (zero head tilt or 3/4 turn). "
    "Leave clean background margin above the top of the head, hair, or hat so nothing is cropped. "
    "Both eyes fully open looking directly at the viewer with clear white sclera visible around the irises. "
    "Both eyebrows clearly visible with bangs ending at or above the eyebrows—nothing covering the eyes, face, or neck. "
    "Neutral relaxed expression with a small, short closed horizontal mouth line (no wide grin or upturned smile corners). "
    "Plain uniform solid chroma-key green (#00B140) background with zero gradients, zero shadows on the background, no text, no microphone, no props."
)

PARTMAP_PROMPT = (
    "Turn the attached character image into a flat colour-coded segmentation map of its parts, for a puppet rig. "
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
_PART_RGB = np.array([p[1] for p in _PART_PALETTE], dtype=np.float32)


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
    parts.append(st["framing_prompt"])
    parts.append(BASE_RIG_SYSTEM_PROMPT)
    if desc:
        parts.append(f"Character details: {desc}")
    elif not has_reference:
        parts.append("Character details: friendly podcast host in casual studio attire.")
    return " ".join(parts)


def _mouth_edit_prompt(desc: str) -> str:
    return (
        "Edit ONLY the mouth inside the attached character image. "
        "Do NOT alter, move, reshape, or re-shade the face, cheeks, chin, jawline, nose, eyes, eyebrows, hair, headwear, clothes, "
        "skin colour, outlines, lighting, or solid #00B140 green background—every pixel outside the mouth itself must stay 100% pixel-identical. "
        "Keep the mouth centered on the exact same spot as the original closed mouth. "
        f"New mouth: {desc}. Match the exact drawing style, line weight, and shading of the original."
    )


def _expression_edit_prompt(desc: str) -> str:
    return (
        "Edit ONLY the inner facial expression (eyebrows, eyelids/eyes, mouth, and optional subtle inner-cheek blush) inside the attached character image. "
        "Do NOT alter, move, widen, shrink, puff, or reshape the face contour, cheeks outline, chin, jawline, ears, head size, hair, headwear, neck, clothes, "
        "lighting, or solid #00B140 green background—every pixel along the head outline, jawline, ears, hair, and clothing must stay 100% pixel-identical. "
        f"New expression: {desc}. Match the exact drawing style, line weight, and shading of the original."
    )


def _draft_dir(avatar_root: Path, draft_id: str) -> Path:
    clean = str(draft_id or "").strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        raise H3Error("Invalid avatar draft ID.")
    return (Path(avatar_root).resolve() / "_drafts" / clean).resolve()


def _consume_image_generator(gen: Any, progress: Callable[[str], None], engine_label: str) -> Path:
    final_outputs: list[str] = []
    last_status = ""
    for update in gen:
        status = getattr(update, "status", "") or ""
        if status:
            last_status = str(status)
            progress(last_status.splitlines()[0][:140])
        out_val = getattr(update, "output", None)
        if isinstance(out_val, (list, tuple)):
            final_outputs = [str(p) for p in out_val if p]
        elif isinstance(out_val, str) and out_val:
            final_outputs = [out_val]
    if not final_outputs:
        raise H3Error(last_status or f"{engine_label} did not return an image.")
    return Path(final_outputs[0]).resolve()


def _stage_reference_images(reference_images: tuple[str, ...], runtime: RuntimeConfig) -> tuple[list[str], list[Path]]:
    staged_names: list[str] = []
    staged_files: list[Path] = []
    input_dir = getattr(runtime, "input_dir", None)
    for ref in reference_images:
        src = Path(ref)
        if input_dir is not None and src.is_file():
            inp = Path(input_dir)
            inp.mkdir(parents=True, exist_ok=True)
            ext = src.suffix.lower() if src.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} else ".png"
            staged_name = f"h3_av_{uuid.uuid4().hex[:12]}{ext}"
            dst = inp / staged_name
            shutil.copy2(src, dst)
            staged_names.append(staged_name)
            staged_files.append(dst)
        else:
            staged_names.append(str(ref))
    return staged_names, staged_files


def _run_cloud_image_model(
    *,
    model_key: str,
    prompt: str,
    width: int,
    height: int,
    reference_images: tuple[str, ...],
    runtime: RuntimeConfig,
    progress: Callable[[str], None],
    is_edit: bool = False,
) -> Path:
    """Run GPT Image, Nano Banana, or MAI-Image (T2I or I2I/layer edit) without requiring local GPU."""
    spec = BASE_IMAGE_MODELS.get(model_key) or EDIT_IMAGE_MODELS.get(model_key)
    label = spec["label"] if spec else model_key

    if model_key == "gpt_image":
        gpt_w, gpt_h = (1088, 1920) if height >= width else (1920, 1088)
        tmp_padded: Path | None = None
        crop_box: tuple[int, int, int, int] | None = None
        refs = tuple(str(p) for p in reference_images if p)
        try:
            # When editing an avatar base portrait (e.g. 1024x1536 or 1024x1024) on GPT Image's fixed 1088x1920 canvas,
            # pad onto solid #00B140 green before sending and crop back the exact region afterwards to keep 1:1 alignment.
            if is_edit and len(refs) == 1 and Path(refs[0]).is_file():
                with Image.open(refs[0]) as src_im:
                    rgb_src = src_im.convert("RGB")
                    bw, bh = rgb_src.size
                    if bw <= gpt_w and bh <= gpt_h:
                        ox = (gpt_w - bw) // 2
                        oy = gpt_h - bh
                        canvas = Image.new("RGB", (gpt_w, gpt_h), (0, 177, 64))
                        canvas.paste(rgb_src, (ox, oy))
                        tmp_padded = runtime.output_dir / f".h3_av_gptpad_{uuid.uuid4().hex[:10]}.png"
                        tmp_padded.parent.mkdir(parents=True, exist_ok=True)
                        canvas.save(tmp_padded, "PNG")
                        refs = (str(tmp_padded),)
                        crop_box = (ox, oy, ox + bw, oy + bh)
            req = GptImageRequest(
                prompt=prompt,
                models=(DEFAULT_GPT_IMAGE_MODEL,),
                quality=GPT_IMAGE_QUALITY,
                width=gpt_w,
                height=gpt_h,
                batch_count=1,
                reference_images=refs,
            )
            gen = generate_gpt_image(req, runtime)
            out_path = _consume_image_generator(gen, progress, label)
            if crop_box is not None:
                with Image.open(out_path) as out_im:
                    out_rgb = out_im.convert("RGB")
                    if out_rgb.size == (gpt_w, gpt_h):
                        cropped = out_rgb.crop(crop_box)
                        cropped.save(out_path, "PNG")
            return out_path
        finally:
            if tmp_padded is not None:
                tmp_padded.unlink(missing_ok=True)

    if model_key in (NANO_BANANA, MAI_IMAGE):
        provider = HOSTED_IMAGE_PROVIDERS[model_key]
        aspect = "1:1" if width == height else ("2:3" if height > width else "3:2")
        gen = generate_hosted_image(
            model_key,
            provider.default_model,
            "1K",
            1,
            prompt,
            [str(p) for p in reference_images if p],
            runtime,
            aspect_ratio=aspect,
        )
        return _consume_image_generator(gen, progress, label)

    raise H3Error(f"Unsupported cloud image model '{model_key}'.")


def _run_base_image_model(
    *,
    base_model: str,
    prompt: str,
    width: int,
    height: int,
    reference_images: tuple[str, ...],
    seed: int,
    steps: int,
    services: Any,
    runtime: RuntimeConfig,
    progress: Callable[[str], None],
) -> Path:
    model_key = base_model if base_model in BASE_IMAGE_MODELS else DEFAULT_BASE_IMAGE_MODEL
    spec = BASE_IMAGE_MODELS[model_key]
    if reference_images and not spec["supports_i2i"]:
        raise H3Error(f"{spec['label']} does not support reference images (I2I). Clear the reference image or pick an I2I-capable model.")

    if not spec.get("requires_gpu", True):
        return _run_cloud_image_model(
            model_key=model_key,
            prompt=prompt,
            width=width,
            height=height,
            reference_images=reference_images,
            runtime=runtime,
            progress=progress,
            is_edit=False,
        )

    staged_names, staged_files = _stage_reference_images(reference_images, runtime)
    prog_cb = lambda _p=None, desc="", **_kw: progress(str(desc)) if desc else None
    try:
        if model_key == "qwen_image21":
            q_model = next(iter(QWEN_IMAGE21_MODEL_CHOICES.keys()))
            q_te = next(iter(QWEN_IMAGE21_TEXT_ENCODER_CHOICES.keys()))
            req = QwenImage21Request(
                mode="Image edit" if staged_names else "Text to image",
                model_choice=q_model,
                text_encoder_choice=q_te,
                prompt=prompt,
                negative_prompt="photorealistic, real photo, 3d render, blurry, cropped head, tilted head, text, watermark",
                reference_images=tuple(staged_names),
                width=width,
                height=height,
                reference_resolution=1024,
                match_input_size=False,
                seed=seed,
                steps=20,
                cfg=4.0,
                sampler_name="euler",
                scheduler="simple",
                cache_device="cpu",
                cache_dtype="auto",
                attention_backend="auto",
            )
            gen = generate_qwen_image21(req, services, runtime, progress=prog_cb)
        elif model_key == "flux3":
            req = Flux3Request(
                prompt=prompt,
                reference_images=tuple(staged_names),
                width=width,
                height=height,
                edit_size=QWEN_EDIT_SIZE_MANUAL,
                seed=seed,
                steps=16,
                expand_prompt=False,
            )
            gen = generate_flux3(req, services, runtime, progress=prog_cb)
        elif model_key == "fibo2":
            req = Fibo2Request(
                prompt=prompt,
                reference_images=tuple(staged_names),
                width=width,
                height=height,
                edit_size=QWEN_EDIT_SIZE_MANUAL,
                seed=seed,
                steps=24,
            )
            gen = generate_fibo2(req, services, runtime, progress=prog_cb)
        elif model_key == "moss_image":
            req = MossImageRequest(
                prompt=prompt,
                width=width,
                height=height,
                seed=seed,
                steps=8,
            )
            gen = generate_moss_image(req, services, runtime, progress=prog_cb)
        else:
            req = Ideogram46Request(
                prompt=prompt,
                reference_images=tuple(staged_names),
                width=width,
                height=height,
                edit_size=QWEN_EDIT_SIZE_MANUAL,
                seed=seed,
                steps=max(6, min(30, int(steps or 12))),
                magic_prompt=False,
                snapback=False,
            )
            gen = generate_ideogram46(req, services, runtime, progress=prog_cb)
        return _consume_image_generator(gen, progress, spec["label"])
    finally:
        for f in staged_files:
            f.unlink(missing_ok=True)


def _run_ideogram_edit(
    *,
    prompt: str,
    width: int,
    height: int,
    reference_images: tuple[str, ...],
    snapback: bool,
    seed: int,
    steps: int,
    services: Any,
    runtime: RuntimeConfig,
    progress: Callable[[str], None],
    force_manual_size: bool = False,
) -> Path:
    staged_names, staged_files = _stage_reference_images(reference_images, runtime)
    try:
        req = Ideogram46Request(
            prompt=prompt,
            reference_images=tuple(staged_names),
            width=width,
            height=height,
            edit_size=QWEN_EDIT_SIZE_MANUAL if (force_manual_size or not staged_names) else "Match first image size",
            seed=seed,
            steps=steps,
            magic_prompt=False,
            snapback=snapback,
        )
        gen = generate_ideogram46(
            req,
            services,
            runtime,
            progress=lambda _p=None, desc="", **_kw: progress(str(desc)) if desc else None,
        )
        return _consume_image_generator(gen, progress, "Ideogram 4.6 Dev")
    finally:
        for f in staged_files:
            f.unlink(missing_ok=True)


def _run_layer_edit(
    *,
    edit_model: str,
    prompt: str,
    width: int,
    height: int,
    reference_images: tuple[str, ...],
    snapback: bool,
    seed: int,
    steps: int,
    services: Any,
    runtime: RuntimeConfig,
    progress: Callable[[str], None],
) -> Path:
    model_key = edit_model if edit_model in EDIT_IMAGE_MODELS else DEFAULT_EDIT_IMAGE_MODEL
    spec = EDIT_IMAGE_MODELS[model_key]
    if not spec.get("requires_gpu", True):
        return _run_cloud_image_model(
            model_key=model_key,
            prompt=prompt,
            width=width,
            height=height,
            reference_images=reference_images,
            runtime=runtime,
            progress=progress,
            is_edit=True,
        )
    return _run_ideogram_edit(
        prompt=prompt,
        width=width,
        height=height,
        reference_images=reference_images,
        snapback=snapback,
        seed=seed,
        steps=steps,
        services=services,
        runtime=runtime,
        progress=progress,
    )


def generate_base_avatar(
    *,
    avatar_root: Path,
    user_prompt: str,
    style: str = "anime",
    custom_style: str = "",
    custom_aspect: str = "2:3",
    base_model: str = DEFAULT_BASE_IMAGE_MODEL,
    reference_image_path: Path | None = None,
    seed: int = -1,
    steps: int = 12,
    services: Any,
    runtime: RuntimeConfig,
    project: dict[str, Any] | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    """Generate a front-facing virtual host base portrait with the chosen image model (T2I or I2I)."""
    style_key, st = resolve_avatar_style(style, custom_style=custom_style, custom_aspect=custom_aspect)
    model_key = base_model if base_model in BASE_IMAGE_MODELS else DEFAULT_BASE_IMAGE_MODEL
    if project is not None and BASE_IMAGE_MODELS[model_key].get("requires_gpu", True):
        haru_serving.evict_haru_server(config=haru_serving.HaruServerConfig.from_project(project), report=report)

    draft_id = f"avd_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    ddir = _draft_dir(avatar_root, draft_id)
    ddir.mkdir(parents=True, exist_ok=True)

    refs: tuple[str, ...] = ()
    if reference_image_path is not None and Path(reference_image_path).is_file():
        ref_copy = ddir / f"ref{Path(reference_image_path).suffix.lower() or '.png'}"
        shutil.copy2(reference_image_path, ref_copy)
        refs = (str(ref_copy),)

    full_prompt = build_base_portrait_prompt(
        user_prompt,
        style=style_key,
        custom_style=custom_style,
        custom_aspect=custom_aspect,
        has_reference=bool(refs),
    )
    model_label = BASE_IMAGE_MODELS[model_key]["label"]
    report(f"Generating base portrait with {model_label}…")
    out_path = _run_base_image_model(
        base_model=model_key,
        prompt=full_prompt,
        width=st["width"],
        height=st["height"],
        reference_images=refs,
        seed=seed,
        steps=max(6, min(30, int(steps or 12))),
        services=services,
        runtime=runtime,
        progress=report,
    )
    base_png = ddir / "base.png"
    with Image.open(out_path) as im:
        rgb_im = im.convert("RGB")
        # Never stretch/distort aspect ratio: fit inside target canvas and pad with corner bg color if needed.
        if rgb_im.size != (st["width"], st["height"]):
            arr = np.asarray(rgb_im, dtype=np.uint8)
            corner_bg = tuple(int(v) for v in np.median(arr[:8, :8].reshape(-1, 3), axis=0))
            canvas = Image.new("RGB", (st["width"], st["height"]), corner_bg)
            rgb_im = ImageOps.contain(rgb_im, canvas.size, Image.Resampling.LANCZOS)
            ox = (st["width"] - rgb_im.width) // 2
            oy = st["height"] - rgb_im.height  # bottom-align bust to canvas bottom edge
            canvas.paste(rgb_im, (ox, oy))
            rgb_im = canvas
        rgb_im.save(base_png, "PNG")
    # Save a chroma-keyed transparent RGBA preview so the UI never shows the raw green screen.
    base_arr = np.asarray(Image.open(base_png).convert("RGB"), dtype=np.uint8)
    prev_rgb, prev_alpha = _chroma_key_rgba(base_arr)
    Image.fromarray(np.dstack([prev_rgb, prev_alpha]), mode="RGBA").save(ddir / "base_preview.png", "PNG")

    meta = {
        "draft_id": draft_id,
        "style": style_key,
        "base_model": model_key,
        "width": st["width"],
        "height": st["height"],
        "user_prompt": user_prompt,
        "full_prompt": full_prompt,
        "has_reference": bool(refs),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    atomic_write_json(ddir / "draft.json", meta)
    return meta


def import_base_avatar_image(
    *,
    avatar_root: Path,
    image_path: str | Path,
    style: str = "anime",
    custom_aspect: str = "2:3",
    source_label: str = "upload",
) -> dict[str, Any]:
    """Import an existing image (uploaded or selected from Media) as a Step 1 base portrait draft.

    Preserves aspect ratio (bottom-aligned, never stretched). If the input already has a transparent
    background, preserves its alpha for `base_preview.png` and composites it onto solid `#00B140`
    chroma-key green for `base.png` so Ideogram 4.6 Dev Snapback layer edits stay clean.
    """
    src = Path(image_path)
    if not src.is_file():
        raise H3Error("Selected base image file was not found.")
    style_key, st = resolve_avatar_style(style, custom_aspect=custom_aspect)
    tw, th = st["width"], st["height"]

    draft_id = f"avd_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    ddir = _draft_dir(avatar_root, draft_id)
    ddir.mkdir(parents=True, exist_ok=True)

    try:
        with Image.open(src) as raw_im:
            rgba_im = raw_im.convert("RGBA")
    except Exception as exc:
        raise H3Error(f"Could not read image file: {exc}") from exc

    # Aspect-preserving fit inside target canvas, bottom-aligned (never stretched).
    rgba_im = ImageOps.contain(rgba_im, (tw, th), Image.Resampling.LANCZOS)
    ox = (tw - rgba_im.width) // 2
    oy = th - rgba_im.height

    alpha_arr = np.asarray(rgba_im.getchannel("A"), dtype=np.uint8)
    has_transparency = bool(np.mean(alpha_arr < 240) > 0.05)

    base_png = ddir / "base.png"
    preview_png = ddir / "base_preview.png"
    if has_transparency:
        preview_canvas = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        preview_canvas.paste(rgba_im, (ox, oy))
        preview_canvas.save(preview_png, "PNG")

        green_canvas = Image.new("RGBA", (tw, th), (0, 177, 64, 255))
        green_canvas.alpha_composite(preview_canvas)
        green_canvas.convert("RGB").save(base_png, "PNG")
    else:
        rgb_im = rgba_im.convert("RGB")
        if rgb_im.size != (tw, th):
            arr = np.asarray(rgb_im, dtype=np.uint8)
            corner_bg = tuple(int(v) for v in np.median(arr[:8, :8].reshape(-1, 3), axis=0))
            canvas = Image.new("RGB", (tw, th), corner_bg)
            canvas.paste(rgb_im, (ox, oy))
            rgb_im = canvas
        rgb_im.save(base_png, "PNG")
        base_arr = np.asarray(rgb_im, dtype=np.uint8)
        prev_rgb, prev_alpha = _chroma_key_rgba(base_arr)
        Image.fromarray(np.dstack([prev_rgb, prev_alpha]), mode="RGBA").save(preview_png, "PNG")

    meta = {
        "draft_id": draft_id,
        "style": style_key,
        "base_model": source_label,
        "width": tw,
        "height": th,
        "user_prompt": "",
        "full_prompt": "",
        "has_reference": False,
        "source_name": src.name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    atomic_write_json(ddir / "draft.json", meta)
    return meta


# ---------------------------------------------------------------------------
# Pure Python/NumPy/Pillow `.bcpuppet` Slicer & Packer
# ---------------------------------------------------------------------------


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

    # Candidate background: close to corner color OR green-dominant shadow/glow when bg is green.
    # Because bg_mask is border-connected flood-fill, catching dark green ambient glow/vignette
    # outside the character's dark outline never punches out green eyes or clothes inside the character.
    bg_is_green = bool(bg[1] > max(bg[0], bg[2]) + 25.0)
    green_dom = g - np.maximum(r, b)
    cand = dist < 82.0
    if bg_is_green:
        cand = cand | ((green_dom > 12.0) & (g > 28.0) & (dist < 195.0))

    # Flood-fill connected background starting from all border candidate pixels (C-fast via scipy if available).
    try:
        from scipy import ndimage

        labeled, _ = ndimage.label(cand)
        border_labels = np.unique(
            np.concatenate([labeled[0, :], labeled[h - 1, :], labeled[:, 0], labeled[:, w - 1]])
        )
        border_labels = border_labels[border_labels > 0]
        bg_mask = np.isin(labeled, border_labels) if len(border_labels) else np.zeros((h, w), dtype=bool)
    except Exception:
        bg_mask = np.zeros((h, w), dtype=bool)
        q: deque[tuple[int, int]] = deque()
        for x in range(w):
            if cand[0, x] and not bg_mask[0, x]:
                bg_mask[0, x] = True
                q.append((0, x))
            if cand[h - 1, x] and not bg_mask[h - 1, x]:
                bg_mask[h - 1, x] = True
                q.append((h - 1, x))
        for y in range(1, h - 1):
            if cand[y, 0] and not bg_mask[y, 0]:
                bg_mask[y, 0] = True
                q.append((y, 0))
            if cand[y, w - 1] and not bg_mask[y, w - 1]:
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


def _classify_partmap(partmap_rgb: np.ndarray, fg_mask: np.ndarray) -> dict[str, np.ndarray]:
    """Assign each foreground pixel to its nearest color-coded anatomical part."""
    flat = partmap_rgb.reshape(-1, 3).astype(np.float32)
    # Squared Euclidean distance to each palette centroid
    dists = np.sum((flat[:, None, :] - _PART_RGB[None, :, :]) ** 2, axis=2)
    labels = np.argmin(dists, axis=1).reshape(partmap_rgb.shape[:2])
    out: dict[str, np.ndarray] = {}
    for idx, name in enumerate(_PART_NAMES):
        out[name] = fg_mask & (labels == idx)
    return out


def _bbox_of(mask: np.ndarray, pad: int = 4) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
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
    from PIL import ImageFilter

    im = Image.fromarray((mask_bool.astype(np.uint8) * 255), mode="L")
    return np.asarray(im.filter(ImageFilter.MaxFilter(size=size)), dtype=np.uint8) > 127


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
) -> tuple[bytes, bytes]:
    """Slice pixel-aligned base + partmap + edits into a valid `.bcpuppet` ZIP + `.webp` thumbnail."""
    base_im = Image.open(base_path).convert("RGB")
    cw, ch = base_im.size
    base_rgb = np.asarray(base_im, dtype=np.uint8)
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
    lids_rgb = _load_aligned(lids_path)

    base_rgb, fg_alpha = _chroma_key_rgba(base_rgb)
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
    face_core_m = _largest_component(face_skin_m | eyes_all_m | mouth_m)
    face_pixels = int(np.count_nonzero(face_core_m))
    if np.count_nonzero(face_core_m & parts["face"]) < max(16, cw * ch * 0.0001):
        raise H3Error("No usable face in the segmentation map. Regenerate the partmap layer.")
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

    # 3. Head / Face (`face.png`): built directly from `base_rgb` for ALL head/hair/hat/brow pixels above neck_y!
    #    Guarantees Invariant #1: at neutral rest, the head, hairline, temples, face width, and bangs are
    #    100% pixel-identical to `base.png` (never corrupted by `bald.png` artifacts or anti-aliased `partmap` seams).
    head_full_m = (fg_mask & (yy <= int(neck_y + 6)) & (~body_m) & (~hanging_back_hair_m)) | face_core_m | front_hair_m | side_hair_m
    face_box_full = _bbox_of(head_full_m, pad=4) or face_box
    face_a = np.minimum(fg_alpha, _feather_mask(head_full_m, 1))
    _add_layer("face", "textures/face.png", base_rgb, face_a, face_box_full, group="head", depth=0.0)

    # 4. Left & Right Eyes (strictly anchored to each eye's iris + Snapback diff(base, lids) so stray
    #    black outline pixels on hair/ears/chin NEVER blow up eye_L/eye_R boxes!)
    base_f = base_rgb.astype(np.float32)
    lids_diff = np.mean(np.abs(lids_rgb.astype(np.float32) - base_f), axis=2)
    upper_face_gate = face_core_m & (yy >= int(hy - 8)) & (yy <= int(head_cy + head_ry * 0.45))
    lids_changed_all = (lids_diff > 16.0) & upper_face_gate
    eye_boxes: list[tuple[int, int, int, int]] = []
    eye_areas: list[int] = []

    for side, side_mask in (("L", xx < head_cx), ("R", xx >= head_cx)):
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
        pm_eye_m = (sclera_m | iris_m | lashes_m) & eye_gate
        e_m = (diff_eye_m & eye_gate) if int((diff_eye_m & eye_gate).sum()) >= 36 else pm_eye_m
        if not np.any(e_m):
            e_m = pm_eye_m
        e_box = _bbox_of(e_m | pm_eye_m, pad=10)
        if not e_box:
            continue
        eye_boxes.append(e_box)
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
                    "range": [round(max(6.0, ew * 0.14), 1), round(max(4.0, eh * 0.10), 1)],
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
            loaded_mouths[vname] = _load_aligned(mouth_paths[vname])

    m_seed_m = _largest_component(mouth_m & face_core_m)
    if not np.any(m_seed_m):
        warnings.append("Mouth position was estimated. Check lip alignment and the partmap.")
        m_seed_m = np.zeros((ch, cw), dtype=bool)
        m_seed_m[int(head_cy + head_ry * 0.45) : int(head_cy + head_ry * 0.68), int(head_cx - head_rx * 0.20) : int(head_cx + head_rx * 0.20)] = True

    seed_box = _bbox_of(m_seed_m, pad=0)
    m_cx = (seed_box[0] + seed_box[2] * 0.5) if seed_box else head_cx
    m_cy = (seed_box[1] + seed_box[3] * 0.5) if seed_box else (head_cy + head_ry * 0.56)
    if abs(m_cx - head_cx) > hw * 0.28 or not hy + hh * 0.45 < m_cy < hy + hh * 0.97:
        warnings.append("Mouth appears outside the lower center of the face. Check the partmap.")

    mouth_gate = (
        face_core_m
        & (~eyes_all_m)
        & (~hair_all_m)
        & (np.abs(xx - m_cx) <= max(44.0, head_rx * 0.42))
        & (yy >= int(m_cy - max(18.0, head_ry * 0.14)))
        & (yy <= int(min(neck_y - 4.0, m_cy + max(28.0, head_ry * 0.24))))
    )
    m_union_m = m_seed_m.copy()
    motion: dict[str, int] = {}
    drifting: list[str] = []
    for vname, m_rgb in loaded_mouths.items():
        if vname == "closed":
            continue
        diff_base = np.mean(np.abs(m_rgb.astype(np.float32) - base_f), axis=2)
        changed_mouth = (diff_base > 16.0) & mouth_gate
        motion[vname] = int(np.count_nonzero(changed_mouth))
        if np.count_nonzero((diff_base > 32) & face_core_m & ~mouth_gate) > face_pixels * 0.15:
            drifting.append(vname)
        m_union_m |= changed_mouth

    min_motion = max(4, face_pixels * 0.0002)
    if max(motion.values(), default=0) < min_motion:
        raise H3Error("No visible mouth movement. Check the partmap and regenerate the open mouth layer.")
    weak = [v for v in viseme_order[1:] if motion.get(v, 0) < min_motion]
    if weak:
        warnings.append(f"Missing or nearly static mouth frames ({', '.join(weak)}). Check these speech poses.")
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
        m_alpha_full = np.minimum(m_alpha_full, fg_alpha)

        frame_files: list[str] = []
        viseme_names: list[str] = []
        for vname in viseme_order:
            src_rgb = loaded_mouths.get(vname)
            if src_rgb is None:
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
    expr_face_gate = face_core_m & (~hair_all_m)
    try:
        from scipy import ndimage

        eroded_face = ndimage.binary_erosion(face_core_m, iterations=5)
        if int(eroded_face.sum()) >= 200:
            expr_face_gate = eroded_face & (~hair_all_m)
    except Exception:
        pass

    expressions_meta: list[dict[str, Any]] = []
    expr_items = expression_paths or {}
    for eid, epath in expr_items.items():
        if not Path(epath).is_file():
            continue
        er_rgb = _load_aligned(Path(epath))
        er_f = er_rgb.astype(np.float32)
        er_green_dom = er_f[:, :, 1] - np.maximum(er_f[:, :, 0], er_f[:, :, 2])
        diff = np.mean(np.abs(er_f - base_f), axis=2)
        changed = (diff > 14.0) & expr_face_gate & (er_green_dom < 28.0)
        if not np.any(changed):
            warnings.append(f"Expression '{eid}' has no visible facial changes. Regenerate its source layer.")
        ebox = _bbox_of(changed, pad=8) or face_box
        patch_a = np.minimum(_feather_mask(_dilate_mask(changed, 7), 3), fg_alpha)
        tex_main = f"textures/expr_{eid}.png"
        textures[tex_main] = _crop_rgba_png(er_rgb, patch_a, ebox)
        # Talk variant blanks out BOTH the neutral mouth box AND any wider expression mouth corners
        # (per BaoCut puppet-format-spec.md §2.3: when an expression draws a wider mouth than neutral,
        # the entire expression mouth must be blanked in `talk` so speaking visemes never collide with smile corners).
        talk_a = patch_a.copy()
        if m_box_base:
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
        layers.append({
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
        })
        expressions_meta.append({"id": eid, "label": {"en": eid.title()}})

    # 7. Front hair / side hair (kept cleanly synced with base_rgb head; no bald scalp exposed underneath)
    sh_box = _bbox_of(side_hair_m & (~face_core_m), pad=4)
    if sh_box:
        sh_a = np.minimum(fg_alpha, _feather_mask(side_hair_m & (~face_core_m), 1))
        _add_layer("side_hair", "textures/side_hair.png", base_rgb, sh_a, sh_box, group="hair_side", depth=0.06)

    fh_box = _bbox_of(front_hair_m, pad=4)
    if fh_box:
        fh_a = np.minimum(fg_alpha, _feather_mask(front_hair_m, 1))
        _add_layer("front_hair", "textures/front_hair.png", base_rgb, fh_a, fh_box, group="hair_front", depth=0.03)

    # Brows: gate strictly above the eyes so red+blue=purple boundary specks on hair/ears are excluded.
    if eye_boxes:
        ey_top = min(b[1] for b in eye_boxes)
        ey_h = max(b[3] for b in eye_boxes)
        ex_min = min(b[0] for b in eye_boxes)
        ex_max = max(b[0] + b[2] for b in eye_boxes)
        brow_gate = (
            (yy >= max(0, int(ey_top - ey_h * 0.85)))
            & (yy <= int(ey_top + 12))
            & (xx >= max(0, int(ex_min - 24)))
            & (xx <= min(cw, int(ex_max + 24)))
        )
        clean_brows_m = brows_m & brow_gate
    else:
        clean_brows_m = brows_m & face_core_m
    br_box = _bbox_of(clean_brows_m, pad=3)
    if br_box:
        br_a = np.minimum(fg_alpha, _feather_mask(clean_brows_m, 1))
        _add_layer("brows", "textures/brows.png", base_rgb, br_a, br_box, group="head", depth=0.0)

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
        "rig": {"neck": {"twist": 0.5}},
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


def build_puppet_from_draft(
    *,
    avatar_store: podcast_avatars.PodcastAvatarStore,
    draft_id: str,
    name: str,
    expression_preset: str = "standard",
    edit_model: str = DEFAULT_EDIT_IMAGE_MODEL,
    snapback: bool = True,
    seed: int = -1,
    steps: int = 12,
    services: Any,
    runtime: RuntimeConfig,
    project: dict[str, Any] | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    """Run layer edit sequence on a generated base portrait and pack into `.bcpuppet`."""
    ddir = _draft_dir(avatar_store.root, draft_id)
    meta_path = ddir / "draft.json"
    base_png = ddir / "base.png"
    if not meta_path.is_file() or not base_png.is_file():
        raise H3Error("Avatar draft not found. Generate a base portrait first.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    style = str(meta.get("style") or "anime")
    cw = int(meta.get("width") or 1024)
    ch = int(meta.get("height") or 1536)
    exprs = EXPRESSION_PRESETS.get(expression_preset, EXPRESSION_PRESETS["standard"])
    edit_key = edit_model if edit_model in EDIT_IMAGE_MODELS else DEFAULT_EDIT_IMAGE_MODEL
    edit_spec = EDIT_IMAGE_MODELS[edit_key]

    if project is not None and edit_spec.get("requires_gpu", True):
        haru_serving.evict_haru_server(config=haru_serving.HaruServerConfig.from_project(project), report=report)

    total_edits = 3 + len(MOUTH_PROMPTS) + len(exprs)
    step_num = 0
    eff_steps = max(6, min(30, int(steps or 12)))

    def _next_edit(label: str, prompt: str, target_name: str, *, snapback: bool) -> Path:
        nonlocal step_num
        step_num += 1
        report(f"[{step_num}/{total_edits}] {edit_spec['label']}: {label}…")
        out_p = _run_layer_edit(
            edit_model=edit_key,
            prompt=prompt,
            width=cw,
            height=ch,
            reference_images=(str(base_png),),
            snapback=snapback,
            seed=seed,
            steps=eff_steps,
            services=services,
            runtime=runtime,
            progress=lambda _m: None,
        )
        dst = ddir / target_name
        shutil.copy2(out_p, dst)
        return dst

    use_snapback = bool(snapback)
    partmap_png = _next_edit("segmentation map (partmap)", PARTMAP_PROMPT, "partmap.png", snapback=False)
    bald_png = _next_edit("bald head inpaint", BALD_PROMPT, "bald.png", snapback=use_snapback)
    lids_png = _next_edit("closed eyelids (blink)", LIDS_PROMPT, "lids.png", snapback=use_snapback)

    mouth_paths: dict[str, Path] = {}
    for mkey, mdesc in MOUTH_PROMPTS.items():
        mouth_paths[mkey] = _next_edit(f"mouth ({mkey})", _mouth_edit_prompt(mdesc), f"mouth_{mkey}.png", snapback=use_snapback)

    expr_paths: dict[str, Path] = {}
    for ek in exprs:
        edesc = EXPRESSION_PROMPTS.get(ek)
        if edesc:
            expr_paths[ek] = _next_edit(f"expression ({ek})", _expression_edit_prompt(edesc), f"expr_{ek}.png", snapback=use_snapback)

    report("Slicing layers & packing .bcpuppet archive…")
    display_name = " ".join(str(name or "AI Host").split())[:60] or "AI Host"
    puppet_bytes, thumb_webp = slice_and_pack_bcpuppet(
        name=display_name,
        style=style,
        base_path=base_png,
        partmap_path=partmap_png,
        bald_path=bald_png,
        lids_path=lids_png,
        mouth_paths=mouth_paths,
        expression_paths=expr_paths,
    )
    entry = avatar_store.import_custom_bcpuppet(f"{display_name}.bcpuppet", puppet_bytes, display_name=display_name)
    # Save crisp transparent WebP thumbnail beside custom .bcpuppet
    (avatar_store.custom_dir / f"{entry['id']}.webp").write_bytes(thumb_webp)
    # Persist raw edit sources alongside the custom avatar so individual layers can be regenerated later
    _save_avatar_sources(
        avatar_store=avatar_store,
        avatar_id=entry["id"],
        style=style,
        width=cw,
        height=ch,
        snapback=use_snapback,
        steps=eff_steps,
        base_path=base_png,
        partmap_path=partmap_png,
        bald_path=bald_png,
        lids_path=lids_png,
        mouth_paths=mouth_paths,
        expression_paths=expr_paths,
    )
    entry["has_sources"] = True
    avatar_store.prepare_small_textures(entry["id"], puppet_bytes)
    return entry


_MOUTH_LAYER_LABELS: dict[str, str] = {
    "half": "Mouth · Half-open",
    "open": "Mouth · Open (Ah)",
    "round": "Mouth · Round (Oh)",
    "wide": "Mouth · Wide (Ee)",
}


def _editable_layer_specs() -> dict[str, dict[str, Any]]:
    specs: dict[str, dict[str, Any]] = {
        "partmap": {
            "key": "partmap",
            "label": "Segmentation Map",
            "group": "core",
            "filename": "partmap.png",
            "snapback": False,
            "prompt": PARTMAP_PROMPT,
        },
        "bald": {
            "key": "bald",
            "label": "Bald Head Inpaint",
            "group": "core",
            "filename": "bald.png",
            "snapback": True,
            "prompt": BALD_PROMPT,
        },
        "lids": {
            "key": "lids",
            "label": "Closed Eyelids (Blink)",
            "group": "core",
            "filename": "lids.png",
            "snapback": True,
            "prompt": LIDS_PROMPT,
        },
    }
    for mkey, mdesc in MOUTH_PROMPTS.items():
        specs[f"mouth_{mkey}"] = {
            "key": f"mouth_{mkey}",
            "label": _MOUTH_LAYER_LABELS.get(mkey, f"Mouth · {mkey.title()}"),
            "group": "mouth",
            "filename": f"mouth_{mkey}.png",
            "snapback": True,
            "prompt": _mouth_edit_prompt(mdesc),
        }
    for ek, edesc in EXPRESSION_PROMPTS.items():
        specs[f"expr_{ek}"] = {
            "key": f"expr_{ek}",
            "label": f"Expression · {ek.title()}",
            "group": "expression",
            "filename": f"expr_{ek}.png",
            "snapback": True,
            "prompt": _expression_edit_prompt(edesc),
        }
    return specs


def _save_avatar_sources(
    *,
    avatar_store: podcast_avatars.PodcastAvatarStore,
    avatar_id: str,
    style: str,
    width: int,
    height: int,
    snapback: bool,
    steps: int,
    base_path: Path,
    partmap_path: Path,
    bald_path: Path,
    lids_path: Path,
    mouth_paths: dict[str, Path],
    expression_paths: dict[str, Path],
) -> Path:
    sdir = avatar_store.sources_dir(avatar_id)
    sdir.mkdir(parents=True, exist_ok=True)
    for src, fname in (
        (base_path, "base.png"),
        (partmap_path, "partmap.png"),
        (bald_path, "bald.png"),
        (lids_path, "lids.png"),
    ):
        if src.is_file():
            shutil.copy2(src, sdir / fname)
    for mkey, mp in (mouth_paths or {}).items():
        if mp.is_file():
            shutil.copy2(mp, sdir / f"mouth_{mkey}.png")
    saved_exprs: list[str] = []
    for ek, ep in (expression_paths or {}).items():
        if ep.is_file():
            shutil.copy2(ep, sdir / f"expr_{ek}.png")
            saved_exprs.append(ek)
    meta = {
        "style": style,
        "width": int(width),
        "height": int(height),
        "snapback": bool(snapback),
        "steps": int(steps),
        "expressions": saved_exprs,
    }
    (sdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return sdir


def _cut_source_key(layer_id: str, role: str, tex_path: str, expr_id: str = "") -> str:
    lid = str(layer_id or "").lower()
    r = str(role or "").lower()
    tp = str(tex_path or "").lower()
    if expr_id:
        return f"expr_{expr_id}"
    if r in ("lid_l", "lid_r") or "closed" in lid:
        return "lids"
    if r == "mouth" or "mouth_" in tp:
        for mk in MOUTH_PROMPTS:
            if f"mouth_{mk}." in tp:
                return f"mouth_{mk}"
        return "partmap"
    if lid == "body":
        return "bald"
    return "partmap"


def _list_bundled_cuts(
    avatar_store: podcast_avatars.PodcastAvatarStore,
    avatar_id: str,
) -> list[dict[str, Any]]:
    """List every sliced PNG cut currently bundled inside `<avatar_id>.bcpuppet`."""
    try:
        model = avatar_store.read_model_json(avatar_id)
    except Exception:
        return []
    cuts: list[dict[str, Any]] = []
    seen_tex: set[str] = set()
    for layer in model.get("layers") or []:
        if not isinstance(layer, dict):
            continue
        lid = str(layer.get("id") or "")
        role = str(layer.get("role") or "")
        expr_id = str(layer.get("expression") or "")
        w = int(layer.get("w") or 0)
        h = int(layer.get("h") or 0)
        frames = layer.get("frames")
        visemes = layer.get("visemes") or []
        if isinstance(frames, list) and frames:
            for idx, ftex in enumerate(frames):
                if not isinstance(ftex, str) or not ftex or ftex in seen_tex:
                    continue
                seen_tex.add(ftex)
                vname = str(visemes[idx]) if idx < len(visemes) else Path(ftex).stem
                cuts.append({
                    "id": f"{lid}_{vname}",
                    "label": f"Mouth Cut · {vname}",
                    "role": role or "mouth",
                    "texture": ftex,
                    "w": w,
                    "h": h,
                    "source_key": _cut_source_key(lid, role, ftex, expr_id),
                })
        else:
            tex = str(layer.get("texture") or "")
            if tex and tex not in seen_tex:
                seen_tex.add(tex)
                label = lid.replace("_", " ").title()
                cuts.append({
                    "id": lid,
                    "label": label,
                    "role": role,
                    "texture": tex,
                    "w": w,
                    "h": h,
                    "source_key": _cut_source_key(lid, role, tex, expr_id),
                })
        talk_tex = str(layer.get("talk") or "")
        if talk_tex and talk_tex not in seen_tex:
            seen_tex.add(talk_tex)
            cuts.append({
                "id": f"{lid}_talk",
                "label": f"{lid.replace('_', ' ').title()} (Talk)",
                "role": f"{role}_talk" if role else "expr_talk",
                "texture": talk_tex,
                "w": w,
                "h": h,
                "source_key": _cut_source_key(lid, role, talk_tex, expr_id),
            })
    return cuts


def list_avatar_source_layers(
    avatar_store: podcast_avatars.PodcastAvatarStore,
    avatar_id: str,
) -> dict[str, Any]:
    """Return metadata, editable source layers, and current bundled `.bcpuppet` cuts for a custom virtual host."""
    entry = avatar_store.get_custom_avatar(avatar_id)
    if entry is None:
        raise H3Error(f"Custom virtual host '{avatar_id}' not found.")
    sdir = avatar_store.sources_dir(avatar_id)
    base_png = sdir / "base.png"
    cuts = _list_bundled_cuts(avatar_store, entry["id"])
    if not base_png.is_file():
        return {
            "avatar_id": entry["id"],
            "name": entry["name"],
            "has_sources": False,
            "dirty": False,
            "layers": [],
            "cuts": cuts,
        }
    meta: dict[str, Any] = {}
    meta_path = sdir / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    layers_out: list[dict[str, Any]] = [
        {
            "key": "base",
            "label": "Base Portrait (Reference)",
            "group": "base",
            "filename": "base.png",
            "exists": True,
            "editable": False,
        }
    ]
    for key, spec in _editable_layer_specs().items():
        fpath = sdir / spec["filename"]
        layers_out.append({
            "key": key,
            "label": spec["label"],
            "group": spec["group"],
            "filename": spec["filename"],
            "exists": fpath.is_file(),
            "editable": True,
        })
    return {
        "avatar_id": entry["id"],
        "name": entry["name"],
        "style": str(meta.get("style") or entry.get("style") or "anime"),
        "width": int(meta.get("width") or 1024),
        "height": int(meta.get("height") or 1536),
        "has_sources": True,
        "dirty": bool(meta.get("dirty", False)),
        "updated_at": str(entry.get("updated_at") or ""),
        "layers": layers_out,
        "cuts": cuts,
    }


def resolve_avatar_source_layer_image(
    avatar_store: podcast_avatars.PodcastAvatarStore,
    avatar_id: str,
    layer_key: str,
) -> Path:
    """Resolve the raw source PNG for `base` or any editable layer key."""
    sdir = avatar_store.sources_dir(avatar_id)
    clean_key = str(layer_key or "").strip().lower()
    if clean_key == "base":
        target = sdir / "base.png"
    else:
        spec = _editable_layer_specs().get(clean_key)
        if spec is None:
            raise H3Error(f"Unknown avatar layer '{layer_key}'.")
        target = sdir / spec["filename"]
    if not target.is_file():
        raise H3Error(f"Layer image '{clean_key}' does not exist for '{avatar_id}'.")
    return target


def rebundle_avatar_from_sources(
    *,
    avatar_store: podcast_avatars.PodcastAvatarStore,
    avatar_id: str,
    report: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    """Re-slice all saved source layers in `<avatar_id>.sources/` and repack `.bcpuppet` in-place (pure Python, no GPU)."""
    entry = avatar_store.get_custom_avatar(avatar_id)
    if entry is None:
        raise H3Error(f"Custom virtual host '{avatar_id}' not found.")
    sdir = avatar_store.sources_dir(avatar_id)
    base_png = sdir / "base.png"
    if not base_png.is_file():
        raise H3Error("This virtual host has no saved edit sources to rebundle.")

    partmap_png = sdir / "partmap.png"
    bald_png = sdir / "bald.png"
    lids_png = sdir / "lids.png"
    for req_name, req_path in (("partmap", partmap_png), ("bald", bald_png), ("lids", lids_png)):
        if not req_path.is_file():
            raise H3Error(f"Missing required core source layer '{req_name}.png'; regenerate it before rebundling.")

    meta_path = sdir / "meta.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    with Image.open(base_png) as bim:
        bw, bh = bim.size
    style = str(meta.get("style") or entry.get("style") or "anime")

    mouth_paths: dict[str, Path] = {}
    for mkey in MOUTH_PROMPTS:
        mp = sdir / f"mouth_{mkey}.png"
        if mp.is_file():
            mouth_paths[mkey] = mp

    expr_paths: dict[str, Path] = {}
    for ek in EXPRESSION_PROMPTS:
        ep = sdir / f"expr_{ek}.png"
        if ep.is_file():
            expr_paths[ek] = ep

    report("Re-slicing layers & repacking .bcpuppet archive…")
    display_name = str(entry.get("name") or avatar_id)
    puppet_bytes, thumb_webp = slice_and_pack_bcpuppet(
        name=display_name,
        style=style,
        base_path=base_png,
        partmap_path=partmap_png,
        bald_path=bald_png,
        lids_path=lids_png,
        mouth_paths=mouth_paths,
        expression_paths=expr_paths,
    )
    updated = avatar_store.update_custom_bcpuppet(
        avatar_id,
        puppet_bytes,
        thumb_webp=thumb_webp,
    )
    meta["expressions"] = list(expr_paths.keys())
    meta["width"] = int(meta.get("width") or bw)
    meta["height"] = int(meta.get("height") or bh)
    meta["style"] = style
    meta["dirty"] = False
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    avatar_store.prepare_small_textures(avatar_id, puppet_bytes)
    return updated


def regenerate_avatar_layers(
    *,
    avatar_store: podcast_avatars.PodcastAvatarStore,
    avatar_id: str,
    layer_keys: list[str] | tuple[str, ...],
    custom_note: str = "",
    edit_model: str = DEFAULT_EDIT_IMAGE_MODEL,
    seed: int = -1,
    steps: int = 12,
    rebundle: bool = False,
    services: Any,
    runtime: RuntimeConfig,
    project: dict[str, Any] | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    """Regenerate one or more raw edit layers for an existing custom avatar (optionally rebundling `.bcpuppet`)."""
    entry = avatar_store.get_custom_avatar(avatar_id)
    if entry is None:
        raise H3Error(f"Custom virtual host '{avatar_id}' not found.")
    sdir = avatar_store.sources_dir(avatar_id)
    base_png = sdir / "base.png"
    if not base_png.is_file():
        raise H3Error(
            "This virtual host has no saved edit sources (e.g. uploaded .bcpuppet or created before layer editing was enabled)."
        )

    specs = _editable_layer_specs()
    clean_keys: list[str] = []
    seen: set[str] = set()
    for raw_k in layer_keys or ():
        k = str(raw_k or "").strip().lower()
        if not k or k in seen:
            continue
        if k not in specs:
            raise H3Error(f"Unsupported layer key '{raw_k}'.")
        seen.add(k)
        clean_keys.append(k)
    if not clean_keys:
        raise H3Error("Select at least one layer to regenerate.")

    meta_path = sdir / "meta.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    with Image.open(base_png) as bim:
        bw, bh = bim.size
    style = str(meta.get("style") or entry.get("style") or "anime")
    cw = int(meta.get("width") or bw)
    ch = int(meta.get("height") or bh)
    use_snapback = bool(meta.get("snapback", True))
    eff_steps = max(6, min(30, int(steps or meta.get("steps") or 12)))

    edit_key = edit_model if edit_model in EDIT_IMAGE_MODELS else DEFAULT_EDIT_IMAGE_MODEL
    edit_spec = EDIT_IMAGE_MODELS[edit_key]
    if project is not None and edit_spec.get("requires_gpu", True):
        haru_serving.evict_haru_server(config=haru_serving.HaruServerConfig.from_project(project), report=report)

    note_clean = " ".join(str(custom_note or "").split()).strip()
    total = len(clean_keys)
    for idx, key in enumerate(clean_keys, start=1):
        spec = specs[key]
        prompt = spec["prompt"]
        if note_clean:
            prompt = f"{prompt} Additional adjustment: {note_clean}"
        report(f"[{idx}/{total}] {edit_spec['label']}: regenerating {spec['label']}…")
        out_p = _run_layer_edit(
            edit_model=edit_key,
            prompt=prompt,
            width=cw,
            height=ch,
            reference_images=(str(base_png),),
            snapback=bool(spec["snapback"]) and use_snapback,
            seed=seed,
            steps=eff_steps,
            services=services,
            runtime=runtime,
            progress=lambda _m: None,
        )
        shutil.copy2(out_p, sdir / spec["filename"])

    meta["width"] = cw
    meta["height"] = ch
    meta["style"] = style
    meta["dirty"] = True
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if rebundle:
        return rebundle_avatar_from_sources(avatar_store=avatar_store, avatar_id=avatar_id, report=report)
    return entry
