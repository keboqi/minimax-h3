"""Next-Gen Virtual Host pipeline: Nano Banana 3 multi-layer split -> WebGL2 Bézier ArtMesh `.bcpuppet` v2."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import contextvars
import hashlib
import io
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable
import zipfile

import numpy as np
from PIL import Image
import requests

from h3_app.errors import H3Error
from h3_app.generation.hosted_image import RATE_LIMITERS, rate_limit_delay
from h3_app.hosted_image import GEMINI_NANO_BANANA_3, NANO_BANANA, hosted_image_endpoint
from h3_app.jobs import check_cancelled
from h3_app.llm import gemini
from .prompts import AVATAR_STYLES
from .slicer import _bbox_of, _chroma_key_rgba, _dilate_mask, _largest_component, estimate_sift_similarity, register_rgba_similarity

NB3_INTERACTIONS_API_REVISION = "2026-05-20"
NB3_ASPECTS: dict[str, float] = {
    "1:1": 1.0,
    "2:3": 2.0 / 3.0,
    "3:4": 3.0 / 4.0,
    "9:16": 9.0 / 16.0,
}

# Tight zoom-in sub-passes (`p4_eyes`, `p5_expr_mouth`) are downscaled when placed back
# on the 1024x1536 canvas, so 1K preserves full final sharpness with lower NB3 latency/cost.
NEXTGEN_PASS_IMAGE_SIZES: dict[str, str] = {
    "p1_body": "2K",
    "p2_face": "2K",
    "p3_hair": "2K",
    "p4_eyes": "1K",
    "p5_expr_mouth": "1K",
}

# 5-pass progressive zoom-in prompts for bust/half-body virtual hosts (no prohibited keywords).
NEXTGEN_PASS_PROMPTS: dict[str, tuple[int, str]] = {
    "p1_body": (
        5,
        "Decompose this front-facing 2D illustrated character portrait into 5 separate full-canvas registered layers for 2.5D rigging. "
        "Keep every layer at the exact original position, scale, line art and colors. Preserve all visible artwork. "
        "Each moving piece must already include its hidden surface in this pass.\n\n"
        "Layer 0: the plain background only, with the character completely removed.\n"
        "Layer 1: complete rear hair behind the head, neck, and shoulders. Paint the INNER hair behind the entire face as one solid, "
        "opaque, continuous mass from crown through both temples to the nape, including behind the jaw. Match the hue and dark shadow "
        "value of the nearby underside at the nape, with subdued flowing strands. No face-shaped opening, no face outline, no skin, "
        "no bright outer highlights, no duplicate bangs.\n"
        "Layer 2: the body only: neck, torso clothing, collar, and shoulders (no head, no hair). Extend the neck upward under the jaw "
        "by about 3% of the portrait height. Complete the shoulders and clothing cleanly behind hanging hair.\n"
        "Layer 3: the head only: face with eyes, eyebrows, nose, mouth and blush, front bangs, side locks framing the face, and ears. "
        "Paint the chin and face outline complete.\n"
        "Layer 4: head accessories only: hats, horns, animal ears, headbands, hairpins, ribbons, or glasses frames worn on top of the head. "
        "If there are none, leave this layer fully transparent.\n\n"
        "Layers 1 to 4 must be transparent RGBA PNGs with clean antialiased edges, no white halo, no checkerboard, and nothing from other layers. "
        "Stacked in order 0 to 4 they must reproduce the original portrait.",
    ),
    "p2_face": (
        5,
        "Decompose this close-up of the character's head into 5 separate full-canvas registered layers for 2.5D facial rigging. "
        "Keep every layer at the exact original position, scale, line art and colors. Do not redraw or restyle visible artwork.\n\n"
        "Layer 0: everything not listed below: background, all hair, head accessories, neck and clothes.\n"
        "Layer 1: the face base only: bare skin-colored face shape with face outline, chin, soft blush and ears, with NO eyes, "
        "NO eyebrows, NO nose, NO mouth, and NO hair. Complete the forehead, temples, cheeks, and chin cleanly behind hair, eyes, brows, and mouth.\n"
        "Layer 2: both eyebrows only, painted complete where bangs cover them.\n"
        "Layer 3: both eyes only: sclera whites, irises, pupils, highlights, upper and lower lashes and eyelid lines, painted complete under bangs.\n"
        "Layer 4: the nose and closed mouth only: nose line/shading and closed lip line.\n\n"
        "Layers 1 to 4 must be transparent RGBA PNGs with clean antialiased edges, no checkerboard, and nothing from other layers.",
    ),
    "p3_hair": (
        5,
        "Return exactly 5 separate registered full-canvas PNGs in order. The first four decompose this head close-up's front and side hair "
        "for 2.5D rigging. The fifth is a fully painted hidden interior rear-hair insert. Keep exact position, scale, line art and colors.\n\n"
        "Layer 0: everything that is NOT front hair or side hair: background, back hair, face with features, ears, accessories, neck and clothes. "
        "Continue clean forehead skin and brows beneath the bangs.\n"
        "Layer 1: front bangs and crown hair only (including any ahoge tuft), painted complete up to the hair parting.\n"
        "Layer 2: side hair lock on the viewer's left only, painted complete from its root under the bangs down to its tip.\n"
        "Layer 3: side hair lock on the viewer's right only, painted complete from its root under the bangs down to its tip.\n"
        "Layer 4: INNER REAR HAIR ONLY. Draw a solid continuous opaque mass of shadowed hair covering the entire face region plus a small "
        "movement margin on every side from crown to nape, matching the dark matte shadow tone from under the hair by the neck. "
        "No opening in the middle, no skin, no face outline, no bangs, no bright highlights. Keep the surrounding canvas transparent.\n\n"
        "Layers 1 to 4 must be transparent RGBA PNGs with clean antialiased edges and no checkerboard.",
    ),
    "p4_eyes": (
        6,
        "Decompose this close-up of the character's pair of eyes into 6 separate full-canvas registered layers for 2.5D eye rigging. "
        "Keep every layer at the exact original position, scale, line art and colors. Do not redraw or restyle visible artwork.\n\n"
        "Layer 0: bare face skin only, with eyes, lashes, brows and hair completely removed and painted over in clean skin color.\n"
        "Layer 1: both eye whites (sclera) only with soft upper shadow, painted complete where iris and lashes cover them, with a smooth curved lower edge.\n"
        "Layer 2: both irises and pupils only, each painted as a complete full round disc including parts hidden under eyelids. "
        "NO white highlights on this layer: paint iris color where highlights were.\n"
        "Layer 3: eye specular highlights / catchlights only.\n"
        "Layer 4: both upper eyelash lines (including outer wing lashes and thin eyelid crease line), painted complete under bangs.\n"
        "Layer 5: both lower eyelash lines and subtle lower rim/inner-corner outlines at original thickness.\n\n"
        "Layers 1 to 5 must be transparent RGBA PNGs with clean antialiased edges and no checkerboard.",
    ),
    "p5_expr_mouth": (
        4,
        "Return exactly 4 separate registered full-canvas PNGs for this head close-up, preserving the exact head position, scale, line weight and style.\n\n"
        "Layer 0: the original head close-up unchanged as alignment reference.\n"
        "Layer 1: ONLY both eyes fully closed in a relaxed blink—each eye drawn as a single smooth downward-curving upper eyelid line "
        "at the exact eye positions, on a fully transparent background (nothing else drawn).\n"
        "Layer 2: ONLY a natural medium-open speaking 'ah' mouth at the exact mouth position (compact rounded oval showing a hint of "
        "upper teeth, soft pink tongue at bottom, dark interior, and matching lip outline) on a fully transparent background (no skin, no nose).\n"
        "Layer 3: ONLY a compact rounded 'oh / oo' pout mouth at the exact mouth position (small circular-oval dark interior with matching lip outline) "
        "on a fully transparent background (no skin, no nose).\n\n"
        "Layers 1 to 3 must be transparent RGBA PNGs with clean antialiased edges, no checkerboard, and exact coordinate lock to Layer 0.",
    ),
}

NEXTGEN_SOURCE_PARTS: tuple[tuple[str, str], ...] = (
    ("back_hair", "Back Hair (Rear)"),
    ("body_inner", "Body & Extended Neck"),
    ("headwear", "Headwear / Accessories"),
    ("face_base", "Clean Face Base"),
    ("nose", "Nose"),
    ("eye_R_sclera", "Right Eye Sclera"),
    ("eye_R_iris", "Right Eye Iris"),
    ("eye_R_highlight_main", "Right Eye Highlight"),
    ("eye_R_lashes_lower", "Right Lower Lashes"),
    ("eye_R_lashes_upper", "Right Upper Lashes"),
    ("eye_R_closed", "Right Closed Eyelid"),
    ("eye_L_sclera", "Left Eye Sclera"),
    ("eye_L_iris", "Left Eye Iris"),
    ("eye_L_highlight_main", "Left Eye Highlight"),
    ("eye_L_lashes_lower", "Left Lower Lashes"),
    ("eye_L_lashes_upper", "Left Upper Lashes"),
    ("eye_L_closed", "Left Closed Eyelid"),
    ("mouth_cavity", "Mouth Cavity (Stencil)"),
    ("mouth_tongue", "Mouth Tongue"),
    ("mouth_teeth", "Upper Teeth"),
    ("mouth_lip_open", "Open Lip Outline"),
    ("mouth_pout", "Rounded Pout (O/U)"),
    ("mouth_closed", "Closed Mouth Line"),
    ("brow_R", "Right Eyebrow"),
    ("brow_L", "Left Eyebrow"),
    ("hair_side_R", "Right Side Hair"),
    ("hair_side_L", "Left Side Hair"),
    ("hair_bangs", "Front Bangs"),
)

# Role, group, mesh density (cols, rows), optional stencil clipper
_PART_RIG_SPEC: dict[str, tuple[str, str, tuple[int, int], str | None]] = {
    "back_hair": ("back_hair", "hair", (16, 14), None),
    "body_inner": ("body_inner", "body", (16, 36), None),
    "neck_shadow": ("neck_shadow", "body", (6, 4), "body_inner"),
    "face_base": ("face_base", "head", (14, 14), None),
    "nose": ("nose", "face", (4, 4), None),
    "eye_R_sclera": ("eye_R_sclera", "face", (8, 4), None),
    "eye_R_iris": ("eye_R_iris", "face", (6, 6), "eye_R_sclera"),
    "eye_R_highlight_main": ("eye_R_highlight", "face", (4, 4), "eye_R_sclera"),
    "eye_R_lashes_lower": ("eye_R_lashes_lower", "face", (6, 2), None),
    "eye_R_lashes_upper": ("eye_R_lashes_upper", "face", (8, 4), None),
    "eye_R_closed": ("eye_R_closed", "face", (8, 4), None),
    "eye_L_sclera": ("eye_L_sclera", "face", (8, 4), None),
    "eye_L_iris": ("eye_L_iris", "face", (6, 6), "eye_L_sclera"),
    "eye_L_highlight_main": ("eye_L_highlight", "face", (4, 4), "eye_L_sclera"),
    "eye_L_lashes_lower": ("eye_L_lashes_lower", "face", (6, 2), None),
    "eye_L_lashes_upper": ("eye_L_lashes_upper", "face", (8, 4), None),
    "eye_L_closed": ("eye_L_closed", "face", (8, 4), None),
    "mouth_cavity": ("mouth_cavity", "face", (8, 6), None),
    "mouth_tongue": ("mouth_tongue", "face", (6, 4), "mouth_cavity"),
    "mouth_teeth": ("mouth_teeth", "face", (6, 2), "mouth_cavity"),
    "mouth_lip_open": ("mouth_lip_open", "face", (8, 6), None),
    "mouth_pout": ("mouth_pout", "face", (6, 6), None),
    "mouth_closed": ("mouth_closed", "face", (8, 4), None),
    "brow_R": ("brow_R", "face", (8, 2), None),
    "brow_L": ("brow_L", "face", (8, 2), None),
    "hair_side_R": ("hair_side_R", "hair", (10, 14), None),
    "hair_side_L": ("hair_side_L", "hair", (10, 14), None),
    "hair_bangs": ("hair_bangs", "hair", (14, 12), None),
    "headwear": ("headwear", "accessory", (8, 8), None),
}


def _collect_interaction_images(node: Any, out: list[dict[str, Any]]) -> None:
    if isinstance(node, dict):
        if node.get("type") == "image" and isinstance(node.get("data"), str):
            out.append(node)
            return
        for val in node.values():
            _collect_interaction_images(val, out)
    elif isinstance(node, list):
        for item in node:
            _collect_interaction_images(item, out)


def _has_fake_checkerboard(rgba: np.ndarray) -> bool:
    """Detect opaque painted grey/white checkerboards along the border."""
    h, w = rgba.shape[:2]
    if h < 8 or w < 8:
        return False
    border = np.concatenate([rgba[0, :], rgba[-1, :], rgba[:, 0], rgba[:, -1]], axis=0)
    opaque = border[border[:, 3] >= 250]
    if len(opaque) < 32:
        return False
    rgb = opaque[:, :3]
    hi = rgb.max(axis=1)
    lo = rgb.min(axis=1)
    neutral = (hi - lo <= 12) & (lo >= 150)
    if float(neutral.mean()) < 0.9:
        return False
    n_lo = lo[neutral]
    light_ratio = float((n_lo >= 242).mean())
    mid_ratio = float((n_lo < 242).mean())
    tones = (n_lo >= 242).astype(np.int8)
    transitions = int(np.count_nonzero(tones[1:] != tones[:-1]))
    return light_ratio >= 0.2 and mid_ratio >= 0.2 and transitions >= 8


def call_nb3_interactions_layers(
    img: Image.Image,
    *,
    pass_tag: str,
    prompt: str,
    n_layers: int,
    aspect_ratio: str,
    cache_dir: Path,
    image_size: str = "2K",
    report: Callable[[str], None] = lambda _m: None,
) -> list[Image.Image]:
    """Call Gemini Nano Banana 3 `/v1beta/interactions` and return `n_layers` native RGBA PIL Images."""
    endpoint = hosted_image_endpoint(NANO_BANANA)
    if endpoint is None:
        raise H3Error("Next-Gen WebGL2 rig requires Nano Banana 3 (configure GEMINI_API_KEY in System).")

    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    input_png = buf.getvalue()

    sig_payload = json.dumps([GEMINI_NANO_BANANA_3, endpoint.url, image_size, aspect_ratio, n_layers, prompt]).encode("utf-8")
    req_hash = hashlib.sha256(sig_payload + input_png).hexdigest()[:24]
    pass_dir = cache_dir / pass_tag / req_hash
    pass_dir.mkdir(parents=True, exist_ok=True)
    cached_paths = [pass_dir / f"layer_{i}.png" for i in range(n_layers)]
    if all(p.is_file() for p in cached_paths):
        try:
            loaded = []
            for p in cached_paths:
                with Image.open(p) as im:
                    loaded.append(im.convert("RGBA"))
            report(f"NB3 {pass_tag}: reusing {n_layers} cached layers")
            return loaded
        except Exception:
            for p in cached_paths:
                p.unlink(missing_ok=True)

    limiter = RATE_LIMITERS[NANO_BANANA]
    body = {
        "model": GEMINI_NANO_BANANA_3,
        "input": [
            {"type": "image", "mime_type": "image/png", "data": base64.b64encode(input_png).decode("ascii")},
            {"type": "text", "text": prompt},
        ],
        "generation_config": {"thinking_level": "high"},
        "response_format": {
            "type": "image",
            "aspect_ratio": aspect_ratio,
            "mime_type": "image/png",
            "image_size": image_size,
        },
    }
    url = f"{endpoint.url.rstrip('/')}/v1beta/interactions"
    headers = {
        "x-goog-api-key": endpoint.api_key,
        "Content-Type": "application/json",
        "Api-Revision": NB3_INTERACTIONS_API_REVISION,
    }

    last_err: str = ""
    for attempt in range(3):
        check_cancelled()
        limiter.acquire(
            endpoint.url,
            NANO_BANANA,
            api_key=endpoint.api_key,
            on_wait=lambda delay: report(f"NB3 {pass_tag}: waiting {delay:.0f}s for API quota…"),
        )
        check_cancelled()
        try:
            resp = requests.post(url, headers=headers, json=body, timeout=600)
            if resp.status_code == 429:
                resp.raise_for_status()
            if not resp.ok:
                raise gemini.error(resp, f"Nano Banana 3 multi-layer {pass_tag}")
            payload = resp.json()
        except Exception as exc:
            delay = rate_limit_delay(exc)
            if delay is not None and attempt < 2:
                limiter.defer(endpoint.url, NANO_BANANA, delay, api_key=endpoint.api_key)
                continue
            if attempt < 2 and isinstance(exc, (requests.Timeout, requests.ConnectionError)):
                last_err = str(exc)
                continue
            raise

        found: list[dict[str, Any]] = []
        _collect_interaction_images(payload.get("steps", payload), found)
        if len(found) != n_layers:
            last_err = f"NB3 {pass_tag} returned {len(found)} layers (expected {n_layers})."
            if attempt < 2:
                report(f"{last_err} Retrying…")
                continue
            raise H3Error(last_err)

        layers: list[Image.Image] = []
        bad_alpha = False
        for idx, blk in enumerate(found):
            raw = base64.b64decode(blk["data"])
            with Image.open(io.BytesIO(raw)) as opened:
                im = opened.convert("RGBA")
            arr = np.asarray(im, dtype=np.uint8)
            if idx >= 1:
                if int(arr[..., 3].min()) == 255 or _has_fake_checkerboard(arr):
                    bad_alpha = True
                    last_err = f"NB3 {pass_tag} layer {idx} lacked native RGBA transparency."
                    break
            layers.append(im)

        if bad_alpha:
            if attempt < 2:
                report(f"{last_err} Retrying…")
                continue
            raise H3Error(last_err)

        for idx, im in enumerate(layers):
            tmp = pass_dir / f".layer_{idx}.tmp.png"
            im.save(tmp, format="PNG")
            tmp.replace(cached_paths[idx])
        return layers

    raise H3Error(last_err or f"Nano Banana 3 {pass_tag} failed.")


def _pick_aspect(w: int, h: int) -> str:
    ratio = w / max(1, h)
    return min(NB3_ASPECTS, key=lambda key: abs(NB3_ASPECTS[key] - ratio))


def _robust_alpha_bbox(rgba: np.ndarray, lo: float = 0.5, hi: float = 99.5) -> tuple[float, float, float, float] | None:
    ys, xs = np.nonzero(rgba[..., 3] > 128)
    if len(xs) < 40:
        return None
    return (
        float(np.percentile(xs, lo)),
        float(np.percentile(ys, lo)),
        float(np.percentile(xs, hi)),
        float(np.percentile(ys, hi)),
    )


def _crop_square(src: Image.Image, cx: float, cy: float, side: float, out_px: int, fill: tuple[int, int, int]) -> tuple[Image.Image, tuple[int, int, int]]:
    s = max(16, int(round(side)))
    x0 = int(round(cx - s * 0.5))
    y0 = int(round(cy - s * 0.5))
    canvas = Image.new("RGB", (s, s), fill)
    canvas.paste(src, (-x0, -y0))
    return canvas.resize((out_px, out_px), Image.Resampling.LANCZOS), (x0, y0, s)


def _place_on_canvas(layer: Image.Image, box: tuple[int, int, int], size: tuple[int, int]) -> Image.Image:
    x0, y0, side = box
    full = Image.new("RGBA", size, (0, 0, 0, 0))
    full.paste(layer.convert("RGBA").resize((side, side), Image.Resampling.LANCZOS), (x0, y0))
    return full


def register_pass_layers(
    layers: list[Image.Image],
    ref_img: Image.Image,
    *,
    use_layer0: bool,
) -> tuple[list[Image.Image], list[dict[str, Any]]]:
    """Register every returned layer of a pass onto `ref_img` via SIFT + RANSAC premultiplied warp."""
    if not layers:
        return [], []
    size = layers[0].size
    ref_rgb = np.asarray(ref_img.convert("RGB").resize(size, Image.Resampling.LANCZOS), dtype=np.uint8)
    fallback_matrix = None
    if use_layer0:
        try:
            import cv2

            l0_rgb = np.asarray(layers[0].convert("RGB").resize(size, Image.Resampling.LANCZOS), dtype=np.uint8)
            fallback_matrix, _, _ = estimate_sift_similarity(
                cv2.cvtColor(np.ascontiguousarray(l0_rgb), cv2.COLOR_RGB2GRAY),
                cv2.cvtColor(np.ascontiguousarray(ref_rgb), cv2.COLOR_RGB2GRAY),
            )
        except Exception:
            fallback_matrix = None

    registered: list[Image.Image] = []
    reports: list[dict[str, Any]] = []
    for idx, layer in enumerate(layers):
        if idx == 0 and not use_layer0:
            registered.append(layer.convert("RGBA").resize(size, Image.Resampling.LANCZOS))
            reports.append({"layer": 0, "fix": "skipped"})
            continue
        arr = np.asarray(layer.convert("RGBA").resize(size, Image.Resampling.LANCZOS), dtype=np.uint8)
        warped, info = register_rgba_similarity(
            arr,
            ref_rgb,
            fallback_matrix=fallback_matrix if use_layer0 else None,
        )
        info["layer"] = idx
        registered.append(Image.fromarray(warped, mode="RGBA"))
        reports.append(info)
    return registered, reports


def split_lr_emptiest(layer: Image.Image, center_x: float, half_window: float) -> tuple[Image.Image, Image.Image]:
    """Split a paired L/R RGBA layer at the emptiest alpha column near `center_x`.

    Returns `(character_R = viewer_left, character_L = viewer_right)`.
    """
    arr = np.asarray(layer.convert("RGBA"), dtype=np.uint8)
    alpha = arr[..., 3]
    lo = max(0, int(round(center_x - half_window)))
    hi = min(alpha.shape[1], int(round(center_x + half_window)) + 1)
    if hi > lo:
        cols = (alpha[:, lo:hi] >= 16).sum(axis=0)
        best = lo + np.flatnonzero(cols == cols.min())
        cut = int(best[int(np.argmin(np.abs(best - center_x)))])
    else:
        cut = max(0, min(alpha.shape[1], int(round(center_x))))
    left = arr.copy()
    right = arr.copy()
    left[:, cut:, 3] = 0
    right[:, :cut, 3] = 0
    return Image.fromarray(left, mode="RGBA"), Image.fromarray(right, mode="RGBA")


def verify_and_patch_rear_hair(
    back_hair: Image.Image,
    face_base: Image.Image,
    underlay: Image.Image | None = None,
) -> tuple[Image.Image, dict[str, Any]]:
    """Verify opaque rear hair behind eroded face interior; patch holes using matte underlay if needed."""
    back_rgba = np.asarray(back_hair.convert("RGBA"), dtype=np.uint8)
    face_rgba = np.asarray(face_base.convert("RGBA"), dtype=np.uint8)
    if back_rgba.shape[:2] != face_rgba.shape[:2]:
        face_rgba = np.asarray(face_base.convert("RGBA").resize(back_hair.size, Image.Resampling.LANCZOS), dtype=np.uint8)

    face_mask = _largest_component(face_rgba[..., 3] > 128)
    fbox = _bbox_of(face_mask, pad=0)
    if not fbox:
        return back_hair, {"status": "empty_face", "missing_before": 0, "missing_after": 0}
    _, _, fw, fh = fbox
    margin_px = max(3, int(round(min(fw, fh) * 0.05)))
    try:
        from scipy import ndimage

        eroded = ndimage.binary_erosion(face_mask, iterations=margin_px)
        core = eroded if np.any(eroded) else face_mask
        margin_mask = ndimage.binary_dilation(face_mask, iterations=margin_px * 2)
    except Exception:
        core = face_mask
        margin_mask = _dilate_mask(face_mask, size=max(5, (margin_px * 4) | 1))

    missing_before = int(np.count_nonzero(core & (back_rgba[..., 3] < 128)))
    patched = back_hair.convert("RGBA")
    if missing_before > 0 and underlay is not None:
        ins_rgba = np.asarray(underlay.convert("RGBA").resize(patched.size, Image.Resampling.LANCZOS), dtype=np.uint8).copy()
        ins_rgba[~margin_mask, 3] = 0
        # Composite underlay strictly BEHIND existing back_hair so visible silhouette is untouched.
        fill = Image.fromarray(ins_rgba, mode="RGBA")
        fill.alpha_composite(patched)
        patched = fill
        back_rgba = np.asarray(patched, dtype=np.uint8)

    missing_after = int(np.count_nonzero(core & (back_rgba[..., 3] < 128)))
    return patched, {
        "status": "ok" if missing_after == 0 else "gap",
        "missing_before": missing_before,
        "missing_after": missing_after,
        "core_pixels": int(np.count_nonzero(core)),
    }


def split_nose_and_mouth(nose_mouth: Image.Image, *, mode: str = "auto") -> tuple[Image.Image, Image.Image]:
    """Deterministically separate combined nose+mouth RGBA layer into `(nose, mouth_closed)`.

    ``mode`` supports:
    - ``"auto"``: connected-component vertical centroid (lowest cluster = mouth, else 56% height split)
    - ``"gap"``: splits along the sparsest horizontal alpha row between upper nose and lower mouth
      (keeps broken-line / dual-stroke mouths intact)
    - ``"all_mouth"``: assigns all pixels to ``mouth_closed`` (for tiny/noseless chibi faces)
    """
    arr = np.asarray(nose_mouth.convert("RGBA"), dtype=np.uint8)
    mask = arr[..., 3] >= 20
    box = _bbox_of(mask, pad=0)
    if not box:
        empty = Image.new("RGBA", nose_mouth.size, (0, 0, 0, 0))
        return empty, empty

    if mode == "all_mouth":
        return Image.new("RGBA", nose_mouth.size, (0, 0, 0, 0)), Image.fromarray(arr.copy(), mode="RGBA")

    _, y0, _, bh = box
    if mode == "gap" and bh >= 10:
        row_counts = mask[y0 : y0 + bh, :].sum(axis=1)
        lo = max(1, int(round(bh * 0.18)))
        hi = min(bh - 1, int(round(bh * 0.80)))
        if hi > lo:
            best_rel = lo + int(np.argmin(row_counts[lo:hi]))
            split_y = y0 + best_rel
            nose_arr = arr.copy()
            mouth_arr = arr.copy()
            nose_arr[split_y:, :, 3] = 0
            mouth_arr[:split_y, :, 3] = 0
            return Image.fromarray(nose_arr, mode="RGBA"), Image.fromarray(mouth_arr, mode="RGBA")

    split_y = y0 + int(round(bh * 0.56))
    try:
        from scipy import ndimage

        labeled, count = ndimage.label(_dilate_mask(mask, size=3))
        if count >= 2:
            # Assign connected components by vertical centroid: lowest substantial cluster is mouth, upper is nose.
            comps = []
            for cid in range(1, count + 1):
                cm = (labeled == cid) & mask
                area = int(np.count_nonzero(cm))
                if area < 4:
                    continue
                ys = np.nonzero(cm)[0]
                comps.append((float(ys.mean()), area, cid))
            if len(comps) >= 2:
                comps.sort(key=lambda item: item[0])
                mouth_cid = comps[-1][2]
                mouth_mask = (labeled == mouth_cid) & mask
                nose_mask = mask & (~mouth_mask)
                nose_arr = arr.copy()
                mouth_arr = arr.copy()
                nose_arr[~nose_mask, 3] = 0
                mouth_arr[~mouth_mask, 3] = 0
                return Image.fromarray(nose_arr, mode="RGBA"), Image.fromarray(mouth_arr, mode="RGBA")
    except Exception:
        pass

    nose_arr = arr.copy()
    mouth_arr = arr.copy()
    nose_arr[split_y:, :, 3] = 0
    mouth_arr[:split_y, :, 3] = 0
    return Image.fromarray(nose_arr, mode="RGBA"), Image.fromarray(mouth_arr, mode="RGBA")


def split_open_mouth_kit(open_mouth: Image.Image, *, preset: str = "standard") -> dict[str, Image.Image]:
    """Split a single open-mouth RGBA layer into `cavity`, `teeth`, `tongue`, and `lip_open`.

    ``preset`` supports ``"standard"``, ``"warm_shaded"`` (relative luminance percentiles + sampled
    cavity color for warm/shaded/stylized art), and ``"high_contrast"`` (tight outline for bold ink).
    """
    arr = np.asarray(open_mouth.convert("RGBA"), dtype=np.uint8)
    h, w = arr.shape[:2]
    cavity = np.zeros_like(arr)
    teeth = np.zeros_like(arr)
    tongue = np.zeros_like(arr)
    lip_open = np.zeros_like(arr)

    mask = arr[..., 3] >= 18
    box = _bbox_of(mask, pad=0)
    if not box:
        empty = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        return {"mouth_cavity": empty, "mouth_teeth": empty, "mouth_tongue": empty, "mouth_lip_open": empty}

    _, my, _, mh = box
    r = arr[..., 0].astype(np.float32)
    g = arr[..., 1].astype(np.float32)
    b = arr[..., 2].astype(np.float32)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    yy = np.arange(h)[:, None]
    rel_y = (yy - my) / max(1.0, float(mh))

    if preset == "warm_shaded":
        lum_vals = lum[mask]
        p20 = float(np.percentile(lum_vals, 20)) if lum_vals.size else 95.0
        p82 = float(np.percentile(lum_vals, 82)) if lum_vals.size else 185.0
        out_thr = min(105.0, max(55.0, p20))
        teeth_thr = max(165.0, min(208.0, p82))
        is_outline = mask & ((lum < out_thr) | ((rel_y <= 0.18) & (lum < out_thr + 28.0)))
        is_teeth = mask & (~is_outline) & (lum >= teeth_thr) & ((r - b) < 62.0) & (rel_y <= 0.50)
        is_tongue = mask & (~is_outline) & (~is_teeth) & (r > 135.0) & ((r - g) > 10.0) & (rel_y >= 0.40)
    elif preset == "high_contrast":
        is_outline = mask & ((lum < 88.0) | ((rel_y <= 0.16) & (lum < 118.0)))
        is_teeth = mask & (~is_outline) & (lum > 206.0) & ((r - b) < 40.0) & (rel_y <= 0.46)
        is_tongue = mask & (~is_outline) & (~is_teeth) & (r > 145.0) & ((r - g) > 14.0) & (rel_y >= 0.36)
    else:
        # Dark outline pixels become lip_open; bright neutral upper interior becomes teeth; warm lower becomes tongue.
        is_outline = mask & ((lum < 110.0) | ((rel_y <= 0.22) & (lum < 142.0)))
        is_teeth = mask & (~is_outline) & (lum > 198.0) & ((r - b) < 42.0) & (rel_y <= 0.48)
        is_tongue = mask & (~is_outline) & (~is_teeth) & (r > 155.0) & ((r - g) > 18.0) & (rel_y >= 0.42)

    lip_open[is_outline] = arr[is_outline]
    interior_other = mask & (~is_outline) & (~is_teeth) & (~is_tongue)
    if preset != "standard" and np.any(interior_other):
        med_cav = np.median(arr[interior_other, :3], axis=0).astype(np.uint8)
        cav_fill = np.array([int(med_cav[0]), int(med_cav[1]), int(med_cav[2]), 255], dtype=np.uint8)
    else:
        cav_fill = np.array([138, 52, 68, 255], dtype=np.uint8)
    # Fill cavity under all interior + outline pixels so stencil masking is seamless with no pinholes.
    cavity[mask] = cav_fill
    cavity[mask, 3] = arr[mask, 3]
    cavity[is_outline, 3] = np.rint(arr[is_outline, 3].astype(np.float32) * 0.88).astype(np.uint8)
    cavity[interior_other] = arr[interior_other]
    teeth[is_teeth] = arr[is_teeth]
    tongue[is_tongue] = arr[is_tongue]

    return {
        "mouth_cavity": Image.fromarray(cavity, mode="RGBA"),
        "mouth_teeth": Image.fromarray(teeth, mode="RGBA"),
        "mouth_tongue": Image.fromarray(tongue, mode="RGBA"),
        "mouth_lip_open": Image.fromarray(lip_open, mode="RGBA"),
    }


def synthesize_neck_shadow(body_inner: Image.Image, head_cx: float, neck_y: float, head_rx: float, head_ry: float) -> Image.Image:
    """Procedurally synthesize a soft cool-toned jaw shadow clipped to `body_inner`."""
    arr = np.asarray(body_inner.convert("RGBA"), dtype=np.uint8)
    h, w = arr.shape[:2]
    out = np.zeros((h, w, 4), dtype=np.uint8)
    rx = max(16.0, head_rx * 0.48)
    ry = max(12.0, head_ry * 0.24)
    cy = neck_y + ry * 0.35
    y0 = max(0, int(cy - ry * 1.4))
    y1 = min(h, int(cy + ry * 1.4) + 1)
    x0 = max(0, int(head_cx - rx * 1.4))
    x1 = min(w, int(head_cx + rx * 1.4) + 1)
    if y1 <= y0 or x1 <= x0:
        return Image.fromarray(out, mode="RGBA")
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.hypot((xx - head_cx) / rx, (yy - cy) / ry)
    body_a = arr[y0:y1, x0:x1, 3] > 90
    valid = body_a & (dist < 1.0)
    falloff = np.where(valid, np.power(np.clip(1.0 - dist, 0.0, 1.0), 1.55), 0.0)
    out[y0:y1, x0:x1, 0] = 108
    out[y0:y1, x0:x1, 1] = 78
    out[y0:y1, x0:x1, 2] = 122
    out[y0:y1, x0:x1, 3] = np.clip(np.rint(falloff * 115.0), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def clean_part_rgba(rgba: np.ndarray, *, unmix: bool = True, bleed_thresh: float = 0.05) -> np.ndarray:
    """Ink-preserving fringe unmixing + nearest-pixel RGB bleed for native-RGBA WebGL2 layers."""
    from h3_app.imaging import edge_matte

    arr = rgba.astype(np.uint8, copy=False)
    rgb_f = arr[..., :3].astype(np.float32) / 255.0
    alpha_f = arr[..., 3].astype(np.float32) / 255.0
    if unmix and np.any((alpha_f > 0.05) & (alpha_f < 0.85)) and np.any(alpha_f >= 0.88):
        cv2_mod = edge_matte.load_cv2()
        band = (alpha_f > 0.05) & (alpha_f < 0.85)
        unmixed = edge_matte.unmix_foreground(rgb_f, alpha_f, band, radius=4, cv2=cv2_mod)
        rgb_f = np.where((alpha_f >= 0.85)[..., None], rgb_f, unmixed)
    rgb_f = edge_matte.bleed_transparent_rgb(rgb_f, alpha_f, alpha_thresh=bleed_thresh)
    out_rgb = np.where(
        (alpha_f >= 0.85)[..., None],
        arr[..., :3],
        np.clip(np.round(rgb_f * 255.0), 0, 255).astype(np.uint8),
    )
    return np.dstack([out_rgb, arr[..., 3]])


def pack_nextgen_bcpuppet(
    *,
    name: str,
    style: str,
    canvas_size: tuple[int, int],
    part_sheets: dict[str, Image.Image],
    preview_base: Image.Image,
    texture_format: str = "webp",
    warnings: list[str] | None = None,
    qa_info: dict[str, Any] | None = None,
) -> tuple[bytes, bytes]:
    """Crop full-canvas native-RGBA part sheets and pack a `.bcpuppet` v2 WebGL2 mesh archive + thumbnail."""
    cw, ch = canvas_size
    warn_list = list(warnings or [])

    sheet_cache: dict[str, tuple[Image.Image, np.ndarray] | None] = {}

    def _sheet(part_id: str, sheets: dict[str, Image.Image] = part_sheets) -> tuple[Image.Image, np.ndarray] | None:
        if part_id in sheet_cache:
            return sheet_cache[part_id]
        im = sheets.get(part_id)
        if im is None:
            sheet_cache[part_id] = None
            return None
        rgba = im.convert("RGBA")
        if rgba.size != (cw, ch):
            rgba = rgba.resize((cw, ch), Image.Resampling.LANCZOS)
        arr = np.asarray(rgba, dtype=np.uint8)
        if int(arr[..., 3].max()) < 16:
            sheet_cache[part_id] = None
            return None
        entry = (rgba, arr)
        sheet_cache[part_id] = entry
        return entry

    def _sheet_arr(part_id: str) -> np.ndarray | None:
        entry = _sheet(part_id)
        return entry[1] if entry is not None else None

    # Compute anatomical anchors from face_base, body_inner, eyes, and mouth.
    face_arr = _sheet_arr("face_base")
    body_arr = _sheet_arr("body_inner")
    if face_arr is None:
        raise H3Error("Next-Gen rig is missing face_base pixels. Retry or inspect the face pass.")

    face_box = _bbox_of(face_arr[..., 3] > 128, pad=0) or (int(cw * 0.28), int(ch * 0.14), int(cw * 0.44), int(ch * 0.34))
    fx, fy, fw, fh = face_box
    head_cx = fx + fw * 0.5
    head_cy = fy + fh * 0.5
    head_rx = max(36.0, fw * 0.5)
    head_ry = max(42.0, fh * 0.5)
    neck_y = float(fy + fh * 0.94)
    head_pivot = [round(head_cx, 1), round(neck_y, 1)]
    neck_pivot = [round(head_cx, 1), round(min(ch - 1, neck_y + head_ry * 0.24), 1)]

    def _center_of(part_id: str, fallback: tuple[float, float]) -> list[float]:
        arr = _sheet_arr(part_id)
        if arr is not None:
            b = _bbox_of(arr[..., 3] > 64, pad=0)
            if b:
                return [round(b[0] + b[2] * 0.5, 1), round(b[1] + b[3] * 0.5, 1)]
        return [round(fallback[0], 1), round(fallback[1], 1)]

    eye_r_center = _center_of("eye_R_sclera", (head_cx - head_rx * 0.36, head_cy - head_ry * 0.04))
    eye_l_center = _center_of("eye_L_sclera", (head_cx + head_rx * 0.36, head_cy - head_ry * 0.04))
    mouth_center = _center_of("mouth_closed", (head_cx, fy + fh * 0.76))

    # Synthesize procedural neck shadow if body_inner exists and no custom neck_shadow was supplied.
    sheets_all = dict(part_sheets)
    if "neck_shadow" not in sheets_all and body_arr is not None:
        sheets_all["neck_shadow"] = synthesize_neck_shadow(
            Image.fromarray(body_arr, mode="RGBA"), head_cx, neck_y, head_rx, head_ry
        )
        sheet_cache.pop("neck_shadow", None)

    # Overall silhouette bounds
    fg_union = np.zeros((ch, cw), dtype=bool)
    for pid in _PART_RIG_SPEC:
        arr = _sheet_arr(pid) if pid in part_sheets else None
        if arr is not None:
            fg_union |= arr[..., 3] > 32
    fg_box = _bbox_of(fg_union, pad=0) or (0, 0, cw, ch)
    top_y = float(fg_box[1])
    bottom_y = float(fg_box[1] + fg_box[3] - 1)
    chest_box = _bbox_of(body_arr[..., 3] > 64, pad=0) if body_arr is not None else (
        int(cw * 0.15), int(neck_y), int(cw * 0.7), int(max(32, ch - neck_y))
    )
    chest_cx = chest_box[0] + chest_box[2] * 0.5
    chest_cy = chest_box[1] + chest_box[3] * 0.45

    part_jobs: list[tuple[str, str, str, tuple[int, int], str | None, int, int, int, int, np.ndarray]] = []
    for pid, (role, group, (mcols, mrows), clip_by) in _PART_RIG_SPEC.items():
        cached = _sheet(pid, sheets_all)
        if cached is None:
            continue
        arr = cached[1]
        pad = 6 if group in ("face", "hair") else 8
        box = _bbox_of(arr[..., 3] >= 12, pad=pad)
        if not box:
            continue
        bx, by, bw, bh = box
        crop_arr = arr[by : by + bh, bx : bx + bw]
        part_jobs.append((pid, role, group, (mcols, mrows), clip_by, bx, by, bw, bh, crop_arr))

    def _encode_part(
        job: tuple[str, str, str, tuple[int, int], str | None, int, int, int, int, np.ndarray],
    ) -> tuple[str, bytes, dict[str, Any]]:
        pid, role, group, (mcols, mrows), clip_by, bx, by, bw, bh, crop_arr = job
        is_shadow = pid == "neck_shadow"
        cleaned = clean_part_rgba(crop_arr, unmix=not is_shadow, bleed_thresh=0.02 if is_shadow else 0.05)
        crop = Image.fromarray(cleaned, mode="RGBA")
        tbuf = io.BytesIO()
        if texture_format == "webp":
            crop.save(tbuf, format="WEBP", quality=94, alpha_quality=100, method=4)
            tex_name = f"textures/{pid}.webp"
        else:
            crop.save(tbuf, format="PNG")
            tex_name = f"textures/{pid}.png"

        # Assign anatomical pivot per part role.
        if pid.startswith("eye_R_"):
            pivot = eye_r_center
        elif pid.startswith("eye_L_"):
            pivot = eye_l_center
        elif pid.startswith("mouth_"):
            pivot = mouth_center
        elif pid in ("back_hair", "hair_bangs", "hair_side_R", "hair_side_L"):
            pivot = [round(bx + bw * 0.5, 1), round(by + bh * 0.08, 1)]
        elif pid == "body_inner":
            pivot = [round(chest_cx, 1), round(min(ch - 1, bottom_y), 1)]
        elif pid == "neck_shadow":
            pivot = neck_pivot
        elif pid == "face_base":
            pivot = head_pivot
        else:
            pivot = [round(bx + bw * 0.5, 1), round(by + bh * 0.5, 1)]

        entry: dict[str, Any] = {
            "id": pid,
            "texture": tex_name,
            "x": bx,
            "y": by,
            "w": bw,
            "h": bh,
            "group": group,
            "role": role,
            "z_index": 0,
            "pivot": pivot,
            "mesh": [mcols, mrows],
            "depth": 0.0,
        }
        if clip_by:
            entry["clip_by"] = clip_by
        return tex_name, tbuf.getvalue(), entry

    textures: dict[str, bytes] = {}
    layers: list[dict[str, Any]] = []
    if part_jobs:
        workers = min(len(part_jobs), min(12, max(2, os.cpu_count() or 4)))
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                encoded = list(pool.map(_encode_part, part_jobs))
        else:
            encoded = [_encode_part(job) for job in part_jobs]
        for z_index, (tex_name, tex_bytes, entry) in enumerate(encoded):
            entry["z_index"] = z_index
            textures[tex_name] = tex_bytes
            layers.append(entry)

    if not layers:
        raise H3Error("Next-Gen packer produced zero non-empty layers.")

    profile_id = (AVATAR_STYLES.get(style) or AVATAR_STYLES["anime"])["profile_id"]
    expressions_meta = [
        {"id": eid, "label": {"en": eid.title()}, "mode": "parametric"}
        for eid in ("smile", "surprised", "shy", "angry", "sad")
    ]
    model: dict[str, Any] = {
        "format": "baocut-puppet",
        "version": 2,
        "rig_type": "mesh_webgl2",
        "name": name,
        "canvas": [cw, ch],
        "profile": {"id": profile_id, "facing": "front", "glasses": False},
        "anchors": {
            "head": {"cx": round(head_cx, 1), "cy": round(head_cy, 1), "rx": round(head_rx, 1), "ry": round(head_ry, 1)},
            "face": [fx, fy, fx + fw, fy + fh],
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
            "head_pivot": head_pivot,
            "neck_pivot": neck_pivot,
            "eye_l_center": eye_l_center,
            "eye_r_center": eye_r_center,
            "mouth_center": mouth_center,
        },
        "rig": {
            "pipeline": "nextgen",
            "renderer": "webgl2_mesh",
            "neck": {"twist": 0.55},
            "bangs_shadow": {"alpha": 0.14, "offset_y": 7},
            "brow_over_bangs_alpha": 0.68,
            "lash_over_bangs_alpha": 0.28,
            "procedural_expressions": ["smile", "surprised", "shy", "angry", "sad"],
        },
        "quality": {
            "warnings": warn_list,
            **(qa_info or {}),
        },
        "expressions": expressions_meta,
        "layers": layers,
    }

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("model.json", json.dumps(model, ensure_ascii=False, indent=1))
        for tname, tbytes in textures.items():
            zf.writestr(tname, tbytes)

    # Thumbnail: composite cached native-RGBA stack (or preview_base) into 256x384 transparent WebP.
    thumb_canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    for pid in (
        "back_hair", "body_inner", "neck_shadow", "face_base", "nose",
        "eye_R_sclera", "eye_R_iris", "eye_R_highlight_main", "eye_R_lashes_lower", "eye_R_lashes_upper",
        "eye_L_sclera", "eye_L_iris", "eye_L_highlight_main", "eye_L_lashes_lower", "eye_L_lashes_upper",
        "mouth_closed", "brow_R", "brow_L", "hair_side_R", "hair_side_L", "hair_bangs", "headwear",
    ):
        cached = _sheet(pid, sheets_all)
        if cached is not None:
            thumb_canvas.alpha_composite(cached[0])
    if int(np.asarray(thumb_canvas)[..., 3].max()) < 16:
        base_rgb = np.asarray(preview_base.convert("RGB"), dtype=np.uint8)
        keyed_rgb, keyed_a = _chroma_key_rgba(base_rgb)
        thumb_canvas = Image.fromarray(np.dstack([keyed_rgb, keyed_a]), mode="RGBA")
    thumb_canvas.thumbnail((256, 384), Image.Resampling.LANCZOS)
    tbuf = io.BytesIO()
    thumb_canvas.save(tbuf, format="WEBP", quality=88)
    return zbuf.getvalue(), tbuf.getvalue()


_PASS_PART_IDS: dict[str, tuple[str, ...]] = {
    "p1_body": ("back_hair", "body_inner", "headwear"),
    "p2_face": ("face_base", "brow_R", "brow_L", "nose", "mouth_closed"),
    "p3_hair": ("hair_bangs", "hair_side_R", "hair_side_L", "back_hair"),
    "p4_eyes": (
        "eye_R_sclera", "eye_R_iris", "eye_R_highlight_main", "eye_R_lashes_upper", "eye_R_lashes_lower",
        "eye_L_sclera", "eye_L_iris", "eye_L_highlight_main", "eye_L_lashes_upper", "eye_L_lashes_lower",
    ),
    "p5_expr_mouth": ("eye_R_closed", "eye_L_closed", "mouth_cavity", "mouth_lip_open", "mouth_pout"),
}


def run_nextgen_split(
    base_path: Path,
    *,
    cache_dir: Path,
    auto_regenerate: bool = False,
    api_key: str = "",
    report: Callable[[str], None] = lambda _m: None,
) -> tuple[dict[str, Image.Image], tuple[int, int], list[str], dict[str, Any]]:
    """Run the 5-pass NB3 progressive zoom-in split with optional Decision 2 smart post-processing."""
    from . import decision as vh_decision

    with Image.open(base_path) as raw_im:
        if raw_im.mode in ("RGBA", "LA", "P"):
            rgba = raw_im.convert("RGBA")
            flat = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            flat.alpha_composite(rgba)
            src = flat.convert("RGB")
        else:
            src = raw_im.convert("RGB")
    cw, ch = src.size
    arr_src = np.asarray(src, dtype=np.uint8)
    corners = np.concatenate(
        [arr_src[:8, :8].reshape(-1, 3), arr_src[:8, -8:].reshape(-1, 3),
         arr_src[-8:, :8].reshape(-1, 3), arr_src[-8:, -8:].reshape(-1, 3)],
        axis=0,
    )
    fill = tuple(int(v) for v in np.median(corners, axis=0))
    warnings: list[str] = []
    qa_info: dict[str, Any] = {"passes": {}}

    use_decision = vh_decision.available(api_key)
    state_lock = threading.Lock()
    auto_fixes: list[str] = []
    retried_passes: list[str] = []
    pass_scores: dict[str, int] = {}
    flagged_layers: list[dict[str, Any]] = []

    def _audit_and_maybe_fix_pass(
        pass_img: Image.Image,
        pass_tag: str,
        raw_layers: list[Image.Image],
        *,
        aspect_ratio: str,
    ) -> list[Image.Image]:
        if not use_decision:
            return raw_layers
        audit = vh_decision.audit_nextgen_pass(pass_tag, pass_img, raw_layers, api_key=api_key)
        if audit is None:
            return raw_layers

        best_layers = raw_layers
        best_audit = audit
        if best_audit.get("slot_remap"):
            remap = best_audit["slot_remap"]
            best_layers = [best_layers[i] for i in remap]
            with state_lock:
                auto_fixes.append(f"Auto-remapped swapped layers in NB3 {pass_tag} (zero extra API cost)")
            re_audit = vh_decision.audit_nextgen_pass(pass_tag, pass_img, best_layers, api_key=api_key)
            if re_audit is not None:
                best_audit = re_audit

        should_retry = False
        if not best_audit.get("pass") and auto_regenerate:
            with state_lock:
                if pass_tag not in retried_passes:
                    retried_passes.append(pass_tag)
                    should_retry = True

        if should_retry:
            n_lay, base_prompt = NEXTGEN_PASS_PROMPTS[pass_tag]
            note = str(best_audit.get("suggested_note") or "").strip()
            retry_prompt = f"{base_prompt}\n\nIMPORTANT CORRECTION: {note}" if note else base_prompt
            report(f"Smart QC: NB3 {pass_tag} scored {best_audit['score']}/100 — auto-regenerating once…")
            try:
                cand_layers = call_nb3_interactions_layers(
                    pass_img,
                    pass_tag=f"{pass_tag}_retry1",
                    prompt=retry_prompt,
                    n_layers=n_lay,
                    aspect_ratio=aspect_ratio,
                    cache_dir=cache_dir,
                    image_size=NEXTGEN_PASS_IMAGE_SIZES.get(pass_tag, "2K"),
                    report=report,
                )
                cand_audit = vh_decision.audit_nextgen_pass(pass_tag, pass_img, cand_layers, api_key=api_key)
                if cand_audit is not None and cand_audit.get("slot_remap"):
                    cand_layers = [cand_layers[i] for i in cand_audit["slot_remap"]]
                    with state_lock:
                        auto_fixes.append(f"Auto-remapped swapped layers in retried NB3 {pass_tag}")
                    re_cand = vh_decision.audit_nextgen_pass(pass_tag, pass_img, cand_layers, api_key=api_key)
                    if re_cand is not None:
                        cand_audit = re_cand
                if cand_audit is not None and int(cand_audit.get("score") or 0) > int(best_audit.get("score") or 0):
                    with state_lock:
                        auto_fixes.append(f"Auto-regenerated NB3 {pass_tag} ({best_audit['score']} -> {cand_audit['score']})")
                    best_layers = cand_layers
                    best_audit = cand_audit
                else:
                    with state_lock:
                        auto_fixes.append(f"Retried NB3 {pass_tag} once but kept original (higher score)")
            except Exception:
                pass

        with state_lock:
            if isinstance(best_audit.get("score"), int):
                pass_scores[pass_tag] = int(best_audit["score"])
            if not best_audit.get("pass"):
                reason = str(best_audit.get("reason") or f"NB3 {pass_tag} failed visual QC.")
                flagged_layers.append({
                    "source_key": pass_tag,
                    "cut_ids": list(_PASS_PART_IDS.get(pass_tag, ())),
                    "areas": [pass_tag],
                    "defects": [str(best_audit.get("defect") or "broken_pass")],
                    "score": best_audit.get("score"),
                    "severity": "source",
                    "reason": reason,
                    "suggested_note": str(best_audit.get("suggested_note") or ""),
                })
                warnings.append(f"Flagged for regenerate ({pass_tag}): {reason}")
        return best_layers

    # Pass 1: Whole portrait -> background, back_hair, body_inner, head_whole, headwear
    aspect = _pick_aspect(cw, ch)
    ar = NB3_ASPECTS[aspect]
    pw, ph = (cw, round(cw / ar)) if cw / max(1, ch) > ar else (round(ch * ar), ch)
    ox, oy = (pw - cw) // 2, (ph - ch) // 2
    padded = Image.new("RGB", (pw, ph), fill)
    padded.paste(src, (ox, oy))
    report("[1/5] Nano Banana 3: Splitting body, rear hair & head…")
    n1, p1_prompt = NEXTGEN_PASS_PROMPTS["p1_body"]
    p1_raw = call_nb3_interactions_layers(
        padded,
        pass_tag="p1_body",
        prompt=p1_prompt,
        n_layers=n1,
        aspect_ratio=aspect,
        cache_dir=cache_dir,
        image_size=NEXTGEN_PASS_IMAGE_SIZES.get("p1_body", "2K"),
        report=report,
    )
    p1_raw = _audit_and_maybe_fix_pass(padded, "p1_body", p1_raw, aspect_ratio=aspect)
    p1_reg, p1_rep = register_pass_layers(p1_raw, padded, use_layer0=False)
    qa_info["passes"]["p1_body"] = p1_rep
    p1_full = [lay.resize((pw, ph), Image.Resampling.LANCZOS).crop((ox, oy, ox + cw, oy + ch)) for lay in p1_reg]

    # Locate head crop from P1 layer 3 (`head_whole`), capping height at 1.25x width for long side locks.
    head_rgba = np.asarray(p1_full[3], dtype=np.uint8)
    hb = _robust_alpha_bbox(head_rgba)
    if hb is None:
        raise H3Error("NB3 Pass 1 returned an empty head layer. Try regenerating or check the base portrait.")
    hx0, hy0, hx1, hy1 = hb
    hw = max(16.0, hx1 - hx0)
    hh = min(max(16.0, hy1 - hy0), 1.25 * hw)
    head_side = max(hw, hh) * 1.18
    head_in, head_box = _crop_square(src, (hx0 + hx1) * 0.5, hy0 + hh * 0.5, head_side, 1536, fill)
    if use_decision:
        adj_head = vh_decision.verify_nextgen_crop_box(src, head_box, target_label="head", api_key=api_key)
        if adj_head is not None:
            ax, ay, asd = adj_head
            head_in, head_box = _crop_square(src, ax + asd * 0.5, ay + asd * 0.5, asd, 1536, fill)
            auto_fixes.append("Adjusted Next-Gen head crop box to prevent feature clipping")

    def _run_nb3_pair(first: tuple[Image.Image, str], second: tuple[Image.Image, str]) -> tuple[list[Image.Image], list[Image.Image]]:
        (img_a, tag_a), (img_b, tag_b) = first, second
        na, prompt_a = NEXTGEN_PASS_PROMPTS[tag_a]
        nb, prompt_b = NEXTGEN_PASS_PROMPTS[tag_b]
        with ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(
                contextvars.copy_context().run,
                call_nb3_interactions_layers,
                img_a,
                pass_tag=tag_a,
                prompt=prompt_a,
                n_layers=na,
                aspect_ratio="1:1",
                cache_dir=cache_dir,
                image_size=NEXTGEN_PASS_IMAGE_SIZES.get(tag_a, "2K"),
                report=report,
            )
            fb = pool.submit(
                contextvars.copy_context().run,
                call_nb3_interactions_layers,
                img_b,
                pass_tag=tag_b,
                prompt=prompt_b,
                n_layers=nb,
                aspect_ratio="1:1",
                cache_dir=cache_dir,
                image_size=NEXTGEN_PASS_IMAGE_SIZES.get(tag_b, "2K"),
                report=report,
            )
            return fa.result(), fb.result()

    def _audit_and_register_pair(
        first: tuple[Image.Image, str, list[Image.Image]],
        second: tuple[Image.Image, str, list[Image.Image]],
    ) -> tuple[tuple[list[Image.Image], list[dict[str, Any]]], tuple[list[Image.Image], list[dict[str, Any]]]]:
        def _finish_one(item: tuple[Image.Image, str, list[Image.Image]]) -> tuple[list[Image.Image], list[dict[str, Any]]]:
            img, tag, raw = item
            fixed = _audit_and_maybe_fix_pass(img, tag, raw, aspect_ratio="1:1")
            return register_pass_layers(fixed, img, use_layer0=True)

        with ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(contextvars.copy_context().run, _finish_one, first)
            fb = pool.submit(contextvars.copy_context().run, _finish_one, second)
            return fa.result(), fb.result()

    # Passes 2 & 3 in parallel on the head crop (+ parallel audit & SIFT registration)
    report("[2/5] Nano Banana 3: Splitting face & front/side hair in parallel…")
    p2_raw, p3_raw = _run_nb3_pair((head_in, "p2_face"), (head_in, "p3_hair"))
    report("[3/5] Auditing, registering face/hair layers & checking rear-hair coverage…")
    (p2_reg, p2_rep), (p3_reg, p3_rep) = _audit_and_register_pair(
        (head_in, "p2_face", p2_raw),
        (head_in, "p3_hair", p3_raw),
    )
    qa_info["passes"]["p2_face"] = p2_rep
    qa_info["passes"]["p3_hair"] = p3_rep
    p2_full = [_place_on_canvas(lay, head_box, (cw, ch)) for lay in p2_reg]
    p3_full = [_place_on_canvas(lay, head_box, (cw, ch)) for lay in p3_reg]

    # Rear hair coverage verification + automatic matte underlay patch
    back_hair, rear_check = verify_and_patch_rear_hair(p1_full[1], p2_full[1], p3_full[4])
    qa_info["rear_hair"] = rear_check
    if rear_check["status"] == "gap":
        warnings.append(f"Rear hair still has {rear_check['missing_after']} transparent pixels behind the face.")

    # Extend long side hair past the head crop using P1 head_whole outside the crop box (3% bottom overlap)
    bx0, by0, bs = head_box
    tail = head_rgba.copy()
    inner_x0, inner_y0 = max(0, bx0), max(0, by0)
    inner_x1, inner_y1 = min(cw, bx0 + bs), min(ch, by0 + int(bs * 0.97))
    tail[inner_y0:inner_y1, inner_x0:inner_x1, 3] = 0
    hair_side_r = p3_full[2]
    hair_side_l = p3_full[3]
    has_tail = int(np.count_nonzero(tail[..., 3] > 128)) > 160

    # Locate eye crop from P2 layer 3 (`eyes_whole`)
    eyes_arr = np.asarray(p2_full[3], dtype=np.uint8)
    eb = _robust_alpha_bbox(eyes_arr)
    if eb is None:
        raise H3Error("NB3 Pass 2 returned an empty eyes layer. Check base portrait eye visibility.")
    ex0, ey0, ex1, ey1 = eb
    eye_pair_cx = (ex0 + ex1) * 0.5
    eye_pair_w = max(16.0, ex1 - ex0)
    eye_side = max(eye_pair_w, max(16.0, ey1 - ey0)) * 1.42
    eyes_in, eye_box = _crop_square(src, eye_pair_cx, (ey0 + ey1) * 0.5, eye_side, 1536, fill)

    # Run side-hair tail classification and eye crop framing verification concurrently when both apply.
    tail_mode = "both"
    if use_decision:
        if has_tail:
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_tail = pool.submit(
                    contextvars.copy_context().run,
                    vh_decision.classify_nextgen_side_hair_tail, src, tail, api_key=api_key,
                )
                f_eye = pool.submit(
                    contextvars.copy_context().run,
                    vh_decision.verify_nextgen_crop_box, src, eye_box, target_label="pair of eyes", api_key=api_key,
                )
                picked_tail = f_tail.result()
                adj_eye = f_eye.result()
        else:
            picked_tail = None
            adj_eye = vh_decision.verify_nextgen_crop_box(src, eye_box, target_label="pair of eyes", api_key=api_key)
        if picked_tail:
            tail_mode = picked_tail
            if tail_mode != "both":
                auto_fixes.append(f"Side-hair tail classifier selected '{tail_mode}'")
        if adj_eye is not None:
            ex_a, ey_a, es_a = adj_eye
            eyes_in, eye_box = _crop_square(src, ex_a + es_a * 0.5, ey_a + es_a * 0.5, es_a, 1536, fill)
            auto_fixes.append("Adjusted Next-Gen eye crop box to keep both eyes comfortably framed")

    if has_tail and tail_mode != "discard":
        mid_x = max(0, min(cw, bx0 + bs // 2))
        if tail_mode in ("both", "viewer_left_only"):
            left_ext = tail.copy()
            if tail_mode == "both":
                left_ext[:, mid_x:, 3] = 0
            ext_r = Image.fromarray(left_ext, mode="RGBA")
            ext_r.alpha_composite(hair_side_r)
            hair_side_r = ext_r
        if tail_mode in ("both", "viewer_right_only"):
            right_ext = tail.copy()
            if tail_mode == "both":
                right_ext[:, :mid_x, 3] = 0
            ext_l = Image.fromarray(right_ext, mode="RGBA")
            ext_l.alpha_composite(hair_side_l)
            hair_side_l = ext_l

    # Passes 4 & 5 in parallel: eye sub-layers + blink/open/pout mouth (+ parallel audit & registration)
    report("[4/5] Nano Banana 3: Splitting eye sub-layers & blink/mouth kit…")
    p4_raw, p5_raw = _run_nb3_pair((eyes_in, "p4_eyes"), (head_in, "p5_expr_mouth"))
    report("[5/5] Auditing, registering eyes/mouth, splitting sub-parts & packing WebGL2 rig…")
    (p4_reg, p4_rep), (p5_reg, p5_rep) = _audit_and_register_pair(
        (eyes_in, "p4_eyes", p4_raw),
        (head_in, "p5_expr_mouth", p5_raw),
    )
    qa_info["passes"]["p4_eyes"] = p4_rep
    qa_info["passes"]["p5_expr_mouth"] = p5_rep
    p4_full = [_place_on_canvas(lay, eye_box, (cw, ch)) for lay in p4_reg]
    p5_full = [_place_on_canvas(lay, head_box, (cw, ch)) for lay in p5_reg]

    half_win = eye_pair_w * 0.22
    sclera_r, sclera_l = split_lr_emptiest(p4_full[1], eye_pair_cx, half_win)
    iris_r, iris_l = split_lr_emptiest(p4_full[2], eye_pair_cx, half_win)
    hl_r, hl_l = split_lr_emptiest(p4_full[3], eye_pair_cx, half_win)
    ulash_r, ulash_l = split_lr_emptiest(p4_full[4], eye_pair_cx, half_win)
    llash_r, llash_l = split_lr_emptiest(p4_full[5], eye_pair_cx, half_win)
    brow_r, brow_l = split_lr_emptiest(p2_full[2], eye_pair_cx, half_win)
    closed_r, closed_l = split_lr_emptiest(p5_full[1], eye_pair_cx, half_win)

    # Smart CPU tournaments for nose/mouth & open-mouth kit run concurrently when Decision 2 is enabled.
    if use_decision:
        nm_candidates = {m: split_nose_and_mouth(p2_full[4], mode=m) for m in ("auto", "gap", "all_mouth")}
        mk_candidates = {p: split_open_mouth_kit(p5_full[2], preset=p) for p in ("standard", "warm_shaded", "high_contrast")}
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_nm = pool.submit(
                contextvars.copy_context().run,
                vh_decision.pick_nextgen_nose_mouth_split, p2_full[1], nm_candidates, api_key=api_key,
            )
            f_mk = pool.submit(
                contextvars.copy_context().run,
                vh_decision.pick_nextgen_mouth_kit_preset, p5_full[2], mk_candidates, api_key=api_key,
            )
            picked_nm = f_nm.result()
            picked_mk = f_mk.result()
        nm_mode = picked_nm or "auto"
        nose_im, mouth_closed_im = nm_candidates[nm_mode]
        if nm_mode != "auto":
            auto_fixes.append(f"Selected '{nm_mode}' nose/mouth splitter via Decision 2 tournament")
        mk_preset = picked_mk or "standard"
        open_mouth_kit = mk_candidates[mk_preset]
        if mk_preset != "standard":
            auto_fixes.append(f"Selected '{mk_preset}' open-mouth kit preset via Decision 2 tournament")
    else:
        nose_im, mouth_closed_im = split_nose_and_mouth(p2_full[4])
        open_mouth_kit = split_open_mouth_kit(p5_full[2])

    if use_decision and pass_scores:
        overall = int(round(sum(pass_scores.values()) / len(pass_scores)))
        qa_info["decision"] = {
            "model": vh_decision.decisions.MODEL,
            "score": overall,
            "label": vh_decision._label_for(overall),
            "pass": overall >= vh_decision.PASS_SCORE and not flagged_layers,
            "scores": pass_scores,
            "auto_fixes": list(dict.fromkeys(auto_fixes)),
            "retried_layers": list(dict.fromkeys(retried_passes)),
            "auto_regenerate": bool(auto_regenerate),
            "flagged_layers": flagged_layers,
            "finished": int(time.time()),
        }

    sheets: dict[str, Image.Image] = {
        "back_hair": back_hair,
        "body_inner": p1_full[2],
        "headwear": p1_full[4],
        "face_base": p2_full[1],
        "nose": nose_im,
        "eye_R_sclera": sclera_r,
        "eye_R_iris": iris_r,
        "eye_R_highlight_main": hl_r,
        "eye_R_lashes_lower": llash_r,
        "eye_R_lashes_upper": ulash_r,
        "eye_R_closed": closed_r,
        "eye_L_sclera": sclera_l,
        "eye_L_iris": iris_l,
        "eye_L_highlight_main": hl_l,
        "eye_L_lashes_lower": llash_l,
        "eye_L_lashes_upper": ulash_l,
        "eye_L_closed": closed_l,
        "mouth_cavity": open_mouth_kit["mouth_cavity"],
        "mouth_tongue": open_mouth_kit["mouth_tongue"],
        "mouth_teeth": open_mouth_kit["mouth_teeth"],
        "mouth_lip_open": open_mouth_kit["mouth_lip_open"],
        "mouth_pout": p5_full[3],
        "mouth_closed": mouth_closed_im,
        "brow_R": brow_r,
        "brow_L": brow_l,
        "hair_side_R": hair_side_r,
        "hair_side_L": hair_side_l,
        "hair_bangs": p3_full[1],
    }
    return sheets, (cw, ch), warnings, qa_info
