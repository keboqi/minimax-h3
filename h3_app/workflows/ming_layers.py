"""Ming-Image 0.2 layer decomposition using native ComfyUI nodes."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from h3_app.catalog import DEFAULT_GEMINI_PROMPT_MODEL, LAYER_STAGING
from h3_app.errors import H3Error
from h3_app.graph import Graph
from h3_gpu import is_b300
from h3_models import MODEL_SPECS

LAYER_MODEL = "Ming-Image 0.2 Design-Layer"
MIN_LAYERS, MAX_LAYERS = 2, 35
DEFAULT_LAYERS = 4
LAYER_RESOLUTIONS = (512, 1024)
DEFAULT_LAYER_RESOLUTION = 1024
LAYER_MODES = ("general", "rigging", "bbox")
DEFAULT_LAYER_MODE = "general"

_GENERAL_PLAN_SYSTEM = """\
You are a graphic-design layer decomposition planner for Ming-Image 0.2 Design-Layer.
Inspect the image and decompose it into independently editable RGBA layers ordered FRONT to BACK.
- Every layer must be one visible semantic group (foreground text/title, badge/logo, person/subject, coherent object, panel/card, decorative accent, etc.).
- The LAST layer is always the full-canvas Background / environment (absorbing supporting surfaces under subjects).
- Write each layer description concisely and directly about the content; do NOT narrate your reasoning.
- Output ONLY lines in this exact format (no markdown fences, no intro or outro):
Layer 1: <concise frontmost layer description>
Layer 2: <concise layer description>
...
Layer N: Background. <concise background description>"""

_RIGGING_PLAN_SYSTEM = """\
You are a 2D character rigging and semantic layer-decomposition expert for Ming-Image 0.2 Design-Layer.
Inspect the flattened character illustration and decompose it into editable RGBA rigging parts ordered FRONT to BACK by actual occlusion.
- Choose a variable number of NONEMPTY character layers plus ONE mandatory full-canvas Background layer at the end.
- Separate actual front and back hair where depth requires it. Give visible headwear, eyewear, earwear, neckwear, tails, wings, held props, or accessories their own layers.
- Separate facial features (eyes, eyebrows, mouth) from the Head (Source Base) when clearly distinct.
- Separate garments (topwear, bottomwear, outerwear) and limbs (arms/sleeves/hands, legs/footwear). If one arm or leg crosses in front of or occludes the other, split into Near and Far layers.
- Order all layers strictly FRONT to BACK so compositing Layer N down to Layer 1 reproduces the image.
- Output ONLY lines in this exact format (no markdown fences, no intro or outro):
Layer 1: <Part Name>. <concise visual description>
Layer 2: <Part Name>. <concise visual description>
...
Layer N: Background. <concise background description>"""

_LAYER_LINE_RE = re.compile(r"^\s*(?:[-*]\s*)?Layer\s+(\d+)\s*:\s*(.+?)\s*$", re.IGNORECASE)


def active_layer_model_keys() -> tuple[str, str, str]:
    """Return the active (DiT, text encoder, VAE) keys for Ming-Image 0.2 Design-Layer."""
    if is_b300():
        return ("ming_image_layer_bf16", "ming_image_layer_text_bf16", "ming_image_vae")
    return ("ming_image_layer_int8", "ming_image_layer_text_int8", "ming_image_vae")


LAYER_MODEL_KEYS = active_layer_model_keys()


def validate_layer_resolution(value: Any) -> int:
    if value is None or value == "":
        return DEFAULT_LAYER_RESOLUTION
    try:
        if type(value) not in (int, str):
            raise ValueError
        resolution = int(value)
    except (TypeError, ValueError) as exc:
        raise H3Error("Working resolution must be 512 or 1024.") from exc
    if resolution not in LAYER_RESOLUTIONS:
        raise H3Error("Working resolution must be 512 or 1024.")
    return resolution


def validate_layer_mode(value: Any) -> str:
    mode = str(value or DEFAULT_LAYER_MODE).strip().lower()
    if mode not in LAYER_MODES:
        raise H3Error(f"Choose a decomposition mode from: {', '.join(LAYER_MODES)}.")
    return mode


def validate_layer_boxes(boxes: Any) -> list[dict[str, Any]]:
    if not isinstance(boxes, list) or not boxes:
        raise H3Error("Draw at least one bounding box on the image.")
    if len(boxes) > MAX_LAYERS - 1:
        raise H3Error(f"Choose at most {MAX_LAYERS - 1} bounding boxes (plus background).")
    cleaned: list[dict[str, Any]] = []
    for index, entry in enumerate(boxes, 1):
        if not isinstance(entry, dict):
            raise H3Error(f"Bounding box {index} is invalid.")
        coords = entry.get("box")
        if not isinstance(coords, (list, tuple)) or len(coords) != 4:
            raise H3Error(f"Bounding box {index} must contain four coordinates [x1, y1, x2, y2].")
        try:
            if any(isinstance(c, bool) for c in coords):
                raise ValueError
            x1, y1, x2, y2 = (int(round(float(c))) for c in coords)
        except (TypeError, ValueError, OverflowError) as exc:
            raise H3Error(f"Bounding box {index} coordinates must be numbers from 0 to 999.") from exc
        if not (0 <= x1 < x2 <= 999 and 0 <= y1 < y2 <= 999):
            raise H3Error(f"Bounding box {index} must have valid 0–999 xyxy coordinates.")
        label = str(entry.get("label") or "").strip()
        if len(label) > 200:
            raise H3Error(f"Bounding box {index} label must be at most 200 characters.")
        cleaned.append({"box": [x1, y1, x2, y2], "label": label})
    return cleaned


def format_bbox_plan(boxes: list[dict[str, Any]]) -> str:
    lines = []
    for index, entry in enumerate(boxes, 1):
        x1, y1, x2, y2 = entry["box"]
        label = entry.get("label", "").strip()
        suffix = f"; target: {label}." if label else "."
        lines.append(
            f"Layer {index}: The foreground element at bbox [{x1}, {y1}, {x2}, {y2}] "
            f"(normalized 0-999 coordinates on a 1000x1000 scale, xyxy){suffix}"
        )
    lines.append(f"Layer {len(boxes) + 1}: The remaining background.")
    return "\n".join(lines)


def layer_prompt(count, plan, *, mode: str = DEFAULT_LAYER_MODE, boxes: Any = None):
    mode = validate_layer_mode(mode)
    if mode == "bbox":
        validated_boxes = validate_layer_boxes(boxes)
        count = len(validated_boxes) + 1
        body = format_bbox_plan(validated_boxes)
        return (
            f"Decompose this image into {count} layers with the following specifications:\n\n"
            f"Number of layers: {count}\n{body}"
        )
    if type(count) is not int or not MIN_LAYERS <= count <= MAX_LAYERS:
        raise H3Error(f"Choose a whole number of layers from {MIN_LAYERS} to {MAX_LAYERS}.")
    if not isinstance(plan, str) or len(plan) > 8000:
        raise H3Error("The layer plan must be text of up to 8,000 characters.")
    plan = plan.strip()
    if not plan:
        return f"Decompose this image into {count} layers."
    if plan.lower().startswith("decompose this image into"):
        return plan
    return (
        f"Decompose this image into {count} layers with the following specifications:\n\n"
        f"Number of layers: {count}\n{plan}"
    )


def parse_planned_layers(reply: str) -> tuple[int, str]:
    lines = []
    for raw in str(reply or "").splitlines():
        match = _LAYER_LINE_RE.match(raw)
        if match:
            lines.append(f"Layer {len(lines) + 1}: {match.group(2).strip()}")
    if len(lines) < MIN_LAYERS:
        raise H3Error("Gemini did not return a valid multi-layer plan. Try again or write the plan manually.")
    if len(lines) > MAX_LAYERS:
        raise H3Error(f"Gemini returned more than {MAX_LAYERS} layers. Try again with fewer layers.")
    return len(lines), "\n".join(lines)


def plan_layers_with_gemini(
    image_path: Path,
    *,
    mode: str = DEFAULT_LAYER_MODE,
    count: int | None = None,
    owner: str | None = None,
    model: str = DEFAULT_GEMINI_PROMPT_MODEL,
) -> dict[str, Any]:
    """Use Gemini vision to generate a front-to-back Ming-Image 0.2 layer plan."""
    from h3_app.llm import client as llm_client, gemini
    from h3_app.llm.config import PROVIDER_GEMINI, load_llm_settings

    mode = validate_layer_mode(mode)
    if mode == "bbox":
        raise H3Error("Bounding-box mode uses drawn boxes directly and does not need auto-planning.")
    if count is not None and (type(count) is not int or not MIN_LAYERS <= count <= MAX_LAYERS):
        raise H3Error(f"Choose a whole number of layers from {MIN_LAYERS} to {MAX_LAYERS}.")

    system_prompt = _RIGGING_PLAN_SYSTEM if mode == "rigging" else _GENERAL_PLAN_SYSTEM
    system_prompt += f"\nProduce at most {MAX_LAYERS} layers including the background."
    if mode == "rigging":
        user_text = (
            f"Create a 2D character-rigging decomposition plan for this image with about {count} layers "
            "(adjust slightly if needed for visible distinct parts, ending with Background)."
            if count is not None
            else "Create a complete 2D character-rigging decomposition plan for this image, choosing the right number of non-empty layers and ending with Background."
        )
    else:
        user_text = (
            f"Create a graphic-design layer decomposition plan with exactly {count} layers, ordered front to back, ending with Background."
            if count is not None
            else "Create a clean graphic-design layer decomposition plan for this image, ordered front to back, ending with Background."
        )

    with gemini.owner_context(owner):
        cfg = load_llm_settings()
        if cfg.provider != PROVIDER_GEMINI:
            text, used_model = llm_client.complete(
                system_prompt=system_prompt,
                user_text=user_text,
                media=[("source image", Path(image_path))],
                backend="global",
                temperature=0.2,
                max_tokens=2048,
                timeout=120,
                action="layer plan generation",
                settings=cfg,
            )
            if not text:
                raise H3Error(f"{cfg.provider_label} returned an empty layer plan.")
            planned_count, plan = parse_planned_layers(text)
            return {"count": planned_count, "plan": plan, "mode": mode, "model": used_model}
        target_model = model or cfg.gemini_model
        key = gemini.api_key(model=target_model)
        with gemini.Session(key) as session:
            parts = [session.file_part(Path(image_path)), {"text": user_text}]
            payload = session.generate(
                target_model,
                parts,
                generation_config={"temperature": 0.2, "maxOutputTokens": 2048},
                system_prompt=system_prompt,
                timeout=120,
                action="layer plan generation",
            )
    text = gemini.reply_text(payload)
    if not text:
        reason = gemini.empty_reply_reason(payload)
        raise H3Error(f"Gemini returned an empty layer plan ({reason}).")
    planned_count, plan = parse_planned_layers(text)
    return {"count": planned_count, "plan": plan, "mode": mode, "model": model or cfg.gemini_model}


def build_ming_layers_graph(*, source, width, height, count, prompt, seed, token):
    graph = Graph()

    def add(kind, **inputs):
        return Graph.out(graph.add(kind, **inputs))

    unet, encoder, vae_name = (MODEL_SPECS[key].local_name for key in active_layer_model_keys())
    model = add("UNETLoader", unet_name=unet, weight_dtype="default")
    model = add("ModelSamplingFlux", model=model, max_shift=1.15, base_shift=0.5, width=width, height=height)
    clip = add("CLIPLoader", clip_name=encoder, type="qwen_image", device="default")
    vae = add("VAELoader", vae_name=vae_name)
    image = graph.add("LoadImage", image=source)
    rgba = add("JoinImageWithAlpha", image=Graph.out(image), alpha=Graph.out(image, 1))
    guide = add("ImageScale", image=rgba, upscale_method="lanczos", width=width, height=height, crop="disabled")
    reference = {"images.image_1": guide}
    positive = add("TextEncodeMingImageEdit", clip=clip, vae=vae, prompt=prompt, **reference)
    negative = add("TextEncodeMingImageEdit", clip=clip, vae=vae, prompt="", **reference)
    # This node produces [1, 16, count + 1, H/8, W/8]. Frame zero is the
    # model's composite. The following frames are layers, front to back.
    latent = add("EmptyHunyuanLatentVideo", width=width, height=height, length=4 * count + 1, batch_size=1)
    sampled = add("KSampler", model=model, positive=positive, negative=negative, latent_image=latent,
                  seed=seed, steps=12, cfg=2.0, sampler_name="euler", scheduler="simple", denoise=1.0)
    for index in range(1, count + 1):
        frame = add("LatentCut", samples=sampled, dim="t", index=index, amount=1)
        decoded = add("VAEDecode", samples=frame, vae=vae)
        graph.add("SaveImage", images=decoded, filename_prefix=f"h3/{LAYER_STAGING}/{token}_{index:02d}")
    return graph.nodes
