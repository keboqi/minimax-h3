"""Image model selection, input staging and generation adapters."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Any, Callable
import uuid

from PIL import Image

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
from h3_app.gpt_image import (
    DEFAULT_GPT_IMAGE_MODELS, GPT_IMAGE_MODELS,
    GPT_IMAGE_QUALITY,
    gpt_image_credentials,
    gpt_image_max_concurrency,
)
from h3_app.hosted_image import GEMINI_NANO_BANANA_3, HOSTED_IMAGE_PROVIDERS, MAI_IMAGE, NANO_BANANA, hosted_image_endpoint
from h3_models import QWEN_IMAGE21_MODEL_CHOICES, QWEN_IMAGE21_TEXT_ENCODER_CHOICES
from .sheet import DEFAULT_FAST_SHEET_MODEL, FAST_SHEET_MODELS, normalize_fast_sheet_model

BASE_IMAGE_MODELS: dict[str, dict[str, Any]] = {
    "gpt_image": {
        "label": "GPT Image (API · T2I & I2I)",
        "family": "gpt_image",
        "supports_i2i": True,
        "requires_gpu": False,
    },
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
DEFAULT_BASE_IMAGE_MODEL = "gpt_image"

EDIT_IMAGE_MODELS: dict[str, dict[str, Any]] = {
    "gpt_image": {
        "label": "GPT Image (API)",
        "family": "gpt_image",
        "requires_gpu": False,
    },
    "nano_banana": {
        "label": "Nano Banana 3 (Gemini API)",
        "family": "nano_banana",
        "requires_gpu": False,
    },
    "ideogram46": {
        "label": "Ideogram 4.6 Dev (GPU · Snapback)",
        "family": "ideogram4",
        "requires_gpu": True,
    },
    "mai_image": {
        "label": "MAI-Image (API)",
        "family": "mai_image",
        "requires_gpu": False,
    },
}
DEFAULT_EDIT_IMAGE_MODEL = "gpt_image"
DEFAULT_PARTMAP_MODEL = NANO_BANANA


def image_model_available(model_key: str, *, gpu_available: bool) -> bool:
    """Return True if a base or edit image model can run in the current runtime."""
    spec = BASE_IMAGE_MODELS.get(model_key) or EDIT_IMAGE_MODELS.get(model_key)
    if not spec:
        return False
    if spec.get("requires_gpu", True):
        return bool(gpu_available)
    if model_key == "gpt_image":
        return bool(gpt_image_credentials().available)
    if model_key in (NANO_BANANA, MAI_IMAGE):
        return hosted_image_endpoint(model_key) is not None
    return False


def fast_sheet_model_available(sheet_model: str) -> bool:
    """Return True if a Fast 6-in-1 contact-sheet model has configured API credentials."""
    spec = FAST_SHEET_MODELS.get(sheet_model)
    if not spec:
        return False
    provider = spec.get("provider")
    if provider == "gpt_image":
        return bool(gpt_image_credentials().available)
    if provider == NANO_BANANA:
        return hosted_image_endpoint(NANO_BANANA) is not None
    return False


def layer_edit_concurrency(edit_model: str) -> int:
    """Maximum parallel layer edits for an edit model (1 for local GPU, up to API concurrency for cloud)."""
    model_key = edit_model if edit_model in EDIT_IMAGE_MODELS else DEFAULT_EDIT_IMAGE_MODEL
    spec = EDIT_IMAGE_MODELS[model_key]
    if spec.get("requires_gpu", True):
        return 1
    if model_key == "gpt_image":
        creds = gpt_image_credentials()
        return max(1, gpt_image_max_concurrency(DEFAULT_GPT_IMAGE_MODELS, creds.default_endpoints, credentials=creds))
    return 4


@contextmanager
def private_image_runtime(runtime: RuntimeConfig):
    """Stage a single provider call privately, including its provenance and extra outputs."""
    if not getattr(runtime, "output_dir", None):
        # In-memory providers have no managed output directory.
        yield runtime
        return
    staging = runtime.output_dir / "h3" / "image_staging" / ".virtual-hosts"
    staging.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=staging, prefix="job-") as temp:
        # Hosted models write directly. Local models use a ComfyUI-relative SaveImage prefix.
        yield replace(runtime, output_root=Path(temp), image_staging_subdir=f".virtual-hosts/{Path(temp).name}")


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
    gpt_model: str = "",
) -> Path:
    """Run GPT Image, Nano Banana, or MAI-Image (T2I or I2I/layer edit) without requiring local GPU."""
    spec = BASE_IMAGE_MODELS.get(model_key) or EDIT_IMAGE_MODELS.get(model_key)
    label = spec["label"] if spec else model_key

    if model_key == "gpt_image":
        if gpt_model and gpt_model not in GPT_IMAGE_MODELS:
            raise H3Error("Unknown GPT Image portrait model.")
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
            creds = gpt_image_credentials()
            req = GptImageRequest(
                prompt=prompt,
                models=(gpt_model,) if gpt_model else DEFAULT_GPT_IMAGE_MODELS,
                endpoints=creds.default_endpoints,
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
        if width == height:
            aspect = "1:1"
        elif height > width:
            aspect = "9:16" if (height / max(1, width)) >= 1.65 else "2:3"
        else:
            aspect = "3:2"
        gen = generate_hosted_image(
            model_key,
            GEMINI_NANO_BANANA_3 if is_edit and model_key == NANO_BANANA else provider.default_model,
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
    gpt_model: str = "",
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
            is_edit=False, gpt_model=gpt_model,
        )

    staged_names, staged_files = _stage_reference_images(reference_images, runtime)

    def prog_cb(_p=None, desc="", **_kw):
        if desc:
            progress(str(desc))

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


def _run_fast_sheet_model(
    *,
    sheet_model: str = DEFAULT_FAST_SHEET_MODEL,
    prompt: str,
    reference_images: tuple[str, ...] = (),
    runtime: RuntimeConfig,
    progress: Callable[[str], None],
) -> Path:
    """Generate a single 6-panel contact sheet with GPT Image 2.5 Sunburst or Nano Banana 3 2K."""
    model_key = normalize_fast_sheet_model(sheet_model)
    spec = FAST_SHEET_MODELS[model_key]
    label = spec["label"]
    refs = tuple(str(p) for p in reference_images if p)

    if spec["provider"] == "gpt_image":
        creds = gpt_image_credentials()
        models = tuple(spec.get("models") or (spec["model"],))
        req = GptImageRequest(
            prompt=prompt,
            models=models,
            endpoints=creds.default_endpoints,
            quality=spec.get("quality", "medium"),
            width=int(spec["width"]),
            height=int(spec["height"]),
            batch_count=1,
            reference_images=refs,
        )
        gen = generate_gpt_image(req, runtime)
        return _consume_image_generator(gen, progress, label)

    if spec["provider"] == NANO_BANANA:
        gen = generate_hosted_image(
            NANO_BANANA,
            spec["model"],
            spec.get("resolution", "2K"),
            1,
            prompt,
            list(refs),
            runtime,
            aspect_ratio=spec.get("aspect_ratio", "1:1"),
        )
        return _consume_image_generator(gen, progress, label)

    raise H3Error(f"Unsupported fast-sheet model '{sheet_model}'.")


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
