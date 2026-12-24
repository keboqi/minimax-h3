"""Pure sampling, Turbo, upscale and attention rules derived from settings."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from h3_gpu import uses_pytorch_attention, normalize_attention_mode

from h3_app.catalog import (
    AUTO_RESOLUTION_MEGAPIXEL_PRESETS,
    AUTO_RESOLUTION_PIXEL_CAP,
    AUTO_SOL_TOKEN_THRESHOLD,
    BUILTIN_TURBO_SETTINGS,
    DEFAULT_AUTO_RESOLUTION_MEGAPIXELS,
    DEFAULT_IMAGE_VAE,
    DEFAULT_RESULT_FORMAT,
    DEFAULT_TURBO,
    H3_CONTEXT_WINDOW_CARRY_FRAMES,
    H3_CONTEXT_WINDOW_COMPACT_FRAMES,
    H3_CONTEXT_WINDOW_FUSE_METHOD,
    H3_CONTEXT_WINDOW_LONG_FRAMES,
    H3_CONTEXT_WINDOW_OVERLAP_FRAMES,
    H3_CONTEXT_WINDOW_PIXEL_THRESHOLD,
    H3_SINGLE_WINDOW_MAX_FRAMES,
    LEGACY_TURBO_VARIANTS,
    H3_LATENT_UPSCALE_STANDARD,
    H3_REGENERATE_MODELS,
    H3_TEMPORAL_UPSCALE_MODES,
    IMAGE_VAE_CHOICES,
    LIGHTX2V_4STEP_TURBO,
    LIGHTX2V_8STEP_TURBO,
    LIGHTX2V_FUSION_TURBO_SETTINGS,
    MAX_IMAGE_FRAMES,
    MIN_IMAGE_FRAMES,
    NATIVE_PIXEL_CAP,
    RESOLUTION_TIERS,
    RESULT_FORMATS,
    SINGLE_FRAME_IMAGE_VAE,
    SLA_PRESET_INPUTS,
    TURBO_SETTINGS,
    DMAD_4STEP_LORA,
    DMAD_8STEP_LORA,
    PIKA_FLEX,
    STANDARD_TURBO_LORA_SETTINGS,
    UPSCALE_RESOLUTION_PRESETS,
)
from h3_app.errors import H3Error
from h3_models import H3_LATENT_UPSCALER_MODEL_CHOICES, MODEL_SPECS


def upscale_target_dimensions(
    source_width: int, source_height: int, preset: str
) -> tuple[int, int]:
    try:
        max_width, max_height = UPSCALE_RESOLUTION_PRESETS[str(preset)]
        source_width, source_height = int(source_width), int(source_height)
    except (KeyError, TypeError, ValueError) as exc:
        raise H3Error(f"Unknown upscale resolution preset: {preset}") from exc
    scale = min(max_width / source_width, max_height / source_height)
    # SeedVR2 can preserve the fitted source ratio exactly.
    # LTX applies its required latent alignment inside its graph.
    width = max(1, int(round(source_width * scale)))
    height = max(1, int(round(source_height * scale)))
    return min(width, max_width), min(height, max_height)


def normalize_turbo_variant(value: str) -> str:
    value = LEGACY_TURBO_VARIANTS.get(value, value)
    return value if value in TURBO_SETTINGS else DEFAULT_TURBO


def turbo_steps_for(value: str) -> int:
    return TURBO_SETTINGS[normalize_turbo_variant(value)].steps


def turbo_strength_for(value: str) -> float:
    return TURBO_SETTINGS[normalize_turbo_variant(value)].strength


def turbo_uses_custom_nodes(value: str) -> bool:
    return TURBO_SETTINGS[normalize_turbo_variant(value)].custom_nodes


def is_builtin_turbo_variant(value: str | None) -> bool:
    """Return whether ``value`` is a built-in (no-LoRA) Turbo mode."""
    return bool(value) and str(value) in BUILTIN_TURBO_SETTINGS


def is_lightx2v_turbo_lora(turbo_variant: str, lora_filename: str | None) -> bool:
    """Return whether a configured LightX2V Turbo LoRA is active."""
    return bool(lora_filename) and normalize_turbo_variant(turbo_variant) in {
        LIGHTX2V_4STEP_TURBO,
        LIGHTX2V_8STEP_TURBO,
        *LIGHTX2V_FUSION_TURBO_SETTINGS,
    }


def lightx2v_uses_768p_schedule(turbo_variant: str, lora_filename: str | None) -> bool:
    """Older 768p FL2VA Turbo checkpoints (4-step, 8-step v1.0/v1.1) use shifts 6/3.

    8-step v1.2 (FL2VA and Ref2VA), Turbo Fusion v1.0, and Ref2VA checkpoints keep 12/3.
    """
    if normalize_turbo_variant(turbo_variant) in LIGHTX2V_FUSION_TURBO_SETTINGS:
        return False
    name = Path(str(lora_filename)).name.lower()
    return is_lightx2v_turbo_lora(turbo_variant, lora_filename) and (
        "768p" in name and "fl2v" in name and "8step_v1.2" not in name
    )


def turbo_sampler_name(turbo_variant: str, lora_filename: str | None) -> str:
    # Built-in Turbo checkpoints (e.g. 10Eros v1.0) run Euler without a LoRA.
    if is_builtin_turbo_variant(turbo_variant):
        return "euler"
    # DMAD's trained re-noise rule is implemented by ComfyUI's stock LCM.
    # A missing LoRA means normal generation and keeps res_multistep.
    if lora_filename and normalize_turbo_variant(turbo_variant) in {DMAD_4STEP_LORA, DMAD_8STEP_LORA, PIKA_FLEX}:
        return "lcm"
    return (
        "euler"
        if is_lightx2v_turbo_lora(turbo_variant, lora_filename)
        or (
            lora_filename
            and normalize_turbo_variant(turbo_variant) in STANDARD_TURBO_LORA_SETTINGS
        )
        else "res_multistep"
    )


def turbo_sigma_shifts(
    turbo_variant: str, lora_filename: str | None,
) -> tuple[float, float] | None:
    """Return a trained video/audio shift override for an active adapter."""
    if is_builtin_turbo_variant(turbo_variant):
        return 12.0, 3.0
    if not lora_filename:
        return None
    if turbo_variant == PIKA_FLEX or turbo_variant in LIGHTX2V_FUSION_TURBO_SETTINGS:
        return 12.0, 3.0
    if turbo_variant in {DMAD_4STEP_LORA, DMAD_8STEP_LORA}:
        return 12.0, 2.0
    if lightx2v_uses_768p_schedule(turbo_variant, lora_filename):
        return 6.0, 3.0
    return None


def h3_latent_upscaler_settings(model_choice: str) -> tuple[str, str, str]:
    key = H3_LATENT_UPSCALER_MODEL_CHOICES.get(str(model_choice))
    if key is None:
        raise H3Error(f"Unknown H3 latent upscaler model: {model_choice}")
    precision = {
        "h3_latent_upscaler_3d_bf16": "bf16",
        "h3_latent_upscaler_3d_fp16": "fp16",
        "h3_latent_upscaler_3d_fp32": "fp32",
    }[key]
    return key, MODEL_SPECS[key].local_name, precision


def resolve_h3_temporal_upscale_mode(value: str | None) -> str:
    """Resolve a UI label or raw upstream motion_mode into the ComfyUI node value."""
    text = str(value or "").strip()
    if not text:
        return next(iter(H3_TEMPORAL_UPSCALE_MODES.values()))
    if text in H3_TEMPORAL_UPSCALE_MODES:
        return H3_TEMPORAL_UPSCALE_MODES[text]
    if text in H3_TEMPORAL_UPSCALE_MODES.values():
        return text
    lowered = text.lower()
    for label, raw in H3_TEMPORAL_UPSCALE_MODES.items():
        if lowered in {label.lower(), raw.lower()}:
            return raw
    raise H3Error(
        "Unknown temporal latent upscale mode. Choose one of: "
        + ", ".join(H3_TEMPORAL_UPSCALE_MODES)
        + "."
    )


def resolve_h3_latent_upscale_method(value: str | None) -> str:
    normalized = str(value or H3_LATENT_UPSCALE_STANDARD).strip().lower()
    aliases = {
        **{name.lower(): name for name in H3_REGENERATE_MODELS},
        "full-frame": H3_LATENT_UPSCALE_STANDARD,
        "full frame": H3_LATENT_UPSCALE_STANDARD,
        "standard": H3_LATENT_UPSCALE_STANDARD,
        H3_LATENT_UPSCALE_STANDARD.lower(): H3_LATENT_UPSCALE_STANDARD,
        # MMH3 Split Upscale was removed; saved selections use full-frame refinement.
        "split": H3_LATENT_UPSCALE_STANDARD,
        "mmh3 split upscale": H3_LATENT_UPSCALE_STANDARD,
        "mmh3 split upscale (experimental)": H3_LATENT_UPSCALE_STANDARD,
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise H3Error(
            "Unknown H3 latent upscale method. Choose full-frame refinement "
            "or H3 Regenerate."
        ) from exc


def frame_length(duration: float) -> int:
    frames = max(5, round(float(duration) * 24))
    return frames + (5 - (frames % 17)) % 17


def normalize_result_format(value: Any) -> str:
    requested = str(value or DEFAULT_RESULT_FORMAT).strip().lower()
    for result_format in RESULT_FORMATS:
        if requested == result_format.lower():
            return result_format
    raise H3Error(
        f"Unsupported result format: {value!r}. Choose {', '.join(RESULT_FORMATS)}."
    )


def validate_image_frame_count(value: Any) -> int:
    try:
        frames = int(value)
    except (TypeError, ValueError) as exc:
        raise H3Error("Image frame count must be an integer.") from exc
    if not MIN_IMAGE_FRAMES <= frames <= MAX_IMAGE_FRAMES:
        raise H3Error(
            f"Image frame count must be between {MIN_IMAGE_FRAMES} and "
            f"{MAX_IMAGE_FRAMES}."
        )
    return frames


def normalize_image_vae(value: Any) -> str:
    requested = str(value or DEFAULT_IMAGE_VAE).strip().lower()
    for choice in IMAGE_VAE_CHOICES:
        if requested == choice.lower():
            return choice
    raise H3Error(
        f"Unsupported image VAE: {value!r}. Choose {', '.join(IMAGE_VAE_CHOICES)}."
    )


def image_sampling_length(frame_count: int) -> int:
    """Return the smallest native H3 temporal packet covering the request."""
    return 5 if validate_image_frame_count(frame_count) <= 5 else 22


def single_frame_image_sampling_length(frame_count: int) -> int:
    """Use the publisher-supported first slice of H3's shortest packet."""
    frames = validate_image_frame_count(frame_count)
    if frames != 1:
        raise H3Error(
            "Single-frame 500K supports exactly one output image. "
            "Select the official video VAE for multi-frame image results."
        )
    return 5


def selected_image_sampling_length(frame_count: int, image_vae: Any) -> int:
    return (
        single_frame_image_sampling_length(frame_count)
        if normalize_image_vae(image_vae) == SINGLE_FRAME_IMAGE_VAE
        else image_sampling_length(frame_count)
    )


def snap_to_grid(value: int | float, grid: int = 32) -> int:
    grid = max(1, int(grid))
    return max(grid, round(int(value) / grid) * grid)


def snap32(value: int | float) -> int:
    return snap_to_grid(value, 32)


def snap64(value: int | float) -> int:
    return snap_to_grid(value, 64)


def validate_resolution(width: int | float, height: int | float) -> tuple[int, int]:
    resolved_width = snap32(width)
    resolved_height = snap32(height)
    return resolved_width, resolved_height


def h3_latent_upscale_dimensions(
    width: int | float,
    height: int | float,
) -> tuple[int, int, int, int]:
    """Return auto-aligned 2x source/target canvases for native H3 upscale."""
    target_width, target_height = snap64(width), snap64(height)
    source_width = target_width // 2
    source_height = target_height // 2
    return source_width, source_height, target_width, target_height


def resolution_for_aspect_ratio(
    source_width: int | float,
    source_height: int | float,
    *,
    preserve_native: bool = False,
    alignment: int = 32,
    pixel_cap: int = AUTO_RESOLUTION_PIXEL_CAP,
) -> tuple[int, int]:
    """Return an aligned native or capped canvas matching an image ratio."""
    width = float(source_width)
    height = float(source_height)
    if (
        not math.isfinite(width)
        or not math.isfinite(height)
        or width <= 0
        or height <= 0
    ):
        raise H3Error("The start frame has no usable image dimensions.")

    if preserve_native:
        return snap_to_grid(width, alignment), snap_to_grid(height, alignment)

    # Do not upscale a smaller source image. Preserve its native dimensions;
    # only oversized inputs need aspect-ratio-based downscaling.
    resolved_pixel_cap = int(pixel_cap)
    if resolved_pixel_cap < 1:
        raise H3Error("The automatic resolution pixel cap must be positive.")
    if width * height <= resolved_pixel_cap:
        return int(width), int(height)

    ratio = width / height
    if ratio >= 1:
        resolved_width = max(
            alignment,
            math.floor(math.sqrt(resolved_pixel_cap * ratio) / alignment) * alignment,
        )
        resolved_height = max(
            alignment,
            math.floor(resolved_width / ratio / alignment) * alignment,
        )
    else:
        resolved_height = max(
            alignment,
            math.floor(math.sqrt(resolved_pixel_cap / ratio) / alignment) * alignment,
        )
        resolved_width = max(
            alignment,
            math.floor(resolved_height * ratio / alignment) * alignment,
        )

    # Rounding to the model grid can cross the selected pixel boundary.
    while resolved_width * resolved_height > resolved_pixel_cap:
        if ratio >= 1:
            resolved_width = max(alignment, resolved_width - alignment)
            resolved_height = max(
                alignment,
                math.floor(resolved_width / ratio / alignment) * alignment,
            )
        else:
            resolved_height = max(alignment, resolved_height - alignment)
            resolved_width = max(
                alignment,
                math.floor(resolved_height * ratio / alignment) * alignment,
            )
    return resolved_width, resolved_height


def resolution_summary(width: int | float, height: int | float) -> str:
    try:
        resolved_width, resolved_height = validate_resolution(width, height)
    except Exception as exc:
        return f"⚠️ {exc}"
    pixels = resolved_width * resolved_height
    megapixels = pixels / 1_000_000
    baseline = 864 * 480
    relative = pixels / baseline
    canvas = "native-sized" if pixels <= NATIVE_PIXEL_CAP else "extended/experimental"
    ratio = resolved_width / resolved_height
    return (
        f"**{resolved_width}×{resolved_height}** · {megapixels:.2f} MP · "
        f"{ratio:.2f}:1 · {canvas} · approximately **{relative:.1f}×** "
        "the pixel workload of 864×480."
    )


def auto_resolution_pixel_cap(value: str | None) -> int:
    preset = str(value or DEFAULT_AUTO_RESOLUTION_MEGAPIXELS)
    try:
        return AUTO_RESOLUTION_MEGAPIXEL_PRESETS[preset]
    except KeyError as exc:
        raise H3Error(f"Unknown automatic resolution cap: {value}") from exc


def resolution_choice_values(name: str, tier: str) -> tuple[int, int, str]:
    key = str(tier).strip().lower()
    if key not in RESOLUTION_TIERS:
        raise H3Error(f"Unknown resolution tier: {tier}")

    table = RESOLUTION_TIERS[key]
    if name not in table:
        name = next(choice for choice in table if choice.startswith("16:9 ·"))

    width, height = table[name]
    return (
        width,
        height,
        f"**{dict(draft='768p', fast='1080p', large='2k')[key]}** · "
        + resolution_summary(width, height),
    )


def normalize_paths(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [str(value)]
    result: list[str] = []
    for item in value:
        if item is None:
            continue
        if isinstance(item, str):
            result.append(item)
        elif isinstance(item, Path):
            result.append(str(item))
        elif hasattr(item, "name"):
            result.append(str(item.name))
        else:
            result.append(str(item))
    return result


def collect_reference_slots(*groups: Any) -> list[str]:
    collected: list[str] = []
    for group in groups:
        collected.extend(normalize_paths(group))
    return [path for path in collected if path]


def video_latent_t(frame_count: int) -> int:
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def h3_uses_context_windows(result_format: str, duration: float) -> bool:
    """Whether a single H3 run exceeds the native 15 s window and needs sequential context windows."""
    return (
        normalize_result_format(result_format) != "Image"
        and frame_length(duration) > H3_SINGLE_WINDOW_MAX_FRAMES
    )


def h3_context_window_length(width: int, height: int) -> int:
    """17n+5 window length in pixel frames sized to keep per-window token count bounded."""
    return (
        H3_CONTEXT_WINDOW_LONG_FRAMES
        if int(width) * int(height) <= H3_CONTEXT_WINDOW_PIXEL_THRESHOLD
        else H3_CONTEXT_WINDOW_COMPACT_FRAMES
    )


def h3_context_window_sequential_steps(steps: int) -> int:
    """Number of sequential warm-up steps before the joint pyramid-fused finish."""
    total = int(steps)
    if total <= 1:
        return 0
    if total <= 4:
        return total - 1
    if total <= 8:
        return total - 2
    return max(1, total - max(2, round(total / 3)))


def h3_context_window_count(
    frames: int,
    context_length: int,
    overlap: int = H3_CONTEXT_WINDOW_OVERLAP_FRAMES,
) -> int:
    """Exact window count produced by ComfyUI STATIC_STANDARD on H3 video latents."""
    total_latents = video_latent_t(int(frames))
    window_latents = video_latent_t(int(context_length))
    if total_latents <= window_latents:
        return 1
    overlap_latents = min(video_latent_t(int(overlap)), window_latents - 5)
    stride = max(1, window_latents - overlap_latents)
    return 1 + math.ceil((total_latents - window_latents) / stride)


def h3_context_window_plan(
    result_format: str,
    width: int,
    height: int,
    duration: float,
    steps: int,
    *,
    latent_upscale: bool = False,
    turbo_variant: str | None = None,
) -> dict[str, Any] | None:
    """Resolved sequential context-window plan for >15 s H3 runs, or None for single-window clips."""
    if not h3_uses_context_windows(result_format, duration):
        return None
    frames = frame_length(duration)
    target_width, target_height = int(width), int(height)
    if latent_upscale:
        stage1_width, stage1_height, target_width, target_height = h3_latent_upscale_dimensions(
            target_width, target_height
        )
    else:
        stage1_width, stage1_height = target_width, target_height
    stage1_steps = 6 if turbo_variant == PIKA_FLEX else int(steps)
    sequential_steps = h3_context_window_sequential_steps(stage1_steps)
    stage1_length = h3_context_window_length(stage1_width, stage1_height)
    stage2_length = h3_context_window_length(target_width, target_height) if latent_upscale else None
    overlap = H3_CONTEXT_WINDOW_OVERLAP_FRAMES
    return {
        "frames": frames,
        "context_length": stage1_length,
        "stage2_context_length": stage2_length,
        "context_overlap": overlap,
        "carry_frames": H3_CONTEXT_WINDOW_CARRY_FRAMES,
        "fuse_method": H3_CONTEXT_WINDOW_FUSE_METHOD,
        "sequential_steps": sequential_steps,
        "joint_steps": max(0, stage1_steps - sequential_steps),
        "stage1_windows": h3_context_window_count(frames, stage1_length, overlap),
        "stage2_windows": (
            h3_context_window_count(frames, stage2_length, overlap)
            if stage2_length is not None
            else 0
        ),
    }


def estimate_packed_tokens(
    mode: str,
    width: int,
    height: int,
    duration: float,
    first_image: str | None = None,
    last_image: str | None = None,
) -> int:
    frames = frame_length(duration)
    latent_t = video_latent_t(frames)
    spatial_rows = max(1, width // 32) * max(1, height // 32)
    video_tokens = latent_t * spatial_rows
    audio_t = round((frames / 24.0) * 40.0)
    audio_tokens = 2 * audio_t
    keyframe_tokens = 0
    if mode == "First / last frame":
        keyframe_tokens = spatial_rows * int(bool(first_image)) + spatial_rows * int(
            bool(last_image)
        )
    return video_tokens + audio_tokens + keyframe_tokens


def resolve_sla_preset(value: str) -> tuple[str, dict[str, Any]]:
    requested = str(value).strip().lower()
    if requested == "balance":
        requested = "balanced"
    for name, inputs in SLA_PRESET_INPUTS.items():
        if requested == name.lower():
            return name, dict(inputs)
    raise H3Error("Unknown SLA preset. Choose Fast, Balanced, Quality, or Spark.")


def resolve_cache_policy(cache_mode: str, *, use_turbo: bool) -> tuple[str, str | None]:
    """Allow opt-in Turbo accelerators with quality warnings."""
    requested = str(cache_mode).strip()
    normalized = requested.lower()
    if not use_turbo or normalized in {"off", "accelerator"}:
        return requested, None
    if normalized == "spectrum":
        return requested, (
            "Spectrum forecasting with Turbo is experimental. Compare the same "
            "prompt and seed with acceleration Off for quality-critical output."
        )
    if normalized in {"easycache", "forecastcache"}:
        return requested, (
            f"{requested} with Turbo is experimental and may amplify low-step "
            "approximation error. Compare the same prompt and seed with Off."
        )
    if normalized == "firstblockcache":
        return requested, (
            "FirstBlockCache with Turbo is experimental and may amplify low-step "
            "approximation error. Compare the same prompt and seed with Off."
        )
    return "Off", (
        f"{requested or 'Selected block cache'} was disabled automatically: "
        "the selected acceleration mode is not supported with Turbo."
    )


def active_fl2va_voice_references(mode: str, *slots: Any) -> list[str]:
    if mode != "First / last frame":
        return []
    seen_empty = False
    for value in slots:
        if not value:
            seen_empty = True
        elif seen_empty:
            raise H3Error("Fill FL2VA voice slots in order, starting with voice 1.")
    return collect_reference_slots(*slots)


def ltx25_frame_length(duration: float, fps: float) -> int:
    """LTX-2.5 requires a frame count of 8n+1."""
    return 1 + max(1, int(float(duration) * float(fps)) // 8) * 8


def input_image_upscale_dimensions(
    image_path: str, frame_width: int | float, frame_height: int | float
) -> tuple[int, int, int, int, float]:
    """Fit an image upward into a bounding frame without ever downscaling it."""
    try:
        target_width = int(round(float(frame_width)))
        target_height = int(round(float(frame_height)))
    except (TypeError, ValueError) as exc:
        raise H3Error("Input upscale frame width and height must be numbers.") from exc
    if target_width < 1 or target_height < 1:
        raise H3Error("Input upscale frame width and height must be positive.")
    try:
        from PIL import Image, ImageOps

        with Image.open(image_path) as image:
            source_width, source_height = ImageOps.exif_transpose(image).size
    except Exception as exc:
        raise H3Error(f"Could not read input image dimensions: {exc}") from exc
    if source_width < 1 or source_height < 1:
        raise H3Error("Input image has invalid dimensions.")
    scale_by = min(target_width / source_width, target_height / source_height)
    if scale_by <= 1.0:
        return (source_width, source_height, source_width, source_height, 1.0)
    destination_width = min(target_width, round(source_width * scale_by))
    destination_height = min(target_height, round(source_height * scale_by))
    return (
        source_width,
        source_height,
        destination_width,
        destination_height,
        scale_by,
    )


def resolve_sol_policy(
    attention_mode: str,
    mode: str,
    width: int,
    height: int,
    duration: float,
    first_image: str | None,
    last_image: str | None,
    use_turbo: bool = False,
    *, attention_backend: str = "sol",
) -> tuple[bool, int, str]:
    requested = normalize_attention_mode(attention_mode).lower()
    tokens = estimate_packed_tokens(
        mode, width, height, duration, first_image, last_image
    )
    if requested == "pytorch":
        return (False, tokens, "forced PyTorch")
    if requested == "kitchen":
        return (False, tokens, "forced Comfy Kitchen")
    if requested == "sage 2":
        return (False, tokens, "forced Sage 2")
    if requested == "veda":
        return (False, tokens, "forced Veda")
    if requested == "sla":
        return (False, tokens, "forced SLA")
    if attention_backend != "sol" or uses_pytorch_attention():
        return (False, tokens, "Sol backend unavailable")
    if requested == "sol-attn":
        return (True, tokens, "forced Sol-Attn")
    if mode == "Reference media":
        prefix = "Auto Turbo" if use_turbo else "Auto"
        return (True, tokens, f"{prefix}: reference mode")
    if use_turbo:
        enabled = tokens >= AUTO_SOL_TOKEN_THRESHOLD
        return (
            enabled,
            tokens,
            f"Auto Turbo: {tokens:,} target tokens {('≥' if enabled else '<')} {AUTO_SOL_TOKEN_THRESHOLD:,}",
        )
    enabled = tokens >= AUTO_SOL_TOKEN_THRESHOLD
    return (
        enabled,
        tokens,
        f"Auto: {tokens:,} target tokens {('≥' if enabled else '<')} {AUTO_SOL_TOKEN_THRESHOLD:,}",
    )
