"""Tela compatibility and effective execution settings shared by preview and generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


from h3_app.catalog import (
    BUILTIN_TURBO,
    H3_REGENERATE_MODELS,
    LARRY_TURBO,
    PIKA_FLEX,
    PIKA_FLEX_SIGMAS,
    SAME_REFINEMENT_LORA,
    TURBO_SETTINGS,
)
from h3_app.config import RuntimeConfig
from h3_app.policy import (
    active_fl2va_voice_references,
    frame_length,
    normalize_result_format,
    normalize_turbo_variant,
    resolve_h3_latent_upscale_method,
)
from h3_models import (
    MODEL_SPECS,
    PROFILE_LABELS,
    PROFILE_MODEL_KEYS,
    QWEN35_H3_ENCODERS,
    QWEN35_H3_FILENAMES,
    is_baked_turbo_profile,
)

H3_BACKEND_AUTO = "auto"
H3_BACKEND_TELA = "tela"
H3_BACKEND_COMFYUI = "comfyui"
_PIKA_KNOTS: tuple[float, ...] = tuple(float(v.strip()) for v in PIKA_FLEX_SIGMAS.split(","))


def _storyboard_has_continuation(storyboard: Any) -> bool:
    return storyboard is not None and any(
        getattr(storyboard, attr, None)
        for attr in (
            "continuation_source",
            "continuation_stage_source",
            "continuation_video",
            "tela_continuation_video",
        )
    )


def resolve_storyboard_extend_video(
    storyboard: Any,
    runtime: RuntimeConfig,
) -> tuple[Path, int] | None:
    """Return `(resolved_video_path, overlap_frames)` when `storyboard` continues a previous clip."""
    if not _storyboard_has_continuation(storyboard):
        return None
    overlap = max(1, int(getattr(storyboard, "continuation_frames", 39) or 39))
    raw_tela = getattr(storyboard, "tela_continuation_video", None)
    raw_staged = getattr(storyboard, "continuation_video", None)
    raw = str(raw_tela or raw_staged or "").strip()
    if not raw:
        return None
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate, overlap
    input_dir = getattr(runtime, "input_dir", None)
    if input_dir is not None:
        in_cand = Path(input_dir) / candidate
        if in_cand.is_file() or not raw_tela:
            return in_cand.resolve(), overlap
    output_dir = getattr(runtime, "output_dir", None) or getattr(runtime, "outputs_dir", None)
    if output_dir is not None:
        out_cand = Path(output_dir) / candidate
        if out_cand.is_file():
            return out_cand.resolve(), overlap
    return candidate.resolve(), overlap


def _tela_compatible(request, runtime, requested_values, storyboard, remake) -> tuple[bool, str]:
    if remake is not None:
        from h3_app.remake.model import SINGLE_WINDOW_MAX_FRAMES

        if not getattr(remake, "pictures", ()):
            return False, "Viggle Remake requires at least one reference picture"
        has_active_pins = any(pin is not None for pin in getattr(remake, "pins", ()))
        if int(getattr(remake, "frames", 0) or 0) > SINGLE_WINDOW_MAX_FRAMES and has_active_pins:
            return False, "Viggle Remake pinned multi-window (>345 frames) uses ComfyUI"
    if _storyboard_has_continuation(storyboard):
        extend_info = resolve_storyboard_extend_video(storyboard, runtime)
        if extend_info is None:
            return False, "Latent-only scene continuation without source video uses ComfyUI"
        _, overlap = extend_info
        target_frames = frame_length(request.output.duration)
        if overlap >= target_frames:
            return False, f"Overlap ({overlap} frames) must be shorter than scene length ({target_frames} frames)"

    fmt = normalize_result_format(request.output.result_format)
    if fmt not in {"Video", "Audio"}:
        return False, f"Result format {fmt} uses ComfyUI"

    if bool(request.finishing.temporal_latent_upscale):
        return False, "Temporal 4x latent upscaler uses ComfyUI"

    upscale_method = resolve_h3_latent_upscale_method(request.finishing.latent_upscale_method)
    if upscale_method in H3_REGENERATE_MODELS:
        return False, "H3 Regenerate 2K refiner uses ComfyUI"

    if is_baked_turbo_profile(request.sampling.model_profile):
        return False, f"{request.sampling.model_profile} uses hybrid weights in ComfyUI"

    if (
        str(request.sampling.text_encoder) in QWEN35_H3_ENCODERS
        or str(request.sampling.text_encoder) in QWEN35_H3_FILENAMES
    ):
        return False, "Qwen3.5 9B projection encoder uses ComfyUI"

    voice_refs = active_fl2va_voice_references(
        request.media.mode,
        request.media.fl2va_audio_1,
        request.media.fl2va_audio_2,
        request.media.fl2va_audio_3,
    )
    if voice_refs:
        return False, "FL2VA hybrid voice reference injection uses ComfyUI"

    gen_mode = str(request.sampling.generation_mode).strip().lower()
    turbo_variant = normalize_turbo_variant(request.sampling.turbo_variant)
    if gen_mode == "turbo" and turbo_variant == LARRY_TURBO:
        return False, "Larry v4-600 EMA custom sampler uses ComfyUI"

    raw_refine = str(request.finishing.latent_upscale_refine_lora or SAME_REFINEMENT_LORA).strip()
    norm_refine = (
        SAME_REFINEMENT_LORA if raw_refine in {"", SAME_REFINEMENT_LORA} else normalize_turbo_variant(raw_refine)
    )
    allowed_refine = {SAME_REFINEMENT_LORA, turbo_variant}
    if bool(request.finishing.latent_upscale) and norm_refine not in allowed_refine:
        return False, f"Cross-adapter Stage-2 refinement LoRA ({raw_refine}) uses ComfyUI"

    return True, "Eligible for Tela sidecar"


def describe_tela_adaptations(
    request: Any,
    *,
    requested_values: Mapping[str, Any] | None = None,
    storyboard: Any = None,
) -> list[str]:
    """Human-readable list of automatic Tela parameter adaptations for `request`."""
    notes: list[str] = []
    if _storyboard_has_continuation(storyboard):
        overlap = max(1, int(getattr(storyboard, "continuation_frames", 39) or 39))
        notes.append(f"Continues previous scene via Tela --extend ({overlap}f overlap)")
    profile_label = str(request.sampling.model_profile).strip()
    if profile_label in {"Quality", "Speed"}:
        notes.append(f"{profile_label} base → Official INT8 ConvRot DiT")
    if bool(request.output.use_trt_vae):
        notes.append("TensorRT VAE → Official INT8 Video VAE")
    elif bool(request.output.use_lynnreal_vae):
        notes.append("LynnReal INT8 VAE → Official INT8 Video VAE")
    elif str(request.output.lightvae_decoder).strip().lower() not in {"", "none"}:
        notes.append("LightVAE decoder → Official INT8 Video VAE")
    elif bool(request.output.use_crisp_vae):
        notes.append("CrispVAE → Official INT8 Video VAE")
    if (
        bool(request.finishing.latent_upscale)
        and str(request.finishing.latent_upscaler_model).strip() == "Quality (FP32)"
    ):
        notes.append("Latent upscaler → Balanced (BF16)")
    return notes


def _profile_key_from_label(profile_label: str) -> str:
    raw = str(profile_label or "").strip().lower()
    if raw in PROFILE_MODEL_KEYS:
        return raw
    for key, label in PROFILE_LABELS.items():
        if label.strip().lower() == raw:
            return key
    return "quality"


def _request_has_visual_refs(request: Any, requested_values: Mapping[str, Any] | None = None) -> bool:
    media = getattr(request, "media", None)
    if media is not None:
        for index in range(1, 10):
            if getattr(media, f"ref_image_{index}", None):
                return True
        for index in range(1, 4):
            if getattr(media, f"ref_video_{index}", None):
                return True
    if requested_values:
        for index in range(1, 10):
            if requested_values.get(f"ref_image_{index}"):
                return True
        for index in range(1, 4):
            if requested_values.get(f"ref_video_{index}"):
                return True
    return False


def _turbo_lora_filename(variant: str, *, is_ref: bool) -> str | None:
    spec = TURBO_SETTINGS.get(normalize_turbo_variant(variant))
    if spec is None or spec.builtin:
        return None
    attr = spec.ref_lora_attr if is_ref else spec.lora_attr
    if not attr:
        return None
    model_spec = MODEL_SPECS.get(attr)
    if model_spec is None and attr == "larry_turbo_ref_lora":
        model_spec = MODEL_SPECS.get("larry_turbo_lora")
    return model_spec.local_name if model_spec is not None else None


def resolve_effective_execution(
    request: Any,
    *,
    active_backend: str,
    blocked: bool = False,
    requested_values: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve the actual base checkpoint, LoRAs, sampler/steps, and field overrides for UI display."""
    use_tela = active_backend == H3_BACKEND_TELA and not blocked
    mode = str(getattr(request.media, "mode", "Text to video")).strip()
    is_ref = mode == "Reference media"
    fmt = normalize_result_format(getattr(request.output, "result_format", "Video"))
    profile_label = str(request.sampling.model_profile).strip()
    profile_key = _profile_key_from_label(profile_label)

    if use_tela:
        ckpt_key, dit_quant = resolve_tela_checkpoint_key(profile_key, mode)
        model_overridden = profile_key in {"quality", "speed"}
        model_label = (
            f"Official INT8 ConvRot ({'Ref2VA' if is_ref else 'FL2VA'})"
            if model_overridden
            else PROFILE_LABELS.get(profile_key, profile_label)
        )
    else:
        fl2va_key, ref2va_key = PROFILE_MODEL_KEYS.get(profile_key, PROFILE_MODEL_KEYS["quality"])
        ckpt_key = ref2va_key if is_ref else fl2va_key
        dit_quant = "bf16" if profile_key == "original" else "int8" if "int8" in ckpt_key else "nvfp4"
        model_overridden = False
        model_label = PROFILE_LABELS.get(profile_key, profile_label)

    model_spec = MODEL_SPECS.get(ckpt_key)
    model_file = model_spec.local_name if model_spec is not None else ckpt_key

    gen_mode = str(request.sampling.generation_mode).strip()
    is_turbo = gen_mode.lower() == "turbo" or is_baked_turbo_profile(profile_label)
    effective_turbo = normalize_turbo_variant(request.sampling.turbo_variant)
    turbo_overridden = False

    loras: list[dict[str, Any]] = []
    if is_turbo:
        if is_baked_turbo_profile(profile_label) or effective_turbo == BUILTIN_TURBO:
            pass
        else:
            lora_file = _turbo_lora_filename(effective_turbo, is_ref=is_ref)
            if lora_file:
                loras.append(
                    {
                        "role": "Turbo",
                        "label": effective_turbo,
                        "file": lora_file,
                        "overridden": turbo_overridden,
                    }
                )
    if profile_key == "singularity_r32" and is_ref:
        loras.append(
            {
                "role": "Base LoRA",
                "label": "Singularity V3 R32",
                "file": MODEL_SPECS["singularity_v3_r32_lora"].local_name,
                "overridden": False,
            }
        )
    if (
        is_ref
        and bool(getattr(request.sampling, "codecopsd", False))
        and _request_has_visual_refs(request, requested_values)
    ):
        loras.append(
            {
                "role": "Ref pruning",
                "label": "CodecOPSD Ref2VA",
                "file": MODEL_SPECS["codecopsd_ref2va_v1_lora"].local_name,
                "overridden": False,
            }
        )
    silent_strength = float(getattr(request.sampling, "silent_acting_strength", 0.0) or 0.0)
    if bool(getattr(request.sampling, "silent_acting", False)) and silent_strength != 0.0 and fmt != "Image":
        loras.append(
            {
                "role": "Facial motion",
                "label": f"Silent Acting ({silent_strength:g})",
                "file": MODEL_SPECS["silent_acting_lora"].local_name,
                "overridden": False,
            }
        )

    effective_steps = int(request.sampling.steps)
    effective_sampler = "LCM" if (is_turbo and effective_turbo == PIKA_FLEX) else "Euler"
    effective_scheduler = str(request.sampling.scheduler)

    field_overrides: dict[str, str] = {}
    if use_tela:
        if model_overridden:
            field_overrides["model_profile"] = f"Tela uses Official INT8 ConvRot ({model_file})"
        if (
            bool(request.output.use_trt_vae)
            or bool(request.output.use_lynnreal_vae)
            or str(request.output.lightvae_decoder).strip().lower() not in {"", "none"}
            or bool(request.output.use_crisp_vae)
        ):
            field_overrides["video_decoder"] = "Tela uses Official INT8 Video VAE"
        if (
            bool(request.finishing.latent_upscale)
            and str(request.finishing.latent_upscaler_model).strip() == "Quality (FP32)"
        ):
            field_overrides["latent_upscaler_model"] = "Tela uses Balanced (BF16)"

    return {
        "backend": H3_BACKEND_TELA if use_tela else H3_BACKEND_COMFYUI,
        "model_label": model_label,
        "model_file": model_file,
        "model_quant": dit_quant,
        "model_overridden": model_overridden,
        "loras": loras,
        "turbo_variant": effective_turbo if is_turbo else None,
        "turbo_overridden": turbo_overridden,
        "steps": effective_steps,
        "sampler": effective_sampler,
        "scheduler": effective_scheduler,
        "field_overrides": field_overrides,
    }


def resolve_tela_checkpoint_key(profile_key: str, mode: str) -> tuple[str, str]:
    """Map an H3 `profile_key` and task `mode` to `(model_spec_key, dit_quant)` for Tela."""
    is_ref = str(mode).strip() == "Reference media"
    key = str(profile_key).strip().lower()
    if key == "original":
        return ("original_ref2va" if is_ref else "original_fl2va"), "bf16"
    if key == "singularity":
        return ("singularity_ref2va" if is_ref else "singularity_fl2va"), "int8"
    if key == "singularity_v2":
        return ("singularity_v2_ref2va" if is_ref else "singularity_v2_fl2va"), "int8"
    if key == "singularity_v3":
        return ("singularity_v3_ref2va" if is_ref else "singularity_v3_fl2va"), "int8"
    if key == "singularity_r32":
        return "singularity_r32_base", "int8"
    # Both `quality` (Balanced) and `speed` (Fast) use Comfy-Org INT8 ConvRot on Tela
    # because lilcheaty's comfy-kitchen NVFP4 U8 packing is incompatible with Tela.
    return ("singularity_r32_base" if is_ref else "official_fl2va_int8"), "int8"


def resolve_tela_text_quant(text_encoder_choice: str) -> str:
    label = str(text_encoder_choice).strip()
    if label == "BF16":
        return "bf16"
    if label == "INT8 ConvRot":
        return "int8"
    return "nvfp4a8"


def resolve_tela_video_vae_keys(output_settings: Any) -> tuple[str, str | None, str]:
    """Return `(video_vae_spec_key, video_vae_decode_spec_key, vae_dec_quant)` for Tela."""
    if bool(getattr(output_settings, "use_sol_vae", False)):
        # Sol INT8 is decoder-only; pair with official INT8 video VAE for frame/video encoding.
        return "video_vae_int8", "video_vae_sol_int8", "int8"
    lightvae = str(getattr(output_settings, "lightvae_decoder", "none") or "none").strip().lower()
    if (
        bool(getattr(output_settings, "use_crisp_vae", False))
        or bool(getattr(output_settings, "use_int8_vae", False))
        or bool(getattr(output_settings, "use_trt_vae", False))
        or bool(getattr(output_settings, "use_lynnreal_vae", False))
        or lightvae not in {"", "none"}
    ):
        return "video_vae_int8", None, "int8"
    return "video_vae", None, "fp16"


def resolve_tela_latent_upscaler_choice(model_choice: str) -> str:
    """Tela requires `.safetensors` latent upscaler weights; map `.pth` FP32 to Balanced BF16."""
    if str(model_choice).strip() == "Fast (FP16)":
        return "Fast (FP16)"
    return "Balanced (BF16)"


def compute_stage2_denoise(*, use_pika: bool, steps: int, refine_steps: int, video_shift: float = 12.0) -> float:
    """Compute Stage-2 starting sigma (`:denoise=<d>`) matching ComfyUI `SplitSigmas`."""
    if use_pika:
        idx = max(0, min(len(_PIKA_KNOTS) - 2, len(_PIKA_KNOTS) - 1 - int(refine_steps)))
        return round(float(_PIKA_KNOTS[idx]), 6)
    total = max(2, int(steps))
    rem = max(1, min(total - 1, int(refine_steps)))
    t = float(rem) / float(total)
    shifted = (video_shift * t) / (1.0 + (video_shift - 1.0) * t)
    return round(max(0.05, min(0.99, shifted)), 6)
