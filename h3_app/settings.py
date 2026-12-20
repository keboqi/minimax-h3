"""Pure requested/effective settings and preset transitions.

No UI, provider SDK, filesystem or model downloads belong in this module.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Mapping

from h3_gpu import (
    default_stage_model_offload,
    default_text_encoder,
    is_b300,
    requires_bf16_stage_offload,
    uses_pytorch_attention,
    validate_attention_mode,
)
from h3_models import is_baked_turbo_profile

from .resources import resolve_decoders
from .decoder_intent import VideoDecoder

H3_MIN_DURATION_SECONDS = 2
H3_SINGLE_WINDOW_MAX_SECONDS = 15
H3_MAX_DURATION_SECONDS = 60
DEFAULT_SILENT_ACTING_STRENGTH = 0.5

LIGHTX2V_4STEP = "LightX2V / 4-step 768p (FL2V v1.3 · Ref2V v1.0)"
LIGHTX2V_8STEP = "LightX2V v1.1 / 8-step 768p"
LARRY = "Larry v4-600 EMA"
PDMD_4STEP = "PDMD / 4-step"
DMAD_4STEP = "DMAD / 4-step"
DMAD_8STEP = "DMAD / 8-step"
PIKA_FLEX = "Pika H3 Flex (6-step)"
PIKA_FLEX_SIGMAS = "1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0"
LIGHTX2V_FUSION_4STEP_FULL = "LightX2V Turbo Fusion v1.0 / 4-step Full"
LIGHTX2V_FUSION_8STEP_FULL = "LightX2V Turbo Fusion v1.0 / 8-step Full"
BUILTIN_TURBO = "Built-in Turbo (no LoRA)"
BUILTIN_TURBO_MIN_STEPS = 6
BUILTIN_TURBO_REQUIRES_BAKED_MESSAGE = (
    f"{BUILTIN_TURBO} requires a fused Turbo base model such as 10Eros v1.0. "
    "Choose an external Turbo LoRA or switch Base model to 10Eros v1.0."
)
BAKED_TURBO_NO_EXTERNAL_REFINE_MESSAGE = (
    "10Eros v1.0 has Turbo built in and refines without external Turbo LoRAs."
)
H3_REGENERATE_16 = "H3 Regenerate 2K · rank 16 (experimental)"
H3_REGENERATE_384 = "H3 Regenerate 2K · rank 384 (experimental)"
DEFAULT_PRESET = "Quality" if is_b300() else "Balanced"
PRESET_MODEL_PROFILES = {
    "Balanced": "Quality",
    "Quality": "Original",
    "Fast": "Speed",
    "Singularity": "Singularity",
    "10Eros": "10Eros v1.0",
}
TURBO_STEPS = {
    LIGHTX2V_4STEP: 4, LIGHTX2V_8STEP: 8, LARRY: 6, PDMD_4STEP: 4, DMAD_4STEP: 4, DMAD_8STEP: 8,
    PIKA_FLEX: 6,
    LIGHTX2V_FUSION_4STEP_FULL: 4,
    LIGHTX2V_FUSION_8STEP_FULL: 8,
    BUILTIN_TURBO: 8,
}


@dataclass(frozen=True)
class SamplingSettings:
    steps: int = 8
    sol_tau: float = 1.0
    sol_thresh_type: str = "diag"
    scheduler: str = "simple"
    sol_exact_mode: str = "exact_kv"
    sol_dense_steps: int = 1
    auto_megapixels: str = "2 MP"
    image_edit_size: str = "Match first image size"
    turbo_variant: str = LIGHTX2V_FUSION_8STEP_FULL
    attention_mode: str = "SLA"
    sla_preset: str = "Balanced"
    latent_upscale_refine_steps: int = 2
    text_encoder: str = "INT8 ConvRot"
    stage_model_offload: bool = default_stage_model_offload()
    encoder_small_input: bool = False


PRESET_FIELDS = tuple(SamplingSettings.__dataclass_fields__)
MODE_MEMORY_FIELDS = (*PRESET_FIELDS, "preset", "cache_mode", "model_profile")
PRESETS = {
    "Balanced": SamplingSettings(
        steps=18,
        sol_tau=1.0,
        sol_exact_mode="exact_kv",
        auto_megapixels="2 MP",
        turbo_variant=LIGHTX2V_FUSION_8STEP_FULL,
        sla_preset="Balanced",
        text_encoder="INT8 ConvRot",
    ),
    "Quality": SamplingSettings(
        steps=20,
        sol_tau=0.8,
        sol_thresh_type="exact",
        scheduler="beta",
        sol_exact_mode="exact_kv_and_rows",
        auto_megapixels="4 MP",
        turbo_variant=LIGHTX2V_FUSION_8STEP_FULL,
        sla_preset="Quality",
        text_encoder="BF16",
    ),
    "Fast": SamplingSettings(
        steps=15,
        sol_tau=1.2,
        sol_exact_mode="off",
        auto_megapixels="1 MP",
        turbo_variant=LIGHTX2V_FUSION_4STEP_FULL,
        sla_preset="Fast",
        text_encoder=default_text_encoder(),
    ),
    "Singularity": SamplingSettings(
        steps=15,
        sol_tau=1.2,
        sol_exact_mode="off",
        auto_megapixels="1 MP",
        turbo_variant=LIGHTX2V_FUSION_4STEP_FULL,
        sla_preset="Fast",
        text_encoder=default_text_encoder(),
    ),
    "10Eros": SamplingSettings(
        steps=8,
        sol_tau=1.2,
        sol_exact_mode="off",
        auto_megapixels="1 MP",
        turbo_variant=BUILTIN_TURBO,
        sla_preset="Balanced",
        text_encoder=default_text_encoder(),
    ),
}
PRESET_CHOICES = tuple(PRESETS)


def preset_settings(name: str, mode: str) -> SamplingSettings:
    baseline = PRESETS.get(name, PRESETS[DEFAULT_PRESET])
    if mode == "Turbo" or is_baked_turbo_profile(PRESET_MODEL_PROFILES.get(name)):
        return replace(
            baseline, steps=TURBO_STEPS[baseline.turbo_variant], scheduler="simple"
        )
    return baseline


@dataclass(frozen=True)
class OutputSettings:
    result_format: str = "Video"
    width: int = 864
    height: int = 480
    duration: float = 5
    image_frames: int = 1
    image_vae: str = ""
    batch_count: int = 1
    seed: int = -1


@dataclass(frozen=True)
class FinishingSettings:
    latent_upscale: bool = True
    postprocess: str = "None"
    latent_upscale_refine_lora: str = "Same as generation"
    latent_upscale_method: str = "Full-frame refinement"
    face_refine: bool = False
    face_refine_strength: float = 0.4
    temporal_latent_upscale: bool = False
    temporal_latent_upscale_mode: str = "Adaptive 4x (recommended)"
    temporal_latent_upscale_steps: int = 2


@dataclass(frozen=True)
class GenerationRequest:
    sampling: SamplingSettings = field(default_factory=SamplingSettings)
    output: OutputSettings = field(default_factory=OutputSettings)
    finishing: FinishingSettings = field(default_factory=FinishingSettings)
    preset: str = DEFAULT_PRESET
    generation_mode: str = "Turbo"
    mode: str = "Text to video"
    model_profile: str = PRESET_MODEL_PROFILES[DEFAULT_PRESET]
    cache_mode: str = "Accelerator"
    accelerator_preset: str = "Balanced"
    use_trt_vae: bool = False
    use_int8_vae: bool = False
    use_lynnreal_vae: bool = False
    use_sol_vae: bool = False
    video_encoder: str = "Original"
    lightvae_decoder: str = "none"
    semantic_bridge: bool = True
    semantic_bridge_alpha: float = 0.10
    codecopsd: bool = True
    codecopsd_pruning: str = "default"
    codecopsd_drop_rate: int = 66
    codecopsd_vlm_drop: bool = True
    silent_acting: bool = False
    silent_acting_strength: float = DEFAULT_SILENT_ACTING_STRENGTH
    fl2va_audio_1: Any = None
    fl2va_audio_2: Any = None
    fl2va_audio_3: Any = None

    @classmethod
    def from_values(cls, values: Mapping[str, Any]) -> GenerationRequest:
        def group(kind):
            return kind(
                **{
                    key: values[key]
                    for key in kind.__dataclass_fields__
                    if key in values
                }
            )

        return cls(
            sampling=group(SamplingSettings),
            output=group(OutputSettings),
            finishing=group(FinishingSettings),
            **{
                key: values[key]
                for key in cls.__dataclass_fields__
                if key not in {"sampling", "output", "finishing"} and key in values
            },
        )


@dataclass(frozen=True)
class Adjustment:
    field: str
    requested: Any
    effective: Any
    reason: str


@dataclass(frozen=True)
class ResolutionContext:
    # The boundary reads image metadata using the existing aspect-ratio policy.
    start_dimensions: tuple[int, int] | None = None
    memory_profile: str = "unknown"
    has_visual_references: bool = True


@dataclass(frozen=True)
class ResolvedSettings:
    requested: GenerationRequest
    effective: GenerationRequest
    adjustments: tuple[Adjustment, ...]
    inactive: frozenset[str]
    issues: tuple[str, ...]

    def differences(self) -> dict[str, tuple[Any, Any]]:
        baseline = asdict(
            preset_settings(self.requested.preset, self.requested.generation_mode)
        )
        requested = asdict(self.requested.sampling)
        return {
            key: (baseline[key], value)
            for key, value in requested.items()
            if key not in self.inactive and value != baseline[key]
        }


def _face_refine_strength_issue(value) -> str | None:
    from .catalog import FACE_REFINE_STRENGTH_RANGE

    low, high = FACE_REFINE_STRENGTH_RANGE
    valid = (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and low <= value <= high
    )
    return None if valid else f"Face refine strength must be a number between {low} and {high}."


def resolve_settings(
    request: GenerationRequest, context: ResolutionContext = ResolutionContext()
) -> ResolvedSettings:
    adjustments: list[Adjustment] = []
    inactive: set[str] = set()
    issues: list[str] = []
    sampling, output, finishing = request.sampling, request.output, request.finishing
    generation_mode = request.generation_mode

    def adjusted(key, before, after, reason):
        if before != after:
            adjustments.append(Adjustment(key, before, after, reason))
        return after

    try:
        attention = validate_attention_mode(sampling.attention_mode)
        sampling = replace(sampling, attention_mode=adjusted(
            "attention_mode", sampling.attention_mode, attention,
            "Normalized attention mode for this GPU profile.",
        ))
    except ValueError as exc:
        issues.append(str(exc))

    baked_turbo = is_baked_turbo_profile(request.model_profile)
    if baked_turbo:
        generation_mode = adjusted(
            "generation_mode",
            generation_mode,
            "Turbo",
            "10Eros v1.0 has Turbo distillation baked into the base weights.",
        )
        inactive.add("generation_mode")
        sampling = replace(
            sampling,
            turbo_variant=adjusted(
                "turbo_variant",
                sampling.turbo_variant,
                BUILTIN_TURBO,
                "10Eros v1.0 uses built-in Turbo without an external Turbo LoRA.",
            ),
        )
        inactive.add("turbo_variant")

    from .catalog import (
        LEGACY_TURBO_VARIANTS,
        RECAVSR_2X,
        RECAVSR_2X_BF16,
        RECAVSR_4X,
        RECAVSR_4X_BF16,
        RECAVSR_MAX_OUTPUT_SIDE,
        RECAVSR_OPTIONS,
    )

    refine_variant = finishing.latent_upscale_refine_lora
    if refine_variant in LEGACY_TURBO_VARIANTS:
        finishing = replace(finishing, latent_upscale_refine_lora=adjusted(
            "latent_upscale_refine_lora", refine_variant, LEGACY_TURBO_VARIANTS[refine_variant],
            "Renamed refinement LoRA.",
        ))

    if generation_mode == "Turbo":
        # Resolve legacy and unknown labels here so every later check sees the
        # adapter that the workflow will actually load.
        from .policy import normalize_turbo_variant

        turbo_variant = normalize_turbo_variant(sampling.turbo_variant)
        sampling = replace(sampling, turbo_variant=adjusted(
            "turbo_variant", sampling.turbo_variant, turbo_variant,
            "Renamed Turbo variant." if sampling.turbo_variant in LEGACY_TURBO_VARIANTS
            else "Unknown Turbo variant; using the default adapter.",
        ))
        if not baked_turbo and sampling.turbo_variant == BUILTIN_TURBO:
            issues.append(BUILTIN_TURBO_REQUIRES_BAKED_MESSAGE)
    builtin_turbo = generation_mode == "Turbo" and sampling.turbo_variant == BUILTIN_TURBO
    pika = generation_mode == "Turbo" and sampling.turbo_variant == PIKA_FLEX
    if pika:
        sampling = replace(
            sampling,
            steps=adjusted("steps", sampling.steps, 6, "Pika H3 Flex uses a fixed six-step schedule."),
            scheduler=adjusted("scheduler", sampling.scheduler, "simple", "Pika H3 Flex uses fixed sigmas instead of a scheduler."),
        )
        inactive.update({"steps", "scheduler"})

    fmt = str(output.result_format).title()
    if fmt not in {"Video", "Image", "Audio"}:
        issues.append("Choose Video, Image, or Audio output.")
    if fmt != "Video":
        inactive.update({
            "postprocess", "batch_count", "face_refine", "face_refine_strength",
            "temporal_latent_upscale", "temporal_latent_upscale_mode", "temporal_latent_upscale_steps",
        })
        finishing = replace(finishing, postprocess="None", face_refine=False, temporal_latent_upscale=False)
        output = replace(output, batch_count=1)
    if fmt == "Image":
        finishing = replace(finishing, latent_upscale=False)
    if fmt == "Audio":
        inactive.update(
            {"width", "height", "latent_upscale", "latent_upscale_refine_steps"}
        )
        finishing = replace(finishing, latent_upscale=False)
        output = replace(output, width=32, height=32)
    else:
        grid = 64 if finishing.latent_upscale else 32
        dimensions = (
            context.start_dimensions
            if fmt == "Image" and request.mode == "First / last frame"
            else None
        )
        source = dimensions or (output.width, output.height)
        snapped = tuple(
            max(grid, int(round(int(value) / grid)) * grid) for value in source
        )
        reason = (
            "From the start image's ratio at the pixel cap."
            if dimensions
            else f"Aligned to {grid}-pixel boundaries."
        )
        adjusted("dimensions", (output.width, output.height), snapped, reason)
        output = replace(output, width=snapped[0], height=snapped[1])
    if fmt == "Video" and finishing.postprocess in RECAVSR_OPTIONS:
        longest = max(output.width, output.height)
        scale = RECAVSR_OPTIONS[finishing.postprocess]
        if longest * scale > RECAVSR_MAX_OUTPUT_SIDE:
            downgrade = {RECAVSR_4X: RECAVSR_2X, RECAVSR_4X_BF16: RECAVSR_2X_BF16}.get(finishing.postprocess)
            if downgrade and longest * RECAVSR_OPTIONS[downgrade] <= RECAVSR_MAX_OUTPUT_SIDE:
                finishing = replace(
                    finishing,
                    postprocess=adjusted(
                        "postprocess",
                        finishing.postprocess,
                        downgrade,
                        f"{finishing.postprocess} exceeds the {RECAVSR_MAX_OUTPUT_SIDE}-pixel ReCaVSR limit at "
                        f"{output.width}×{output.height}; using {downgrade}.",
                    ),
                )
            else:
                issues.append(
                    f"{finishing.postprocess} would produce {output.width * scale}×{output.height * scale}, "
                    f"over the {RECAVSR_MAX_OUTPUT_SIDE}-pixel limit. Use a lower scale or a smaller source."
                )
    inactive.update({"image_frames", "image_vae"})
    if fmt == "Image":
        inactive.add("duration")
    if sampling.text_encoder == "BF16" and requires_bf16_stage_offload():
        offload = adjusted(
            "stage_model_offload",
            sampling.stage_model_offload,
            True,
            "Required by the BF16 text encoder.",
        )
        sampling = replace(sampling, stage_model_offload=offload)
        inactive.add("stage_model_offload")
    if sampling.stage_model_offload and context.memory_profile == "gpu-only":
        issues.append("Stage offload requires restarting ComfyUI in Dynamic VRAM mode.")
    cache = request.cache_mode
    is_h3_accelerator = str(cache).strip().lower() == "accelerator"
    if finishing.latent_upscale and not is_h3_accelerator:
        cache = adjusted(
            "cache_mode",
            cache,
            "Off",
            "Native refinement uses two samplers; acceleration cannot share cache state across them.",
        )
    if (
        fmt != "Image"
        and output.duration > H3_SINGLE_WINDOW_MAX_SECONDS
        and cache != "Off"
        and not is_h3_accelerator
    ):
        cache = adjusted(
            "cache_mode",
            cache,
            "Off",
            f"Long videos over {H3_SINGLE_WINDOW_MAX_SECONDS} seconds use sequential context windows; "
            "sampling cache acceleration cannot share state across windows.",
        )
    if fmt == "Video" and output.duration > H3_SINGLE_WINDOW_MAX_SECONDS:
        if finishing.temporal_latent_upscale:
            finishing = replace(
                finishing,
                temporal_latent_upscale=adjusted(
                    "temporal_latent_upscale",
                    True,
                    False,
                    f"Temporal latent upscaling applies to single-window videos up to {H3_SINGLE_WINDOW_MAX_SECONDS} seconds.",
                ),
            )
        inactive.update({
            "temporal_latent_upscale",
            "temporal_latent_upscale_mode",
            "temporal_latent_upscale_steps",
        })
    elif fmt == "Video":
        from .catalog import H3_TEMPORAL_UPSCALE_MODES, TEMPORAL_LATENT_UPSCALE_STEPS_RANGE

        if not finishing.temporal_latent_upscale:
            inactive.update({"temporal_latent_upscale_mode", "temporal_latent_upscale_steps"})
        else:
            if (
                finishing.temporal_latent_upscale_mode not in H3_TEMPORAL_UPSCALE_MODES
                and finishing.temporal_latent_upscale_mode not in H3_TEMPORAL_UPSCALE_MODES.values()
            ):
                issues.append(
                    "Temporal latent upscale mode must be one of: "
                    + ", ".join(H3_TEMPORAL_UPSCALE_MODES)
                    + "."
                )
            t_low, t_high = TEMPORAL_LATENT_UPSCALE_STEPS_RANGE
            t_steps = finishing.temporal_latent_upscale_steps
            if (
                isinstance(t_steps, bool)
                or not isinstance(t_steps, (int, float))
                or not math.isfinite(t_steps)
                or int(t_steps) != t_steps
                or not t_low <= int(t_steps) <= t_high
            ):
                issues.append(
                    f"Temporal repair steps must be a whole number between {t_low} and {t_high}."
                )
            if cache != "Off" and str(cache).strip().lower() != "accelerator":
                cache = adjusted(
                    "cache_mode",
                    cache,
                    "Off",
                    "Temporal latent upscaling runs a repair sampler; sampling cache acceleration cannot share state across samplers.",
                )
    if not finishing.latent_upscale:
        inactive.update({"latent_upscale_refine_steps", "latent_upscale_refine_lora"})
    elif baked_turbo:
        finishing = replace(
            finishing,
            latent_upscale_method=adjusted(
                "latent_upscale_method",
                finishing.latent_upscale_method,
                "Full-frame refinement",
                BAKED_TURBO_NO_EXTERNAL_REFINE_MESSAGE,
            ),
            latent_upscale_refine_lora=adjusted(
                "latent_upscale_refine_lora",
                finishing.latent_upscale_refine_lora,
                "Same as generation",
                BAKED_TURBO_NO_EXTERNAL_REFINE_MESSAGE,
            ),
        )
        inactive.update({"latent_upscale_method", "latent_upscale_refine_lora"})
    elif finishing.latent_upscale_method in {H3_REGENERATE_16, H3_REGENERATE_384}:
        refine_steps = adjusted(
            "latent_upscale_refine_steps",
            sampling.latent_upscale_refine_steps,
            3,
            "H3 Regenerate uses a fixed three-step refinement schedule.",
        )
        sampling = replace(sampling, latent_upscale_refine_steps=refine_steps)
        inactive.update({"latent_upscale_refine_steps", "latent_upscale_refine_lora"})
    if not finishing.face_refine:
        inactive.add("face_refine_strength")
    elif strength_issue := _face_refine_strength_issue(finishing.face_refine_strength):
        issues.append(strength_issue)
        finishing = replace(finishing, face_refine_strength=FinishingSettings.face_refine_strength)
    if generation_mode != "Turbo":
        inactive.add("turbo_variant")
    if sampling.attention_mode not in {"Sol-Attn", "Auto"} or uses_pytorch_attention():
        inactive.update(
            {"sol_tau", "sol_thresh_type", "sol_exact_mode", "sol_dense_steps"}
        )
    if sampling.attention_mode not in {"SLA", "Veda"}:
        inactive.add("sla_preset")
    if request.mode != "First / last frame":
        inactive.add("auto_megapixels")
    if request.mode != "First / last frame" or request.output.result_format != "Image":
        inactive.add("image_edit_size")
    minimum = BUILTIN_TURBO_MIN_STEPS if builtin_turbo else 4 if generation_mode == "Turbo" else 10
    if sampling.steps < minimum:
        issues.append(
            f"{BUILTIN_TURBO} requires at least {minimum} sampling steps."
            if builtin_turbo
            else f"{generation_mode} requires at least {minimum} sampling steps."
        )
    refine_limit = (
        6
        if finishing.latent_upscale_refine_lora == PIKA_FLEX
        else TURBO_STEPS.get(finishing.latent_upscale_refine_lora, sampling.steps)
        if pika and finishing.latent_upscale_refine_lora != "Same as generation"
        else sampling.steps
    )
    if (
        finishing.latent_upscale
        and not 1 <= sampling.latent_upscale_refine_steps < refine_limit
    ):
        issues.append(
            "Refinement steps must be positive and smaller than base sampling steps."
            if refine_limit == sampling.steps
            else "Refinement steps must be positive and smaller than the selected refinement adapter's schedule."
        )
    if fmt != "Image" and not H3_MIN_DURATION_SECONDS <= output.duration <= H3_MAX_DURATION_SECONDS:
        issues.append(
            f"Duration must be between {H3_MIN_DURATION_SECONDS} and {H3_MAX_DURATION_SECONDS} seconds."
        )
    if fmt == "Video" and not 1 <= output.batch_count <= 4:
        issues.append("Choose between 1 and 4 videos per batch.")
    bridge = request.semantic_bridge
    has_voice_refs = request.mode == "First / last frame" and any(
        getattr(request, f"fl2va_audio_{i}") for i in range(1, 4)
    )
    if has_voice_refs:
        empty_slot = False
        for i in range(1, 4):
            if not getattr(request, f"fl2va_audio_{i}"):
                empty_slot = True
            elif empty_slot:
                issues.append("Fill FL2VA voice slots in order, starting with voice 1.")
                break
    if request.mode == "Reference media":
        adjusted(
            "semantic_bridge",
            bridge,
            False,
            "Semantic Bridge v1 supports FL2VA only; disabled for reference media.",
        )
        bridge = False
        inactive.add("semantic_bridge")
    if not bridge:
        inactive.add("semantic_bridge_alpha")
    elif (
        isinstance(request.semantic_bridge_alpha, bool)
        or not isinstance(request.semantic_bridge_alpha, (int, float))
        or not math.isfinite(request.semantic_bridge_alpha)
        or not 0 <= request.semantic_bridge_alpha <= 1
    ):
        issues.append(
            "Semantic Bridge strength must be a finite number between 0 and 1."
        )
    from .catalog import CODECOPSD_DROP_RATE_RANGE, CODECOPSD_PRUNING_CHOICES

    codecopsd = bool(request.codecopsd)
    codecopsd_pruning = str(request.codecopsd_pruning).strip().lower()
    codecopsd_drop_rate = request.codecopsd_drop_rate
    codecopsd_vlm_drop = bool(request.codecopsd_vlm_drop)
    if request.mode != "Reference media" or fmt == "Image" or not context.has_visual_references:
        codecopsd = False
        inactive.update({"codecopsd", "codecopsd_pruning", "codecopsd_drop_rate", "codecopsd_vlm_drop"})
    elif codecopsd and str(sampling.text_encoder).startswith("Qwen3.5 9B"):
        codecopsd = adjusted(
            "codecopsd",
            codecopsd,
            False,
            "CodecOPSD requires a 32B Qwen3-VL text encoder; disabled for Qwen3.5 9B.",
        )
        inactive.update({"codecopsd", "codecopsd_pruning", "codecopsd_drop_rate", "codecopsd_vlm_drop"})
    elif not codecopsd:
        inactive.update({"codecopsd_pruning", "codecopsd_drop_rate", "codecopsd_vlm_drop"})
    else:
        if codecopsd_pruning not in CODECOPSD_PRUNING_CHOICES:
            issues.append(
                "CodecOPSD pruning mode must be one of: " + ", ".join(CODECOPSD_PRUNING_CHOICES) + "."
            )
        if codecopsd_pruning != "priority":
            inactive.add("codecopsd_drop_rate")
        else:
            low, high = CODECOPSD_DROP_RATE_RANGE
            valid_rate = (
                not isinstance(codecopsd_drop_rate, bool)
                and isinstance(codecopsd_drop_rate, (int, float))
                and math.isfinite(codecopsd_drop_rate)
                and low <= float(codecopsd_drop_rate) <= high
            )
            if not valid_rate:
                issues.append(f"CodecOPSD drop rate must be a number between {low} and {high}%.")
            else:
                codecopsd_drop_rate = int(round(float(codecopsd_drop_rate)))
        if sampling.attention_mode == "Sol-Attn":
            sampling = replace(
                sampling,
                attention_mode=adjusted(
                    "attention_mode",
                    sampling.attention_mode,
                    "SLA",
                    "Sol-Attn patches attn.forward, which CodecOPSD bypasses; using SLA.",
                ),
            )
            inactive.update({"sol_tau", "sol_thresh_type", "sol_exact_mode", "sol_dense_steps"})
            inactive.discard("sla_preset")
        if cache != "Off":
            cache = adjusted(
                "cache_mode",
                cache,
                "Off",
                "Sampling cache acceleration is disabled while CodecOPSD reference pruning is enabled.",
            )
    from .catalog import H3_ACCELERATOR_PRESETS, SILENT_ACTING_STRENGTH_RANGE

    silent_acting = bool(request.silent_acting)
    silent_acting_strength = request.silent_acting_strength
    if fmt == "Image":
        silent_acting = False
        inactive.update({"silent_acting", "silent_acting_strength"})
    elif not silent_acting:
        inactive.add("silent_acting_strength")
    else:
        low, high = SILENT_ACTING_STRENGTH_RANGE
        if (
            isinstance(silent_acting_strength, bool)
            or not isinstance(silent_acting_strength, (int, float))
            or not math.isfinite(silent_acting_strength)
            or not low <= float(silent_acting_strength) <= high
        ):
            issues.append(
                f"Silent Acting strength must be a finite number between {low:g} and {high:g}."
            )
        else:
            silent_acting_strength = round(float(silent_acting_strength), 2)

    accelerator_preset = str(request.accelerator_preset or "Balanced").strip()
    if str(cache).strip().lower() != "accelerator":
        inactive.add("accelerator_preset")
    elif accelerator_preset not in H3_ACCELERATOR_PRESETS:
        issues.append(
            "MiniMax H3 Accelerator preset must be one of: "
            + ", ".join(H3_ACCELERATOR_PRESETS)
            + "."
        )
    try:
        decoders = resolve_decoders(
            fmt,
            output.image_vae,
            use_trt_vae=request.use_trt_vae,
            use_int8_vae=request.use_int8_vae,
            use_lynnreal_vae=request.use_lynnreal_vae,
            use_sol_vae=request.use_sol_vae,
            video_encoder=request.video_encoder,
            lightvae_decoder=request.lightvae_decoder,
        )
    except ValueError as exc:
        issues.append(str(exc))
        decoders = None
    if decoders and decoders.video_decoder == "none":
        inactive.update({"use_trt_vae", "use_int8_vae", "use_lynnreal_vae", "use_sol_vae", "lightvae_decoder"})
    effective = replace(
        request,
        sampling=sampling,
        output=output,
        finishing=finishing,
        generation_mode=generation_mode,
        cache_mode=cache,
        accelerator_preset=(
            accelerator_preset
            if accelerator_preset in H3_ACCELERATOR_PRESETS
            else request.accelerator_preset
        ),
        semantic_bridge=bridge,
        codecopsd=codecopsd,
        codecopsd_pruning=codecopsd_pruning if codecopsd_pruning in CODECOPSD_PRUNING_CHOICES else request.codecopsd_pruning,
        codecopsd_drop_rate=codecopsd_drop_rate if isinstance(codecopsd_drop_rate, int) and not isinstance(codecopsd_drop_rate, bool) else request.codecopsd_drop_rate,
        codecopsd_vlm_drop=codecopsd_vlm_drop,
        silent_acting=silent_acting,
        silent_acting_strength=(
            silent_acting_strength
            if isinstance(silent_acting_strength, (int, float))
            and not isinstance(silent_acting_strength, bool)
            and math.isfinite(silent_acting_strength)
            else request.silent_acting_strength
        ),
        lightvae_decoder=request.lightvae_decoder if decoders and decoders.video_decoder != "none" else "none",
        use_trt_vae=decoders.use_trt_vae if decoders else request.use_trt_vae,
        use_int8_vae=decoders.use_int8_vae if decoders else request.use_int8_vae,
        use_lynnreal_vae=decoders.use_lynnreal_vae if decoders else request.use_lynnreal_vae,
        use_sol_vae=decoders.use_sol_vae if decoders else request.use_sol_vae,
    )
    if fmt == "Image":
        # P-H3-Image runs its own workflow, so the video checks above can't block it.
        issues.clear()
    return ResolvedSettings(
        request, effective, tuple(adjustments), frozenset(inactive), tuple(issues)
    )


def preset_vae_settings(preset: str) -> dict[str, Any]:
    decoder = {
        "Quality": VideoDecoder.STANDARD,
        "Singularity": VideoDecoder.SOL_INT8,
        "10Eros": VideoDecoder.SOL_INT8,
        "Fast": VideoDecoder.SOL_INT8,
    }.get(preset, VideoDecoder.OFFICIAL_INT8)
    return {
        "video_encoder": "LightVAE Lite" if preset in {"Singularity", "Fast"} else "Original",
        **decoder.workflow_flags(),
    }


def _external_turbo_variant(preset: str) -> str:
    candidate = PRESETS.get(preset, PRESETS[DEFAULT_PRESET]).turbo_variant
    return LIGHTX2V_FUSION_8STEP_FULL if candidate == BUILTIN_TURBO else candidate


def _apply_baked_turbo_defaults(
    current: dict[str, Any], *, include_sampling: bool = True
) -> str:
    current["generation_mode"] = "Turbo"
    current["latent_upscale_refine_lora"] = "Same as generation"
    current["latent_upscale_method"] = "Full-frame refinement"
    if include_sampling:
        current.update(
            turbo_variant=BUILTIN_TURBO,
            steps=TURBO_STEPS[BUILTIN_TURBO],
            scheduler="simple",
        )
    return "Turbo"


def _restore_external_turbo_variant(current: dict[str, Any], mode: str) -> None:
    if current.get("turbo_variant") != BUILTIN_TURBO:
        return
    variant = _external_turbo_variant(current.get("preset", DEFAULT_PRESET))
    current["turbo_variant"] = variant
    if mode == "Turbo":
        current.update(steps=TURBO_STEPS[variant], scheduler="simple")


def transition_modes(
    saved: Mapping[str, Any] | None, values: Mapping[str, Any], action: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a new mode memory and controls. Only explicit actions apply presets."""
    memory = dict(saved or {})
    modes = {key: dict(value) for key, value in memory.get("modes", {}).items()}
    mode = values.get("generation_mode", "Turbo")
    previous = memory.get("active", mode)
    current = dict(values)
    if action == "generation_mode" and mode != previous:
        # Only a mode event carries the outgoing controls intact. A preset or
        # model edit that forces Turbo already carries the new preset or model.
        modes[previous] = {key: current[key] for key in MODE_MEMORY_FIELDS if key in current}
        if is_baked_turbo_profile(current.get("model_profile")):
            mode = current["generation_mode"] = "Turbo"
        else:
            remembered = modes.get(mode)
            if remembered:
                current.update(remembered)
                # Older mode memories only recorded the preset.
                if "model_profile" not in remembered and remembered.get("preset") in PRESET_MODEL_PROFILES:
                    profile = PRESET_MODEL_PROFILES[remembered["preset"]]
                    if not is_baked_turbo_profile(profile) or remembered.get("turbo_variant") == BUILTIN_TURBO:
                        current["model_profile"] = profile
            else:
                preset = current.get("preset", DEFAULT_PRESET)
                if mode == "Normal" and is_baked_turbo_profile(PRESET_MODEL_PROFILES.get(preset)):
                    preset = next((name for name, profile in PRESET_MODEL_PROFILES.items()
                                   if profile == current.get("model_profile")), DEFAULT_PRESET)
                    current["preset"] = preset
                current.update(asdict(preset_settings(preset, mode)))
            if not is_baked_turbo_profile(current.get("model_profile")):
                _restore_external_turbo_variant(current, mode)
    elif action in {"preset", "restore"}:
        preset = current.get("preset", DEFAULT_PRESET)
        if preset in PRESET_MODEL_PROFILES:
            current["model_profile"] = PRESET_MODEL_PROFILES[preset]
        if is_baked_turbo_profile(current.get("model_profile")):
            mode = _apply_baked_turbo_defaults(current, include_sampling=False)
        current.update(asdict(preset_settings(preset, mode)))
        current.update(preset_vae_settings(preset))
    elif action == "model_profile":
        if is_baked_turbo_profile(current.get("model_profile")):
            mode = _apply_baked_turbo_defaults(current)
        else:
            _restore_external_turbo_variant(current, mode)
    elif action == "use_trt_vae" and current.get("use_trt_vae"):
        current["use_sol_vae"] = False
        current["lightvae_decoder"] = "none"
        current["use_int8_vae"] = False
        current["use_lynnreal_vae"] = False
    elif action == "use_int8_vae" and current.get("use_int8_vae"):
        current["use_sol_vae"] = False
        current["lightvae_decoder"] = "none"
        current["use_trt_vae"] = False
        current["use_lynnreal_vae"] = False
    elif action == "use_lynnreal_vae" and current.get("use_lynnreal_vae"):
        current["use_sol_vae"] = False
        current["lightvae_decoder"] = "none"
        current["use_int8_vae"] = False
        current["use_trt_vae"] = False
    elif action == "use_sol_vae" and current.get("use_sol_vae"):
        current.update(use_int8_vae=False, use_lynnreal_vae=False, use_trt_vae=False, lightvae_decoder="none")
    elif action == "turbo_variant" and mode == "Turbo":
        if is_baked_turbo_profile(current.get("model_profile")):
            _apply_baked_turbo_defaults(current)
        else:
            current.update(
                steps=TURBO_STEPS.get(current["turbo_variant"], 8), scheduler="simple"
            )
    mode = current.get("generation_mode", mode)
    modes[mode] = {key: current[key] for key in MODE_MEMORY_FIELDS if key in current}
    return {"active": mode, "modes": modes}, current


def valid_preference(
    value: Any, default: Any, *, choices=None, minimum=None, maximum=None
) -> Any:
    """Fail per field, never coerce strings into booleans or accept NaN."""
    if choices is not None and value not in choices:
        return default
    if isinstance(default, bool):
        return value if isinstance(value, bool) else default
    if isinstance(default, (int, float)):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            return default
        if (
            minimum is not None
            and value < minimum
            or maximum is not None
            and value > maximum
        ):
            return default
        if isinstance(default, int) and int(value) != value:
            return default
    elif default is not None and not isinstance(value, type(default)):
        return default
    return value
