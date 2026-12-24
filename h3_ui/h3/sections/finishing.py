"""Build the finishing section in its existing parent container."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping

import gradio as gr
from h3_app.catalog import (
    AI_POSTPROCESS_OPTIONS,
    FACE_REFINE_STRENGTH_RANGE,
    H3_TEMPORAL_UPSCALE_MODES,
    RECAVSR_OPTIONS,
    REFINEMENT_LORA_CHOICES,
    SEEDVR2_UPSCALE,
    TEMPORAL_LATENT_UPSCALE_STEPS_RANGE,
)

if TYPE_CHECKING:
    from ..services import H3ViewServices


@dataclass(frozen=True)
class FinishingSection:
    face_refine: gr.components.Component
    face_refine_settings: gr.components.Component
    face_refine_strength: gr.components.Component
    ltx25_model: gr.components.Component
    generation_force_offload: gr.components.Component
    generation_ltx25_note: gr.components.Component
    generation_postprocess: gr.components.Component
    generation_postprocess_settings: gr.components.Component
    generation_seedvr2_model: gr.components.Component
    generation_upscale_resolution: gr.components.Component
    latent_upscale: gr.components.Component
    latent_upscale_method: gr.components.Component
    latent_upscale_refine_lora: gr.components.Component
    latent_upscale_refine_steps: gr.components.Component
    latent_upscale_settings: gr.components.Component
    latent_upscaler_model: gr.components.Component
    temporal_latent_upscale: gr.components.Component
    temporal_latent_upscale_mode: gr.components.Component
    temporal_latent_upscale_settings: gr.components.Component
    temporal_latent_upscale_steps: gr.components.Component


def build_finishing_section(
    defaults: Mapping[str, Any],
    services: H3ViewServices,
    finishing_section: gr.blocks.BlockContext,
) -> FinishingSection:
    with finishing_section:
        gr.Markdown("**Temporal latent upscale (optional · before spatial)**")
        temporal_latent_upscale = gr.Checkbox(
            value=defaults["temporal_latent_upscale"],
            label="Temporal latent upscale (de-smear fast motion)",
            info=(
                "Optional step before 2x spatial latent upscaling (or standalone). Detects "
                "fast-motion 17-frame blocks in latent space, slows them down up to 4x with the "
                "V3-A temporal upscaler (661 MiB, downloaded on first use, V2 fallback available), repairs only the active "
                "burst, then recovers exact 24 fps frames while keeping original audio locked. "
                "Calm clips auto-skip in 0 steps. Single-window videos up to 15 s."
            ),
        )
        with gr.Group(visible=defaults["temporal_latent_upscale"]) as temporal_latent_upscale_settings:
            temporal_latent_upscale_mode = gr.Dropdown(
                choices=list(H3_TEMPORAL_UPSCALE_MODES),
                value=defaults["temporal_latent_upscale_mode"],
                label="Temporal dilation mode",
                info=(
                    "Adaptive 4x keeps calm blocks at 1x and scales bursts 2x/3x/4x automatically. "
                    "Full clip 2x/4x dilates every frame for rapid global camera pans."
                ),
            )
            temporal_latent_upscale_steps = gr.Slider(
                *TEMPORAL_LATENT_UPSCALE_STEPS_RANGE,
                value=defaults["temporal_latent_upscale_steps"],
                step=1,
                label="Temporal repair steps",
                info=(
                    "Turbo runs 1–3 step DMAD re-noise repair (2 recommended). "
                    "Normal runs a matching tail of the base scheduler. Calm clips auto-skip in 0 steps."
                ),
            )
        gr.Markdown("**Native latent upscale**")
        latent_upscale = gr.Checkbox(
            value=defaults["latent_upscale"],
            label="Generate at half resolution, then latent upscale 2x",
            info=(
                "Runs inside H3 sampling, not after video generation. Width and "
                "height remain the H3 output resolution. Acceleration is disabled while this is enabled."
            ),
        )
        with gr.Group(visible=defaults["latent_upscale"]) as latent_upscale_settings:
            latent_upscaler_model = gr.Dropdown(
                choices=list(services.H3_LATENT_UPSCALER_MODEL_CHOICES),
                value=defaults["latent_upscaler_model"],
                label="Latent upscaler model",
                info=(
                    "Balanced uses BF16 and is the default. Fast uses FP16; "
                    "Quality uses FP32 and needs more memory. Downloaded on first use."
                ),
            )
            latent_upscale_refine_steps = gr.Slider(
                1,
                6,
                value=defaults["latent_upscale_refine_steps"],
                step=1,
                label="High-resolution refinement steps",
                info=(
                    "H3 first finishes all generation steps at half resolution. "
                    "The clean 2x latent is then lightly re-noised and refined. "
                    "Two expensive high-resolution steps is the default."
                ),
            )
            latent_upscale_refine_lora = gr.Dropdown(
                choices=list(REFINEMENT_LORA_CHOICES),
                value=defaults["latent_upscale_refine_lora"],
                label="High-resolution refinement LoRA",
                info=(
                    "Same as generation preserves the generation LoRA. Choose a different "
                    "LoRA for just the high-resolution pass; downloaded on first use. "
                    "LoRA step labels describe training, not the number of refinement steps. "
                    "Regenerate methods use their own adapter stack and three-step schedule. "
                    "PDMD and DMAD are experimental."
                ),
            )
            latent_upscale_method = gr.Dropdown(
                choices=list(services.H3_LATENT_UPSCALE_METHODS),
                value=defaults["latent_upscale_method"],
                label="High-resolution refinement method",
                info=(
                    "Full-frame is the normal path. "
                    "Regenerate rank 16/384 uses a dedicated refiner plus LightX2V "
                    "with three Euler steps, overriding refinement steps and LoRA above. "
                    "Rank 16 downloads 155 MB; rank 384 downloads 5.87 GB. "
                    "Both are experimental; LMS Sharp is not included."
                ),
            )
            gr.Markdown(
                "Final width and height must both be divisible by 64. For example, "
                "1024×1024 generates the first stage at 512×512 and finishes at "
                "1024×1024. Only the video latent is upscaled; H3 audio is preserved."
            )

        gr.Markdown("**After generation**")
        generation_postprocess = gr.Dropdown(
            choices=services.GENERATION_POSTPROCESS_OPTIONS,
            value=defaults["postprocess"],
            label="After generation",
            info=(
                "ReCaVSR upscales the generated video by the selected factor. "
                "Select None to skip the finishing pass. The source video remains in the gallery."
            ),
        )
        with gr.Group(visible=defaults["postprocess"] in AI_POSTPROCESS_OPTIONS) as generation_postprocess_settings:
            generation_upscale_resolution = gr.Dropdown(
                choices=list(services.UPSCALE_RESOLUTION_PRESETS),
                value=services.DEFAULT_UPSCALE_RESOLUTION,
                label="Output resolution",
                visible=defaults["postprocess"] not in RECAVSR_OPTIONS,
                info="Fits the source inside the selected square while preserving aspect ratio.",
            )
            generation_seedvr2_model = gr.Dropdown(
                choices=list(services.SEEDVR2_MODEL_CHOICES),
                value=defaults["seedvr2_model"],
                label="SeedVR2 model",
                visible=defaults["postprocess"] == SEEDVR2_UPSCALE,
                info=(
                    "Downloaded on first use. 7B INT8 is the default quality/VRAM "
                    "balance; FP16 favors fidelity, 7B Sharp favors stronger detail, "
                    "and MXFP8/NVFP4 are experimental speed options."
                ),
            )
            ltx25_model = gr.Dropdown(
                choices=list(services.LTX25_MODEL_CHOICES),
                value=services.DEFAULT_LTX25_MODEL,
                label="Generation finishing LTX model",
                visible=False,
                info="Used for H3 finishing independently of the LTX generation workspace.",
            )
            generation_ltx25_note = gr.Markdown(
                "Uses the finishing model selected here and "
                "the H3 generation prompt. The gated 2x IC-LoRA downloads "
                "on first use.",
                visible=False,
            )
            generation_force_offload = gr.Checkbox(
                value=defaults["upscale_force_offload"],
                label="Unload H3 models before upscaling",
                info=(
                    "Reduces peak VRAM at the cost of reloading H3 for "
                    "the next generation."
                ),
            )
        gr.Markdown("**Face refine**")
        face_refine = gr.Checkbox(
            value=defaults["face_refine"],
            label="Refine small faces after generation",
            info=(
                "Turn on for wide shots with distant faces. Re-renders the largest face up "
                "close and blends it back before any upscaling, adding an extra H3 pass per "
                "video using the selected H3 sampler and LoRA. The face detector downloads on first use."
            ),
        )
        with gr.Group(visible=defaults["face_refine"]) as face_refine_settings:
            face_refine_strength = gr.Slider(
                *FACE_REFINE_STRENGTH_RANGE,
                value=defaults["face_refine_strength"],
                step=0.05,
                label="Face refine strength",
                info=(
                    "How much of the face H3 may redraw. Very small faces get the full "
                    "amount and larger ones about a third of it. Higher fixes more "
                    "but can drift from the original face."
                ),
            )
    return FinishingSection(
        face_refine=face_refine,
        face_refine_settings=face_refine_settings,
        face_refine_strength=face_refine_strength,
        ltx25_model=ltx25_model,
        generation_force_offload=generation_force_offload,
        generation_ltx25_note=generation_ltx25_note,
        generation_postprocess=generation_postprocess,
        generation_postprocess_settings=generation_postprocess_settings,
        generation_seedvr2_model=generation_seedvr2_model,
        generation_upscale_resolution=generation_upscale_resolution,
        latent_upscale=latent_upscale,
        latent_upscale_method=latent_upscale_method,
        latent_upscale_refine_steps=latent_upscale_refine_steps,
        latent_upscale_refine_lora=latent_upscale_refine_lora,
        latent_upscale_settings=latent_upscale_settings,
        latent_upscaler_model=latent_upscaler_model,
        temporal_latent_upscale=temporal_latent_upscale,
        temporal_latent_upscale_mode=temporal_latent_upscale_mode,
        temporal_latent_upscale_settings=temporal_latent_upscale_settings,
        temporal_latent_upscale_steps=temporal_latent_upscale_steps,
    )
