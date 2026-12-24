"""Build the model section in its existing parent container."""

from __future__ import annotations
from dataclasses import dataclass
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Mapping
import gradio as gr
from h3_app.decoder_intent import VideoDecoder

if TYPE_CHECKING:
    from ..services import H3ViewServices


@dataclass(frozen=True)
class ModelSection:
    video_decoder: gr.components.Component
    generation_mode: gr.components.Component
    image_vae: gr.components.Component
    mode: gr.components.Component
    model_profile: gr.components.Component
    result_format: gr.components.Component
    reuse_unchanged_inputs: gr.components.Component
    semantic_bridge: gr.components.Component
    semantic_bridge_alpha: gr.components.Component
    stage_model_offload: gr.components.Component
    text_encoder: gr.components.Component
    encoder_small_input: gr.components.Component
    trt_vae_compile: gr.components.Component
    use_int8_vae: gr.components.Component
    use_lynnreal_vae: gr.components.Component
    use_sol_vae: gr.components.Component
    use_crisp_vae: gr.components.Component
    video_encoder: gr.components.Component
    lightvae_decoder: gr.components.Component
    use_trt_vae: gr.components.Component


def build_model_section(
    defaults: Mapping[str, Any],
    services: H3ViewServices,
    *,
    advanced_parent=None,
    conditioning_parent=None,
    model_parent=None,
    bridge_parent=None,
) -> ModelSection:
    """Conditioning in ``conditioning_parent``; base model and generation in
    ``model_parent``; Semantic Bridge in ``bridge_parent``; encoders, decoders and
    memory in ``advanced_parent``. A missing parent leaves its controls in the current one."""
    with (
        conditioning_parent if conditioning_parent is not None else nullcontext(),
        gr.Row(elem_classes=["h3-mode-row"]),
    ):
        mode = gr.Radio(
            ["Text to video", "First / last frame", "Reference media"],
            elem_id="h3-conditioning-mode",
            value=defaults["mode"],
            label="Conditioning mode",
        )
        result_format = gr.Radio(
            services.RESULT_FORMATS,
            value=defaults["result_format"],
            label="Result format",
            info="Image uses P-H3-Image with the selected FL2VA base and its image LoRA: one image, eight steps, automatic prompt expansion.",
            visible=False,
        )
    with model_parent if model_parent is not None else nullcontext():
        model_profile = gr.Radio(
            services.MODEL_PROFILE_CHOICES,
            value=defaults["model_profile"],
            label="Base model",
            info="Speed uses the rebuilt single-pass NVFP4 files. Quality uses the mixed NVFP4/FP8/INT8 ConvRot files (preloaded for Balanced). Original uses the official BF16 files. Singularity uses the fine-tuned pruned v1.3 INT8 checkpoint. 10Eros v1.0 automatically uses Ref2VA Orthfix INT8 (20.20 GB) for Reference media and hybrid INT8 HQ (22.89 GB) for text or frames. Both have 8-step Turbo built in. Non-preloaded profiles download when first selected.",
        )
        generation_mode = gr.Radio(
            ["Normal", "Turbo"],
            value=defaults["generation_mode"],
            label="Generation",
            info="Turbo uses the Turbo implementation below. LightX2V uses the matching reference adapter; Larry reference mode is experimental.",
        )
    with bridge_parent if bridge_parent is not None else nullcontext():
        semantic_bridge = gr.Checkbox(
            value=defaults["semantic_bridge"],
            label="Semantic Bridge (experimental)",
            interactive=defaults["mode"] != "Reference media",
            info="May improve prompt adherence. Downloads an 11 MB adapter on first use. FL2VA only; disabled for reference media.",
        )
        semantic_bridge_alpha = gr.Slider(
            0.0,
            1.0,
            step=0.01,
            value=defaults["semantic_bridge_alpha"],
            visible=defaults["semantic_bridge"]
            and defaults["mode"] != "Reference media",
            label="Semantic Bridge strength",
            info="Start at 0.10; try 0.15 for a stronger effect. Higher values can reduce quality. Uses per-token magnitude matching.",
        )
    with advanced_parent if advanced_parent is not None else nullcontext():
        with gr.Row():
            text_encoder = gr.Dropdown(
                choices=list(services.H3_TEXT_ENCODER_CHOICES),
                value=defaults["text_encoder"],
                label="Text encoder",
                info="32B BF16 is 51.5 GB. Qwen3.5 9B encodes text and static images. Its encoder and H3 adapters download on first use.",
            )
            stage_model_offload = gr.Checkbox(
                value=defaults["stage_model_offload"],
                interactive=defaults["text_encoder"] != "BF16",
                label="Offload models between H3 stages",
                info="Unload resident models between text encoding, diffusion, latent upscaling, and VAE decoding.",
            )
            reuse_unchanged_inputs = gr.Checkbox(
                value=defaults["reuse_unchanged_inputs"],
                label="Reuse unchanged prompt and media",
                info="Reuse matching prompt/media encoding and unchanged workflow nodes. Off forces fresh conditioning at every stage, including refinement. Sampling still reruns when the seed changes.",
            )
        encoder_small_input = gr.Checkbox(
            value=defaults["encoder_small_input"],
            label="Qwen small input attention",
            info="On: upstream PyTorch/basic attention. Off: the server attention backend (Kitchen in this app). Applies to Qwen text and vision encoding. Changing this rebuilds conditioning on the next generation. The diffusion Sage 2 selection does not change the encoder backend.",
        )
        video_encoder = gr.Dropdown(
            choices=["Original", "LightVAE Lite"],
            value=defaults.get("video_encoder", "Original"),
            label="Video encoder",
            info="LightVAE downloads on first use. First/last-frame encoding is experimental; compare keyframe and reference fidelity.",
        )
        lightvae_decoder = gr.Dropdown(
            choices=["none", "lite", "int8"], value=defaults.get("lightvae_decoder", "none"),
            visible=False, label="LightVAE decoder compatibility",
        )
        video_decoder = gr.Dropdown(
            choices=[item.value for item in VideoDecoder],
            value=VideoDecoder.from_flags(
                defaults["use_int8_vae"],
                defaults["use_lynnreal_vae"],
                defaults["use_trt_vae"],
                defaults.get("lightvae_decoder", "none"),
                defaults["use_sol_vae"],
                defaults["use_crisp_vae"],
            ).value,
            label="Video decoder",
            visible=True,
            info="Sol INT8 decodes whole clips with more VRAM and may change fine detail. CrispVAE INT8 enhances fine detail and loads in BF16. Image decoding is configured separately. TensorRT prepares a local engine when needed.",
        )
        use_int8_vae = gr.Checkbox(
            visible=False,
            value=defaults["use_int8_vae"],
            label="INT8 ConvRot video VAE",
            info="On for Balanced and Quality presets. Downloads the official Comfy-Org checkpoint on first use for faster H3 video decoding.",
        )
        use_sol_vae = gr.Checkbox(visible=False, value=defaults["use_sol_vae"], label="Sol INT8 video decoder")
        use_crisp_vae = gr.Checkbox(visible=False, value=defaults["use_crisp_vae"], label="CrispVAE INT8 video decoder")
        use_lynnreal_vae = gr.Checkbox(
            visible=False,
            value=defaults["use_lynnreal_vae"],
            label="LynnReal Light INT8 video VAE",
            info="Optional experimental distilled decoder; downloads 2.14 GB on first use and may change fine detail.",
        )
        with gr.Row():
            use_trt_vae = gr.Checkbox(
                visible=False,
                value=defaults["use_trt_vae"],
                label="Experimental TensorRT video VAE",
                info="Default off. Uses a local TensorRT engine for final H3 video decoding and compiles it automatically when needed.",
                scale=2,
            )
            trt_vae_compile = gr.Button("Compile TensorRT VAE engine", scale=1)
        image_vae = gr.Radio(
            services.IMAGE_VAE_CHOICES,
            value=defaults["image_vae"],
            label="Image VAE",
            visible=False,
            info="Official uses the selected video decoder for image frames. The experimental 500K option downloads 9.69 GB on first use and decodes one image from temporal latent slice 0.",
        )
    return ModelSection(
        video_decoder=video_decoder,
        video_encoder=video_encoder,
        lightvae_decoder=lightvae_decoder,
        generation_mode=generation_mode,
        image_vae=image_vae,
        mode=mode,
        model_profile=model_profile,
        result_format=result_format,
        reuse_unchanged_inputs=reuse_unchanged_inputs,
        semantic_bridge=semantic_bridge,
        semantic_bridge_alpha=semantic_bridge_alpha,
        stage_model_offload=stage_model_offload,
        text_encoder=text_encoder,
        encoder_small_input=encoder_small_input,
        trt_vae_compile=trt_vae_compile,
        use_int8_vae=use_int8_vae,
        use_lynnreal_vae=use_lynnreal_vae,
        use_sol_vae=use_sol_vae,
        use_crisp_vae=use_crisp_vae,
        use_trt_vae=use_trt_vae,
    )
