"""SeedVR2, CQ image, LTX upscale and HDR finishing graph builders."""

from __future__ import annotations

from typing import Any

from h3_app.catalog import (
    LTX25_CQ_ENHANCER,
    LTX25_CQ_VIDEO_ENHANCERS,
    LTX25_DEBLUR,
    LTX25_DECOMPRESSION,
    LTX25_REFINE_DETAILS,
    LTX25_RESTORE,
    LTX25_POSTPROCESS_MODELS,
    LTX25_RESTORATION_OPTIONS,
    LTX25_SDR_TO_HDR,
    LTX25_SIGMAS,
    LTX25_UPSCALE,
    LTX25_TILED_UPSCALE,
    SEEDVR2_UPSCALE,
    RELAYVSR_OPTIONS,
    RECAVSR_OPTIONS,
    KANDINSKY_VSR_OPTIONS,
    H3_REFINEMENT,
    H3_REGENERATE_MODELS,
)
from h3_app.refinement import resolve_refinement
from h3_app.errors import H3Error
from h3_app.workflows.kandinsky_vsr import build_kandinsky_vsr_graph, required_kandinsky_vsr_nodes
from h3_app.workflows.recavsr import build_recavsr_graph, required_recavsr_nodes
from h3_app.workflows.regenerate import build_h3_regenerate_graph, required_h3_regenerate_nodes
from h3_app.workflows.relayvsr import build_relayvsr_graph, required_relayvsr_nodes
from h3_app.graph import Graph
from h3_app.model_types import (
    ModelConfig,
    ltx25_model_names,
    seedvr2_upscale_model_names,
)
from h3_app.policy import snap32
from h3_models import DEFAULT_LTX25_MODEL, DEFAULT_SEEDVR2_MODEL, MODEL_SPECS


def required_seedvr2_upscale_nodes() -> set[str]:
    return {
        "LoadVideo",
        "GetVideoComponents",
        "ImageScaleBy",
        "SeedVR2Preprocess",
        "VAELoader",
        "UNETLoader",
        "VAEEncodeTiled",
        "SeedVR2TemporalChunk",
        "SeedVR2Conditioning",
        "KSampler",
        "SeedVR2TemporalMerge",
        "VAEDecodeTiled",
        "SeedVR2PostProcessing",
        "CreateVideo",
        "SaveVideo",
    }


def required_seedvr2_image_upscale_nodes() -> set[str]:
    """Return the node contract for pre-generation still-image upscaling."""
    return {
        "LoadImage",
        "ImageScaleBy",
        "SeedVR2Preprocess",
        "VAELoader",
        "UNETLoader",
        "VAEEncodeTiled",
        "SeedVR2Conditioning",
        "KSampler",
        "VAEDecodeTiled",
        "SeedVR2PostProcessing",
        "SaveImage",
    }


def build_seedvr2_image_upscale_graph(
    *,
    source_images: list[tuple[str, str, float]],
    seed: int,
    models: ModelConfig,
    model_choice: str = DEFAULT_SEEDVR2_MODEL,
    output_token: str,
    output_stamp: str = "0",
    output_nonce: str = "",
) -> dict[str, Any]:
    """Build one native SeedVR2 graph for one or more independent stills."""
    if not source_images:
        raise H3Error("Select at least one input image to upscale.")
    assets = seedvr2_upscale_model_names(models, model_choice)
    graph = Graph()
    vae = graph.add("VAELoader", vae_name=assets["seedvr2_vae"])
    model = graph.add(
        "UNETLoader", unet_name=assets["seedvr2_dit"], weight_dtype="default"
    )
    model_ref = Graph.out(model)
    for image_index, (slot_key, source_image, scale_by) in enumerate(source_images):
        loaded = graph.add("LoadImage", image=source_image)
        resized = graph.add(
            "ImageScaleBy",
            image=Graph.out(loaded),
            upscale_method="lanczos",
            scale_by=float(scale_by),
        )
        prepared = graph.add("SeedVR2Preprocess", resized_images=Graph.out(resized))
        latent = graph.add(
            "VAEEncodeTiled",
            pixels=Graph.out(prepared),
            vae=Graph.out(vae),
            tile_size=1024,
            overlap=128,
            temporal_size=64,
            temporal_overlap=8,
        )
        conditioning = graph.add(
            "SeedVR2Conditioning",
            model=model_ref,
            vae_conditioning=Graph.out(latent),
        )
        sampled = graph.add(
            "KSampler",
            model=model_ref,
            seed=(int(seed) + image_index) % (2**63 - 1),
            steps=1,
            cfg=1.0,
            sampler_name="euler",
            scheduler="simple",
            positive=Graph.out(conditioning, 0),
            negative=Graph.out(conditioning, 1),
            latent_image=Graph.out(latent),
            denoise=1.0,
        )
        decoded = graph.add(
            "VAEDecodeTiled",
            samples=Graph.out(sampled),
            vae=Graph.out(vae),
            tile_size=1024,
            overlap=128,
            temporal_size=64,
            temporal_overlap=8,
        )
        restored = graph.add(
            "SeedVR2PostProcessing",
            images=Graph.out(decoded),
            original_resized_images=Graph.out(resized),
            color_correction_method="none",
        )
        graph.add(
            "SaveImage",
            images=Graph.out(restored),
            filename_prefix=f"h3/input_upscale/{output_token}_{slot_key}",
        )
    return graph.nodes


def required_cq_image_enhance_nodes() -> set[str]:
    return {
        "LoadImage", "ImageScale", "UNETLoader", "LoraLoaderModelOnly",
        "CLIPLoader", "CLIPTextEncode", "VAELoader", "LTXVConditioning",
        "EmptyLTXVLatentVideo", "LTXAddVideoICLoRAGuide", "CFGGuider",
        "RandomNoise", "KSamplerSelect", "ManualSigmas", "SamplerCustomAdvanced",
        "LTXVCropGuides", "VAEDecodeTiled", "SaveImage",
    }


def build_cq_image_enhance_graph(
    *, source_image: str, seed: int, target_width: int, target_height: int,
    output_token: str,
) -> dict[str, Any]:
    """CQ's image recipe: development model + 0.5 distillation + image LoRA.

    Resize before enhancement, use one latent frame and empty conditioning.
    Core loaders and tiled VAE decoding replace optional KJ optimizations.
    """
    width, height = snap32(target_width), snap32(target_height)
    graph = Graph()
    loaded = graph.add("LoadImage", image=source_image)
    resized = graph.add(
        "ImageScale", image=Graph.out(loaded), upscale_method="lanczos",
        width=width, height=height, crop="disabled",
    )
    base = graph.add(
        "UNETLoader", unet_name=MODEL_SPECS["ltx25_dev_int8"].local_name,
        weight_dtype="default",
    )
    distilled = graph.add(
        "LoraLoaderModelOnly", model=Graph.out(base),
        lora_name=MODEL_SPECS["ltx25_distillation_lora"].local_name,
        strength_model=0.5,
    )
    model = graph.add(
        "LoraLoaderModelOnly", model=Graph.out(distilled),
        lora_name=MODEL_SPECS["ltx25_cq_image_enhancer"].local_name,
        strength_model=1.0,
    )
    vae = graph.add("VAELoader", vae_name=MODEL_SPECS["ltx25_video_vae"].local_name)
    clip = graph.add(
        "CLIPLoader", clip_name=MODEL_SPECS["ltx25_text_encoder"].local_name,
        type="ltxv", device="default",
    )
    positive = graph.add("CLIPTextEncode", clip=Graph.out(clip), text="")
    negative = graph.add("CLIPTextEncode", clip=Graph.out(clip), text="")
    conditioning = graph.add(
        "LTXVConditioning", positive=Graph.out(positive),
        negative=Graph.out(negative), frame_rate=1.0,
    )
    latent = graph.add(
        "EmptyLTXVLatentVideo", width=width, height=height, length=1, batch_size=1,
    )
    guide = graph.add(
        "LTXAddVideoICLoRAGuide", positive=Graph.out(conditioning, 0),
        negative=Graph.out(conditioning, 1), vae=Graph.out(vae),
        latent=Graph.out(latent), image=Graph.out(resized), frame_idx=0,
        strength=1.0, latent_downscale_factor=1, crop="disabled",
        use_tiled_encode=True, tile_size=512, tile_overlap=64,
    )
    guider = graph.add(
        "CFGGuider", model=Graph.out(model), positive=Graph.out(guide, 0),
        negative=Graph.out(guide, 1), cfg=1.0,
    )
    noise = graph.add("RandomNoise", noise_seed=int(seed))
    sampler = graph.add("KSamplerSelect", sampler_name="euler_ancestral")
    sigmas = graph.add("ManualSigmas", sigmas=LTX25_SIGMAS)
    sampled = graph.add(
        "SamplerCustomAdvanced", noise=Graph.out(noise), guider=Graph.out(guider),
        sampler=Graph.out(sampler), sigmas=Graph.out(sigmas),
        latent_image=Graph.out(guide, 2),
    )
    cropped = graph.add(
        "LTXVCropGuides", positive=Graph.out(guide, 0),
        negative=Graph.out(guide, 1), latent=Graph.out(sampled),
    )
    decoded = graph.add(
        "VAEDecodeTiled", samples=Graph.out(cropped, 2), vae=Graph.out(vae),
        tile_size=512, overlap=64, temporal_size=64, temporal_overlap=8,
    )
    if (width, height) != (target_width, target_height):
        decoded = graph.add(
            "ImageScale", image=Graph.out(decoded), upscale_method="lanczos",
            width=target_width, height=target_height, crop="disabled",
        )
    graph.add(
        "SaveImage", images=Graph.out(decoded),
        filename_prefix=f"h3/input_upscale/{output_token}_gallery",
    )
    return graph.nodes


def build_seedvr2_upscale_graph(
    *,
    source_video: str,
    seed: int,
    models: ModelConfig,
    model_choice: str = DEFAULT_SEEDVR2_MODEL,
    target_width: int | None = None,
    source_width: int | None = None,
    fps: float = 24.0,
    output_stamp: str = "0",
    output_nonce: str = "",
) -> dict[str, Any]:
    """Build ComfyUI's native one-step SeedVR2 2x workflow."""
    assets = seedvr2_upscale_model_names(models, model_choice)
    graph = Graph()
    loaded = graph.add("LoadVideo", file=source_video)
    components = graph.add("GetVideoComponents", video=Graph.out(loaded))
    resized = graph.add(
        "ImageScaleBy",
        image=Graph.out(components, 0),
        upscale_method="lanczos",
        scale_by=(
            float(target_width) / float(source_width)
            if target_width and source_width
            else 2.0
        ),
    )
    prepared = graph.add("SeedVR2Preprocess", resized_images=Graph.out(resized))
    vae = graph.add("VAELoader", vae_name=assets["seedvr2_vae"])
    model = graph.add(
        "UNETLoader", unet_name=assets["seedvr2_dit"], weight_dtype="default"
    )
    model_ref = Graph.out(model)
    latent = graph.add(
        "VAEEncodeTiled",
        pixels=Graph.out(prepared),
        vae=Graph.out(vae),
        tile_size=1024,
        overlap=128,
        temporal_size=64,
        temporal_overlap=8,
    )
    chunks = graph.add(
        "SeedVR2TemporalChunk",
        latent=Graph.out(latent),
        temporal_overlap=1,
        # DynamicCombo selections are plain option strings in API prompts;
        # ComfyUI expands this to the mapping consumed by execute().
        chunking_mode="auto",
    )
    conditioning = graph.add(
        "SeedVR2Conditioning",
        model=model_ref,
        vae_conditioning=Graph.out(chunks, 0),
    )
    sampled = graph.add(
        "KSampler",
        model=model_ref,
        seed=int(seed),
        steps=1,
        cfg=1.0,
        sampler_name="euler",
        scheduler="simple",
        positive=Graph.out(conditioning, 0),
        negative=Graph.out(conditioning, 1),
        latent_image=Graph.out(chunks, 0),
        denoise=1.0,
    )
    merged = graph.add(
        "SeedVR2TemporalMerge",
        latents=Graph.out(sampled),
        temporal_overlap=Graph.out(chunks, 1),
    )
    decoded = graph.add(
        "VAEDecodeTiled",
        samples=Graph.out(merged),
        vae=Graph.out(vae),
        tile_size=1024,
        overlap=128,
        temporal_size=64,
        temporal_overlap=8,
    )
    restored = graph.add(
        "SeedVR2PostProcessing",
        images=Graph.out(decoded),
        original_resized_images=Graph.out(resized),
        color_correction_method="none",
    )
    video = graph.add(
        "CreateVideo",
        images=Graph.out(restored),
        audio=Graph.out(components, 1),
        fps=float(fps),
        bit_depth=8,
    )
    graph.add(
        "SaveVideo",
        video=Graph.out(video),
        filename_prefix=f"seedvr2/upscale_{output_stamp}",
        format="auto",
        codec="auto",
    )
    return graph.nodes


def required_ltx25_upscale_nodes() -> set[str]:
    return {
        "LoadVideo",
        "GetVideoComponents",
        "ImageScale",
        "GetImageSize",
        "UNETLoader",
        "LTXICLoRALoaderModelOnly",
        "CLIPLoader",
        "VAELoader",
        "CLIPTextEncode",
        "LTXVConditioning",
        "EmptyLTXVLatentVideo",
        "LTXAddVideoICLoRAGuide",
        "LTXVEmptyLatentAudio",
        "LTXVConcatAVLatent",
        "RandomNoise",
        "CFGGuider",
        "KSamplerSelect",
        "ManualSigmas",
        "SamplerCustomAdvanced",
        "LTXVSeparateAVLatent",
        "LTXVCropGuides",
        "VAEDecodeTiled",
        "CreateVideo",
        "SaveVideo",
    }


def ltx25_postprocess_prompt(option: str, prompt: str) -> str:
    """Add restoration instructions to the user's source-scene description."""
    if option in LTX25_CQ_VIDEO_ENHANCERS:
        # CQ's video enhancer reference workflows intentionally use empty conditioning;
        # the adapter performs generative enhancement without a scene prompt.
        return ""
    if option == LTX25_REFINE_DETAILS:
        return prompt.strip() or "Natural fine texture, crisp edges, subtle grain, consistent lighting and color."
    if option == LTX25_RESTORE:
        return prompt.strip() or "Restore damaged footage with clean detail and natural, plausible color."
    scene = prompt.strip().rstrip(".") or "the scene in the source video"
    if option == LTX25_DECOMPRESSION:
        return (
            f"Reference shows {scene}, with compression artifacts. "
            "Edited shows the same scene with clean edges and restored detail. "
            f"ENHANCE QUALITY {scene}. Preserve subject identity, framing, and "
            "background geometry; remove macroblocking, chroma bleed, ringing, "
            "and banding without changing the scene."
        )
    if option == LTX25_DEBLUR:
        return (
            f"Reference shows {scene}, out of focus with defocused blur. "
            "Edited shows the same scene in sharp focus with crisp detail. "
            f"DEBLUR {scene}. Preserve subject identity, framing, and background "
            "geometry; change only focus and sharpness."
        )
    return prompt.strip() or "high quality, detailed video"


def build_ltx25_upscale_graph(
    *,
    source_video: str,
    seed: int,
    model_choice: str = DEFAULT_LTX25_MODEL,
    prompt: str = "",
    width: int,
    height: int,
    target_width: int | None = None,
    target_height: int | None = None,
    fps: float = 24.0,
    output_stamp: str = "0",
    output_nonce: str = "",
    option: str = LTX25_UPSCALE,
) -> dict[str, Any]:
    """Build single-stage IC-LoRA upscaling or same-resolution restoration."""
    if option not in LTX25_POSTPROCESS_MODELS:
        raise H3Error(f"Unknown LTX-2.5 post-processing method: {option}")
    if option == LTX25_TILED_UPSCALE:
        return build_ltx25_tiled_upscale_graph(
            source_video=source_video, seed=seed, model_choice=model_choice,
            prompt=prompt, width=target_width or width * 2,
            height=target_height or height * 2, fps=fps,
            output_stamp=output_stamp,
        )
    if option == LTX25_SDR_TO_HDR:
        return build_ltx25_hdr_graph(
            source_video=source_video, seed=seed, model_choice=model_choice,
            width=width, height=height, fps=fps,
            output_stamp=output_stamp, output_nonce=output_nonce,
        )
    names = ltx25_model_names(model_choice)
    restoration = option in LTX25_RESTORATION_OPTIONS
    if restoration:
        # The restoration adapters use a 1x reference, not the upscaler's 2x.
        base_width = target_width = snap32(width)
        base_height = target_height = snap32(height)
    elif target_width is None or target_height is None:
        base_width = snap32(width)
        base_height = snap32(height)
        target_width = base_width * 2
        target_height = base_height * 2
    else:
        base_width = snap32(int(target_width) // 2)
        base_height = snap32(int(target_height) // 2)
        target_width = base_width * 2
        target_height = base_height * 2

    graph = Graph()
    loaded = graph.add("LoadVideo", file=source_video)
    components = graph.add("GetVideoComponents", video=Graph.out(loaded))
    guide = graph.add(
        "ImageScale",
        image=Graph.out(components, 0),
        upscale_method="lanczos",
        width=base_width,
        height=base_height,
        crop="disabled",
    )
    guide_size = graph.add("GetImageSize", image=Graph.out(guide))

    base_model = graph.add(
        "UNETLoader", unet_name=names["distilled"], weight_dtype="default"
    )
    upscaler = graph.add(
        "LTXICLoRALoaderModelOnly",
        model=Graph.out(base_model),
        lora_name=MODEL_SPECS[LTX25_POSTPROCESS_MODELS[option]].local_name,
        strength_model=1.0,
    )
    clip = graph.add(
        "CLIPLoader", clip_name=names["text_encoder"], type="ltxv", device="default"
    )
    video_vae = graph.add("VAELoader", vae_name=names["video_vae"])
    audio_vae = graph.add("VAELoader", vae_name=names["audio_vae"])
    positive = graph.add(
        "CLIPTextEncode",
        clip=Graph.out(clip),
        text=ltx25_postprocess_prompt(option, prompt),
    )
    negative = graph.add("CLIPTextEncode", clip=Graph.out(clip), text="")
    conditioned = graph.add(
        "LTXVConditioning",
        positive=Graph.out(positive),
        negative=Graph.out(negative),
        frame_rate=float(fps),
    )
    video_latent = graph.add(
        "EmptyLTXVLatentVideo",
        width=target_width,
        height=target_height,
        length=Graph.out(guide_size, 2),
        batch_size=1,
    )
    guided = graph.add(
        "LTXAddVideoICLoRAGuide",
        positive=Graph.out(conditioned, 0),
        negative=Graph.out(conditioned, 1),
        vae=Graph.out(video_vae),
        latent=Graph.out(video_latent),
        image=Graph.out(guide),
        frame_idx=0,
        strength=1.0,
        latent_downscale_factor=1 if restoration else Graph.out(upscaler, 1),
        crop="disabled",
        use_tiled_encode=True,
        tile_size=512,
        tile_overlap=64,
    )
    audio_latent = graph.add(
        "LTXVEmptyLatentAudio",
        audio_vae=Graph.out(audio_vae),
        frames_number=Graph.out(guide_size, 2),
        frame_rate=int(round(float(fps))),
        batch_size=1,
    )
    av_latent = graph.add(
        "LTXVConcatAVLatent",
        video_latent=Graph.out(guided, 2),
        audio_latent=Graph.out(audio_latent),
    )
    noise = graph.add("RandomNoise", noise_seed=int(seed))
    guider = graph.add(
        "CFGGuider",
        model=Graph.out(upscaler),
        positive=Graph.out(guided, 0),
        negative=Graph.out(guided, 1),
        cfg=1.0,
    )
    sampler = graph.add("KSamplerSelect", sampler_name="euler_ancestral")
    sigmas = graph.add("ManualSigmas", sigmas=LTX25_SIGMAS)
    sampled = graph.add(
        "SamplerCustomAdvanced",
        noise=Graph.out(noise),
        guider=Graph.out(guider),
        sampler=Graph.out(sampler),
        sigmas=Graph.out(sigmas),
        latent_image=Graph.out(av_latent),
    )
    separated = graph.add("LTXVSeparateAVLatent", av_latent=Graph.out(sampled))
    cropped = graph.add(
        "LTXVCropGuides",
        positive=Graph.out(guided, 0),
        negative=Graph.out(guided, 1),
        latent=Graph.out(separated, 0),
    )
    images = graph.add(
        "VAEDecodeTiled",
        samples=Graph.out(cropped, 2),
        vae=Graph.out(video_vae),
        tile_size=512,
        overlap=64,
        temporal_size=128,
        temporal_overlap=32,
    )
    if restoration and (target_width, target_height) != (width, height):
        images = graph.add(
            "ImageScale",
            image=Graph.out(images),
            upscale_method="lanczos",
            width=width,
            height=height,
            crop="disabled",
        )
    video = graph.add(
        "CreateVideo",
        images=Graph.out(images),
        audio=Graph.out(components, 1),
        fps=float(fps),
        bit_depth=8,
    )
    graph.add(
        "SaveVideo",
        video=Graph.out(video),
        filename_prefix=(
            f"ltx25/{LTX25_POSTPROCESS_MODELS[option].removeprefix('ltx25_')}_{output_stamp}"
            if restoration
            else f"ltx25/upscale_{output_stamp}"
        ),
        format="auto",
        codec="auto",
    )
    return graph.nodes


def required_ltx25_tiled_upscale_nodes() -> set[str]:
    return {
        "LoadVideo", "GetVideoComponents", "H3LTXPadVideoFrames",
        "UNETLoader", "LTXICLoRALoaderModelOnly", "CLIPLoader", "VAELoader",
        "CLIPTextEncode", "LTXVConditioning", "EmptyLTXVLatentVideo",
        "LTXAddVideoICLoRAGuide", "KSamplerSelect", "ManualSigmas",
        "LTXVTiledFusionSampler", "VAEDecodeTiled", "ImageFromBatch",
        "CreateVideo", "SaveVideo",
    }


def build_ltx25_tiled_upscale_graph(
    *, source_video: str, seed: int, width: int, height: int,
    model_choice: str = DEFAULT_LTX25_MODEL, prompt: str = "",
    fps: float = 24.0, output_stamp: str = "0",
) -> dict[str, Any]:
    """Refine one shared canvas with spatial tiles and fresh temporal guides."""
    width, height = snap32(width), snap32(height)
    # Match the reference workflow's HD long edge, retaining the canvas aspect.
    scale = 1280 / max(width, height)
    tile_width = max(256, snap32(width * scale))
    tile_height = max(256, snap32(height * scale))
    names = ltx25_model_names(model_choice)
    graph = Graph()
    loaded = graph.add("LoadVideo", file=source_video)
    components = graph.add("GetVideoComponents", video=Graph.out(loaded))
    padded = graph.add("H3LTXPadVideoFrames", images=Graph.out(components, 0))
    base = graph.add("UNETLoader", unet_name=names["distilled"], weight_dtype="default")
    model = graph.add(
        "LTXICLoRALoaderModelOnly", model=Graph.out(base),
        lora_name=MODEL_SPECS["ltx25_refine_details"].local_name, strength_model=1.0,
    )
    clip = graph.add(
        "CLIPLoader", clip_name=names["text_encoder"], type="ltxv", device="default",
    )
    vae = graph.add("VAELoader", vae_name=names["video_vae"])
    positive = graph.add(
        "CLIPTextEncode", clip=Graph.out(clip),
        text=prompt.strip() or "Natural fine texture, crisp edges, consistent lighting and color.",
    )
    negative = graph.add("CLIPTextEncode", clip=Graph.out(clip), text="")
    conditioning = graph.add(
        "LTXVConditioning", positive=Graph.out(positive), negative=Graph.out(negative),
        frame_rate=float(fps),
    )
    latent = graph.add(
        "EmptyLTXVLatentVideo", width=width, height=height,
        length=Graph.out(padded, 1), batch_size=1,
    )
    guide = graph.add(
        "LTXAddVideoICLoRAGuide", positive=Graph.out(conditioning, 0),
        negative=Graph.out(conditioning, 1), vae=Graph.out(vae),
        latent=Graph.out(latent), image=Graph.out(padded, 0), frame_idx=0,
        strength=1.0, latent_downscale_factor=1, crop="disabled",
        use_tiled_encode=False, tile_size=512, tile_overlap=64,
        use_streaming=True, tile_frames=97,
    )
    sampler = graph.add("KSamplerSelect", sampler_name="euler")
    sigmas = graph.add("ManualSigmas", sigmas=LTX25_SIGMAS)
    sampled = graph.add(
        "LTXVTiledFusionSampler", model=Graph.out(model),
        positive=Graph.out(guide, 0), negative=Graph.out(guide, 1),
        latents=Graph.out(guide, 2), sigmas=Graph.out(sigmas), sampler=Graph.out(sampler),
        seed=int(seed), cfg=1.0, tile_width=tile_width, tile_height=tile_height,
        overlap_frac=0.5, blend_var=0.05, grid_cycle=1, tile_frames=97,
        vae=Graph.out(vae), canvas_device="auto",
    )
    decoded = graph.add(
        "VAEDecodeTiled", samples=Graph.out(sampled), vae=Graph.out(vae),
        tile_size=512, overlap=64, temporal_size=128, temporal_overlap=32,
    )
    trimmed = graph.add(
        "ImageFromBatch", image=Graph.out(decoded), batch_index=0,
        length=Graph.out(padded, 2),
    )
    video = graph.add(
        "CreateVideo", images=Graph.out(trimmed), audio=Graph.out(components, 1),
        fps=float(fps), bit_depth=8,
    )
    graph.add(
        "SaveVideo", video=Graph.out(video), filename_prefix=f"ltx25/tiled_upscale_{output_stamp}",
        format="auto", codec="auto",
    )
    return graph.nodes


def required_upscale_nodes(option: str, models: ModelConfig | None = None, refinement=None) -> set[str]:
    if option in RELAYVSR_OPTIONS:
        return required_relayvsr_nodes()
    if option in RECAVSR_OPTIONS:
        return required_recavsr_nodes()
    if option in KANDINSKY_VSR_OPTIONS:
        return required_kandinsky_vsr_nodes()
    if option in H3_REGENERATE_MODELS or option == H3_REFINEMENT:
        return required_h3_regenerate_nodes(models, (refinement or {}) if option == H3_REFINEMENT else None)
    if option == LTX25_TILED_UPSCALE:
        return required_ltx25_tiled_upscale_nodes()
    if option == SEEDVR2_UPSCALE:
        return required_seedvr2_upscale_nodes()
    if option == LTX25_SDR_TO_HDR:
        return required_ltx25_hdr_nodes()
    if option in LTX25_POSTPROCESS_MODELS:
        return required_ltx25_upscale_nodes()
    raise H3Error(f"Unknown AI post-processing method: {option}")


def required_ltx25_hdr_nodes() -> set[str]:
    return {
        "LoadVideo", "GetVideoComponents", "ImageColorSpace",
        "ImageScale", "GetImageSize", "UNETLoader", "LTXICLoRALoaderModelOnly",
        "VAELoader", "VAEComputeDtype", "H3LTXHDRConditioning",
        "LTXVConditioning", "EmptyLTXVLatentVideo", "LTXAddVideoICLoRAGuide",
        "RandomNoise", "CFGGuider", "KSamplerSelect", "ManualSigmas",
        "SamplerCustomAdvanced", "LTXVCropGuides", "VAEDecodeTiled",
        "CreateVideo", "SaveVideo",
    }


def build_ltx25_hdr_graph(
    *, source_video: str, seed: int, model_choice: str,
    width: int, height: int, fps: float,
    output_stamp: str, output_nonce: str,
) -> dict[str, Any]:
    """Plain video-only HDR IC-LoRA: ACEScct ingest and 10-bit HLG delivery.

    Follows LTXVideo's own SDR-to-HDR example, which replaced its HDR nodes with
    core color conversion: sRGB -> HDR ACEScct in, ACEScct -> linear ACEScg ->
    HDR (Rec.2020 HLG) out, then a 10-bit BT.2020/HLG Create/Save Video.
    """
    names = ltx25_model_names(model_choice)
    graph = Graph()
    loaded = graph.add("LoadVideo", file=source_video)
    components = graph.add("GetVideoComponents", video=Graph.out(loaded))
    working = graph.add(
        "ImageColorSpace", image=Graph.out(components, 0),
        source="sRGB", destination="HDR ACEScct",
    )
    # Apply the source EOTF before spatial filtering, as upstream requires.
    guide = graph.add(
        "ImageScale", image=Graph.out(working), upscale_method="lanczos",
        width=snap32(width), height=snap32(height), crop="disabled",
    )
    size = graph.add("GetImageSize", image=Graph.out(guide))
    base = graph.add("UNETLoader", unet_name=names["distilled"], weight_dtype="default")
    model = graph.add(
        "LTXICLoRALoaderModelOnly", model=Graph.out(base),
        lora_name=MODEL_SPECS["ltx25_sdr_to_hdr"].local_name, strength_model=1.0,
    )
    vae = graph.add("VAELoader", vae_name=MODEL_SPECS["ltx25_video_vae_full"].local_name)
    vae = graph.add("VAEComputeDtype", vae=Graph.out(vae), dtype="fp32")
    context = graph.add(
        "H3LTXHDRConditioning",
        file_name=MODEL_SPECS["ltx25_sdr_to_hdr_conditioning"].local_name,
    )
    conditioning = graph.add(
        "LTXVConditioning", positive=Graph.out(context), negative=Graph.out(context),
        frame_rate=min(float(fps), 30.0),
    )
    latent = graph.add(
        "EmptyLTXVLatentVideo", width=snap32(width), height=snap32(height),
        length=Graph.out(size, 2), batch_size=1,
    )
    guided = graph.add(
        "LTXAddVideoICLoRAGuide", positive=Graph.out(conditioning, 0),
        negative=Graph.out(conditioning, 1), vae=Graph.out(vae), latent=Graph.out(latent),
        image=Graph.out(guide), frame_idx=0, strength=1.0,
        latent_downscale_factor=1, crop="disabled", use_tiled_encode=True,
        tile_size=512, tile_overlap=64,
    )
    noise = graph.add("RandomNoise", noise_seed=int(seed))
    guider = graph.add(
        "CFGGuider", model=Graph.out(model), positive=Graph.out(guided, 0),
        negative=Graph.out(guided, 1), cfg=1.0,
    )
    sampler = graph.add("KSamplerSelect", sampler_name="euler")
    sigmas = graph.add("ManualSigmas", sigmas=LTX25_SIGMAS)
    sampled = graph.add(
        "SamplerCustomAdvanced", noise=Graph.out(noise), guider=Graph.out(guider),
        sampler=Graph.out(sampler), sigmas=Graph.out(sigmas), latent_image=Graph.out(guided, 2),
    )
    cropped = graph.add(
        "LTXVCropGuides", positive=Graph.out(guided, 0), negative=Graph.out(guided, 1),
        latent=Graph.out(sampled),
    )
    images = graph.add(
        "VAEDecodeTiled", samples=Graph.out(cropped, 2), vae=Graph.out(vae),
        tile_size=512, overlap=64, temporal_size=128, temporal_overlap=32,
    )
    if (snap32(width), snap32(height)) != (width, height):
        images = graph.add(
            "ImageScale", image=Graph.out(images), upscale_method="lanczos",
            width=width, height=height, crop="disabled",
        )
    linear = graph.add(
        "ImageColorSpace", image=Graph.out(images),
        source="HDR ACEScct", destination="linear ACEScg",
    )
    hlg = graph.add(
        "ImageColorSpace", image=Graph.out(linear),
        source="linear ACEScg", destination="HDR",
    )
    video = graph.add(
        "CreateVideo", images=Graph.out(hlg), fps=float(fps),
        audio=Graph.out(components, 1), bit_depth=10, color_space="HDR",
    )
    graph.add(
        "SaveVideo", video=Graph.out(video),
        filename_prefix=f"ltx25/sdr_to_hdr_{output_stamp}_{output_nonce}",
        format="auto", codec="h264",
    )
    return graph.nodes


def build_upscale_graph(
    *,
    option: str,
    source_video: str,
    seed: int,
    models: ModelConfig,
    seedvr2_model: str = DEFAULT_SEEDVR2_MODEL,
    ltx25_model: str = DEFAULT_LTX25_MODEL,
    prompt: str = "",
    width: int | None = None,
    height: int | None = None,
    target_width: int | None = None,
    target_height: int | None = None,
    fps: float = 24.0,
    output_stamp: str = "0",
    output_nonce: str = "",
    refinement=None,
) -> tuple[dict[str, Any], int]:
    """Build one selected AI post-processing workflow and return its sampler steps."""
    if option in RELAYVSR_OPTIONS:
        return build_relayvsr_graph(
            option=option, source=source_video, seed=seed, fps=fps,
            output_token=f"{output_stamp}_{output_nonce}",
        ), 1
    if option in RECAVSR_OPTIONS:
        return build_recavsr_graph(
            option=option, source=source_video, seed=seed,
            output_token=f"{output_stamp}_{output_nonce}",
        ), 1
    if option in KANDINSKY_VSR_OPTIONS:
        return build_kandinsky_vsr_graph(
            option=option, source=source_video, seed=seed, fps=fps,
            output_token=f"{output_stamp}_{output_nonce}",
        ), 2
    if option in H3_REGENERATE_MODELS or option == H3_REFINEMENT:
        if width is None or height is None:
            raise H3Error("H3 Regenerate requires the source video dimensions.")
        return build_h3_regenerate_graph(
            option=option, source_video=source_video, seed=seed, models=models,
            target_width=target_width or width * 2, target_height=target_height or height * 2,
            prompt=prompt, fps=fps, output_stamp=output_stamp, output_nonce=output_nonce,
            refinement=refinement,
        ), (resolve_refinement(refinement, models)["steps"] if option == H3_REFINEMENT else 3)
    if option == SEEDVR2_UPSCALE:
        return (
            build_seedvr2_upscale_graph(
                source_video=source_video,
                output_stamp=output_stamp,
                output_nonce=output_nonce,
                seed=seed,
                models=models,
                model_choice=seedvr2_model,
                target_width=target_width,
                source_width=width,
                fps=fps,
            ),
            1,
        )
    if option in LTX25_POSTPROCESS_MODELS:
        if width is None or height is None:
            raise H3Error(
                "LTX-2.5 post-processing requires the source video dimensions."
            )
        return (
            build_ltx25_upscale_graph(
                option=option,
                source_video=source_video,
                output_stamp=output_stamp,
                output_nonce=output_nonce,
                seed=seed,
                model_choice=ltx25_model,
                prompt=prompt,
                width=width,
                height=height,
                target_width=target_width,
                target_height=target_height,
                fps=fps,
            ),
            8,
        )
    raise H3Error(f"Unknown AI post-processing method: {option}")
