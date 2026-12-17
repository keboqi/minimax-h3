"""Native ComfyUI Kandinsky ImageSR 2.0 super-resolution workflow."""

from collections.abc import Sequence
from typing import Any

from h3_app.catalog import (
    KANDINSKY_IMAGESR_DEFAULT_CREATIVITY,
    KANDINSKY_IMAGESR_MAX_OUTPUT_SIDE,
    KANDINSKY_IMAGESR_OPTIONS,
)
from h3_app.errors import H3Error
from h3_app.graph import Graph
from h3_models import KANDINSKY_IMAGESR_MODEL_KEYS, MODEL_SPECS

TILE_SIZE = 1024
TILE_OVERLAP = 256


def kandinsky_imagesr_model_keys(option: str) -> tuple[str, ...]:
    if option not in KANDINSKY_IMAGESR_OPTIONS:
        raise H3Error(f"Unknown Kandinsky ImageSR method: {option}")
    return KANDINSKY_IMAGESR_MODEL_KEYS


def check_kandinsky_imagesr_size(option: str, width: int, height: int) -> None:
    """Refuse an output over the maximum side limit before downloading models or using the GPU."""
    if option not in KANDINSKY_IMAGESR_OPTIONS:
        raise H3Error(f"Unknown Kandinsky ImageSR method: {option}")
    scale = KANDINSKY_IMAGESR_OPTIONS[option]
    if max(width, height) * scale > KANDINSKY_IMAGESR_MAX_OUTPUT_SIDE:
        raise H3Error(
            f"{option} would produce {width * scale}×{height * scale}, over the "
            f"{KANDINSKY_IMAGESR_MAX_OUTPUT_SIDE}-pixel limit. Use a lower scale or a smaller source."
        )


def required_kandinsky_imagesr_nodes() -> set[str]:
    return {
        "UNETLoader",
        "VAELoader",
        "LoadImage",
        "ImageScaleBy",
        "GetImageSize",
        "SplitImageToTileList",
        "VAEEncode",
        "ConditioningEmpty",
        "BasicGuider",
        "KandinskyImageSRScheduler",
        "KSamplerSelect",
        "DisableNoise",
        "SamplerCustomAdvanced",
        "VAEDecode",
        "ImageMergeTileList",
        "ColorTransfer",
        "SaveImage",
    }


def build_kandinsky_imagesr_graph(
    *,
    option: str,
    source_images: Sequence[tuple[str, str]],
    creativity: float = KANDINSKY_IMAGESR_DEFAULT_CREATIVITY,
    output_token: str = "0",
) -> dict[str, Any]:
    """Build one native ComfyUI Kandinsky ImageSR 2.0 graph for one or more stills."""
    if option not in KANDINSKY_IMAGESR_OPTIONS:
        raise H3Error(f"Unknown Kandinsky ImageSR method: {option}")
    if not source_images:
        raise H3Error("Select at least one image to upscale.")
    creativity_value = float(creativity)
    if not 0.0 <= creativity_value <= 8.0:
        raise H3Error("Kandinsky ImageSR creativity must be between 0 and 8.")
    scale = float(KANDINSKY_IMAGESR_OPTIONS[option])

    graph = Graph()
    model = graph.add(
        "UNETLoader",
        unet_name=MODEL_SPECS["kandinsky_imagesr_dit"].local_name,
        weight_dtype="default",
    )
    vae = graph.add(
        "VAELoader",
        vae_name=MODEL_SPECS["kandinsky_imagesr_vae"].local_name,
    )
    empty_cond = graph.add("ConditioningEmpty")
    guider = graph.add(
        "BasicGuider",
        model=Graph.out(model),
        conditioning=Graph.out(empty_cond),
    )
    sigmas = graph.add(
        "KandinskyImageSRScheduler",
        scale=scale,
        creativity=creativity_value,
    )
    sampler = graph.add("KSamplerSelect", sampler_name="euler")
    noise = graph.add("DisableNoise")

    for slot_key, source in source_images:
        loaded = graph.add("LoadImage", image=source)
        scaled = graph.add(
            "ImageScaleBy",
            image=Graph.out(loaded),
            upscale_method="bicubic",
            scale_by=scale,
        )
        size = graph.add("GetImageSize", image=Graph.out(scaled))
        tiles = graph.add(
            "SplitImageToTileList",
            image=Graph.out(scaled),
            tile_width=TILE_SIZE,
            tile_height=TILE_SIZE,
            overlap=TILE_OVERLAP,
        )
        latent = graph.add("VAEEncode", pixels=Graph.out(tiles), vae=Graph.out(vae))
        sampled = graph.add(
            "SamplerCustomAdvanced",
            noise=Graph.out(noise),
            guider=Graph.out(guider),
            sampler=Graph.out(sampler),
            sigmas=Graph.out(sigmas),
            latent_image=Graph.out(latent),
        )
        decoded = graph.add("VAEDecode", samples=Graph.out(sampled), vae=Graph.out(vae))
        merged = graph.add(
            "ImageMergeTileList",
            image_list=Graph.out(decoded),
            final_width=Graph.out(size, 0),
            final_height=Graph.out(size, 1),
            overlap=TILE_OVERLAP,
        )
        colored = graph.add(
            "ColorTransfer",
            image_target=Graph.out(merged),
            image_ref=Graph.out(loaded),
            method="wavelet",
            source_stats="per_frame",
            strength=1.0,
        )
        graph.add(
            "SaveImage",
            images=Graph.out(colored),
            filename_prefix=f"h3/input_upscale/{output_token}_{slot_key}",
        )
    return graph.nodes
