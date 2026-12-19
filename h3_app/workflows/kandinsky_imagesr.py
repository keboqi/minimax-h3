"""Native ComfyUI Kandinsky ImageSR 2.0 super-resolution workflow."""

from collections.abc import Sequence
from typing import Any

from h3_app.catalog import (
    INPUT_IMAGE_KANDINSKY_SCALES,
    KANDINSKY_IMAGESR_DEFAULT_CREATIVITY,
    KANDINSKY_IMAGESR_FLASH_2X,
    KANDINSKY_IMAGESR_FLASH_4X,
    KANDINSKY_IMAGESR_MAX_OUTPUT_SIDE,
    KANDINSKY_IMAGESR_OPTIONS,
)
from h3_app.errors import H3Error
from h3_app.graph import Graph
from h3_models import (
    DEFAULT_KANDINSKY_IMAGESR_MODEL,
    KANDINSKY_IMAGESR_FLASH_DIT_KEYS,
    KANDINSKY_IMAGESR_MODEL_CHOICES,
    MODEL_SPECS,
)

TILE_SIZE = 1024
TILE_OVERLAP = 256
FLASH_VAE_TILE_SIZE = 1024
FLASH_VAE_TILE_OVERLAP = 128

_FLASH_OPTIONS = frozenset({KANDINSKY_IMAGESR_FLASH_2X, KANDINSKY_IMAGESR_FLASH_4X})
_ALL_SCALES = {**KANDINSKY_IMAGESR_OPTIONS, **INPUT_IMAGE_KANDINSKY_SCALES}


def _resolve_dit_key(option: str | None = None, model_choice: str | None = None) -> str:
    if model_choice:
        if model_choice in KANDINSKY_IMAGESR_MODEL_CHOICES:
            return KANDINSKY_IMAGESR_MODEL_CHOICES[model_choice]
        if model_choice in KANDINSKY_IMAGESR_MODEL_CHOICES.values():
            return model_choice
        if model_choice not in _FLASH_OPTIONS and model_choice not in _ALL_SCALES:
            raise H3Error(f"Unknown Kandinsky ImageSR model: {model_choice}")
    if (option in _FLASH_OPTIONS) or (model_choice in _FLASH_OPTIONS):
        return "kandinsky_imagesr_flash_int8"
    return KANDINSKY_IMAGESR_MODEL_CHOICES[DEFAULT_KANDINSKY_IMAGESR_MODEL]


def kandinsky_imagesr_model_keys(option: str, model_choice: str | None = None) -> tuple[str, ...]:
    if option not in _ALL_SCALES:
        raise H3Error(f"Unknown Kandinsky ImageSR method: {option}")
    return (_resolve_dit_key(option, model_choice), "kandinsky_imagesr_vae")


def check_kandinsky_imagesr_size(option: str, width: int, height: int) -> None:
    """Refuse an output over the maximum side limit before downloading models or using the GPU."""
    if option not in _ALL_SCALES:
        raise H3Error(f"Unknown Kandinsky ImageSR method: {option}")
    scale = _ALL_SCALES[option]
    if max(width, height) * scale > KANDINSKY_IMAGESR_MAX_OUTPUT_SIDE:
        raise H3Error(
            f"{option} would produce {width * scale}×{height * scale}, over the "
            f"{KANDINSKY_IMAGESR_MAX_OUTPUT_SIDE}-pixel limit. Use a lower scale or a smaller source."
        )


def required_kandinsky_imagesr_nodes(model_choice: str | None = None) -> set[str]:
    dit_key = _resolve_dit_key(option=None, model_choice=model_choice)
    common = {
        "UNETLoader",
        "VAELoader",
        "LoadImage",
        "ImageScaleBy",
        "ConditioningEmpty",
        "BasicGuider",
        "KandinskyImageSRScheduler",
        "KSamplerSelect",
        "DisableNoise",
        "SamplerCustomAdvanced",
        "ColorTransfer",
        "SaveImage",
    }
    if dit_key in KANDINSKY_IMAGESR_FLASH_DIT_KEYS:
        return common | {"VAEEncodeTiled", "VAEDecodeTiled"}
    return common | {
        "GetImageSize",
        "SplitImageToTileList",
        "VAEEncode",
        "VAEDecode",
        "ImageMergeTileList",
    }


def build_kandinsky_imagesr_graph(
    *,
    option: str,
    source_images: Sequence[tuple[str, str]],
    creativity: float = KANDINSKY_IMAGESR_DEFAULT_CREATIVITY,
    model_choice: str | None = None,
    output_token: str = "0",
) -> dict[str, Any]:
    """Build one native ComfyUI Kandinsky ImageSR 2.0 graph (4B tiled or Flash 2B neighborhood)."""
    if option not in _ALL_SCALES:
        raise H3Error(f"Unknown Kandinsky ImageSR method: {option}")
    if not source_images:
        raise H3Error("Select at least one image to upscale.")
    creativity_value = float(creativity)
    if not 0.0 <= creativity_value <= 8.0:
        raise H3Error("Kandinsky ImageSR creativity must be between 0 and 8.")
    scale = float(_ALL_SCALES[option])
    dit_key = _resolve_dit_key(option, model_choice)
    is_flash = dit_key in KANDINSKY_IMAGESR_FLASH_DIT_KEYS

    graph = Graph()
    model = graph.add(
        "UNETLoader",
        unet_name=MODEL_SPECS[dit_key].local_name,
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
        if is_flash:
            # Flash 2B uses 31x31 sliding neighborhood attention, so run the DiT full-frame
            # with tiled FLUX VAE encode/decode to bound VRAM on large outputs.
            latent = graph.add(
                "VAEEncodeTiled",
                pixels=Graph.out(scaled),
                vae=Graph.out(vae),
                tile_size=FLASH_VAE_TILE_SIZE,
                overlap=FLASH_VAE_TILE_OVERLAP,
                temporal_size=64,
                temporal_overlap=8,
            )
            sampled = graph.add(
                "SamplerCustomAdvanced",
                noise=Graph.out(noise),
                guider=Graph.out(guider),
                sampler=Graph.out(sampler),
                sigmas=Graph.out(sigmas),
                latent_image=Graph.out(latent),
            )
            merged = graph.add(
                "VAEDecodeTiled",
                samples=Graph.out(sampled),
                vae=Graph.out(vae),
                tile_size=FLASH_VAE_TILE_SIZE,
                overlap=FLASH_VAE_TILE_OVERLAP,
                temporal_size=64,
                temporal_overlap=8,
            )
        else:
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
