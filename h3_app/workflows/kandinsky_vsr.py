"""Kandinsky 6.0 Video Super-Resolution (VSR 2.0 distilled 2-step) ComfyUI workflow."""

from typing import Any

from h3_app.catalog import (
    KANDINSKY_VSR_MAX_OUTPUT_SIDE,
    KANDINSKY_VSR_OPTIONS,
    KANDINSKY_VSR_SCALES,
)
from h3_app.errors import H3Error
from h3_app.graph import Graph
from h3_models import KANDINSKY_VSR_MODEL_KEYS, MODEL_SPECS


def kandinsky_vsr_model_keys(option: str) -> tuple[str, ...]:
    if option not in KANDINSKY_VSR_OPTIONS:
        raise H3Error(f"Unknown Kandinsky VSR method: {option}")
    return KANDINSKY_VSR_MODEL_KEYS


def check_kandinsky_vsr_size(option: str, width: int, height: int) -> None:
    """Refuse an output over the maximum side limit before downloading models or using the GPU."""
    if option not in KANDINSKY_VSR_SCALES:
        raise H3Error(f"Unknown Kandinsky VSR method: {option}")
    scale = KANDINSKY_VSR_SCALES[option]
    out_w = round(width * scale)
    out_h = round(height * scale)
    if max(out_w, out_h) > KANDINSKY_VSR_MAX_OUTPUT_SIDE:
        raise H3Error(
            f"{option} would produce {out_w}×{out_h}, over the "
            f"{KANDINSKY_VSR_MAX_OUTPUT_SIDE}-pixel limit. Use a lower scale or a smaller source."
        )


def required_kandinsky_vsr_nodes() -> set[str]:
    return {
        "LoadVideo",
        "GetVideoComponents",
        "UNETLoader",
        "Kandinsky6SRVAELoader",
        "Kandinsky6LatentUpscalerLoader",
        "Kandinsky6VSRUpscale",
        "CreateVideo",
        "SaveVideo",
    }


def build_kandinsky_vsr_graph(
    *, option: str, source: str, seed: int, fps: float = 24.0, output_token: str = "0",
) -> dict[str, Any]:
    """Build the Kandinsky 6.0 VSR 2.0 distilled 2-step tiled video upscaling graph."""
    if option not in KANDINSKY_VSR_OPTIONS:
        raise H3Error(f"Unknown Kandinsky VSR method: {option}")
    scale = KANDINSKY_VSR_OPTIONS[option]
    lu_scale = "4x" if scale == "4x" else "2x"
    graph = Graph()
    loaded = graph.add("LoadVideo", file=source)
    components = graph.add("GetVideoComponents", video=Graph.out(loaded))
    sr_model = graph.add(
        "UNETLoader",
        unet_name=MODEL_SPECS["kandinsky_vsr_dit"].local_name,
        weight_dtype="default",
    )
    sr_vae = graph.add(
        "Kandinsky6SRVAELoader",
        kvae_checkpoint=MODEL_SPECS["kandinsky_vsr_vae"].local_name,
    )
    latent_upscaler = graph.add(
        "Kandinsky6LatentUpscalerLoader",
        latent_upscaler_checkpoint=MODEL_SPECS["kandinsky_vsr_latent_upscaler"].local_name,
        target_scale=lu_scale,
    )
    upscaled = graph.add(
        "Kandinsky6VSRUpscale",
        sr_model=Graph.out(sr_model),
        sr_vae=Graph.out(sr_vae),
        images=Graph.out(components, 0),
        seed=int(seed),
        steps=2,
        tiles_batch_size=1,
        scale=scale,
        overlap=0.2,
        frame_rate=float(fps),
        target_resolution="none",
        latent_upscaler=Graph.out(latent_upscaler),
        audio=Graph.out(components, 1),
        use_nabla=False,
    )
    video = graph.add(
        "CreateVideo",
        images=Graph.out(upscaled, 0),
        audio=Graph.out(upscaled, 2),
        fps=Graph.out(upscaled, 1),
        bit_depth=8,
    )
    graph.add(
        "SaveVideo",
        video=Graph.out(video),
        filename_prefix=f"kandinsky_vsr/upscale_{output_token}",
        format="auto",
        codec="auto",
    )
    return graph.nodes
