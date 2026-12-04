"""Native ComfyUI ReCaVSR streaming video super-resolution workflow."""

from typing import Any

from h3_app.catalog import RECAVSR_BF16_OPTIONS, RECAVSR_MAX_OUTPUT_SIDE, RECAVSR_OPTIONS
from h3_app.errors import H3Error
from h3_app.graph import Graph
from h3_models import MODEL_SPECS, RECAVSR_BF16_MODEL_KEYS, RECAVSR_MODEL_KEYS


def recavsr_model_keys(option: str) -> tuple[str, ...]:
    if option not in RECAVSR_OPTIONS:
        raise H3Error(f"Unknown ReCaVSR method: {option}")
    return RECAVSR_BF16_MODEL_KEYS if option in RECAVSR_BF16_OPTIONS else RECAVSR_MODEL_KEYS


def check_recavsr_size(option: str, width: int, height: int) -> None:
    """Refuse an output over the maximum side limit before downloading models or using the GPU."""
    if option not in RECAVSR_OPTIONS:
        raise H3Error(f"Unknown ReCaVSR method: {option}")
    scale = RECAVSR_OPTIONS[option]
    if max(width, height) * scale > RECAVSR_MAX_OUTPUT_SIDE:
        raise H3Error(
            f"{option} would produce {width * scale}×{height * scale}, over the "
            f"{RECAVSR_MAX_OUTPUT_SIDE}-pixel limit. Use a lower scale or a smaller source."
        )


def required_recavsr_nodes() -> set[str]:
    return {"LoadVideo", "ReCaVSRLoader", "ReCaVSRUpscale", "SaveVideo"}


def build_recavsr_graph(
    *, option: str, source: str, seed: int, output_token: str = "0",
) -> dict[str, Any]:
    """Stream-upscale a video with ReCaVSR (INT8 ConvRot or BF16) + FlashDecoder, preserving audio and fps."""
    if option not in RECAVSR_OPTIONS:
        raise H3Error(f"Unknown ReCaVSR method: {option}")
    scale = float(RECAVSR_OPTIONS[option])
    dit_key = "recavsr_dit_bf16" if option in RECAVSR_BF16_OPTIONS else "recavsr_dit"
    graph = Graph()
    loaded = graph.add("LoadVideo", file=source)
    model = graph.add(
        "ReCaVSRLoader",
        transformer=MODEL_SPECS[dit_key].local_name,
    )
    upscaled = graph.add(
        "ReCaVSRUpscale",
        model=Graph.out(model),
        video=Graph.out(loaded),
        scale=scale,
        color_fix="none",
        seed=int(seed),
        decoder="flashdecoder",
        kernels="fast",
        kv_offload=False,
        encoder="auto",
    )
    graph.add(
        "SaveVideo",
        video=Graph.out(upscaled),
        filename_prefix=f"recavsr/upscale_{output_token}",
        format="auto",
        codec="auto",
    )
    return graph.nodes
