"""Build the output section in its existing parent container."""

from __future__ import annotations
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping
from h3_app.settings import H3_MAX_DURATION_SECONDS, H3_MIN_DURATION_SECONDS

import gradio as gr

from h3_app.catalog import DEFAULT_SILENT_ACTING_STRENGTH, H3_EDIT_SIZE_CAP, H3_EDIT_SIZE_MATCH

if TYPE_CHECKING:
    from ..services import H3ViewServices


@dataclass(frozen=True)
class OutputSection:
    auto_megapixels: gr.components.Component
    batch_count: gr.components.Component
    draft_resolution: gr.components.Component
    duration: gr.components.Component
    fast_resolution: gr.components.Component
    height: gr.components.Component
    image_edit_size: gr.components.Component
    image_frames: gr.components.Component
    large_resolution: gr.components.Component
    resolution_info: gr.components.Component
    seed: gr.components.Component
    silent_acting: gr.components.Component
    silent_acting_strength: gr.components.Component
    width: gr.components.Component
    aspect_ratio: gr.components.Component | None = None
    size_tier: gr.components.Component | None = None
    canvas_controls: tuple = ()
    canvas_preview: gr.Image | None = None
    canvas_status: gr.Markdown | None = None


def build_output_section(
    defaults: Mapping[str, Any],
    services: H3ViewServices,
    output_settings_section: gr.blocks.BlockContext,
    *,
    details_parent=None,
    details_link: Callable[[], Any] | None = None,
) -> OutputSection:
    return build_workspace_output(
        defaults, services, output_settings_section,
        details_parent=details_parent, details_link=details_link,
    )


def build_workspace_output(defaults, services, root, *, details_parent=None, details_link=None):
    """Seconds, variations and size in ``root``; exact size, seed and canvas in ``details_parent``."""
    with root:
        gr.Markdown("### Output essentials")
        with gr.Row():
            duration = gr.Slider(
                H3_MIN_DURATION_SECONDS, H3_MAX_DURATION_SECONDS,
                value=defaults["duration"], step=0.5, label="Seconds",
            )
            batch_count = gr.Slider(
                services.MIN_VIDEO_BATCH_COUNT,
                services.MAX_VIDEO_BATCH_COUNT,
                value=services.DEFAULT_VIDEO_BATCH_COUNT,
                step=1,
                label="Variations",
                info="Multiple videos use independent random seeds.",
            )
        with gr.Row():
            aspect_ratio = gr.Dropdown(
                ["16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "Custom"],
                value="16:9",
                label="Aspect ratio",
            )
            size_tier = gr.Dropdown(
                [
                    ("768p", "draft"),
                    ("1080p", "fast"),
                    ("2K", "large"),
                    ("Exact dimensions", "custom"),
                ],
                value="custom",
                label="Size",
            )
        resolution_info = gr.Markdown(
            services.resolution_summary(defaults["width"], defaults["height"])
        )
        with gr.Row():
            silent_acting = gr.Checkbox(
                value=defaults.get("silent_acting", False),
                label="Silent Acting",
                info="SOLRICKS v1 motion LoRA (~569 MB). Suppresses unwanted speech-like lip/jaw motion across T2VA, I2VA/FL2VA, and Ref2VA.",
            )
            silent_acting_strength = gr.Slider(
                0.0,
                2.0,
                step=0.05,
                value=defaults.get("silent_acting_strength", DEFAULT_SILENT_ACTING_STRENGTH),
                visible=bool(defaults.get("silent_acting", False)),
                label="Silent Acting strength",
                info=f"Recommended starting strength: {DEFAULT_SILENT_ACTING_STRENGTH:g}.",
            )
        if details_link is not None:
            with gr.Row(elem_classes=["h3-settings-links"]):
                details_link()
        draft_resolution = gr.Dropdown(
            list(services.DRAFT_RESOLUTIONS), value=None, label="768p", visible=False
        )
        fast_resolution = gr.Dropdown(
            list(services.FAST_RESOLUTIONS), value=None, label="1080p", visible=False
        )
        large_resolution = gr.Dropdown(
            list(services.LARGE_RESOLUTIONS), value=None, label="2k", visible=False
        )
    with details_parent if details_parent is not None else root:
        with gr.Row():
            width = gr.Number(value=defaults["width"], precision=0, label="Width")
            height = gr.Number(
                value=defaults["height"], precision=0, label="Height"
            )
        auto_megapixels = gr.Dropdown(
            list(services.AUTO_RESOLUTION_MEGAPIXEL_PRESETS),
            value=services.DEFAULT_AUTO_RESOLUTION_MEGAPIXELS,
            label="Start-frame auto cap",
            info="Caps automatic video size. Image edits can scale to this size instead of matching their first frame.",
        )
        image_edit_size = gr.Radio(
            [H3_EDIT_SIZE_MATCH, H3_EDIT_SIZE_CAP],
            value=H3_EDIT_SIZE_MATCH,
            label="Image edit size",
            info="For Image from a first frame. Match keeps its size on the model's grid, up to 8 MP.",
        )
        seed = gr.Number(
            value=defaults["seed"],
            precision=0,
            label="Seed",
            info="-1 chooses a random seed. Multiple videos always use independent seeds.",
        )
        image_frames = gr.Slider(
            services.MIN_IMAGE_FRAMES,
            services.MAX_IMAGE_FRAMES,
            value=defaults["image_frames"],
            step=1,
            label="Image frames",
            visible=False,
        )
        from h3_app.image_canvas import MODES

        gr.Markdown(
            "**Conditioned image canvas** · Applies only to Image → First / last frame. "
            "Originals are preserved. Fit adds black padding; fill crops the center. "
            "Both frames use the same canvas."
        )
        canvas_mode = gr.Dropdown(
            MODES, value="Input-derived", label="Conditioned image canvas"
        )
        with gr.Row():
            canvas_width = gr.Number(
                value=1024, precision=0, label="Image canvas width"
            )
            canvas_height = gr.Number(
                value=1024, precision=0, label="Image canvas height"
            )
        canvas_preview = gr.Image(
            label="Working image canvas preview",
            interactive=False,
            visible=False,
            height=240,
        )
        canvas_status = gr.Markdown()
    return OutputSection(
        auto_megapixels,
        batch_count,
        draft_resolution,
        duration,
        fast_resolution,
        height,
        image_edit_size,
        image_frames,
        large_resolution,
        resolution_info,
        seed,
        silent_acting,
        silent_acting_strength,
        width,
        aspect_ratio,
        size_tier,
        (canvas_mode, canvas_width, canvas_height),
        canvas_preview,
        canvas_status,
    )
