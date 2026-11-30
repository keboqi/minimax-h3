"""Build the input upscale section in its existing parent container."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import gradio as gr
from h3_app.catalog import DEFAULT_INPUT_IMAGE_UPSCALE_MODEL, INPUT_IMAGE_UPSCALE_MODELS

if TYPE_CHECKING:
    from ..services import H3ViewServices


@dataclass(frozen=True)
class InputUpscaleSection:
    input_upscale_downloads: gr.components.Component
    input_upscale_force_offload: gr.components.Component
    input_upscale_frame_height: gr.components.Component
    input_upscale_frame_preset: gr.components.Component
    input_upscale_frame_width: gr.components.Component
    input_upscale_model: gr.components.Component
    input_upscale_run: gr.components.Component
    input_upscale_seed: gr.components.Component
    input_upscale_slots: gr.components.Component
    input_upscale_status: gr.components.Component


def build_input_upscale_section(services: H3ViewServices) -> InputUpscaleSection:
    input_upscale_slots = gr.CheckboxGroup(
        choices=list(services.INPUT_IMAGE_UPSCALE_SLOTS),
        value=[],
        label="Images to upscale",
    )
    input_upscale_model = gr.Dropdown(
        choices=list(INPUT_IMAGE_UPSCALE_MODELS),
        value=DEFAULT_INPUT_IMAGE_UPSCALE_MODEL,
        label="Input upscaler",
        info="Kandinsky uses a fixed scale. SeedVR2 models fit images into a target frame while preserving aspect ratio.",
    )
    input_upscale_frame_preset = gr.Dropdown(
        choices=list(services.INPUT_IMAGE_FRAME_PRESETS),
        value=services.DEFAULT_INPUT_IMAGE_FRAME_PRESET,
        label="Target frame preset",
        visible=False,
    )
    with gr.Row():
        input_upscale_frame_width = gr.Number(
            value=1920,
            precision=0,
            label="Frame width",
            visible=False,
        )
        input_upscale_frame_height = gr.Number(
            value=1920,
            precision=0,
            label="Frame height",
            visible=False,
        )
    with gr.Row():
        input_upscale_seed = gr.Number(
            value=-1,
            precision=0,
            label="Seed (-1 random)",
            visible=False,
        )
    input_upscale_force_offload = gr.Checkbox(
        value=False,
        label="Unload resident models before input upscaling",
        info="Useful when H3 or another large model is already resident in VRAM.",
    )
    input_upscale_run = gr.Button(
        "Upscale selected inputs", variant="secondary"
    )
    input_upscale_downloads = gr.File(
        label="Selected input image files",
        file_count="multiple",
        interactive=False,
    )
    input_upscale_status = gr.Markdown()

    return InputUpscaleSection(
        input_upscale_downloads=input_upscale_downloads,
        input_upscale_force_offload=input_upscale_force_offload,
        input_upscale_frame_height=input_upscale_frame_height,
        input_upscale_frame_preset=input_upscale_frame_preset,
        input_upscale_frame_width=input_upscale_frame_width,
        input_upscale_model=input_upscale_model,
        input_upscale_run=input_upscale_run,
        input_upscale_seed=input_upscale_seed,
        input_upscale_slots=input_upscale_slots,
        input_upscale_status=input_upscale_status,
    )
