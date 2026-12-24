"""Ideogram 4.6 Dev in Create: view, bindings and handlers."""

from dataclasses import dataclass, replace
from pathlib import Path

import gradio as gr

from h3_app.catalog import QWEN_EDIT_SIZE_MANUAL, QWEN_EDIT_SIZE_MATCH
from h3_app.generation.ideogram46 import generate_ideogram46, validate_ideogram46
from h3_app.generation.requests import Ideogram46Request
from h3_app.workflows.ideogram46 import (
    IDEOGRAM46_1M_RESOLUTION_PRESETS,
    IDEOGRAM46_2M_RESOLUTION_PRESETS,
    IDEOGRAM46_4M_RESOLUTION_PRESETS,
    IDEOGRAM46_EDIT_SIZES,
    IDEOGRAM46_MODELS,
    IDEOGRAM46_TEXT_ENCODERS,
)
from h3_models import DEFAULT_IDEOGRAM46_MODEL, DEFAULT_IDEOGRAM46_TEXT_ENCODER

from ..image_library import build_image_file_input
from .controls import QUIET, bind_generation, bind_resolution_presets, generation_actions, resolution_presets
from .feature import EngineDeps, EngineFeature


@dataclass(frozen=True)
class Ideogram46View:
    prompt: gr.Textbox
    model: gr.Dropdown
    text_encoder: gr.Dropdown
    reference_images: gr.File
    width: gr.Slider
    height: gr.Slider
    edit_size: gr.Radio
    seed: gr.Number
    steps: gr.Slider
    magic_prompt: gr.Checkbox
    snapback: gr.Checkbox
    turbo_2step: gr.Checkbox
    turbo_3step: gr.Checkbox
    output: gr.Gallery
    run: gr.Button
    stop: gr.Button
    status: gr.Textbox
    resolution_small: gr.Dropdown
    resolution_large: gr.Dropdown


class Ideogram46Handlers:
    """Generation; the parameter names are the public API's."""

    def __init__(self, deps: EngineDeps):
        self.deps = deps

    def generate_ideogram46(
        self,
        prompt,
        model_choice,
        text_encoder_choice,
        reference_images,
        width,
        height,
        edit_size,
        seed,
        steps,
        magic_prompt,
        snapback,
        turbo_2step=False,
        turbo_3step=False,
        progress=gr.Progress(track_tqdm=False),
    ):
        paths = reference_images or []
        if isinstance(paths, (str, Path)):
            paths = [paths]
        request = Ideogram46Request(
            prompt,
            model_choice,
            text_encoder_choice,
            tuple(str(path) for path in paths),
            width,
            height,
            edit_size,
            seed,
            steps,
            bool(magic_prompt),
            bool(snapback),
            bool(turbo_2step),
            bool(turbo_3step),
        )
        validate_ideogram46(request)
        request = replace(
            request,
            reference_images=tuple(
                self.deps.stage_file(path, "ideogram46_references", reuse=True)
                for path in request.reference_images
            ),
        )
        yield from generate_ideogram46(
            request,
            self.deps.generation_services(),
            self.deps.runtime_config(),
            progress=progress,
        )


def build_ideogram46_view(root):
    with root:
        gr.Markdown(
            "## Ideogram 4.6 Dev\n9.3B open-weight precision image editing and typography model "
            "(12 steps, no CFG). Weights download from "
            "[ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) "
            "(non-commercial / <$1M revenue license; accept repo terms on Hugging Face and configure `HF_TOKEN`)."
        )
        with gr.Row(equal_height=False, elem_classes=["h3-generator-shell"]):
            with gr.Column(scale=3, min_width=320, elem_classes=["h3-composer"]):
                with gr.Row():
                    model = gr.Dropdown(
                        list(IDEOGRAM46_MODELS),
                        value=DEFAULT_IDEOGRAM46_MODEL,
                        label="Ideogram 4.6 model",
                    )
                    text_encoder = gr.Dropdown(
                        list(IDEOGRAM46_TEXT_ENCODERS),
                        value=DEFAULT_IDEOGRAM46_TEXT_ENCODER,
                        label="Qwen3-VL 8B text encoder",
                    )
                prompt = gr.Textbox(
                    label="Image prompt / edit instruction",
                    lines=8,
                    placeholder="Describe a scene (quote exact text) or describe the edit to apply.",
                )
                refs = build_image_file_input(
                    label="Reference images (optional, up to 10)",
                    file_count="multiple",
                    file_types=["image"],
                    type="filepath",
                )
                magic_prompt = gr.Checkbox(
                    value=True,
                    label="Magic Prompt",
                    info="Expands your prompt into a structured JSON caption locally using Qwen3-VL 8B + Magic Prompt LoRA. "
                         "Disable to send exact copy, hex codes, or raw JSON verbatim.",
                )
                turbo_2step = gr.Checkbox(
                    value=False,
                    label="Turbo 2-step (DMD2 LoRA)",
                    info="Loads the 2-step DMD2 LoRA (134 MB, ComfyUI fused-QKV conversion of linoyts/Ideogram-4.6-dev-DMD2-2steps) "
                         "for fast 2-step generation and editing. Automatically switches Steps between 2 and 12.",
                )
                turbo_3step = gr.Checkbox(
                    value=False,
                    label="Turbo 3-step (eDMD-LADD LoRA)",
                    info="Uses the ComfyUI rank 64 adapter at strength 1.0 with the native three-step schedule.",
                )
                snapback = gr.Checkbox(
                    value=True,
                    label="Snapback",
                    visible=False,
                    info="Restores pixels from Image 1 that the edit did not change so repeated edits don't drift.",
                )
                resolution_small, resolution_large = resolution_presets(
                    (*IDEOGRAM46_1M_RESOLUTION_PRESETS, *IDEOGRAM46_2M_RESOLUTION_PRESETS),
                    IDEOGRAM46_4M_RESOLUTION_PRESETS,
                    "1M / 2M resolution preset",
                    "4M resolution preset",
                    "Recommended 1M and 2M 32px-aligned canvases.",
                    "High-resolution 4M canvases up to 4096×4096.",
                )
                with gr.Row():
                    width = gr.Slider(256, 4096, value=1440, step=32, label="Width")
                    height = gr.Slider(256, 4096, value=1440, step=32, label="Height")
                edit_size = gr.Radio(
                    list(IDEOGRAM46_EDIT_SIZES),
                    value=QWEN_EDIT_SIZE_MATCH,
                    label="Edit output size",
                    visible=False,
                    info="Match the first image floored to the 32 px grid (enables Snapback pixel restore), "
                         "or use the manual width and height above.",
                )
                refs.change(
                    lambda paths: (gr.update(visible=bool(paths)), gr.update(visible=bool(paths))),
                    inputs=refs,
                    outputs=[edit_size, snapback],
                    queue=False,
                    api_name=False,
                )
                with gr.Accordion("Sampling", open=False):
                    steps = gr.Slider(1, 50, value=12, step=1, label="Steps")
                    seed = gr.Number(value=-1, precision=0, label="Seed (-1 random)")
                for option, other, count in ((turbo_2step, turbo_3step, 2), (turbo_3step, turbo_2step, 3)):
                    option.input(
                        lambda enabled, n=count: (gr.update(value=n if enabled else 12, interactive=not enabled), False),
                        inputs=option,
                        outputs=[steps, other],
                        queue=False,
                        api_name=False,
                    )
            with gr.Column(scale=2, min_width=320, elem_classes=["h3-preview-panel"]):
                output = gr.Gallery(label="Generated image", columns=1, interactive=False)
                output.h3_metadata_root = gr.Column()
                run, stop, status = generation_actions("Generate / edit image")
    return Ideogram46View(
        prompt,
        model,
        text_encoder,
        refs,
        width,
        height,
        edit_size,
        seed,
        steps,
        magic_prompt,
        snapback,
        turbo_2step,
        turbo_3step,
        output,
        run,
        stop,
        status,
        resolution_small,
        resolution_large,
    )


def bind_ideogram46(view, deps: EngineDeps) -> Ideogram46Handlers:
    handlers = Ideogram46Handlers(deps)
    bind_resolution_presets(view, extra_outputs=(view.edit_size,), extra_values=(QWEN_EDIT_SIZE_MANUAL,))
    bind_generation(
        view,
        "ideogram46",
        handlers.generate_ideogram46,
        deps.interrupt,
        [
            view.prompt,
            view.model,
            view.text_encoder,
            view.reference_images,
            view.width,
            view.height,
            view.edit_size,
            view.seed,
            view.steps,
            view.magic_prompt,
            view.snapback,
            view.turbo_2step,
            view.turbo_3step,
        ],
    )
    return handlers


FEATURE = EngineFeature(
    "ideogram46",
    lambda root, deps: build_ideogram46_view(root),
    bind_ideogram46,
    library_label="Ideogram 4.6 Dev",
    library_inputs=lambda view: (view.reference_images,),
)
