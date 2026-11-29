"""Nemotron-Labs-Image-30B-A3B in Create: view, bindings and handlers."""

from dataclasses import dataclass

import gradio as gr

from h3_app.generation.nemotron_image import generate_nemotron_image, validate_nemotron_image
from h3_app.generation.requests import NemotronImageRequest
from h3_app.workflows.nemotron_image import (
    NEMOTRON_IMAGE_MODELS,
    NEMOTRON_IMAGE_RECOMMENDED_PRESETS,
)
from h3_models import DEFAULT_NEMOTRON_IMAGE_MODEL

from .controls import QUIET, bind_generation, generation_actions, resolution_preset_values
from .feature import EngineDeps, EngineFeature


@dataclass(frozen=True)
class NemotronImageView:
    prompt: gr.Textbox
    model: gr.Dropdown
    width: gr.Slider
    height: gr.Slider
    seed: gr.Number
    temperature: gr.Slider
    top_p: gr.Slider
    top_k: gr.Slider
    output: gr.Gallery
    run: gr.Button
    stop: gr.Button
    status: gr.Textbox
    resolution_small: gr.Dropdown


class NemotronImageHandlers:
    """Generation; the parameter names are the public API's."""

    def __init__(self, deps: EngineDeps):
        self.deps = deps

    def generate_nemotron_image(self, prompt, model_choice, width, height, seed, temperature, top_p, top_k,
                                progress=gr.Progress(track_tqdm=False)):
        request = NemotronImageRequest(prompt, model_choice, width, height, seed, temperature, top_p, top_k)
        validate_nemotron_image(request)
        yield from generate_nemotron_image(request, self.deps.generation_services(), self.deps.runtime_config(),
                                           progress=progress)


def build_nemotron_image_view(root):
    with root:
        gr.Markdown("## Nemotron-Labs-Image 30B\nNVIDIA 30B-A3B autoregressive MoE text-to-image model "
                    "(non-commercial / research & evaluation use only). Weights download from "
                    "[PedroMarinhoDev/Nemotron-Labs-Image-ComfyUI](https://huggingface.co/PedroMarinhoDev/Nemotron-Labs-Image-ComfyUI) "
                    "on first use.")
        with gr.Row(equal_height=False, elem_classes=["h3-generator-shell"]):
            with gr.Column(scale=3, min_width=320, elem_classes=["h3-composer"]):
                model = gr.Dropdown(list(NEMOTRON_IMAGE_MODELS), value=DEFAULT_NEMOTRON_IMAGE_MODEL,
                                    label="Nemotron checkpoint")
                prompt = gr.Textbox(label="Image prompt", lines=8,
                    placeholder="Write a detailed description: subjects, colors, text, layout, and lighting.")
                resolution_small = gr.Dropdown(
                    list(NEMOTRON_IMAGE_RECOMMENDED_PRESETS), value=None,
                    label="Recommended resolution preset",
                    info="Trained ~1 MP sizes (multiples of 16).",
                )
                with gr.Row():
                    width = gr.Slider(256, 2048, value=1024, step=16, label="Width")
                    height = gr.Slider(256, 2048, value=1024, step=16, label="Height")
                with gr.Accordion("Sampling", open=False):
                    temperature = gr.Slider(0.0, 2.0, value=0.9, step=0.01, label="Temperature")
                    top_p = gr.Slider(0.0, 1.0, value=1.0, step=0.01, label="Top-P")
                    top_k = gr.Slider(0, 196560, value=0, step=1, label="Top-K (0 = off)")
                    seed = gr.Number(value=-1, precision=0, label="Seed (-1 random)")
            with gr.Column(scale=2, min_width=320, elem_classes=["h3-preview-panel"]):
                output = gr.Gallery(label="Generated image", columns=1, interactive=False)
                output.h3_metadata_root = gr.Column()
                run, stop, status = generation_actions("Generate image")
    return NemotronImageView(prompt, model, width, height, seed, temperature, top_p, top_k,
                             output, run, stop, status, resolution_small)


def bind_nemotron_image(view, deps: EngineDeps) -> NemotronImageHandlers:
    handlers = NemotronImageHandlers(deps)
    view.resolution_small.input(
        lambda name: resolution_preset_values(name) if name else (gr.skip(), gr.skip()),
        inputs=view.resolution_small, outputs=[view.width, view.height], **QUIET,
    )
    bind_generation(view, "nemotron_image", handlers.generate_nemotron_image, deps.interrupt, [
        view.prompt, view.model, view.width, view.height, view.seed, view.temperature, view.top_p, view.top_k,
    ])
    return handlers


FEATURE = EngineFeature("nemotron_image", lambda root, deps: build_nemotron_image_view(root), bind_nemotron_image,
                        library_label="Nemotron-Labs-Image 30B")
