"""Ming-Image 0.2 Design in Create: view, bindings and handlers."""

from dataclasses import dataclass

import gradio as gr

from h3_app.generation.ming_image import generate_ming_image, validate_ming_image
from h3_app.generation.requests import MingImageRequest
from h3_app.workflows.ming_image import (
    MING_IMAGE_1K_RESOLUTION_PRESETS,
    MING_IMAGE_2K_RESOLUTION_PRESETS,
    MING_IMAGE_MODELS,
    MING_IMAGE_TEXT_ENCODERS,
)
from h3_models import DEFAULT_MING_IMAGE_MODEL, DEFAULT_MING_IMAGE_TEXT_ENCODER

from .controls import bind_generation, bind_resolution_presets, generation_actions, resolution_presets
from .feature import EngineDeps, EngineFeature


@dataclass(frozen=True)
class MingImageView:
    prompt: gr.Textbox
    model: gr.Dropdown
    text_encoder: gr.Dropdown
    width: gr.Slider
    height: gr.Slider
    seed: gr.Number
    steps: gr.Slider
    output: gr.Gallery
    run: gr.Button
    stop: gr.Button
    status: gr.Textbox
    resolution_small: gr.Dropdown
    resolution_large: gr.Dropdown


class MingImageHandlers:
    """Generation; the parameter names are the public API's."""

    def __init__(self, deps: EngineDeps):
        self.deps = deps

    def generate_ming_image(self, prompt, model_choice, text_encoder_choice, width, height, seed, steps,
                            progress=gr.Progress(track_tqdm=False)):
        request = MingImageRequest(prompt, model_choice, text_encoder_choice, width, height, seed, steps)
        validate_ming_image(request)
        yield from generate_ming_image(request, self.deps.generation_services(), self.deps.runtime_config(),
                                       progress=progress)


def build_ming_image_view(root):
    with root:
        gr.Markdown("## Ming-Image 0.2 Design\nMIT-licensed 6B visual design and text-to-image model "
                    "optimized for 2K typography and layouts. Weights download from "
                    "[Comfy-Org/Ming-Image](https://huggingface.co/Comfy-Org/Ming-Image) on first use.")
        with gr.Row(equal_height=False, elem_classes=["h3-generator-shell"]):
            with gr.Column(scale=3, min_width=320, elem_classes=["h3-composer"]):
                with gr.Row():
                    model = gr.Dropdown(list(MING_IMAGE_MODELS), value=DEFAULT_MING_IMAGE_MODEL,
                                        label="Ming-Image model")
                    text_encoder = gr.Dropdown(list(MING_IMAGE_TEXT_ENCODERS),
                                               value=DEFAULT_MING_IMAGE_TEXT_ENCODER,
                                               label="Ling-Mini-2.0 text encoder")
                prompt = gr.Textbox(label="Image prompt", lines=8,
                    placeholder="Describe the design, layout, typography, or scene you want to create.")
                resolution_small, resolution_large = resolution_presets(
                    MING_IMAGE_1K_RESOLUTION_PRESETS, MING_IMAGE_2K_RESOLUTION_PRESETS,
                    "1K resolution preset", "2K resolution preset",
                    "Faster 1K preview sizes.",
                    "Native 2K design sizes (2048×2048 recommended).")
                with gr.Row():
                    width = gr.Slider(256, 2048, value=2048, step=16, label="Width")
                    height = gr.Slider(256, 2048, value=2048, step=16, label="Height")
                with gr.Accordion("Sampling", open=False):
                    steps = gr.Slider(1, 50, value=12, step=1, label="Steps")
                    seed = gr.Number(value=-1, precision=0, label="Seed (-1 random)")
            with gr.Column(scale=2, min_width=320, elem_classes=["h3-preview-panel"]):
                output = gr.Gallery(label="Generated image", columns=1, interactive=False)
                output.h3_metadata_root = gr.Column()
                run, stop, status = generation_actions("Generate image")
    return MingImageView(prompt, model, text_encoder, width, height, seed, steps,
                         output, run, stop, status, resolution_small, resolution_large)


def bind_ming_image(view, deps: EngineDeps) -> MingImageHandlers:
    handlers = MingImageHandlers(deps)
    bind_resolution_presets(view)
    bind_generation(view, "ming_image", handlers.generate_ming_image, deps.interrupt, [
        view.prompt, view.model, view.text_encoder, view.width, view.height, view.seed, view.steps,
    ])
    return handlers


FEATURE = EngineFeature("ming_image", lambda root, deps: build_ming_image_view(root), bind_ming_image,
                        library_label="Ming-Image 0.2 Design")
