"""Build the common Image view; generation and event bindings have separate owners."""

from dataclasses import dataclass
import gradio as gr
from h3_app.capabilities import engines_for_task
from h3_app.catalog import (
    H3_EDIT_SIZE_MATCH, H3_IMAGE_4M_RESOLUTION_PRESETS, H3_IMAGE_8M_RESOLUTION_PRESETS, H3_IMAGE_EDIT_SIZE_MAX,
    QWEN_EDIT_SIZE_MANUAL,
)
from h3_app.h3_image import (
    H3_IMAGE_OFFICIAL, H3_IMAGE_BACKENDS, H3_IMAGE_EDIT_SIZE_MAX as OFFICIAL_EDIT_MAX,
    H3_IMAGE_16M_PRESETS,
)
from h3_app.gpt_image import (
    DEFAULT_GPT_IMAGE_MODELS, GPT_IMAGE_ENDPOINT_CHOICES, GPT_IMAGE_MAX_CONCURRENCY,
    GPT_IMAGE_MODELS, GPT_IMAGE_OUTPUT_PRICES, GPT_IMAGE_PRICE_SCOPE,
    GPT_IMAGE_QUALITIES, GPT_IMAGE_QUALITY, GPT_IMAGE_RESOLUTION_PRESETS,
    gpt_image_credentials,
)
from h3_app.hosted_image import (
    API_IMAGE_ENGINES, DEFAULT_ASPECT_RATIO, DEFAULT_NANO_BANANA_BACKGROUND, DEFAULT_NANO_BANANA_GROUNDING,
    DEFAULT_NANO_BANANA_TASK, DEFAULT_NANO_BANANA_THINKING, GEMINI_NANO_BANANA_3, HOSTED_IMAGE_PROVIDERS,
    NANO_BANANA, NANO_BANANA_3_BACKGROUNDS, NANO_BANANA_3_GROUNDING, NANO_BANANA_3_TASKS,
    NANO_BANANA_3_THINKING_LEVELS, hosted_aspect_ratios,
)
from .engines.controls import QUIET, generation_actions, prompt_writer, resolution_presets
from .image_controller import IMAGE_MODELS, reference_tag
from .image_library import build_image_file_input
from .prompt_review import build_prompt_review
from .prompt_writer_controls import RemotePromptWriterControls

SIZE_FIELDS = ("output_resolution_1k", "output_resolution_2k", "resolution_small", "resolution_large",
               "width", "height", "edit_size", "seed")
OPTION_FIELDS = {
    "qwen": ("preset", "model", "turbo_variant", "lightning_strength", "text_encoder", "steps", "cfg",
             "negative_prompt", "sampler", "scheduler", "reference_resolution", "batch_count", "batch_edit_inputs",
             "attention_backend", "accelerator", "cache_device", "cache_dtype", "prompt_enhancer"),
    "flux3": ("model", "expand_prompt", "upsampler", "steps", "cfg", "layout"),
    "moss_image": ("preset", "turbo_variant", "model", "text_encoder", "vae", "steps", "cfg", "accelerate",
                   "rewrite_mode", "layout"),
    "fibo2": ("model", "precision", "steps", "cfg"),
    "ming_image": ("model", "text_encoder", "steps"),
    "nemotron_image": ("model", "temperature", "top_p", "top_k"),
    "ideogram46": ("model", "text_encoder", "steps", "magic_prompt", "snapback"),
}


@dataclass(frozen=True)
class ImageWorkspace:
    prompt: gr.Textbox
    mode: gr.Radio
    reference_images: gr.File
    output: gr.Gallery
    run: gr.Button
    stop: gr.Button
    status: gr.Textbox
    h3_backend: gr.Dropdown
    h3_expand_prompt: gr.Checkbox
    h3_width: gr.Slider
    h3_height: gr.Slider
    h3_seed: gr.Number
    h3_edit_size: gr.Radio
    h3_resolution_small: gr.Dropdown
    h3_resolution_large: gr.Dropdown
    gpt_image_resolution: gr.Dropdown
    gpt_image_width: gr.Slider
    gpt_image_height: gr.Slider
    gpt_image_seed: gr.Number
    gpt_image_models: gr.CheckboxGroup
    gpt_image_endpoints: gr.CheckboxGroup
    gpt_image_quality: gr.Dropdown
    hosted_fields: dict
    batch_counts: dict[str, gr.Slider]

    reference_panel: gr.Column
    guidance: gr.Markdown
    readiness: gr.HTML
    size_groups: dict[str, gr.Group]
    option_groups: dict[str, gr.Group]
    base_summary: gr.Markdown
    writer: RemotePromptWriterControls
    enhance: gr.Button
    enhance_status: gr.Textbox
    selected_result: gr.State
    use_result: gr.Button
    result_edit_actions: gr.Group
    reference_source: gr.Number
    reference_destination: gr.Number
    move_reference: gr.Button

    def preference_components(self):
        return {
            **{name: getattr(self, name) for name in ("mode", "h3_backend", "h3_expand_prompt", "h3_width", "h3_height", "h3_edit_size", "h3_seed")},
            "prompt_backend": self.writer.backend, "prompt_model": self.writer.model,
            "openai_model": self.writer.openai_model,
        }


def _move(component):
    component.unrender()
    component.render()


def _build_size_settings(engine_views):
    size_groups = {}
    hosted_fields = {}
    hosted_ratios = {}
    hosted_matches = {}
    with gr.Accordion("Output settings", open=True):
        for engine in IMAGE_MODELS:
            with gr.Group(visible=engine == "qwen") as size_groups[engine]:
                if engine == "h3":
                    h3_small, h3_large = resolution_presets(
                        (*H3_IMAGE_4M_RESOLUTION_PRESETS, *H3_IMAGE_8M_RESOLUTION_PRESETS), H3_IMAGE_16M_PRESETS,
                        "4M / 8M resolution preset", "16M resolution preset",
                        "A recommended size for edits.",
                        "Official MiniMax H3 Image recommended size. "
                        "Edits use these instead of the first image size.")
                    with gr.Row():
                        h3_width = gr.Slider(256, 8192, value=4096, step=32, label="Width")
                        h3_height = gr.Slider(256, 8192, value=4096, step=32, label="Height")
                    h3_edit_size = gr.Radio(
                        [H3_EDIT_SIZE_MATCH, OFFICIAL_EDIT_MAX, H3_IMAGE_EDIT_SIZE_MAX, QWEN_EDIT_SIZE_MANUAL],
                        value=OFFICIAL_EDIT_MAX, label="Edit output size", visible=False,
                        info="Keep the first image aspect ratio, scale toward 16 MP (official) or 8 MP (Pruna), "
                             "or use the width and height above. Applies only to edits.")
                    h3_seed = gr.Number(value=-1, precision=0, label="Seed (-1 random)")
                elif engine == "gpt_image":
                    gpt_image_resolution = gr.Dropdown(
                        list(GPT_IMAGE_RESOLUTION_PRESETS), value=GPT_IMAGE_RESOLUTION_PRESETS[0],
                        label="Resolution preset", info="GPT Image supports only 1920×1088 and 1088×1920.",
                    )
                    with gr.Row():
                        gpt_image_width = gr.Slider(1088, 1920, value=1920, step=832, label="Width")
                        gpt_image_height = gr.Slider(1088, 1920, value=1088, step=832, label="Height")
                    # Keep the input position used by retained image jobs.
                    gpt_image_seed = gr.Number(value=-1, precision=0, visible=False)
                elif engine in HOSTED_IMAGE_PROVIDERS:
                    provider = HOSTED_IMAGE_PROVIDERS[engine]
                    hosted_ratios[f"{engine}__aspect_ratio"] = gr.Dropdown(
                        hosted_aspect_ratios(engine), value=DEFAULT_ASPECT_RATIO, label="Aspect ratio",
                    )
                    hosted_fields[f"{engine}__resolution"] = gr.Dropdown(
                        provider.resolution_choices(provider.default_model), value="1K",
                        label="Output size", info="Estimated USD per image. Input and gateway charges may vary.",
                    )
                else:
                    for name in SIZE_FIELDS:
                        component = getattr(engine_views[engine], name, None)
                        if component is not None:
                            _move(component)
                if engine in API_IMAGE_ENGINES:
                    hosted_matches[f"{engine}__match_first_aspect"] = gr.Checkbox(
                        value=False, visible=False, label="Match first image",
                        info="Use the closest supported aspect ratio for edits.",
                    )
    return (
        size_groups, h3_width, h3_height, h3_seed, h3_edit_size, h3_small, h3_large,
        gpt_image_resolution, gpt_image_width, gpt_image_height, gpt_image_seed,
        hosted_fields, {**hosted_ratios, **hosted_matches},
    )


def _build_model_settings(engine_views, h3, labels, hosted_fields):
    option_groups = {}
    batch_counts = {"qwen": engine_views["qwen"].batch_count}
    nb3_fields = {}
    with gr.Accordion("Model settings", open=False):
        for engine in IMAGE_MODELS:
            with gr.Group(visible=engine == "qwen") as option_groups[engine]:
                gr.Markdown(f"### {labels[engine]}")
                if engine != "qwen" and engine not in HOSTED_IMAGE_PROVIDERS:
                    batch_counts[engine] = gr.Slider(
                        1, GPT_IMAGE_MAX_CONCURRENCY if engine == "gpt_image" else 4, value=1, step=1,
                        label="Variations",
                    )
                if engine == "h3":
                    backend = gr.Dropdown(H3_IMAGE_BACKENDS, value=H3_IMAGE_OFFICIAL, label="H3 image backend")
                    expand_prompt = gr.Checkbox(value=True, label="Expand official image prompts locally",
                                                info="Uses Qwen3.5 9B. Turn off for a complete English image description.")
                    base = gr.Markdown("Official: dedicated image model, 6 steps, Euler and CFG 1. "
                                       "Pruna: selected Video FL2VA profile, 8 steps.")
                    settings = gr.Button("Open Video → MiniMax H3 settings")
                    from .engines.remake import open_engine_js
                    settings.click(None, js=open_engine_js("Video", "MiniMax H3"), **QUIET)
                elif engine == "gpt_image":
                    gpt_image_models = gr.CheckboxGroup(
                        list(GPT_IMAGE_MODELS), value=list(DEFAULT_GPT_IMAGE_MODELS),
                        label="GPT Image models",
                        info="Select one or more models; 2 requests/min per model on each endpoint.",
                    )
                    gpt_image_endpoints = gr.CheckboxGroup(
                        GPT_IMAGE_ENDPOINT_CHOICES, value=list(gpt_image_credentials().default_endpoints),
                        label="GPT Image endpoints",
                        info="Select Primary, Failback, or both. Each distinct endpoint allows 2 requests/min per model.",
                    )
                    gpt_image_quality = gr.Dropdown(
                        list(GPT_IMAGE_QUALITIES), value=GPT_IMAGE_QUALITY, label="Image quality",
                        interactive=True,
                        info=f"Low ~{GPT_IMAGE_OUTPUT_PRICES['low']}/image. "
                             f"Medium ~{GPT_IMAGE_OUTPUT_PRICES['medium']}/image with GPT Image 2.5. "
                             f"{GPT_IMAGE_PRICE_SCOPE}",
                    )
                elif engine in HOSTED_IMAGE_PROVIDERS:
                    provider = HOSTED_IMAGE_PROVIDERS[engine]
                    hosted_fields[f"{engine}__model_choice"] = gr.Dropdown(
                        list(provider.native_prices), value=provider.default_model, label="Model",
                    )
                    hosted_fields[f"{engine}__batch_count"] = gr.Slider(
                        1, provider.requests_per_minute, value=1, step=1, label="Concurrent images",
                        info=f"Shared limit of {provider.requests_per_minute} requests per minute.",
                    )
                    if engine == NANO_BANANA:
                        is_nb3 = provider.default_model == GEMINI_NANO_BANANA_3
                        nb3_fields["nano_banana__task"] = gr.Dropdown(
                            list(NANO_BANANA_3_TASKS), value=DEFAULT_NANO_BANANA_TASK,
                            label="Task", visible=is_nb3,
                            info="Nano Banana 3 workflows: Standard (incl. layer decomposition & cutouts), "
                                 "Direct upscale (2K/4K/8K), Layered SVG, or Hard mask edit.",
                        )
                        nb3_fields["nano_banana__background"] = gr.Dropdown(
                            list(NANO_BANANA_3_BACKGROUNDS), value=DEFAULT_NANO_BANANA_BACKGROUND,
                            label="Background", visible=is_nb3,
                            info="Native RGBA alpha transparency (Transparent) or solid background (Opaque).",
                        )
                        nb3_fields["nano_banana__thinking_level"] = gr.Dropdown(
                            list(NANO_BANANA_3_THINKING_LEVELS), value=DEFAULT_NANO_BANANA_THINKING,
                            label="Thinking", visible=is_nb3,
                            info="Higher thinking helps with dense layouts, multi-object cutouts, and layer splits.",
                        )
                        nb3_fields["nano_banana__grounding"] = gr.Dropdown(
                            list(NANO_BANANA_3_GROUNDING), value=DEFAULT_NANO_BANANA_GROUNDING,
                            label="Search grounding", visible=is_nb3,
                            info="Ground generations with Google Web Search and Image Search.",
                        )
                else:
                    for name in OPTION_FIELDS[engine]:
                        _move(getattr(engine_views[engine], name))
    return (
        option_groups, base, backend, expand_prompt, batch_counts,
        gpt_image_models, gpt_image_endpoints, gpt_image_quality, nb3_fields,
    )


def build_image_view(root, engine, engine_views, h3):
    labels = {engine.id: engine.label for engine in engines_for_task("Image")}
    with root:
        gr.Markdown("## Image\nCreate an image or edit your references. Switch models without losing your draft.")
        with gr.Row(equal_height=False, elem_classes=["h3-generator-shell"]):
            with gr.Column(scale=3, min_width=320, elem_classes=["h3-composer"]):
                mode = gr.Radio([("Generate", "Text to image"), ("Edit", "Image edit")],
                                value="Text to image", label="Image task")
                prompt = gr.Textbox(label="Image prompt", lines=6, elem_id="h3-image-prompt",
                                    placeholder="Describe the image you want to create.")
                with gr.Column(visible=False) as reference_panel:
                    refs = build_image_file_input(
                        label="Reference images, in order", thumbnails=True, file_count="multiple",
                        file_types=["image"], type="filepath",
                        thumbnail_tags=((engine, engine_views["qwen"].batch_edit_inputs),
                                        lambda index, count, model, separate:
                                        reference_tag(model, index, count, separate)))
                    with gr.Accordion("Reorder references", open=False):
                        gr.Markdown("The first image is the edit target. Move later references to change their order.")
                        with gr.Row():
                            source = gr.Number(value=1, minimum=1, precision=0, label="From position")
                            destination = gr.Number(value=1, minimum=1, precision=0, label="To position")
                            move = gr.Button("Move image", size="sm")
                guidance = gr.Markdown()
                readiness = gr.HTML('<p class="h3-readiness" role="status">Write an image prompt to start.</p>')
                run, stop, status = generation_actions("Generate image", readiness=readiness)
                run.h3_dynamic_label = True
            with gr.Column(scale=2, min_width=320, elem_classes=["h3-preview-panel"]):
                output = gr.Gallery(label="Image results", columns=2, height=500, interactive=False, elem_id="h3-image-results")
                output.h3_metadata_root = gr.Column()
                selected = gr.State(None)
                with gr.Group() as result_edit_actions:
                    use = gr.Button("Use selected result as edit input")
                    gr.Markdown("Select a result, then use it as the starting image for your next edit.")
        # Results precede optional settings in the mobile stack.
        with gr.Row(equal_height=False):
            with gr.Column(scale=3, min_width=320):
                (
                    size_groups, h3_width, h3_height, h3_seed, h3_edit_size, h3_small, h3_large,
                    gpt_image_resolution, gpt_image_width, gpt_image_height, gpt_image_seed, hosted_fields, hosted_ratios,
                ) = _build_size_settings(engine_views)
            with gr.Column(scale=2, min_width=320):
                (
                    option_groups, base, backend, expand_prompt, batch_counts,
                    gpt_image_models, gpt_image_endpoints, gpt_image_quality, nb3_fields,
                ) = _build_model_settings(engine_views, h3, labels, hosted_fields)
                with gr.Accordion("Prompt assistance", open=False):
                    writer, enhance, enhance_status = prompt_writer("Suggest a prompt")
                    enhance.h3_review = build_prompt_review(compact=True)
    return ImageWorkspace(
        prompt=prompt, mode=mode, reference_images=refs, output=output, run=run, stop=stop, status=status,
        h3_backend=backend, h3_expand_prompt=expand_prompt, h3_width=h3_width, h3_height=h3_height, h3_seed=h3_seed, h3_edit_size=h3_edit_size,
        h3_resolution_small=h3_small, h3_resolution_large=h3_large,
        gpt_image_resolution=gpt_image_resolution, gpt_image_width=gpt_image_width,
        gpt_image_height=gpt_image_height, gpt_image_seed=gpt_image_seed,
        gpt_image_models=gpt_image_models, gpt_image_endpoints=gpt_image_endpoints,
        gpt_image_quality=gpt_image_quality,
        hosted_fields={**hosted_fields, **hosted_ratios, **nb3_fields},
        reference_panel=reference_panel,
        batch_counts=batch_counts,
        guidance=guidance, readiness=readiness, size_groups=size_groups, option_groups=option_groups,
        base_summary=base, writer=writer, enhance=enhance, enhance_status=enhance_status,
        selected_result=selected, use_result=use, result_edit_actions=result_edit_actions,
        reference_source=source, reference_destination=destination,
        move_reference=move,
    )



def build_image_workspace(root, app_views, engine_views, handlers, h3, deps, demo):
    from .image_bindings import bind_image_workspace

    view = build_image_view(root, app_views.engine, engine_views, h3)
    controller = bind_image_workspace(view, app_views, engine_views, handlers, h3, deps, demo)
    return view, controller
