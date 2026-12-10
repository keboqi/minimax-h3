"""Bind Image navigation, draft actions, generation and prompt review."""

from html import escape
from math import isfinite
from types import SimpleNamespace
import gradio as gr
from h3_app.capabilities import engines_for_task
from h3_app.catalog import QWEN_EDIT_SIZE_MANUAL
from h3_app.errors import H3Error
from h3_app.gpt_image import (
    DEFAULT_GPT_IMAGE_MODEL, GPT_IMAGE_QUALITY, GPT_IMAGE_RESOLUTION_PRESETS,
    gpt_image_credentials, gpt_image_max_concurrency, gpt_image_quality_choices, normalize_gpt_image_models,
)
from h3_app.h3_image import H3_IMAGE_OFFICIAL
from h3_app.hosted_image import (
    DEFAULT_NANO_BANANA_TASK, GEMINI_NANO_BANANA_3, HOSTED_IMAGE_PROVIDERS, NANO_BANANA, is_nano_banana_3,
)
from .engines.controls import QUIET, bind_resolution_presets, resolution_preset_values
from .image_controller import (
    GENERATE_ONLY_IMAGE_MODELS, IMAGE_MODELS, ImageGenerationController, draft_issue, image_mode, matched_api_aspect,
    reference_limit, suggest_prompt,
)
from .job_bindings import bind_gpu_action, bind_prompt_action, owned_generation, owned_interrupt


def move_reference(paths, source, destination):
    paths = list(paths or [])
    if any(isinstance(n, bool) or not isinstance(n, (int, float)) or not isfinite(n)
           or int(n) != n or not 1 <= n <= len(paths) for n in (source, destination)):
        raise gr.Error("Choose reference positions within the uploaded images.")
    paths.insert(int(destination) - 1, paths.pop(int(source) - 1))
    return paths


def bind_image_workspace(view, app_views, engine_views, handlers, h3, deps, demo):
    labels = {engine.id: engine.label for engine in engines_for_task("Image")}
    prompt, mode, refs = view.prompt, view.mode, view.reference_images
    output, selected, use = view.output, view.selected_result, view.use_result
    run, stop, status = view.run, view.stop, view.status
    reference_panel, guidance, readiness = view.reference_panel, view.guidance, view.readiness
    size_groups, option_groups = view.size_groups, view.option_groups
    enhance, enhance_status = view.enhance, view.enhance_status
    view.move_reference.click(move_reference,
                              inputs=[refs, view.reference_source, view.reference_destination], outputs=refs, **QUIET)

    def choose_result(items, event: gr.SelectData):
        index = event.index[0] if isinstance(event.index, (tuple, list)) else event.index
        return items[index][0] if items and 0 <= index < len(items) else None

    output.select(choose_result, inputs=output, outputs=selected, **QUIET)
    output.change(lambda: None, outputs=selected, **QUIET)
    refs.change(lambda paths: "Image edit" if paths else gr.skip(), inputs=refs, outputs=mode, **QUIET)

    def use_result(engine, path):
        if engine in GENERATE_ONLY_IMAGE_MODELS:
            raise gr.Error(f"{labels[engine]} supports generation only. Choose an edit-capable model first.")
        if not path:
            raise gr.Error("Select an image result first.")
        return [path], "Image edit"

    use.click(use_result, inputs=[app_views.engine, selected], outputs=[refs, mode], **QUIET)
    def backend_summary(backend, profile):
        return ("Official: dedicated image model, 6 steps, Euler and CFG 1." if backend == H3_IMAGE_OFFICIAL
                else f"Pruna uses Video FL2VA profile **{profile}**, 8 steps, Euler and CFG 1.")

    gr.on(triggers=[h3.model_profile.change, view.h3_backend.change], fn=backend_summary,
          inputs=[view.h3_backend, h3.model_profile], outputs=view.base_summary, **QUIET)

    state_inputs = [app_views.engine, mode, prompt, refs, engine_views["qwen"].turbo_variant,
                    engine_views["fibo2"].model, engine_views["qwen"].batch_edit_inputs, view.h3_backend,
                    view.gpt_image_models, view.gpt_image_endpoints, view.gpt_image_width,
                    view.gpt_image_height, view.gpt_image_quality, view.batch_counts["gpt_image"],
                    *view.hosted_fields.values()]

    for engine, provider in HOSTED_IMAGE_PROVIDERS.items():
        model = view.hosted_fields[f"{engine}__model_choice"]
        resolution = view.hosted_fields[f"{engine}__resolution"]
        if engine == NANO_BANANA and "nano_banana__task" in view.hosted_fields:
            nb_task = view.hosted_fields["nano_banana__task"]
            nb_bg = view.hosted_fields["nano_banana__background"]
            nb_think = view.hosted_fields["nano_banana__thinking_level"]
            nb_ground = view.hosted_fields["nano_banana__grounding"]
            nb_aspect = view.hosted_fields["nano_banana__aspect_ratio"]

            def nano_banana_controls(value, tier, task_value, provider=provider):
                selected = value or provider.default_model
                nb3 = selected == GEMINI_NANO_BANANA_3
                active_task = (task_value or DEFAULT_NANO_BANANA_TASK) if nb3 else DEFAULT_NANO_BANANA_TASK
                upscaling = nb3 and active_task == "upscale"
                svg = nb3 and active_task == "svg_layering"
                return (
                    gr.update(choices=provider.resolution_choices(selected, task=active_task),
                              value=provider.clamp_resolution(selected, tier, task=active_task)),
                    gr.update(visible=nb3),
                    gr.update(visible=nb3, interactive=not upscaling),
                    gr.update(visible=nb3, interactive=not upscaling),
                    gr.update(visible=nb3, interactive=not (upscaling or svg)),
                    gr.update(interactive=not upscaling),
                )

            gr.on(
                triggers=[model.change, nb_task.change],
                fn=nano_banana_controls,
                inputs=[model, resolution, nb_task],
                outputs=[resolution, nb_task, nb_bg, nb_think, nb_ground, nb_aspect],
                **QUIET,
            )
        else:
            def hosted_sizes(value, tier, provider=provider):
                selected = value or provider.default_model
                return gr.update(choices=provider.resolution_choices(selected),
                                 value=provider.clamp_resolution(selected, tier))

            model.change(hosted_sizes, inputs=[model, resolution], outputs=resolution, **QUIET)

    # As in the other engines, a chosen preset takes priority over the first image's size.
    bind_resolution_presets(
        SimpleNamespace(width=view.h3_width, height=view.h3_height, resolution_small=view.h3_resolution_small,
                        resolution_large=view.h3_resolution_large),
        extra_outputs=(view.h3_edit_size,), extra_values=(QWEN_EDIT_SIZE_MANUAL,))
    view.gpt_image_resolution.input(
        lambda name: resolution_preset_values(name) if name else (gr.skip(), gr.skip()),
        inputs=view.gpt_image_resolution, outputs=[view.gpt_image_width, view.gpt_image_height], **QUIET,
    )
    view.gpt_image_width.input(
        lambda w: (1088, GPT_IMAGE_RESOLUTION_PRESETS[0]) if int(w) == 1920 else (1920, GPT_IMAGE_RESOLUTION_PRESETS[1]),
        inputs=view.gpt_image_width, outputs=[view.gpt_image_height, view.gpt_image_resolution], **QUIET,
    )
    view.gpt_image_height.input(
        lambda h: (1088, GPT_IMAGE_RESOLUTION_PRESETS[1]) if int(h) == 1920 else (1920, GPT_IMAGE_RESOLUTION_PRESETS[0]),
        inputs=view.gpt_image_height, outputs=[view.gpt_image_width, view.gpt_image_resolution], **QUIET,
    )

    def gpt_batch_limit(models, endpoints, count):
        try:
            normalized = normalize_gpt_image_models(models or (DEFAULT_GPT_IMAGE_MODEL,))
        except H3Error:
            normalized = (DEFAULT_GPT_IMAGE_MODEL,)
        creds = gpt_image_credentials()
        limit = gpt_image_max_concurrency(normalized, endpoints or creds.default_endpoints, credentials=creds)
        current = int(count) if isinstance(count, (int, float)) and not isinstance(count, bool) else 1
        return gr.update(maximum=limit, value=max(1, min(current, limit)))

    gr.on(
        triggers=[view.gpt_image_models.change, view.gpt_image_endpoints.change],
        fn=gpt_batch_limit,
        inputs=[view.gpt_image_models, view.gpt_image_endpoints, view.batch_counts["gpt_image"]],
        outputs=view.batch_counts["gpt_image"],
        trigger_mode="always_last",
        **QUIET,
    )

    def gpt_quality_options(models, quality):
        choices = gpt_image_quality_choices(models or ())
        return gr.update(choices=list(choices), value=quality if quality in choices else GPT_IMAGE_QUALITY,
                         interactive=len(choices) > 1)

    view.gpt_image_models.change(
        gpt_quality_options,
        inputs=[view.gpt_image_models, view.gpt_image_quality], outputs=view.gpt_image_quality,
        trigger_mode="always_last", **QUIET,
    )

    edit_controls = [engine_views[engine].edit_size for engine in ("qwen", "flux3", "fibo2", "ideogram46")]
    edit_controls.extend([engine_views["ideogram46"].snapback, view.h3_edit_size,
                          engine_views["qwen"].batch_edit_inputs, engine_views["qwen"].reference_resolution])
    edit_controls.extend(component for name, component in view.hosted_fields.items()
                         if name.endswith("__match_first_aspect"))
    cache_controls = [engine_views["qwen"].cache_device, engine_views["qwen"].cache_dtype]
    def edit_actions(engine):
        if engine not in IMAGE_MODELS:
            return gr.skip(), gr.skip()
        editable = engine not in GENERATE_ONLY_IMAGE_MODELS
        return gr.update(visible=editable), gr.update(visible=editable)

    gr.on(triggers=[app_views.engine.input], fn=edit_actions, inputs=app_views.engine,
          outputs=[mode, view.result_edit_actions], trigger_mode="always_last", **QUIET)

    layout_outputs = [reference_panel, prompt, *size_groups.values(), *option_groups.values(),
                      *edit_controls, *cache_controls]

    def layout(engine, intent):
        if engine not in IMAGE_MODELS:
            return (gr.skip(),) * len(layout_outputs)
        editing = image_mode(engine, intent) == "Image edit"
        return (
            gr.update(visible=editing),
            gr.update(label="Edit instruction" if editing else "Image prompt",
                      placeholder="Describe what to change and what to preserve." if editing else
                      "Describe the image you want to create."),
            *(gr.update(visible=key == engine) for key in IMAGE_MODELS),
            *(gr.update(visible=key == engine) for key in IMAGE_MODELS),
            *(gr.update(visible=editing) for _ in edit_controls),
            *(gr.update(interactive=editing) for _ in cache_controls),
        )

    gr.on(triggers=[app_views.engine.input, mode.change], fn=layout,
          inputs=[app_views.engine, mode], outputs=layout_outputs, trigger_mode="always_last", **QUIET)

    def readiness_state(engine, intent, text, paths, variant, fibo_model, separate, backend,
                        gpt_models, gpt_endpoints, gpt_width, gpt_height, gpt_quality, gpt_batch_count,
                        *hosted_values):
        if engine not in IMAGE_MODELS:
            return (gr.skip(),) * 4
        intent = image_mode(engine, intent)
        editing = intent == "Image edit"
        hosted_options = dict(zip(view.hosted_fields, hosted_values, strict=True))
        issue = draft_issue(
            engine, intent, text, paths, variant, fibo_model, separate, backend,
            gpt_models=gpt_models, gpt_endpoints=gpt_endpoints,
            gpt_quality=gpt_quality, gpt_width=gpt_width, gpt_height=gpt_height,
            gpt_batch_count=gpt_batch_count,
            hosted_options=hosted_options,
        )
        limit = reference_limit(engine, variant, backend)
        note = (f"{labels[engine]} generates from text only." if engine in GENERATE_ONLY_IMAGE_MODELS else
                f"Up to {limit} references per edit. Upload order is preserved.")
        if editing and engine == "qwen":
            note += " First image is the target; use `<image1>`, `<image2>`, … for multiple references."
        if engine == "fibo2":
            note += " Plain text or VGL JSON supported; refer to images as `<image_1>`, `<image_2>`, …"
        if engine == "ideogram46":
            note += (" Refer to images as `image 1`, `image 2`, …; Snapback restores untouched pixels from `image 1`."
                     if editing else " Quote exact lettering; Magic Prompt expands short prompts locally.")
        if editing and engine == "gpt_image":
            note += " Refer to images as `<image_1>`, `<image_2>`, …"
        if editing and engine == "h3":
            note += " Refer to images as `<Picture 1>`, `<Picture 2>`, …"
        if editing and engine == "flux3":
            note += (" Layout descriptions can refer to `<ref_image_0>`, `<ref_image_1>`, …; "
                     "clicking an image adds its name to Layout boxes.")
        if is_nano_banana_3(engine, hosted_options.get("nano_banana__model_choice", "")):
            nb_task = hosted_options.get("nano_banana__task", DEFAULT_NANO_BANANA_TASK)
            if nb_task == "upscale":
                note += " Direct upscale preserves each input's aspect ratio; prompt is not used."
            elif nb_task == "svg_layering":
                note += " Generates an editable layered SVG alongside a flattened PNG preview."
            elif nb_task == "hard_mask":
                note += " Image 1 is the base image; Image 2 is a matching-size PNG mask (white = edit, black = keep)."
        if not editing and paths:
            note += f" {len(paths)} saved reference(s) are inactive in Generate mode."
        if not issue and (aspect := matched_api_aspect(engine, intent, paths, hosted_options)):
            note += f" First image matches the {aspect} preset."
        ready = issue or f"Ready to {'edit' if editing else 'generate'} with {labels[engine]}."
        return (
            note, f'<p class="h3-readiness" role="status">{escape(ready)}</p>',
            gr.update(value="Edit image" if editing else "Generate image", interactive=not issue),
            gr.update(interactive=engine in {"h3", "qwen", "flux3", "moss_image"} and not (editing and engine == "moss_image")),
        )

    state_triggers = [app_views.engine.input, *(component.change for component in state_inputs[1:])]
    gr.on(triggers=state_triggers, fn=readiness_state,
          inputs=state_inputs, outputs=[guidance, readiness, run, enhance],
          trigger_mode="always_last", **QUIET)

    controller = ImageGenerationController(engine_views, handlers, h3, view, deps)

    def generate(engine, intent, text, paths, *values):
        # Retained jobs may predate the hosted-engine fields appended to this callback.
        captured = dict(zip(controller.fields, values))
        try:
            updates = controller.generate(engine, image_mode(engine, intent), text, paths, captured)
        except H3Error as exc:
            raise gr.Error(str(exc)) from exc
        for result, message in updates:
            if isinstance(result, str):
                result = [result]
            yield (result if result is not None else gr.skip()), f"{labels[engine]} · {message}"

    inputs = [app_views.engine, mode, prompt, refs, *controller.fields.values()]
    event = bind_gpu_action(run.click, owned_generation(generate, "image", input_names=(
        "engine", "mode", "prompt", "reference_images", *controller.fields)),
        inputs=inputs, outputs=[output, status], api_name=False, show_progress="minimal")
    stopped = stop.click(owned_interrupt(deps.interrupt, "image"), outputs=status, **QUIET)
    stopped.then(None, cancels=[event], **QUIET)

    writer = view.writer
    prompt_fields = {
        "h3_width": view.h3_width, "h3_height": view.h3_height,
        "h3_edit_size": view.h3_edit_size, "h3_backend": view.h3_backend,
        "moss_rewrite_mode": engine_views["moss_image"].rewrite_mode,
        "qwen_edit_size": engine_views["qwen"].edit_size,
        **{f"{engine}_{name}": getattr(engine_views[engine], name)
           for engine in ("qwen", "flux3", "moss_image") for name in ("width", "height")},
        "writer_model": writer.model, "writer_key": writer.gemini_api_key, "writer_backend": writer.backend,
        "writer_openai_key": writer.openai_api_key, "writer_openai_model": writer.openai_model,
        "writer_base_url": writer.openai_base_url,
    }

    def suggest_selected(engine, intent, text, paths, *values):
        try:
            return suggest_prompt(handlers, engine, image_mode(engine, intent), text, paths,
                                  dict(zip(prompt_fields, values, strict=True)), runtime=deps.runtime_config())
        except H3Error as exc:
            raise gr.Error(str(exc)) from exc

    suggestion = bind_prompt_action(enhance.click, suggest_selected,
                                    inputs=[app_views.engine, mode, prompt, refs, *prompt_fields.values()],
                                    outputs=[prompt, enhance_status], api_name=False, show_progress="minimal")

    def accepted_suggestion(engine, text, message):
        if message != "Suggested prompt accepted.":
            return gr.skip(), gr.skip(), gr.skip()
        from h3_app.workflows.moss_image_prompt import is_layout_prompt

        return (False if engine == "flux3" else gr.skip(),
                "" if engine == "moss_image" and is_layout_prompt(text) else gr.skip(),
                False if engine == "h3" else gr.skip())

    suggestion.acceptance.success(accepted_suggestion, inputs=[app_views.engine, prompt, enhance_status],
                                  outputs=[engine_views["flux3"].expand_prompt, engine_views["moss_image"].layout, view.h3_expand_prompt],
                                  **QUIET)
    return controller
