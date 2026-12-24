"""Ideogram 4.6 Dev generation and editing over the shared ComfyUI image job."""

from h3_app.catalog import QWEN_EDIT_SIZE_MANUAL
from h3_app.errors import H3Error
from h3_app.progress import no_progress
from h3_app.workflows.ideogram46 import (
    IDEOGRAM46_EDIT_SIZES,
    IDEOGRAM46_GRID,
    IDEOGRAM46_MAX_PIXELS,
    build_ideogram46_graph,
    ideogram46_model_keys,
    validate_ideogram46_inputs,
)
from h3_models import MODEL_SPECS

from .checks import check_image_dimensions, check_seed, whole_number
from .image_jobs import ImageEngine, PreparedImage, aspect_edit_dimensions, output_naming, run_image_job
from .qwen import first_reference_dimensions


def resolve_ideogram46_dimensions(request, *, input_dir=None):
    """Match first reference floored to 32 px so Snapback restores exact pixels; Manual uses width/height."""
    if not request.reference_images or request.edit_size == QWEN_EDIT_SIZE_MANUAL:
        return int(request.width), int(request.height)
    source_width, source_height = first_reference_dimensions(request.reference_images[0], input_dir)
    if 256 <= source_width <= 4096 and 256 <= source_height <= 4096:
        return (source_width // IDEOGRAM46_GRID) * IDEOGRAM46_GRID, (source_height // IDEOGRAM46_GRID) * IDEOGRAM46_GRID
    return aspect_edit_dimensions(
        source_width,
        source_height,
        maximize=False,
        max_pixels=IDEOGRAM46_MAX_PIXELS,
        min_side=256,
        max_side=4096,
        grid=IDEOGRAM46_GRID,
        label="Ideogram 4.6 Dev",
    )


def validate_ideogram46(request):
    check_seed(request.seed)
    check_image_dimensions(request, max_side=4096, grid=IDEOGRAM46_GRID)
    whole_number(request.steps, 1, 50, "Steps")
    if request.edit_size not in IDEOGRAM46_EDIT_SIZES:
        raise H3Error("Choose a valid Ideogram 4.6 Dev edit output size.")
    try:
        validate_ideogram46_inputs(
            request.model_choice,
            request.text_encoder_choice,
            request.prompt,
            reference_images=request.reference_images,
            steps=request.steps,
            magic_prompt=request.magic_prompt,
            snapback=request.snapback,
            turbo_2step=request.turbo_2step,
            turbo_3step=request.turbo_3step,
        )
    except ValueError as exc:
        raise H3Error(str(exc)) from exc


def _prepare(request, values, info, runtime):
    values["width"], values["height"] = resolve_ideogram46_dimensions(
        request,
        input_dir=getattr(runtime, "input_dir", None),
    )
    graph = build_ideogram46_graph(
        **{key: value for key, value in values.items() if key != "edit_size"},
        **output_naming(),
    )
    keys = ideogram46_model_keys(
        request.model_choice,
        request.text_encoder_choice,
        magic_prompt=request.magic_prompt,
        turbo_2step=request.turbo_2step,
        turbo_3step=request.turbo_3step,
    )
    return PreparedImage(
        graph,
        keys,
        {
            "reference_count": len(request.reference_images),
            "text_encoder": MODEL_SPECS[keys[1]].local_name,
            "magic_prompt": bool(request.magic_prompt),
            "snapback": bool(request.snapback and request.reference_images),
            "turbo_2step": bool(request.turbo_2step),
            "turbo_3step": bool(request.turbo_3step),
            "steps": 3 if request.turbo_3step else request.steps,
        },
    )


ENGINE = ImageEngine(
    "Ideogram 4.6 Dev",
    "ideogram4",
    validate_ideogram46,
    _prepare,
    encoder_label="Ideogram 4.6",
)


def generate_ideogram46(request, services, runtime, *, progress=no_progress):
    return run_image_job(ENGINE, request, services, runtime, progress=progress)
