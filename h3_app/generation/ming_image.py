"""Ming-Image 0.2 Design generation over the shared ComfyUI image job."""

from h3_app.errors import H3Error
from h3_app.progress import no_progress
from h3_app.workflows.ming_image import (
    build_ming_image_graph,
    ming_image_model_keys,
    validate_ming_image_inputs,
)
from h3_models import MODEL_SPECS

from .checks import check_image_dimensions, check_seed, whole_number
from .image_jobs import ImageEngine, PreparedImage, output_naming, run_image_job


def validate_ming_image(request):
    check_seed(request.seed)
    check_image_dimensions(request)
    whole_number(request.steps, 1, 50, "Steps")
    try:
        validate_ming_image_inputs(request.model_choice, request.text_encoder_choice, request.prompt, request.steps)
    except ValueError as exc:
        raise H3Error(str(exc)) from exc


def _prepare(request, values, info, runtime):
    graph = build_ming_image_graph(**values, **output_naming())
    keys = ming_image_model_keys(request.model_choice, request.text_encoder_choice)
    return PreparedImage(graph, keys, {
        "model": MODEL_SPECS[keys[0]].local_name,
        "text_encoder": MODEL_SPECS[keys[1]].local_name,
    })


ENGINE = ImageEngine("Ming-Image 0.2 Design", "qwen_image", validate_ming_image, _prepare)


def generate_ming_image(request, services, runtime, *, progress=no_progress):
    return run_image_job(ENGINE, request, services, runtime, progress=progress)
