"""Ideogram 4.6 Dev generation and editing over the shared ComfyUI image job."""

from dataclasses import asdict
from pathlib import Path
import random
import time
import uuid

from h3_app.catalog import QWEN_EDIT_SIZE_MANUAL
from h3_app.errors import H3Error
from h3_app.jobs import CURRENT_JOB, record_failure, variant_seed
from h3_app.progress import no_progress
from h3_app.provenance import write_snapshot
from h3_app.status import StageTimings
from h3_app.tela_sidecar import (
    build_ideogram46_tela_command,
    describe_ideogram46_backend_routing,
    shared_tela_server,
)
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
from .image_jobs import (
    PRIVATE_FIELDS,
    ImageEngine,
    PreparedImage,
    aspect_edit_dimensions,
    output_naming,
    run_image_job,
)
from .qwen import first_reference_dimensions
from .results import GenerationUpdate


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


def _resolve_ref_path(raw, runtime) -> Path:
    candidate = Path(str(raw))
    if candidate.is_absolute():
        return candidate
    input_dir = getattr(runtime, "input_dir", None)
    if input_dir is not None:
        staged = Path(input_dir) / candidate
        if staged.is_file():
            return staged.resolve()
    return candidate.resolve()


def _ideogram46_tela_output_path(runtime, stamp: str, nonce: str) -> Path:
    subdir = getattr(runtime, "image_staging_subdir", "")
    if subdir:
        return (Path(runtime.output_dir) / "h3" / "image_staging" / subdir / f"ideogram46_{stamp}_{nonce}.png").resolve()
    return (Path(runtime.output_dir) / "h3" / f"ideogram46_{stamp}_{nonce}.png").resolve()


def _generate_ideogram46_tela(request, services, runtime, *, progress=no_progress):
    family = ENGINE.family
    started = time.monotonic()
    timings = StageTimings(family, started, "Validating request")
    try:
        validate_ideogram46(request)
        job = CURRENT_JOB.get()
        seed = variant_seed(
            job.variant if job else 0,
            lambda: random.randrange(2**31 - 1) if request.seed < 0 else int(request.seed),
        )
        width, height = resolve_ideogram46_dimensions(
            request,
            input_dir=getattr(runtime, "input_dir", None),
        )
        keys = ideogram46_model_keys(
            request.model_choice,
            request.text_encoder_choice,
            magic_prompt=False,
            turbo_2step=request.turbo_2step,
            turbo_3step=request.turbo_3step,
        )
        model_key, text_encoder_key = keys[0], keys[1]
        lora_keys = tuple(keys[3:])
        effective_steps = 3 if request.turbo_3step else (2 if request.turbo_2step else int(request.steps))
        services.models.unload_prompt_rewriter()
        yield GenerationUpdate(None, f"Preparing {family} models for Tela; missing weights download on first use.")
        services.models.ensure_model_keys(keys)
        naming = output_naming()
        target_path = _ideogram46_tela_output_path(runtime, naming["output_stamp"], naming["output_nonce"])
        ref_paths = tuple(_resolve_ref_path(ref, runtime) for ref in request.reference_images)
        result = yield from shared_tela_server(runtime).run_cli_render(
            lambda binary, pending: build_ideogram46_tela_command(
                binary,
                runtime,
                prompt=request.prompt,
                model_key=model_key,
                text_encoder_key=text_encoder_key,
                width=width,
                height=height,
                seed=seed,
                steps=effective_steps,
                reference_paths=ref_paths,
                snapback=bool(request.snapback),
                lora_keys=lora_keys,
                output_path=pending,
            ),
            target_path,
            stage_label=f"Generating {family} (Tela)",
            detail=f"{width}×{height} · {effective_steps} steps · seed {seed}",
            started=started,
            timings=timings,
            progress=progress,
            unload_prompt_rewriter=services.models.unload_prompt_rewriter,
        )
        values = {**asdict(request), "seed": seed, "width": width, "height": height}
        settings = {key: value for key, value in values.items() if key not in PRIVATE_FIELDS}
        settings.update({
            "backend": "tela",
            "reference_count": len(request.reference_images),
            "text_encoder": MODEL_SPECS[text_encoder_key].local_name,
            "magic_prompt": False,
            "snapback": bool(request.snapback and request.reference_images),
            "turbo_2step": bool(request.turbo_2step),
            "turbo_3step": bool(request.turbo_3step),
            "steps": effective_steps,
        })
        job_id = f"tela_ideogram46_{naming['output_nonce']}"
        write_snapshot(result, {"job_id": job_id, "family": family, "backend": "tela", "settings": settings})
        progress(1, desc="Complete")
        yield GenerationUpdate([str(result)], f"{family} complete (Tela) · seed {seed}\n\n{timings.summary()}")
    except Exception as exc:
        record_failure(exc)
        yield GenerationUpdate(None, f"Error: {exc}\n\n{timings.summary()}")
    finally:
        timings.finish()


def _blocked_ideogram46(reason: str):
    exc = H3Error(reason)
    record_failure(exc)
    yield GenerationUpdate(None, f"Error: {exc}")


def generate_ideogram46(request, services, runtime, *, progress=no_progress):
    routing = describe_ideogram46_backend_routing(request, runtime)
    if routing["blocked"]:
        return _blocked_ideogram46(routing["reason"])
    if routing["active_backend"] == "tela":
        return _generate_ideogram46_tela(request, services, runtime, progress=progress)
    return run_image_job(ENGINE, request, services, runtime, progress=progress)
