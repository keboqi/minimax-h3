"""Official image jobs, independent of the video request's reference slots and settings."""

from dataclasses import asdict, dataclass
from pathlib import Path
import random
import time

from h3_app.errors import H3Error
from h3_app.jobs import CURRENT_JOB, record_failure, variant_seed
from h3_app.progress import no_progress
from h3_app.provenance import write_snapshot
from h3_app.status import StageTimings
from h3_app.tela_sidecar import (
    build_h3_image_tela_command,
    describe_h3_image_backend_routing,
    shared_tela_server,
)
from h3_app.workflows.h3_image import H3_IMAGE_KEYS, build_h3_image_graph
from h3_app.h3_image import (H3_IMAGE_OFFICIAL, H3_IMAGE_MAX_REFERENCES,
                             h3_image_prompt_path, validate_h3_image_canvas)
from h3_app.prompt_writers.common import read_system_prompt

from .checks import check_seed
from .image_jobs import PRIVATE_FIELDS, ImageEngine, PreparedImage, output_naming, run_image_job
from .results import GenerationUpdate


@dataclass(frozen=True)
class H3ImageRequest:
    prompt: str
    width: int = 4096
    height: int = 4096
    seed: int = -1
    reference_images: tuple[str, ...] = ()
    expand_prompt: bool = True


def validate_h3_image(request):
    if not request.prompt.strip():
        raise H3Error("Write an image prompt or edit instruction.")
    check_seed(request.seed)
    validate_h3_image_canvas(request.width, request.height)
    if len(request.reference_images) > H3_IMAGE_MAX_REFERENCES:
        raise H3Error("MiniMax H3 Image supports at most sixteen images.")


def _h3_image_tela_output_path(runtime, stamp: str, nonce: str) -> Path:
    subdir = getattr(runtime, "image_staging_subdir", "")
    base = Path(runtime.output_dir) / "h3" / "image_staging"
    if subdir:
        base = base / subdir
    return (base / f"h3image_{stamp}_{nonce}.png").resolve()


def _generate_h3_image_tela(request, services, runtime, *, progress=no_progress):
    family = H3_IMAGE_OFFICIAL
    started = time.monotonic()
    timings = StageTimings(family, started, "Validating request")
    try:
        validate_h3_image(request)
        job = CURRENT_JOB.get()
        seed = variant_seed(
            job.variant if job else 0,
            lambda: random.randrange(2**31 - 1) if request.seed < 0 else int(request.seed),
        )
        services.models.unload_prompt_rewriter()
        yield GenerationUpdate(None, f"Preparing {family} models for Tela; missing weights download on first use.")
        services.models.ensure_model_keys(H3_IMAGE_KEYS)
        naming = output_naming()
        target_path = _h3_image_tela_output_path(runtime, naming["output_stamp"], naming["output_nonce"])
        ref_paths = tuple(Path(path).resolve() for path in request.reference_images)
        result = yield from shared_tela_server(runtime).run_cli_render(
            lambda binary, pending: build_h3_image_tela_command(
                binary,
                runtime,
                prompt=request.prompt,
                width=int(request.width),
                height=int(request.height),
                seed=seed,
                reference_paths=ref_paths,
                output_path=pending,
            ),
            target_path,
            stage_label=f"Generating {family} (Tela)",
            detail=f"{int(request.width)}×{int(request.height)} · 6 steps · seed {seed}",
            started=started,
            timings=timings,
            progress=progress,
            unload_prompt_rewriter=services.models.unload_prompt_rewriter,
        )
        values = {**asdict(request), "seed": seed}
        settings = {key: value for key, value in values.items() if key not in PRIVATE_FIELDS}
        settings.update({
            "backend": "tela",
            "engine": H3_IMAGE_OFFICIAL,
            "steps": 6,
            "sampler": "euler",
            "scheduler": "simple",
            "cfg": 1.0,
            "reference_count": len(request.reference_images),
        })
        job_id = f"tela_h3image_{naming['output_nonce']}"
        write_snapshot(result, {"job_id": job_id, "family": family, "backend": "tela", "settings": settings})
        progress(1, desc="Complete")
        yield GenerationUpdate([str(result)], f"{family} complete (Tela) · seed {seed}\n\n{timings.summary()}")
    except Exception as exc:
        record_failure(exc)
        yield GenerationUpdate(None, f"Error: {exc}\n\n{timings.summary()}")
    finally:
        timings.finish()


def generate_h3_image(request, services, runtime, *, progress=no_progress):
    routing = describe_h3_image_backend_routing(request, runtime)
    if routing["blocked"]:
        exc = H3Error(routing["reason"])
        record_failure(exc)
        yield GenerationUpdate(None, f"Error: {exc}")
        return
    if routing["active_backend"] == "tela":
        yield from _generate_h3_image_tela(request, services, runtime, progress=progress)
        return

    def prepare(request, values, info, runtime):
        values["reference_images"] = tuple(services.media.stage_file(path, "h3_images")
                                           for path in request.reference_images)
        system_prompt = None
        if request.expand_prompt:
            editing = bool(request.reference_images)
            target = "MiniMax H3 Image edit" if editing else "MiniMax H3 Image"
            path = getattr(runtime, "prompt_systems", {}).get(target, h3_image_prompt_path(editing))
            system_prompt = read_system_prompt(path, target)
        graph = build_h3_image_graph(**values, system_prompt=system_prompt, **output_naming())
        keys = H3_IMAGE_KEYS + (("h3_image_upsampler",) if request.expand_prompt else ())
        return PreparedImage(graph, keys, {
            "backend": H3_IMAGE_OFFICIAL, "steps": 6, "sampler": "euler", "scheduler": "simple",
            "cfg": 1.0, "reference_count": len(request.reference_images),
        })

    engine = ImageEngine(H3_IMAGE_OFFICIAL, "minimax", validate_h3_image, prepare)
    yield from run_image_job(engine, request, services, runtime, progress=progress)


def generate_h3_image_from_h3(request, services, runtime, *, progress=no_progress):
    """Legacy Image result format defaults to the official backend too."""
    from h3_app.jobs import record_failure
    from .ph3_image import image_references
    from .results import GenerationUpdate

    try:
        references = image_references(request.media, label=H3_IMAGE_OFFICIAL)
        plan = services.policy.resolve_request_settings(request.values())
        if plan.issues:
            raise H3Error(" ".join(plan.issues))
        output = plan.effective.output
        image = H3ImageRequest(request.media.prompt, output.width, output.height, output.seed, references)
        yield from generate_h3_image(image, services, runtime, progress=progress)
    except Exception as exc:
        record_failure(exc)
        yield GenerationUpdate(None, f"Error: {exc}")
