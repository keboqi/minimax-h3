"""H3 finish video phase."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Generator

from h3_app.catalog import (
    COMFY_UPSCALE_OPTIONS,
    H3_REGENERATE_MODELS,
    LTX25_TILED_UPSCALE,
    RECAVSR_OPTIONS,
    RELAYVSR_OPTIONS,
    SEEDVR2_UPSCALE,
)
from h3_app.policy import upscale_target_dimensions
from h3_app.progress import ProgressCallback
from h3_app.jobs import CURRENT_JOB, record_failure
from h3_app.provenance import write_snapshot
from h3_app.status import StageTimings, progress_status
from h3_app.tela_sidecar import (
    build_upscaler_tela_command,
    can_route_upscaler_to_tela,
    shared_tela_server,
)
from h3_app.workflows.recavsr import check_recavsr_size, recavsr_model_keys
from h3_app.workflows.relayvsr import check_relayvsr_size, relayvsr_model_keys

from .preparation import PreparedH3
from .requests import H3Request
from .results import GenerationUpdate
from .services import GenerationServices

# H3FaceTrackCrop's wording when a clip has nothing to track.
NO_FACE_ERROR = "No face detected in any frame"


def make_finishing_retry(
    request, prepared, services, execution_snapshot, raw_source=None, output_prefix=None, runtime=None,
):
    """Start at finishing using the retained source and resolved model policy.

    A retained clip other than ``raw_source`` already has its faces refined.
    """
    saved_request = request.copy()

    def finish_again(retained_source, _request):
        job = CURRENT_JOB.get()
        if job is not None:
            job.state = "finishing"
            job.stage = "Finishing retained H3 source"
            job.variant_seeds[job.variant] = prepared.actual_seed
        started = time.monotonic()
        timings = StageTimings(
            "H3 finishing retry", started, "Finishing retained source"
        )
        source = Path(retained_source)
        try:
            result = yield from finish_video(
                saved_request,
                prepared,
                services,
                source,
                uuid.uuid4().hex,
                started,
                timings,
                lambda *args, **kwargs: None,
                face_refined=raw_source is not None and source != Path(raw_source),
                output_prefix=output_prefix,
                runtime=runtime,
            )
            write_snapshot(result, execution_snapshot)
            yield GenerationUpdate(
                str(result), "Finishing completed from retained H3 source."
            )
        except Exception as exc:
            record_failure(exc)
            yield GenerationUpdate(
                str(source),
                f"Finishing failed: {exc}. The H3 source remains available.",
            )
        finally:
            timings.finish()

    return finish_again


def refine_faces(
    request: H3Request,
    prepared: PreparedH3,
    services: GenerationServices,
    source: Path,
    client_id: str,
    started: float,
    timings: StageTimings,
    progress: ProgressCallback,
    output_prefix: str | None = None,
) -> Generator[GenerationUpdate, None, Path]:
    """Re-render the largest face and return the new clip, or the source if none is found."""
    job = CURRENT_JOB.get()
    timings.transition("Refining faces")
    yield GenerationUpdate(None, progress_status("Checking face refine models", started=started))
    downloaded = [
        services.models.ensure_model_keys(("face_yolov8m",)),
        services.models.ensure_base_video_vae(prepared.models),
    ]
    if any(downloaded):
        yield GenerationUpdate(None, progress_status("Face refine models downloaded", started=started))
    metadata = services.media.probe_video_metadata(source)
    graph = services.workflows.build_face_refine_graph(
        source_video=services.media.stage_file(str(source), "h3_face_refine"),
        seed=prepared.actual_seed,
        models=prepared.models,
        prompt=request.media.prompt,
        fps=metadata.fps,
        strength=request.finishing.face_refine_strength,
        refinement={**request.values(), "_source_duration": metadata.duration},
        output_nonce=client_id,
        output_prefix=f"{output_prefix}_face" if output_prefix else None,
    )
    queued_at = time.time()
    prompt_id = services.execution.submit_prompt(graph, client_id)
    try:
        for stage, completed, total, step, step_total in services.execution.poll_comfy_progress(
            prompt_id, graph
        ):
            if stage == "Generating video and audio":
                stage = "Refining faces"
            timings.transition(stage)
            if step is not None and step_total:
                progress((step, step_total), desc=stage)
            elif total:
                progress((completed, total), desc=stage)
            yield GenerationUpdate(None, progress_status(
                stage, started=started, completed_nodes=completed, total_nodes=total,
                step=step, step_total=step_total,
                configured_steps=prepared.plan.effective.sampling.steps if step is not None else None,
                detail=f"Face refine job `{prompt_id}`",
            ))
        refined = services.media.resolve_output(
            services.execution.wait_for_history(prompt_id), queued_at
        )
    except Exception as exc:
        if NO_FACE_ERROR not in str(exc):
            raise
    else:
        # A later failure keeps this clip, so a retry doesn't repeat the pass.
        if job is not None:
            job.recoverable_sources[job.variant] = str(refined)
            job.persist()
        return refined
    if job is not None:
        job.settle_prompt(prompt_id)
    yield GenerationUpdate(None, progress_status(
        "Face refine found no face; keeping the clip as generated", started=started,
    ))
    return source


def finish_video(
    request: H3Request,
    prepared: PreparedH3,
    services: GenerationServices,
    source: Path,
    client_id: str,
    started: float,
    timings: StageTimings,
    progress: ProgressCallback,
    *,
    face_refined: bool = False,
    output_prefix: str | None = None,
    runtime=None,
) -> Generator[GenerationUpdate, None, Path]:
    """``output_prefix`` is where the take was saved; the face pass saves beside it."""
    if request.finishing.face_refine and not face_refined:
        source = yield from refine_faces(
            request, prepared, services, source, client_id, started, timings, progress,
            output_prefix=output_prefix,
        )
    if request.finishing.postprocess in COMFY_UPSCALE_OPTIONS:
        option = request.finishing.postprocess
        metadata = services.media.probe_video_metadata(source)
        if option in RECAVSR_OPTIONS:
            check_recavsr_size(option, metadata.width, metadata.height)
            scale = RECAVSR_OPTIONS[option]
            target_width, target_height = metadata.width * scale, metadata.height * scale
        elif option in RELAYVSR_OPTIONS:
            check_relayvsr_size(option, metadata.width, metadata.height)
            scale = RELAYVSR_OPTIONS[option]
            target_width, target_height = metadata.width * scale, metadata.height * scale
        else:
            target_width, target_height = upscale_target_dimensions(
                metadata.width, metadata.height, request.finishing.upscale_resolution
            )
        if option in RECAVSR_OPTIONS:
            stage_bucket = "recavsr_upscale"
            yield GenerationUpdate(None, progress_status(f"Checking {option} models", started=started))
            downloaded = services.models.ensure_model_keys(recavsr_model_keys(option))
        elif option in RELAYVSR_OPTIONS:
            stage_bucket = "relayvsr_upscale"
            yield GenerationUpdate(None, progress_status(f"Checking {option} models", started=started))
            downloaded = services.models.ensure_model_keys(relayvsr_model_keys(option))
        elif option in H3_REGENERATE_MODELS:
            stage_bucket = "h3_regenerate"
            yield GenerationUpdate(None, progress_status(
                f"Checking {request.finishing.postprocess} models", started=started,
            ))
            downloaded = services.models.ensure_h3_regenerate_models(
                prepared.models, request.finishing.postprocess,
            )
        elif request.finishing.postprocess == SEEDVR2_UPSCALE:
            model_status = f"SeedVR2 {request.finishing.seedvr2_model}"
            stage_bucket = "seedvr2_upscale"
            yield GenerationUpdate(
                None,
                progress_status(f"Checking {model_status} models", started=started),
            )
            downloaded = services.models.ensure_seedvr2_upscale_models(
                prepared.models, request.finishing.seedvr2_model
            )
        else:
            model_status = f"{request.finishing.postprocess} with {request.finishing.ltx25_model}"
            stage_bucket = "ltx25_upscale"
            yield GenerationUpdate(
                None,
                progress_status(f"Checking {model_status} models", started=started),
            )
            downloaded = services.models.ensure_ltx25_upscale_models(
                request.finishing.ltx25_model, option=request.finishing.postprocess
            )

        if downloaded:
            yield GenerationUpdate(
                None,
                progress_status(
                    f"{request.finishing.postprocess} models downloaded",
                    started=started,
                ),
            )
        if runtime is not None and can_route_upscaler_to_tela(
            option, runtime, seedvr2_model=request.finishing.seedvr2_model,
        )[0]:
            subdir = "relayvsr" if option in RELAYVSR_OPTIONS else "seedvr2"
            token = (client_id or uuid.uuid4().hex)[:8]
            target_mp4 = (Path(runtime.output_dir) / subdir / f"upscale_{int(time.time())}_{token}.mp4").resolve()
            scale_factor = (
                RELAYVSR_OPTIONS[option]
                if option in RELAYVSR_OPTIONS
                else max(1.0, round(max(target_width / max(1, metadata.width), target_height / max(1, metadata.height)), 2))
            )
            result = yield from shared_tela_server(runtime).run_cli_render(
                lambda binary, pending: build_upscaler_tela_command(
                    binary,
                    runtime,
                    option=option,
                    source_path=source,
                    output_path=pending,
                    seed=prepared.actual_seed,
                    scale=scale_factor,
                    seedvr2_model=request.finishing.seedvr2_model,
                    is_image=False,
                ),
                target_mp4,
                stage_label=f"Upscaling with {option} (Tela)",
                detail=f"{target_width}×{target_height}",
                started=started,
                timings=timings,
                progress=progress,
            )
            return result

        # Narrative prompts can stamp subjects into each spatial tile.
        upscale_prompt = (
            ""
            if request.finishing.postprocess == LTX25_TILED_UPSCALE
            else request.media.prompt
        )
        staged_source = services.media.stage_file(str(source), stage_bucket)
        unload_h3_before_upscale = bool(request.finishing.upscale_force_offload)
        if unload_h3_before_upscale:
            progress(0, desc="Unloading H3 models")
            yield GenerationUpdate(
                None,
                progress_status(
                    f"Unloading H3 models before {request.finishing.postprocess}",
                    started=started,
                ),
            )
            services.models.unload_comfy_models()

        upscale_graph, configured_upscale_steps = (
            services.workflows.build_upscale_graph(
                option=request.finishing.postprocess,
                source_video=staged_source,
                seed=prepared.actual_seed,
                models=prepared.models,
                seedvr2_model=request.finishing.seedvr2_model,
                ltx25_model=request.finishing.ltx25_model,
                prompt=upscale_prompt,
                width=prepared.resolved_width,
                height=prepared.resolved_height,
                target_width=target_width,
                target_height=target_height,
                fps=metadata.fps,
                **({"output_nonce": client_id} if option in RECAVSR_OPTIONS else {}),
            )
        )

        upscale_queued_at = time.time()
        upscale_prompt_id = services.execution.submit_prompt(
            upscale_graph, client_id
        )
        unload_note = (
            "H3 unload enabled"
            if unload_h3_before_upscale
            else "automatic residency"
        )
        yield GenerationUpdate(
            None,
            progress_status(
                f"{request.finishing.postprocess} queued",
                started=started,
                detail=(
                    f"Job `{upscale_prompt_id}` · {target_width}×"
                    f"{target_height} · {unload_note}"
                ),
            ),
        )
        upscale_updates = services.execution.poll_comfy_progress(
            upscale_prompt_id, upscale_graph
        )
        for (
            stage,
            completed_nodes,
            total_nodes,
            step,
            step_total,
        ) in upscale_updates:
            if stage == "Generating video and audio":
                stage = f"Upscaling with {request.finishing.postprocess}"
            timings.transition(stage)
            if step is not None and step_total:
                progress((step, step_total), desc=stage)
            elif total_nodes:
                progress((completed_nodes, total_nodes), desc=stage)
            yield GenerationUpdate(
                None,
                progress_status(
                    stage,
                    started=started,
                    completed_nodes=completed_nodes,
                    total_nodes=total_nodes,
                    step=step,
                    step_total=step_total,
                    configured_steps=(
                        configured_upscale_steps if step is not None else None
                    ),
                    detail=f"Upscale job `{upscale_prompt_id}`",
                ),
            )
        upscale_history = services.execution.wait_for_history(upscale_prompt_id)
        result = services.media.resolve_output(upscale_history, upscale_queued_at)
    else:
        if request.finishing.postprocess != "None":
            timings.transition(f"Applying {request.finishing.postprocess}")
        result = services.media.postprocess_video(
            source, request.finishing.postprocess
        )

    return result
