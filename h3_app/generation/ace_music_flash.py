"""ACE Music V1 Flash generation orchestration over the shared ComfyUI queue."""

from __future__ import annotations

from dataclasses import asdict
import random
import time
from typing import Iterator
import uuid

from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.jobs import CURRENT_JOB, record_failure, variant_seed
from h3_app.media_tools import probe_audio_seconds
from h3_app.progress import ProgressCallback, no_progress
from h3_app.provenance import write_score, write_snapshot
from h3_app.song_brief import take_note
from h3_app.status import StageTimings, progress_status
from h3_app.workflows.ace_music_flash import (
    build_ace_music_flash_graph,
    planned_score,
    required_ace_music_flash_nodes,
)

from .requests import AceMusicFlashRequest
from .results import GenerationUpdate
from .services import GenerationServices


def generate_ace_music_flash(
    request: AceMusicFlashRequest,
    services: GenerationServices,
    runtime: RuntimeConfig,
    *,
    progress: ProgressCallback = no_progress,
) -> Iterator[GenerationUpdate]:
    """Run ACE Music V1 Flash through ComfyUI and resolve its saved audio output."""
    del runtime
    snapshot_values = {
        key: value
        for key, value in asdict(request).items()
        if key not in {"caption", "lyrics", "abc"}
    }
    started = time.monotonic()
    timings = StageTimings("ACE Music V1 Flash generation", started, "Preparing request")
    queued_at = time.time()
    try:
        services.models.unload_prompt_rewriter()
        yield GenerationUpdate(
            None, progress_status("Validating ACE Music V1 Flash request", started=started)
        )
        caption = str(request.caption or "").strip()
        lyrics = str(request.lyrics or "").strip()
        if not caption:
            raise H3Error("An ACE Music V1 Flash music description is required.")
        if request.mode not in {"abc", "off"}:
            raise H3Error("ACE Music V1 Flash score mode must be abc or off.")
        if not 0.08 <= float(request.max_duration) <= 600:
            raise H3Error("Maximum duration must be between 0.08 and 600 seconds.")
        if not 1 <= int(request.steps) <= 100:
            raise H3Error("Sampling steps must be between 1 and 100.")
        if not 0 <= float(request.cfg) <= 20:
            raise H3Error("Diffusion CFG must be between 0 and 20.")
        if not 1 <= int(request.loop_depth) <= 20:
            raise H3Error("Loop depth must be between 1 and 20.")
        if (
            not 0.05 <= float(request.temperature) <= 2.0
            or not 0.01 <= float(request.top_p) <= 1.0
        ):
            raise H3Error("Music temperature must be 0.05–2.0 and top-p must be in [0.01, 1].")
        if not 1 <= int(request.top_k) <= 1000:
            raise H3Error("Music top-k must be between 1 and 1000.")
        if not 1.0 <= float(request.repetition_penalty) <= 2.0:
            raise H3Error("Music repetition penalty must be between 1.0 and 2.0.")
        if not 0 <= int(request.penalty_window) <= 100:
            raise H3Error("Music penalty window must be between 0 and 100.")
        if not 1 <= int(request.max_abc_tokens) <= 8192:
            raise H3Error("Maximum ABC tokens must be between 1 and 8192.")
        if (
            not 0.05 <= float(request.abc_temperature) <= 2.0
            or not 0.01 <= float(request.abc_top_p) <= 1.0
        ):
            raise H3Error("ABC temperature must be 0.05–2.0 and top-p must be in [0.01, 1].")
        if not 1 <= int(request.abc_top_k) <= 1000:
            raise H3Error("ABC top-k must be between 1 and 1000.")
        if not 1.0 <= float(request.abc_repetition_penalty) <= 2.0:
            raise H3Error("ABC repetition penalty must be between 1.0 and 2.0.")
        if not 0 <= int(request.abc_penalty_window) <= 100:
            raise H3Error("ABC penalty window must be between 0 and 100.")

        actual_seed = variant_seed(
            (CURRENT_JOB.get().variant if CURRENT_JOB.get() else 0),
            lambda: (
                random.randrange(0, 2**63 - 1)
                if int(request.seed) < 0
                else int(request.seed)
            ),
        )

        missing_files = services.models.missing_ace_music_flash_model_names(request.model_choice)
        if missing_files:
            yield GenerationUpdate(
                None,
                progress_status(
                    "Downloading ACE Music V1 Flash checkpoint on demand",
                    started=started,
                    detail=", ".join(missing_files),
                ),
            )
        services.models.ensure_ace_music_flash_models(request.model_choice)
        generate_abc = request.mode == "abc" and not str(request.abc or "").strip()
        available = set(services.execution.object_info())
        missing_nodes = (
            required_ace_music_flash_nodes(
                tiled_decode=bool(request.tiled_decode), generate_abc=generate_abc
            )
            - available
        )
        if missing_nodes:
            raise H3Error(
                "ACE Music V1 Flash requires a newer ComfyUI build with native ACE Music Flash nodes; "
                "missing nodes: " + ", ".join(sorted(missing_nodes))
            )
        graph = build_ace_music_flash_graph(
            model_choice=request.model_choice,
            caption=caption,
            lyrics=lyrics,
            abc=str(request.abc or "").strip(),
            mode=str(request.mode),
            max_duration=float(request.max_duration),
            seed=actual_seed,
            steps=int(request.steps),
            cfg=float(request.cfg),
            loop_depth=int(request.loop_depth),
            temperature=float(request.temperature),
            top_p=float(request.top_p),
            top_k=int(request.top_k),
            repetition_penalty=float(request.repetition_penalty),
            penalty_window=int(request.penalty_window),
            max_abc_tokens=int(request.max_abc_tokens),
            abc_temperature=float(request.abc_temperature),
            abc_top_p=float(request.abc_top_p),
            abc_top_k=int(request.abc_top_k),
            abc_repetition_penalty=float(request.abc_repetition_penalty),
            abc_penalty_window=int(request.abc_penalty_window),
            tiled_decode=bool(request.tiled_decode),
        )
        prompt_id = services.execution.submit_prompt(graph, str(uuid.uuid4()))
        timings.label = f"ACE Music V1 Flash job {prompt_id}"
        timings.transition("Waiting for ComfyUI")
        yield GenerationUpdate(
            None,
            f"Queued ACE Music V1 Flash job {prompt_id} · seed {actual_seed} · "
            f"up to {float(request.max_duration):g}s · {request.model_choice}",
        )
        for (
            stage,
            completed_nodes,
            total_nodes,
            step,
            step_total,
        ) in services.execution.poll_comfy_progress(prompt_id, graph):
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
                        int(request.steps) if stage == "Generating ACE Music V1 Flash audio" else None
                    ),
                    detail=f"ACE Music V1 Flash job {prompt_id}",
                ),
            )
        timings.transition("Locating generated output")
        history = services.execution.wait_for_history(prompt_id)
        result = services.media.resolve_audio_output(history, queued_at)
        snapshot_values.update(seed=actual_seed)
        seconds = probe_audio_seconds(result)
        write_snapshot(
            result,
            {
                "job_id": prompt_id,
                "family": "ACE Music V1 Flash",
                "settings": snapshot_values,
                "audio_seconds": seconds,
            },
        )
        score = (
            planned_score(graph, history)
            if generate_abc
            else ("" if request.mode == "off" else str(request.abc or "").strip())
        )
        if score:
            write_score(result, score)
        note = take_note(seconds, float(request.max_duration))
        finished_at = time.monotonic()
        elapsed = finished_at - started
        timing_summary = timings.summary(now=finished_at)
        progress(1, desc="Complete")
        yield GenerationUpdate(
            str(result),
            f"ACE Music V1 Flash completed in {elapsed:.1f}s · output {result.name} · "
            f"seed {actual_seed}"
            + (" · score saved in the Score tab" if score else "")
            + (f"\n{note}" if note else "")
            + f"\n\n{timing_summary}",
        )
    except Exception as exc:
        record_failure(exc)
        yield GenerationUpdate(None, f"Error: {exc}\n\n{timings.summary()}")
    finally:
        timings.finish()
