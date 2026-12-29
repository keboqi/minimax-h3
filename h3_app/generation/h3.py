"""H3 request orchestration."""

from __future__ import annotations

from h3_app.jobs import CURRENT_JOB, record_failure

import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Iterator, Mapping

from h3_app.config import RuntimeConfig
from h3_app.contracts import GENERATION_FIELDS
from h3_app.progress import ProgressCallback, no_progress
from h3_app.provenance import write_snapshot
from h3_app.status import StageTimings, progress_status
from h3_models import MODEL_SPECS, PROFILE_MODEL_KEYS, is_baked_turbo_profile
from h3_app.catalog import (
    temporal_upscaler_key,
    BUILTIN_TURBO,
    DEFAULT_PRESET,
    H3_REGENERATE_MODELS,
    LIGHTX2V_FUSION_TURBO_SETTINGS,
    PIKA_FLEX,
    PIKA_FLEX_SIGMAS,
    STORYBOARD_NODES,
)
from h3_app.errors import H3Error
from h3_app.policy import is_builtin_turbo_variant, turbo_sampler_name, turbo_sigma_shifts
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only
from h3_app.media import history_output_candidates
from h3_app.remake import REMAKE_NODES, STEPS as REMAKE_STEPS, RemakeGraph
from h3_app.tela_sidecar import (
    build_tela_render_plan,
    can_route_to_tela,
    describe_h3_backend_routing,
    resolve_tela_checkpoint_key,
    resolve_tela_text_quant,
    resolve_tela_video_vae_keys,
    shared_tela_server,
)

from .construct_graph import StoryboardGraph, construct_graph
from .finish_video import finish_video, make_finishing_retry
from .preparation import prepare_h3
from .requests import H3Request
from .results import GenerationUpdate
from .services import GenerationServices


def pika_sampling_profile(mode: str, adapter: str) -> dict[str, Any]:
    """Provenance for a Pika run; upstream identity only for the pinned file."""
    reference = str(mode).strip().lower() == "reference media"
    spec = MODEL_SPECS["pika_flex_ref2va_lora" if reference else "pika_flex_fl2va_lora"]
    # A configured replacement file is not the pinned upstream artifact.
    pinned = adapter == spec.local_name
    return {
        "name": PIKA_FLEX,
        "sampler": "lcm",
        "sigmas": [float(value) for value in PIKA_FLEX_SIGMAS.split(",")],
        "video_shift": 12.0, "audio_shift": 3.0,
        "steps": 6, "strength": 1.0,
        "adapter": adapter,
        "repo_id": spec.repo_id if pinned else None,
        "revision": spec.revision if pinned else None,
        "sha256": spec.expected_sha256 if pinned else None,
    }


def lightx2v_fusion_sampling_profile(variant: str, adapter: str, steps: int) -> dict[str, Any]:
    """Provenance for a LightX2V Turbo Fusion run; upstream identity only for the pinned file."""
    spec = MODEL_SPECS[LIGHTX2V_FUSION_TURBO_SETTINGS[variant].lora_attr]
    pinned = adapter == spec.local_name
    return {
        "name": variant,
        "sampler": "euler",
        "video_shift": 12.0, "audio_shift": 3.0,
        "steps": int(steps), "strength": 1.0,
        "adapter": adapter,
        "repo_id": spec.repo_id if pinned else None,
        "revision": spec.revision if pinned else None,
        "sha256": spec.expected_sha256 if pinned else None,
    }


def builtin_turbo_sampling_profile(model_filename: str, steps: int, scheduler: str) -> dict[str, Any]:
    """Provenance for a fused built-in Turbo base checkpoint; upstream identity only for the pinned file."""
    specs = (MODEL_SPECS[key] for key in PROFILE_MODEL_KEYS["10eros"])
    spec = next((spec for spec in specs if model_filename == spec.local_name), None)
    video_shift, audio_shift = turbo_sigma_shifts(BUILTIN_TURBO, None) or (12.0, 3.0)
    return {
        "name": BUILTIN_TURBO,
        "sampler": turbo_sampler_name(BUILTIN_TURBO, None),
        "scheduler": str(scheduler),
        "video_shift": video_shift, "audio_shift": audio_shift,
        "steps": int(steps),
        "adapter": None,
        "base_model": model_filename,
        "repo_id": spec.repo_id if spec else None,
        "revision": spec.revision if spec else None,
        "sha256": spec.expected_sha256 if spec else None,
    }


def _storyboard_latents(runtime: RuntimeConfig, history: Mapping[str, Any]) -> dict[str, str]:
    """Output-relative paths of a take's saved latents, by role."""
    found = {}
    for path in history_output_candidates(
        runtime.output_dir, dict(history), frozenset({".safetensors"})
    ):
        relative = path.relative_to(runtime.output_dir.resolve()).as_posix()
        # H3SaveAVLatent names stage-one files "<prefix>_stage1_<counter>_.safetensors".
        found["stage_latent" if "_stage1_" in path.name else "latent"] = relative
    if "latent" not in found:
        raise H3Error("The take finished, but its latent wasn't saved, so later scenes can't continue from it.")
    return found


def generate(
    request: H3Request,
    services: GenerationServices,
    runtime: RuntimeConfig,
    *,
    run_context: Mapping[str, Any],
    progress: ProgressCallback = no_progress,
    storyboard: StoryboardGraph | None = None,
    storyboard_outputs: dict[str, str] | None = None,
    remake: RemakeGraph | None = None,
) -> Iterator[GenerationUpdate]:
    """``storyboard`` makes this a storyboard take; its saved latents land in ``storyboard_outputs``.

    ``remake`` runs Viggle Remake on the same model stack, attention, memory and finishing settings.
    """
    if is_cpu_only():
        record_failure(H3Error(CPU_ONLY_MESSAGE))
        yield GenerationUpdate(None, f"Error: {CPU_ONLY_MESSAGE}")
        return
    if str(request.output.result_format).strip().lower() == "image":
        from .h3_image import generate_h3_image_from_h3

        yield from generate_h3_image_from_h3(request, services, runtime, progress=progress)
        return
    requested_values = request.values()
    requested_values.update(run_context)
    request = request.copy()
    started = time.monotonic()
    timings = StageTimings("H3 generation", started, "Preparing request")
    queued_at = time.time()
    fallback_video: Path | None = None
    try:
        if remake is not None and is_baked_turbo_profile(request.sampling.model_profile):
            raise H3Error(
                "Viggle Remake requires a non-turbo base model (Original, Speed, Quality, or Singularity). "
                "Switch Base model in MiniMax H3 before running Remake."
            )
        services.models.unload_prompt_rewriter()
        routing = describe_h3_backend_routing(
            request,
            runtime,
            requested_values=requested_values,
            storyboard=storyboard,
            storyboard_outputs=storyboard_outputs,
            remake=remake,
        )
        if routing["blocked"]:
            raise H3Error(routing["reason"])
        use_tela = routing["active_backend"] == "tela"
        progress(0, desc="Validating request")
        yield GenerationUpdate(
            None, progress_status("Validating request", started=started)
        )
        prepared = yield from prepare_h3(
            request, services, runtime, requested_values, started, progress,
            encode_continuation_video=bool(storyboard and storyboard.continuation_video),
            remake_frames=(remake.frames if remake is not None else None),
            allow_temporal_upscale=(storyboard is None and remake is None),
            use_tela_backend=use_tela,
        )

        client_id = str(uuid.uuid4())
        if use_tela:
            profile_key = prepared.models.profile_key(request.sampling.model_profile)
            _, dit_quant = resolve_tela_checkpoint_key(profile_key, request.media.mode)
            text_quant = resolve_tela_text_quant(request.sampling.text_encoder)
            vae_key, vae_decode_key, vae_dec_quant = resolve_tela_video_vae_keys(request.output)
            video_vae_name = (
                prepared.models.video_vae_int8
                if vae_key == "video_vae_int8"
                else prepared.models.video_vae
            )
            video_vae_decode_name = (
                prepared.models.video_vae_sol_int8
                if vae_decode_key == "video_vae_sol_int8"
                else None
            )
            storyboard_prefix = storyboard.output_prefix if storyboard is not None else None
            tela_plan = build_tela_render_plan(
                request,
                prepared,
                runtime,
                dit_quant=dit_quant,
                text_quant=text_quant,
                video_vae_name=video_vae_name,
                video_vae_decode_name=video_vae_decode_name,
                vae_dec_quant=vae_dec_quant,
                output_prefix=storyboard_prefix,
                storyboard=storyboard,
            )
            tela_queued = (
                f"Routing to Tela sidecar · seed {prepared.actual_seed} · "
                f"{prepared.resolved_width}×{prepared.resolved_height} · "
                f"{prepared.generation_frames} sampled frames · "
                f"result {request.output.result_format.lower()} · "
                f"model `{prepared.selected_model}` ({dit_quant.upper()}) · "
                f"adapter `{prepared.selected_turbo}` ({prepared.effective_steps} steps/{tela_plan.sampler}) · "
                f"attention {'Spark FP4 (min_rows=8192)' if tela_plan.server_key.spark_on else 'Dense FP4'} · "
                f"video VAE `{video_vae_decode_name or video_vae_name}`"
            )
            if request.finishing.latent_upscale:
                tela_queued += (
                    f"\n\nTela 2-stage latent upscale: `{prepared.latent_upscale_model_name}` · "
                    f"Stage 1 {prepared.effective_steps} steps at "
                    f"{prepared.latent_source_width}×{prepared.latent_source_height} → "
                    f"Stage 2 {int(request.finishing.latent_upscale_refine_steps)} {tela_plan.sampler} refine steps at "
                    f"{prepared.resolved_width}×{prepared.resolved_height}."
                )
            progress(0, desc="Submitting to Tela sidecar")
            yield GenerationUpdate(None, tela_queued)

            rendered_output, prompt_id, tela_exec_mode = yield from shared_tela_server(runtime).render(
                tela_plan,
                started=started,
                timings=timings,
                progress=progress,
                unload_prompt_rewriter=services.models.unload_prompt_rewriter,
            )
            execution_snapshot = {
                "job_id": prompt_id,
                "backend": "tela",
                "backend_mode": tela_exec_mode,
                "preset": requested_values.get("preset", DEFAULT_PRESET),
                "settings": {
                    key: value
                    for key, value in requested_values.items()
                    if key in GENERATION_FIELDS
                    and key not in {"prompt", "first_image", "last_image"}
                    and not key.startswith(("ref_", "fl2va_audio_"))
                },
                "changes_from_preset": (
                    prepared.plan.differences() if requested_values.get("preset") else {}
                ),
                "adjustments": [asdict(item) for item in prepared.plan.adjustments],
            }
            if prepared.turbo_lora_name and prepared.selected_turbo == PIKA_FLEX:
                execution_snapshot["sampling_profile"] = pika_sampling_profile(
                    request.media.mode, prepared.turbo_lora_name,
                )
            elif prepared.turbo_lora_name and prepared.selected_turbo in LIGHTX2V_FUSION_TURBO_SETTINGS:
                execution_snapshot["sampling_profile"] = lightx2v_fusion_sampling_profile(
                    prepared.selected_turbo, prepared.turbo_lora_name, prepared.effective_steps,
                )
            if prepared.singularity_r32:
                adapter = MODEL_SPECS["singularity_v3_r32_lora"]
                execution_snapshot["singularity_adapter"] = {
                    "filename": adapter.local_name, "strength": 1.0,
                    "revision": adapter.revision, "sha256": adapter.expected_sha256,
                }
            execution_snapshot["settings"].update(
                backend="tela",
                backend_mode=tela_exec_mode,
                seed=prepared.actual_seed,
                width=prepared.resolved_width,
                height=prepared.resolved_height,
                steps=prepared.effective_steps,
                scheduler=prepared.effective_scheduler,
                turbo_variant=prepared.selected_turbo,
                postprocess=request.finishing.postprocess,
                face_refine=request.finishing.face_refine,
                face_refine_strength=(
                    request.finishing.face_refine_strength if request.finishing.face_refine else None
                ),
                latent_upscale=request.finishing.latent_upscale,
                latent_upscale_refine_steps=request.finishing.latent_upscale_refine_steps,
                latent_upscaler_model=prepared.latent_upscale_model_name,
                model_filename=prepared.selected_model,
                text_encoder_filename=prepared.selected_text_encoder,
                video_vae_filename=video_vae_decode_name or video_vae_name,
                attention_mode=(
                    "Tela Spark FP4" if tela_plan.server_key.spark_on else "Tela Dense FP4"
                ),
                codecopsd=prepared.effective_codecopsd,
                codecopsd_pruning=(
                    request.sampling.codecopsd_pruning if prepared.effective_codecopsd else None
                ),
                codecopsd_drop_rate=(
                    int(request.sampling.codecopsd_drop_rate)
                    if prepared.effective_codecopsd and request.sampling.codecopsd_pruning == "priority"
                    else None
                ),
                codecopsd_vlm_drop=(
                    bool(request.sampling.codecopsd_vlm_drop) if prepared.effective_codecopsd else None
                ),
                silent_acting=bool(prepared.silent_acting_lora_name),
                silent_acting_strength=(
                    prepared.silent_acting_strength if prepared.silent_acting_lora_name else None
                ),
                sampled_frames=prepared.generation_frames,
                context_windows=prepared.context_windows,
            )
            if request.output.result_format == "Audio":
                write_snapshot(rendered_output, execution_snapshot)
                finished_at = time.monotonic()
                elapsed = finished_at - started
                timing_summary = timings.summary(now=finished_at)
                progress(1, desc="Complete")
                yield GenerationUpdate(
                    str(rendered_output),
                    f"Completed in {elapsed:.1f}s (Tela) · audio {rendered_output.name} · "
                    f"seed {prepared.actual_seed} · "
                    f"{elapsed / float(request.output.duration):.1f}s compute per output second"
                    f"\n\n{timing_summary}",
                )
                return
            source = rendered_output
            fallback_video = source
            if storyboard_outputs is not None:
                storyboard_outputs["backend"] = "tela"
                storyboard_outputs["latent"] = None
            job = CURRENT_JOB.get()
            finishing_needed = request.finishing.postprocess != "None" or request.finishing.face_refine
            output_prefix = None
            if job is not None and finishing_needed:
                job.recoverable_sources[job.variant] = str(source)
                job.finishing_callbacks[job.variant] = make_finishing_retry(
                    request, prepared, services, execution_snapshot, raw_source=source,
                    output_prefix=output_prefix,
                )
                job.finishing_offsets[job.variant] = sum(
                    entry["variant"] == job.variant for entry in job.ledger
                )
            write_snapshot(
                source, {**execution_snapshot, "stage": "H3 output before post-processing"}
            )
            if finishing_needed:
                finishing_name = (
                    "Face refine" if request.finishing.postprocess == "None"
                    else request.finishing.postprocess
                )
                if job is not None:
                    job.state = "finishing"
                    job.stage = f"Finishing: {finishing_name}"
                timings.transition(f"Post-processing: {finishing_name}")
                progress(0, desc="Post-processing video")
                yield GenerationUpdate(
                    None,
                    progress_status(f"Post-processing: {finishing_name}", started=started),
                )
            result = yield from finish_video(
                request, prepared, services, source, client_id, started, timings, progress,
                output_prefix=output_prefix,
            )
            write_snapshot(result, execution_snapshot)
            finished_at = time.monotonic()
            elapsed = finished_at - started
            timing_summary = timings.summary(now=finished_at)
            progress(1, desc="Complete")
            yield GenerationUpdate(
                str(result),
                f"Completed in {elapsed:.1f}s (Tela) · output {result.name} · seed {prepared.actual_seed} · "
                f"{elapsed / float(request.output.duration):.1f}s compute per output second"
                f"\n\n{timing_summary}",
            )
            return

        progress(0, desc="Building ComfyUI workflow")
        yield GenerationUpdate(
            None,
            progress_status("Preparing inputs and building workflow", started=started),
        )
        if storyboard is not None:
            missing = STORYBOARD_NODES - prepared.available
            if missing:
                raise H3Error(
                    "Missing storyboard nodes: " + ", ".join(sorted(missing))
                    + ". Update provisioning and restart ComfyUI."
                )
        if remake is not None:
            missing = REMAKE_NODES - prepared.available
            if missing:
                raise H3Error(
                    "Missing Remake nodes: " + ", ".join(sorted(missing))
                    + ". Update provisioning and restart ComfyUI."
                )
            yield GenerationUpdate(None, progress_status("Checking the Remake LoRA", started=started))
            services.models.ensure_model_keys((remake.lora_key,))
            prepared = replace(prepared, effective_steps=REMAKE_STEPS, effective_scheduler="euler")
        graph = construct_graph(request, prepared, services, storyboard, remake)

        websocket_note = None
        prompt_id = services.execution.submit_prompt(graph, client_id)
        websocket_note = getattr(prompt_id, "notice", None)
        execution_snapshot = {
            "job_id": prompt_id,
            "preset": requested_values.get("preset", DEFAULT_PRESET),
            "settings": {
                key: value
                for key, value in requested_values.items()
                if key in GENERATION_FIELDS
                and key not in {"prompt", "first_image", "last_image"}
                and not key.startswith(("ref_", "fl2va_audio_"))
            },
            "changes_from_preset": (
                prepared.plan.differences() if requested_values.get("preset") else {}
            ),
            "adjustments": [asdict(item) for item in prepared.plan.adjustments],
        }
        if remake is not None:
            spec = MODEL_SPECS[remake.lora_key]
            execution_snapshot["remake"] = {
                "mode": remake.mode, "frames": remake.frames, "pins": list(remake.pins),
                "pictures": len(remake.pictures), "held": bool(remake.held_frames), "sigmas": remake.sigmas, "adapter": spec.local_name,
                "repo_id": spec.repo_id, "revision": spec.revision, "sha256": spec.expected_sha256,
            }
        if prepared.turbo_lora_name and prepared.selected_turbo == PIKA_FLEX:
            execution_snapshot["sampling_profile"] = pika_sampling_profile(
                request.media.mode, prepared.turbo_lora_name,
            )
        elif prepared.turbo_lora_name and prepared.selected_turbo in LIGHTX2V_FUSION_TURBO_SETTINGS:
            execution_snapshot["sampling_profile"] = lightx2v_fusion_sampling_profile(
                prepared.selected_turbo, prepared.turbo_lora_name, prepared.effective_steps,
            )
        elif not prepared.turbo_lora_name and is_builtin_turbo_variant(prepared.selected_turbo):
            execution_snapshot["sampling_profile"] = builtin_turbo_sampling_profile(
                prepared.selected_model, prepared.effective_steps, prepared.effective_scheduler,
            )
        temporal = (
            MODEL_SPECS[temporal_upscaler_key(request.finishing.temporal_latent_upscale_mode)]
            if request.finishing.temporal_latent_upscale else None
        )
        if prepared.singularity_r32:
            adapter = MODEL_SPECS["singularity_v3_r32_lora"]
            execution_snapshot["singularity_adapter"] = {
                "filename": adapter.local_name, "strength": 1.0,
                "revision": adapter.revision, "sha256": adapter.expected_sha256,
            }
        execution_snapshot["settings"].update(
            seed=prepared.actual_seed,
            width=prepared.resolved_width,
            height=prepared.resolved_height,
            steps=prepared.effective_steps,
            scheduler=prepared.effective_scheduler,
            cache_mode=prepared.effective_cache_mode,
            accelerator_preset=(
                request.sampling.accelerator_preset
                if prepared.effective_cache_mode.lower() == "accelerator"
                else None
            ),
            stage_model_offload=prepared.effective_stage_offload,
            postprocess=request.finishing.postprocess,
            face_refine=request.finishing.face_refine,
            face_refine_strength=(
                request.finishing.face_refine_strength if request.finishing.face_refine else None
            ),
            latent_upscale=request.finishing.latent_upscale,
            latent_upscale_refine_steps=request.finishing.latent_upscale_refine_steps,
            latent_upscale_refine_lora=request.finishing.latent_upscale_refine_lora,
            temporal_latent_upscale=request.finishing.temporal_latent_upscale,
            temporal_latent_upscale_mode=(
                request.finishing.temporal_latent_upscale_mode
                if request.finishing.temporal_latent_upscale
                else None
            ),
            temporal_latent_upscale_steps=(
                int(request.finishing.temporal_latent_upscale_steps)
                if request.finishing.temporal_latent_upscale
                else None
            ),
            temporal_latent_upscaler_model=temporal.local_name if temporal else None,
            temporal_latent_upscaler_repo_id=temporal.repo_id if temporal else None,
            temporal_latent_upscaler_revision=temporal.revision if temporal else None,
            temporal_latent_upscaler_sha256=temporal.expected_sha256 if temporal else None,
            regenerate_refiner=(
                prepared.refinement_lora_name if prepared.refinement_variant in H3_REGENERATE_MODELS else None
            ),
            model_filename=prepared.selected_model,
            text_encoder_filename=prepared.selected_text_encoder,
            attention_mode=(
                "Veda" if prepared.effective_veda
                else "SLA" if prepared.effective_sla
                else "Sage 2" if prepared.effective_sage
                else "Sol-Attn" if prepared.effective_sol
                else ("PyTorch" if runtime.dense_attention_backend == "pytorch" else "Kitchen")
            ),
            fl2va_voice_reference_count=len(prepared.voice_refs),
            fl2va_voice_reference_mode="Hybrid/native" if prepared.voice_refs else None,
            semantic_bridge=request.sampling.semantic_bridge,
            semantic_bridge_alpha=(
                request.sampling.semantic_bridge_alpha
                if request.sampling.semantic_bridge
                else 0.0
            ),
            semantic_bridge_adapter=(
                MODEL_SPECS["semantic_bridge_v1"].local_name
                if request.sampling.semantic_bridge
                else None
            ),
            semantic_bridge_sha256=(
                MODEL_SPECS["semantic_bridge_v1"].expected_sha256
                if request.sampling.semantic_bridge
                else None
            ),
            semantic_bridge_magnitude_match=(
                "per_token" if request.sampling.semantic_bridge else None
            ),
            codecopsd=prepared.effective_codecopsd,
            codecopsd_pruning=(
                request.sampling.codecopsd_pruning if prepared.effective_codecopsd else None
            ),
            codecopsd_drop_rate=(
                int(request.sampling.codecopsd_drop_rate)
                if prepared.effective_codecopsd and request.sampling.codecopsd_pruning == "priority"
                else None
            ),
            codecopsd_vlm_drop=(
                bool(request.sampling.codecopsd_vlm_drop) if prepared.effective_codecopsd else None
            ),
            codecopsd_lora=(
                MODEL_SPECS["codecopsd_ref2va_lora"].local_name if prepared.effective_codecopsd else None
            ),
            codecopsd_repo_id=(
                MODEL_SPECS["codecopsd_ref2va_lora"].repo_id if prepared.effective_codecopsd else None
            ),
            codecopsd_revision=(
                MODEL_SPECS["codecopsd_ref2va_lora"].revision if prepared.effective_codecopsd else None
            ),
            codecopsd_sha256=(
                MODEL_SPECS["codecopsd_ref2va_lora"].expected_sha256 if prepared.effective_codecopsd else None
            ),
            silent_acting=bool(prepared.silent_acting_lora_name),
            silent_acting_strength=(
                prepared.silent_acting_strength if prepared.silent_acting_lora_name else None
            ),
            silent_acting_lora=prepared.silent_acting_lora_name,
            silent_acting_repo_id=(
                MODEL_SPECS["silent_acting_lora"].repo_id if prepared.silent_acting_lora_name else None
            ),
            silent_acting_revision=(
                MODEL_SPECS["silent_acting_lora"].revision if prepared.silent_acting_lora_name else None
            ),
            sampled_frames=prepared.generation_frames,
            context_windows=prepared.context_windows,
            use_trt_vae=request.output.use_trt_vae,
            use_int8_vae=request.output.use_int8_vae,
            video_encoder=request.output.video_encoder,
            lightvae_decoder=request.output.lightvae_decoder,
            use_lynnreal_vae=request.output.use_lynnreal_vae,
            use_sol_vae=request.output.use_sol_vae,
            use_crisp_vae=request.output.use_crisp_vae,
        )
        if prepared.effective_veda:
            predictor_key = (
                "veda_r2va" if request.media.mode == "Reference media" else "veda_t2va"
            )
            predictor = MODEL_SPECS[predictor_key]
            execution_snapshot["settings"].update(
                veda_predictor=predictor.local_name,
                veda_predictor_sha256=predictor.expected_sha256,
                veda_generated_budget="32",
                veda_reference_sparsity="0%",
                veda_preset=prepared.effective_sla_preset,
                veda_base_dense_steps=(
                    f"0, {prepared.effective_steps - 1}"
                    if prepared.effective_sla_preset == "Quality" else "0"
                ),
                veda_refine_dense_steps=(
                    str(int(request.finishing.latent_upscale_refine_steps) - 1)
                    if request.finishing.latent_upscale
                    and prepared.effective_sla_preset == "Quality"
                    else ""
                ),
            )
        timings.label = f"H3 job {prompt_id}"
        timings.transition("Waiting for ComfyUI")
        attention_status = (
            f"SLA {prepared.effective_sla_preset} "
            f"(sparsity={prepared.effective_sla_inputs['sparsity_ratio']:.2f}, "
            f"block={prepared.effective_sla_inputs['block_size']}, "
            f"dense-last={prepared.effective_sla_inputs['dense_last_steps']}, audio protected)"
            if prepared.effective_sla
            else (
                "Sage 2"
                if prepared.effective_sage
                else (
                    f"zero-copy on ({request.sampling.sol_thresh_type}, τ={float(request.sampling.sol_tau):.1f}, "
                    f"{request.sampling.sol_exact_mode}, dense-tail-blocks={int(request.sampling.sol_dense_steps)})"
                    if prepared.effective_sol
                    else ("PyTorch" if runtime.dense_attention_backend == "pytorch" else "Comfy Kitchen")
                )
            )
        )
        if prepared.effective_veda:
            attention_status = (
                f"Veda {prepared.effective_sla_preset} "
                "(32 key tiles, reference attention full, dense first base step"
                + (", dense final step per stage)" if prepared.effective_sla_preset == "Quality" else ")")
            )
        if prepared.effective_cache_mode.lower() == "accelerator":
            accel_scope = ""
            if request.finishing.latent_upscale:
                effective_refine_steps = (
                    3
                    if prepared.refinement_variant in H3_REGENERATE_MODELS
                    else int(request.finishing.latent_upscale_refine_steps)
                )
                accel_scope = (
                    ", Stage 1 + Stage 2"
                    if effective_refine_steps >= 3
                    else ", Stage 1 only (Stage 2 skipped for <3 refine steps)"
                )
            cache_status = (
                f"MiniMax H3 Accelerator ({request.sampling.accelerator_preset}{accel_scope})"
            )
        elif prepared.effective_cache_mode.lower() == "firstblockcache":
            cache_status = (
                f"FirstBlockCache {request.sampling.fbcache_preset} "
                f"(threshold={float(request.sampling.fbcache_threshold):.3f}, "
                f"window={float(request.sampling.fbcache_start):.2f}–{float(request.sampling.fbcache_end):.2f}, "
                f"max-hits={int(request.sampling.fbcache_max_hits)}, "
                f"temporal-guard={'on' if request.sampling.fbcache_temporal_guard else 'off'})"
            )
        elif prepared.effective_cache_mode.lower() == "spectrum":
            cache_status = (
                "Spectrum (degree=1, audio-isolated offline replay, "
                "audio-blend=0, history/archive=system RAM)"
            )
        elif prepared.effective_cache_mode.lower() in {"easycache", "forecastcache"}:
            cache_status = (
                f"{prepared.effective_cache_mode} (threshold={float(request.sampling.easycache_threshold):.2f}, "
                f"{float(request.sampling.easycache_start):.2f}–{float(request.sampling.easycache_end):.2f})"
            )
        else:
            cache_status = "off"
        queued_status = (
            f"Queued `{prompt_id}` · seed {prepared.actual_seed} · "
            f"{prepared.resolved_width}×{prepared.resolved_height} · {prepared.generation_frames} sampled frames · "
            f"result {request.output.result_format.lower()} · "
            f"model {prepared.selected_label} · {prepared.effective_steps} steps/{prepared.effective_scheduler} · "
            f"attention {attention_status} ({prepared.sol_reason}; ~{prepared.packed_tokens:,} target tokens) · "
            f"dense-backend {runtime.dense_attention_backend} · "
            f"cache {cache_status} · unchanged-input reuse "
            f"{'on' if request.media.reuse_unchanged_inputs else 'off'}"
        )
        if request.finishing.temporal_latent_upscale:
            stage_desc = (
                f"before 2x spatial upscale at {prepared.latent_source_width}×{prepared.latent_source_height}"
                if request.finishing.latent_upscale
                else f"at {prepared.resolved_width}×{prepared.resolved_height}"
            )
            queued_status += (
                f"\n\nTemporal latent upscale (de-smear): {request.finishing.temporal_latent_upscale_mode} · "
                f"{int(request.finishing.temporal_latent_upscale_steps)} repair step(s) {stage_desc} "
                f"(calm clips auto-skip in 0 steps)."
            )
        if request.finishing.latent_upscale:
            refinement_status = (
                "3 Euler refinement steps · refiner + LightX2V · "
                if prepared.refinement_variant in H3_REGENERATE_MODELS else
                f"{int(request.finishing.latent_upscale_refine_steps)} low-denoise refinement steps · "
                + (
                    "built-in Turbo (no LoRA) · "
                    if is_builtin_turbo_variant(prepared.selected_turbo)
                    and not prepared.refinement_lora_name
                    else f"LoRA {request.finishing.latent_upscale_refine_lora} · "
                )
            )
            queued_status += (
                f"\n\nH3 latent upscale: {request.finishing.latent_upscaler_model} · "
                f"full {prepared.effective_steps}-step generation at "
                f"{prepared.latent_source_width}×{prepared.latent_source_height} → "
                f"{prepared.resolved_width}×{prepared.resolved_height} · "
                f"{refinement_status}"
                f"{prepared.resolved_latent_upscale_method}."
            )
        if prepared.context_windows:
            cw = prepared.context_windows
            stage2_note = (
                f"; Stage 2 joint-only {cw['stage2_context_length']}f windows ({cw['stage2_windows']} windows)"
                if cw["stage2_context_length"] is not None
                else ""
            )
            queued_status += (
                f"\n\nLong video context windows: {cw['stage1_windows']} windows of {cw['context_length']}f "
                f"({cw['context_overlap']}f overlap, {cw['carry_frames']}f carry, {cw['fuse_method']} fuse) · "
                f"{cw['sequential_steps']} sequential + {cw['joint_steps']} joint steps{stage2_note}."
            )
        if prepared.cache_note:
            queued_status += f"\n\nAcceleration notice: {prepared.cache_note}"
        if prepared.generation_note:
            queued_status += f"\n\nGeneration notice: {prepared.generation_note}"
        if websocket_note:
            queued_status += f"\n\nProgress notice: {websocket_note}"
        progress(0, desc="Queued in ComfyUI")
        yield GenerationUpdate(None, queued_status)

        updates = services.execution.poll_comfy_progress(prompt_id, graph)
        for stage, completed_nodes, total_nodes, step, step_total in updates:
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
                        prepared.effective_steps
                        if stage == "Generating video and audio"
                        else None
                    ),
                    detail=f"Job `{prompt_id}`",
                ),
            )

        timings.transition("Locating generated output")
        progress(1, desc="Resolving generated output")
        yield GenerationUpdate(
            None,
            progress_status(
                "Generation complete; locating output",
                started=started,
                completed_nodes=len(graph),
                total_nodes=len(graph),
            ),
        )
        history = services.execution.wait_for_history(prompt_id)
        if request.output.result_format == "Audio":
            result = services.media.resolve_audio_output(history, queued_at)
            write_snapshot(result, execution_snapshot)
            finished_at = time.monotonic()
            elapsed = finished_at - started
            timing_summary = timings.summary(now=finished_at)
            progress(1, desc="Complete")
            yield GenerationUpdate(
                str(result),
                f"Completed in {elapsed:.1f}s · audio {result.name} · "
                f"seed {prepared.actual_seed} · "
                f"{elapsed / float(request.output.duration):.1f}s compute per output second"
                f"\n\n{timing_summary}",
            )
            return
        source = services.media.resolve_output(history, queued_at)
        fallback_video = source
        if storyboard_outputs is not None:
            storyboard_outputs.update(_storyboard_latents(runtime, history))
            storyboard_outputs.setdefault("backend", "comfyui")
        job = CURRENT_JOB.get()
        finishing_needed = request.finishing.postprocess != "None" or request.finishing.face_refine
        # A Remake window's face pass stays in its project, out of Media.
        output_prefix = remake.output_prefix if remake is not None else None
        if job is not None and finishing_needed:
            # Retain only process-local policy objects, never model weights.
            # The callback starts directly at finishing with the same seed.
            job.recoverable_sources[job.variant] = str(source)
            job.finishing_callbacks[job.variant] = make_finishing_retry(
                request, prepared, services, execution_snapshot, raw_source=source,
                output_prefix=output_prefix,
            )
            job.finishing_offsets[job.variant] = sum(
                entry["variant"] == job.variant for entry in job.ledger
            )
        write_snapshot(
            source, {**execution_snapshot, "stage": "H3 output before post-processing"}
        )
        if finishing_needed:
            finishing_name = (
                "Face refine" if request.finishing.postprocess == "None"
                else request.finishing.postprocess
            )
            if job is not None:
                job.state = "finishing"
                job.stage = f"Finishing: {finishing_name}"
            timings.transition(f"Post-processing: {finishing_name}")
            progress(0, desc="Post-processing video")
            yield GenerationUpdate(
                None,
                progress_status(f"Post-processing: {finishing_name}", started=started),
            )
        result = yield from finish_video(
            request, prepared, services, source, client_id, started, timings, progress,
            output_prefix=output_prefix,
        )
        write_snapshot(result, execution_snapshot)
        finished_at = time.monotonic()
        elapsed = finished_at - started
        timing_summary = timings.summary(now=finished_at)
        progress(1, desc="Complete")
        yield GenerationUpdate(
            str(result),
            f"Completed in {elapsed:.1f}s · output {result.name} · seed {prepared.actual_seed} · "
            f"{elapsed / float(request.output.duration):.1f}s compute per output second"
            f"\n\n{timing_summary}",
        )
    except Exception as exc:
        record_failure(exc)
        job = CURRENT_JOB.get()
        if job is not None:
            fallback_video = job.recoverable_sources.get(job.variant, fallback_video)
        fallback = str(fallback_video) if fallback_video is not None else None
        suffix = " The completed H3 video is still available." if fallback else ""
        if "Failed to deserialize TensorRT engine" in str(
            exc
        ) or "deserializeCudaEngine" in str(exc):
            try:
                _, _, marker_path = services.models.trt_vae_decoder_paths(
                    services.models.load_model_config()
                )
                marker_path.unlink(missing_ok=True)
            except Exception:
                pass
        yield GenerationUpdate(fallback, f"Error: {exc}{suffix}\n\n{timings.summary()}")
    finally:
        timings.finish()
