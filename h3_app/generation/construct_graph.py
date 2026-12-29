"""H3 construct graph phase: one set of graph options, then the task's builder."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from h3_app.remake import KEYFRAME_UNTIL, RemakeGraph
from h3_models import MODEL_SPECS

from .preparation import PreparedH3
from .requests import H3Request
from .services import GenerationServices


@dataclass(frozen=True)
class StoryboardGraph:
    """Where a storyboard take continues from and saves its output and latents.

    Field names are ``H3GraphOptions`` names; the defaults are a regular H3 run.
    """

    output_prefix: str | None = None
    latent_output_prefix: str | None = None
    continuation_source: str | None = None
    continuation_stage_source: str | None = None
    # A scene from Media: its tail clip, staged in ComfyUI's input, encoded in this take's graph.
    continuation_video: str | None = None
    continuation_frames: int = 39
    # Real filesystem path to the previous take's tail or full video clip for Tela `--extend`.
    tela_continuation_video: str | None = None


def graph_options(
    request: H3Request, prepared: PreparedH3, storyboard: StoryboardGraph | None = None
) -> dict[str, Any]:
    """The ``H3GraphOptions`` values both H3 tasks share, by keyword."""
    return dict(
        width=prepared.resolved_width,
        height=prepared.resolved_height,
        duration=float(request.output.duration),
        result_format=request.output.result_format,
        image_frames=prepared.requested_image_frames,
        image_vae=prepared.selected_image_vae,
        steps=prepared.effective_steps,
        seed=prepared.actual_seed,
        scheduler=prepared.effective_scheduler,
        refinement_lora_name=prepared.refinement_lora_name,
        refinement_variant=prepared.refinement_variant,
        turbo_lora_name=prepared.turbo_lora_name,
        turbo_variant=prepared.selected_turbo,
        turbo_strength=prepared.turbo_strength,
        silent_acting_lora_name=prepared.silent_acting_lora_name,
        silent_acting_strength=prepared.silent_acting_strength,
        use_sol=prepared.effective_sol,
        sol_tau=float(request.sampling.sol_tau),
        use_sage=prepared.effective_sage,
        use_sla=prepared.effective_sla,
        use_veda=prepared.effective_veda,
        sol_thresh_type=request.sampling.sol_thresh_type,
        sla_preset=prepared.effective_sla_preset,
        sol_exact_mode=request.sampling.sol_exact_mode,
        sol_dense_steps=int(request.sampling.sol_dense_steps),
        sol_step_off=float(request.sampling.sol_step_off),
        sol_sink_tokens=int(request.sampling.sol_sink_tokens),
        cache_mode=prepared.effective_cache_mode,
        accelerator_preset=str(request.sampling.accelerator_preset),
        fbcache_preset=str(request.sampling.fbcache_preset),
        fbcache_threshold=float(request.sampling.fbcache_threshold),
        fbcache_start=float(request.sampling.fbcache_start),
        fbcache_end=float(request.sampling.fbcache_end),
        fbcache_max_hits=int(request.sampling.fbcache_max_hits),
        fbcache_temporal_guard=bool(request.sampling.fbcache_temporal_guard),
        easycache_threshold=float(request.sampling.easycache_threshold),
        easycache_start=float(request.sampling.easycache_start),
        easycache_end=float(request.sampling.easycache_end),
        easycache_verbose=bool(request.sampling.easycache_verbose),
        model_name=prepared.selected_model,
        models=prepared.models,
        available_nodes=prepared.available,
        video_encoder=request.output.video_encoder,
        lightvae_decoder=request.output.lightvae_decoder,
        use_lynnreal_vae=bool(request.output.use_lynnreal_vae),
        use_sol_vae=bool(request.output.use_sol_vae),
        use_crisp_vae=bool(request.output.use_crisp_vae),
        use_int8_vae=bool(request.output.use_int8_vae),
        use_trt_vae=bool(request.output.use_trt_vae),
        latent_upscale_model_name=prepared.latent_upscale_model_name,
        latent_upscale_precision=prepared.latent_upscale_precision,
        latent_upscale_refine_steps=int(request.finishing.latent_upscale_refine_steps),
        temporal_upscale_model_name=prepared.temporal_upscale_model_name,
        temporal_upscale_mode=prepared.temporal_upscale_mode,
        temporal_upscale_steps=prepared.temporal_upscale_steps,
        text_encoder_name=prepared.selected_text_encoder,
        encoder_small_input=request.sampling.encoder_small_input,
        reuse_unchanged_inputs=bool(request.media.reuse_unchanged_inputs),
        stage_model_offload=prepared.effective_stage_offload,
        smart_stage_offload=prepared.smart_stage_offload,
        **{
            key: value
            for key, value in asdict(storyboard or StoryboardGraph()).items()
            if key != "tela_continuation_video"
        },
    )


def construct_graph(
    request: H3Request,
    prepared: PreparedH3,
    services: GenerationServices,
    storyboard: StoryboardGraph | None = None,
    remake: RemakeGraph | None = None,
) -> dict[str, Any]:
    if remake is not None:
        storyboard = StoryboardGraph(output_prefix=remake.output_prefix)
    options = graph_options(request, prepared, storyboard)
    if remake is not None:
        return services.workflows.build_remake_graph(
            prompt=request.media.prompt,
            source_video=remake.source_video,
            pictures=list(remake.pictures),
            pins=remake.pins,
            frames=remake.frames,
            held_frames=remake.held_frames,
            lora_name=MODEL_SPECS[remake.lora_key].local_name,
            sigmas=remake.sigmas,
            keyframe_until=KEYFRAME_UNTIL,
            **options,
        )
    if request.media.mode == "Reference media":
        return services.workflows.build_ref2va_graph(
            prompt=request.media.prompt,
            reference_images=prepared.refs_i,
            reference_videos=prepared.refs_v,
            reference_audios=prepared.refs_a,
            ref_image_size=request.media.ref_image_size,
            singularity_r32=prepared.singularity_r32,
            codecopsd=prepared.effective_codecopsd,
            codecopsd_pruning=request.sampling.codecopsd_pruning,
            codecopsd_drop_rate=int(request.sampling.codecopsd_drop_rate),
            codecopsd_vlm_drop=bool(request.sampling.codecopsd_vlm_drop),
            **options,
        )
    return services.workflows.build_fl2va_graph(
        prompt=request.media.prompt,
        first_image=request.media.first_image,
        last_image=request.media.last_image,
        voice_reference_audios=prepared.voice_refs,
        semantic_bridge=request.sampling.semantic_bridge,
        semantic_bridge_alpha=request.sampling.semantic_bridge_alpha,
        **options,
    )
