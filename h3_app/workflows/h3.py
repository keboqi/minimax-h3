"""MiniMax H3 FL2VA and Ref2VA graph builders and their required nodes."""

from __future__ import annotations

from dataclasses import MISSING, dataclass, fields, replace
import hashlib
import inspect
import json
from typing import Any, Callable

from h3_app.catalog import (
    DEFAULT_SILENT_ACTING_STRENGTH,
    AUTO_SOL_TOKEN_THRESHOLD,
    CHUNK_FEED_FORWARD_NODE,
    CORE_SAMPLER_NODE,
    CORE_LORA_LOADER_NODE,
    DEFAULT_H3_ACCELERATOR_PRESET,
    DEFAULT_IMAGE_FRAMES,
    DEFAULT_IMAGE_VAE,
    DEFAULT_RESULT_FORMAT,
    DEFAULT_SLA_PRESET,
    DMAD_4STEP_LORA,
    DMAD_8STEP_LORA,
    PIKA_FLEX,
    PIKA_FLEX_SIGMAS,
    FUSED_MODULATION_NODE,
    H3_ACCELERATOR_NODE,
    H3_ACCELERATOR_PRESETS,
    H3_CODECOPSD_ENCODE_NODE,
    H3_CODECOPSD_LORA_NODE,
    H3_COMBINE_AV_LATENT_NODE,
    H3_CONTINUATION_PREFIX_NODE,
    H3_CONTEXT_WINDOWS_NODE,
    H3_ENCODE_AV_TAIL_NODE,
    H3_LOAD_AV_LATENT_NODE,
    H3_TAIL_FRAMES,
    H3_SAVE_AV_LATENT_NODE,
    H3_CONDITIONING_CACHE_NODE,
    H3_IMAGE_SLICES_NODE,
    H3_LATENT_UPSCALE_STANDARD,
    H3_LATENT_UPSCALER_NODE,
    H3_LATENT_UPSCALER_LOADER_NODE,
    H3_NVENC_SAVE_NODE,
    H3_REFINEMENT_COMPILER_GUARD_NODE,
    H3_SEMANTIC_BRIDGE_NODE,
    H3_SEPARATE_AV_LATENT_NODE,
    H3_SIGMA_SHIFT_NODE,
    H3_SINGLE_FRAME_VAE_LOADER_NODE,
    H3_STAGE_OFFLOAD_NODE,
    H3_STAGE_OFFLOAD_POLICY_NODE,
    H3_TEMPORAL_CROP_NODE,
    H3_TEMPORAL_DECODE_NODE,
    H3_TEMPORAL_MERGE_NODE,
    H3_TEMPORAL_REMAP_CONDITIONING_NODE,
    H3_TEMPORAL_SAMPLER_NODE,
    H3_TEMPORAL_SCHEDULE_NODE,
    H3_TEMPORAL_UPSCALER_NODE,
    LARRY_TURBO_LORA_NODE,
    LARRY_TURBO_SAMPLER_NODE,
    LIGHTX2V_4STEP_TURBO,
    LIGHTX2V_BYPASS_LORA_NODE,
    LIGHTX2V_FUSION_TURBO_SETTINGS,
    MAX_REFERENCE_AUDIOS,
    MAX_REFERENCE_IMAGES,
    MAX_REFERENCE_VIDEOS,
    SAGE_ATTENTION_NODE,
    SINGLE_FRAME_IMAGE_VAE,
    SLA_ATTENTION_NODE,
    VEDA_ATTENTION_NODE,
    SOL_ATTENTION_NODE,
    SPECTRUM_DEFAULT_INPUTS,
    STANDARD_TURBO_LORA_SETTINGS,
    REFINEMENT_LORA_SETTINGS,
    H3_REGENERATE_MODELS,
    H3_REGENERATE_SIGMAS,
)
from h3_app.errors import H3Error
from h3_models import MODEL_SPECS, QWEN35_H3_FILENAMES
from h3_app.workflows.regenerate import add_regenerate_model
from h3_app.workflows.latent_upscale import add_h3_latent_upscale
from h3_app.graph import Graph
from h3_app.remake.model import refine_tail_steps, remake_context_window_plan
from h3_app.model_types import ModelConfig, trt_vae_engine_name
from h3_app.policy import (
    frame_length,
    h3_context_window_plan,
    h3_latent_upscale_dimensions,
    image_sampling_length,
    is_builtin_turbo_variant,
    normalize_image_vae,
    normalize_result_format,
    normalize_turbo_variant,
    resolve_sla_preset,
    selected_image_sampling_length,
    snap32,
    turbo_sampler_name,
    turbo_sigma_shifts,
    turbo_steps_for,
    turbo_uses_custom_nodes,
    validate_image_frame_count,
)


def turbo_required_nodes(
    turbo_variant: str,
    lora_filename: str = "",
) -> set[str]:
    """Return the external node contract for one normalized Turbo variant."""
    if is_builtin_turbo_variant(turbo_variant):
        return {CORE_SAMPLER_NODE, H3_SIGMA_SHIFT_NODE}
    if turbo_variant in H3_REGENERATE_MODELS:
        return {CORE_LORA_LOADER_NODE, CORE_SAMPLER_NODE, "ManualSigmas", "H3RegeneratePrepareLatent"}
    if turbo_variant in STANDARD_TURBO_LORA_SETTINGS:
        required = {CORE_LORA_LOADER_NODE, CORE_SAMPLER_NODE}
        if turbo_variant in {DMAD_4STEP_LORA, DMAD_8STEP_LORA, PIKA_FLEX}:
            required.add(H3_SIGMA_SHIFT_NODE)
        if turbo_variant == PIKA_FLEX:
            required.add("ManualSigmas")
        return required
    if turbo_uses_custom_nodes(turbo_variant):
        return {LARRY_TURBO_LORA_NODE, LARRY_TURBO_SAMPLER_NODE}
    required = {
        LIGHTX2V_BYPASS_LORA_NODE,
        CORE_SAMPLER_NODE,
        FUSED_MODULATION_NODE,
    }
    if (
        turbo_variant in LIGHTX2V_FUSION_TURBO_SETTINGS
        or turbo_sigma_shifts(turbo_variant, lora_filename) is not None
    ):
        required.add(H3_SIGMA_SHIFT_NODE)
    return required


def add_turbo_model_patch(
    graph: Graph,
    model_ref: list[Any],
    *,
    lora_name: str,
    turbo_variant: str,
    strength: float,
    available_nodes: set[str],
) -> list[Any]:
    """Apply a Turbo LoRA and compatible model-level optimizations."""
    variant = (
        turbo_variant if turbo_variant in STANDARD_TURBO_LORA_SETTINGS
        else normalize_turbo_variant(turbo_variant)
    )
    required = turbo_required_nodes(variant, lora_name)
    missing = required - available_nodes
    if missing:
        missing_names = ", ".join(sorted(missing))
        raise H3Error(
            f"{variant} Turbo requires unavailable nodes: {missing_names}. "
            "Re-run setup_h3.py and restart ComfyUI."
        )

    if variant in STANDARD_TURBO_LORA_SETTINGS:
        # The ComfyUI conversion embeds alpha tensors for the standard loader.
        turbo = graph.add(
            CORE_LORA_LOADER_NODE,
            model=model_ref,
            lora_name=lora_name,
            strength_model=1.0 if variant == PIKA_FLEX else float(strength),
        )
        return Graph.out(turbo)

    if turbo_uses_custom_nodes(variant):
        turbo = graph.add(
            LARRY_TURBO_LORA_NODE,
            model=model_ref,
            lora_name=lora_name,
            strength=float(strength),
            low_vram=False,
        )
        # Larry's documented sharp path is runtime bypass on every base. Its
        # node handles fused ConvRot INT8 fc2 projections through transient
        # weight patches because those kernels never call fc2.forward.
        return Graph.out(turbo)

    turbo = graph.add(
        LIGHTX2V_BYPASS_LORA_NODE,
        model=model_ref,
        lora_name=lora_name,
        strength=float(strength),
    )

    # The bundled node uses activation-space bypass for every base and the same
    # fused-INT8 fc2 exception as Larry. Pruned bases use curve AdaLN inputs;
    # the bypass reconstructs dense timestep rows for v1.2's AdaLN adapters.
    # Fused modulation still calls adaln_proj, so these hooks remain active.
    fused_modulation = graph.add(
        FUSED_MODULATION_NODE,
        model=Graph.out(turbo),
        enabled=True,
    )
    return Graph.out(fused_modulation)


def add_h3_clip(graph: Graph, filename: str) -> str:
    clip = graph.add("CLIPLoader", clip_name=filename, type="minimax", device="default")
    if filename in QWEN35_H3_FILENAMES:
        clip = graph.add("Qwen35H3Apply", clip=Graph.out(clip), use_lora=True,
                         auto_download=False, weights_version="v2 (latest)", lora_strength=1.0)
    return clip


def add_model_stack(
    graph: Graph,
    model_name: str,
    models: ModelConfig,
    *,
    turbo_lora_name: str | None,
    turbo_variant: str,
    turbo_strength: float,
    use_sol: bool,
    sol_tau: float,
    sol_thresh_type: str,
    sol_exact_mode: str,
    sol_dense_steps: int,
    sol_step_off: float,
    sol_sink_tokens: int,
    cache_mode: str,
    fbcache_preset: str,
    fbcache_threshold: float,
    fbcache_start: float,
    fbcache_end: float,
    fbcache_max_hits: int,
    fbcache_temporal_guard: bool,
    easycache_threshold: float,
    easycache_start: float,
    easycache_end: float,
    easycache_verbose: bool,
    available_nodes: set[str],
    text_encoder_name: str | None = None,
    lightvae_decoder: str = "none",
    use_lynnreal_vae: bool = False,
    use_sol_vae: bool = False,
    use_crisp_vae: bool = False,
    use_int8_vae: bool = False,
    use_trt_vae: bool = False,
    use_sage: bool = False,
    use_sla: bool = False,
    use_veda: bool = False,
    veda_predictor: str | None = None,
    sampling_steps: int = 4,
    sla_preset: str = DEFAULT_SLA_PRESET,
    adapter_lora_name: str | None = None,
    singularity_r32: bool = False,
    silent_acting_lora_name: str | None = None,
    silent_acting_strength: float = DEFAULT_SILENT_ACTING_STRENGTH,
    use_codecopsd: bool = False,
) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    from h3_gpu import uses_pytorch_attention, validate_attention_mode

    try:
        for enabled, mode in ((use_sol, "Sol-Attn"), (use_sage, "Sage 2"), (use_veda, "Veda")):
            if enabled:
                validate_attention_mode(mode)
    except ValueError as exc:
        raise H3Error(str(exc)) from exc
    if use_veda and (use_sla or use_sol or use_sage):
        raise H3Error("Veda must be selected as the only attention override.")
    if use_codecopsd and use_sol:
        raise H3Error(
            "CodecOPSD bypasses Sol-Attn's attn.forward hook; use SLA, Veda, Sage 2, Kitchen, or PyTorch."
        )
    if use_codecopsd and str(cache_mode).strip().lower() in {
        "accelerator", "firstblockcache", "spectrum", "easycache", "forecastcache",
    }:
        raise H3Error(
            "Sampling cache acceleration is incompatible with CodecOPSD reference pruning."
        )
    unet = graph.add("UNETLoader", unet_name=model_name, weight_dtype="default")
    model_ref = Graph.out(unet)

    if adapter_lora_name:
        # Merging into BF16 weights loses part of the update, so the adapter runs in bypass.
        model_ref = Graph.out(graph.add(
            "LoraLoaderBypassModelOnly", model=model_ref, lora_name=adapter_lora_name, strength_model=1.0,
        ))

    if singularity_r32:
        if model_name != MODEL_SPECS["singularity_r32_base"].local_name:
            raise H3Error("Singularity V3 rank 32 requires the base Ref2VA INT8 checkpoint.")
        if CORE_LORA_LOADER_NODE not in available_nodes:
            raise H3Error(f"Singularity V3 requires {CORE_LORA_LOADER_NODE}.")
        model_ref = Graph.out(graph.add(
            CORE_LORA_LOADER_NODE, model=model_ref,
            lora_name=MODEL_SPECS["singularity_v3_r32_lora"].local_name, strength_model=1.0,
        ))

    if silent_acting_lora_name and float(silent_acting_strength) != 0.0:
        if CORE_LORA_LOADER_NODE not in available_nodes:
            raise H3Error(
                f"Silent Acting requires {CORE_LORA_LOADER_NODE}, which is not loaded."
            )
        model_ref = Graph.out(graph.add(
            CORE_LORA_LOADER_NODE,
            model=model_ref,
            lora_name=silent_acting_lora_name,
            strength_model=float(silent_acting_strength),
        ))

    if turbo_lora_name:
        model_ref = add_turbo_model_patch(
            graph,
            model_ref,
            lora_name=turbo_lora_name,
            turbo_variant=turbo_variant,
            strength=turbo_strength,
            available_nodes=available_nodes,
        )

    # Keep FirstBlockCache ahead of attention/object patches so its sampling and
    # diffusion wrappers own the outer execution context.
    cache_mode_normalized = str(cache_mode).strip().lower()
    if cache_mode_normalized == "firstblockcache":
        if "H3FirstBlockCache" not in available_nodes:
            raise H3Error(
                "FirstBlockCache was requested, but H3FirstBlockCache is not loaded. "
                "Re-run setup_h3.py and restart ComfyUI."
            )
        cache = graph.add(
            "H3FirstBlockCache",
            model=model_ref,
            preset=str(fbcache_preset),
            residual_diff_threshold=float(fbcache_threshold),
            start_percent=float(fbcache_start),
            end_percent=float(fbcache_end),
            max_consecutive_cache_hits=max(1, int(fbcache_max_hits)),
            temporal_guard=bool(fbcache_temporal_guard),
        )
        model_ref = Graph.out(cache)

    if use_veda:
        if VEDA_ATTENTION_NODE not in available_nodes:
            raise H3Error(
                "Veda was requested, but VedaSparseAttention is not loaded. "
                "Re-run setup_h3.py and restart ComfyUI."
            )
        preset, _ = resolve_sla_preset(sla_preset)
        dense_steps = "0"
        if preset == "Quality":
            dense_steps += f", {max(0, int(sampling_steps) - 1)}"
        veda = graph.add(
            VEDA_ATTENTION_NODE,
            model=model_ref,
            predictor=veda_predictor or MODEL_SPECS["veda_t2va"].local_name,
            # Ratios can retain too few tiles in the small first pass. Use
            # upstream's fixed budget for both stages and keep references dense.
            generated_sparsity="32",
            reference_sparsity="0%",
            full_attention_layers="",
            full_attention_steps=dense_steps,
            verbose=False,
        )
        model_ref = Graph.out(veda)

    if use_sla:
        if SLA_ATTENTION_NODE not in available_nodes:
            raise H3Error(
                "SLA was requested, but H3 SLA Attention is not loaded. "
                "Re-run setup_h3.py and restart ComfyUI."
            )
        _sla_name, sla_inputs = resolve_sla_preset(sla_preset)
        sla = graph.add(
            SLA_ATTENTION_NODE,
            model=model_ref,
            **{
                # Preserve the audio-safe legacy sparse path and first-step anchor.
                # Spark preset opts into PlagueKind v1.7+ compiled Spark-Attn.
                "engine": "triton",
                **({"dense_backend": "pytorch"} if uses_pytorch_attention() else {}),
                "use_int8_qk": False,
                "tail_correction": False,
                "dense_steps": "0",
                "enabled": True,
                **sla_inputs,
            },
        )
        model_ref = Graph.out(sla)

    if use_sage:
        if SAGE_ATTENTION_NODE not in available_nodes:
            raise H3Error(
                "Sage 2 was requested, but Patch Sage Attention KJ is not loaded. "
                "Re-run setup_h3.py and restart ComfyUI."
            )
        sage = graph.add(
            SAGE_ATTENTION_NODE,
            model=model_ref,
            sage_attention="auto",
            allow_compile=False,
        )
        model_ref = Graph.out(sage)

    if use_sol:
        if SOL_ATTENTION_NODE not in available_nodes:
            raise H3Error(
                "Sol-Attn was requested, but the H3 zero-copy Sol node is not loaded. "
                "Run deploy_h3.sh install and inspect the ComfyUI startup log."
            )
        exact_mode = (
            sol_exact_mode
            if sol_exact_mode in {"off", "exact_kv", "exact_kv_and_rows"}
            else "off"
        )
        dense_block_count = max(0, min(int(sol_dense_steps), 8))
        dense_blocks = ",".join(
            f"-{index}" for index in range(1, dense_block_count + 1)
        )

        # The H3-native path consumes strided q/k/v views directly, avoiding
        # the large contiguous copies required by generic attention hooks.
        sol = graph.add(
            SOL_ATTENTION_NODE,
            model=model_ref,
            enabled=True,
            tau=float(sol_tau),
            min_tokens=AUTO_SOL_TOKEN_THRESHOLD,
            strict=False,
            thresh_type=(
                sol_thresh_type if sol_thresh_type in {"diag", "exact"} else "diag"
            ),
            int8_qk=False,
            int8_pv=False,
            sink_conditioning=exact_mode,
            dense_blocks=dense_blocks,
        )
        model_ref = Graph.out(sol)

    # The ConvRot quality checkpoints have the largest feed-forward activation
    # peak. Two-way token chunking preserves their row-wise quantization math
    # while substantially reducing peak VRAM.
    if "convrot" in model_name.lower():
        if CHUNK_FEED_FORWARD_NODE not in available_nodes:
            raise H3Error(
                "The quality model requires MiniMaxH3ChunkFeedForward, but the "
                "updated Sol-Attn plugin is not loaded. Re-run setup_h3.py."
            )
        chunked = graph.add(
            CHUNK_FEED_FORWARD_NODE,
            model=model_ref,
            enabled=True,
            chunks=2,
            min_tokens=AUTO_SOL_TOKEN_THRESHOLD,
        )
        model_ref = Graph.out(chunked)

    # Apply CodecOPSD after attention overrides (SLA/Veda/Sage) so DropWrapper runs
    # outermost in DIFFUSION_MODEL and supplies the pruned PackedLayout to them, while
    # leaving optimized_attention_override intact (sage_attention=False).
    if use_codecopsd:
        if H3_CODECOPSD_LORA_NODE not in available_nodes:
            raise H3Error(
                "CodecOPSD was requested, but CodecOPSDLoRA is not loaded. "
                "Re-run setup_h3.py and restart ComfyUI."
            )
        codecopsd = graph.add(
            H3_CODECOPSD_LORA_NODE,
            model=model_ref,
            lora_name=MODEL_SPECS["codecopsd_ref2va_lora"].local_name,
            strength=1.0,
            sage_attention=False,
        )
        model_ref = Graph.out(codecopsd)

    # Keep Spectrum after LoRA, Sol-Attn, and feed-forward patches so actual
    # anchor evaluations observe the final H3 model path. The selected radio
    # mode prevents it from being stacked with either cache implementation.
    if cache_mode_normalized == "spectrum":
        if "SpectrumApplyMiniMaxH3" not in available_nodes:
            raise H3Error(
                "Spectrum was requested, but SpectrumApplyMiniMaxH3 is not "
                "loaded. Re-run setup_h3.py and restart ComfyUI."
            )
        spectrum = graph.add(
            "SpectrumApplyMiniMaxH3",
            model=model_ref,
            **SPECTRUM_DEFAULT_INPUTS,
        )
        model_ref = Graph.out(spectrum)

    if cache_mode_normalized in {"easycache", "forecastcache"}:
        forecast = cache_mode_normalized == "forecastcache"
        cache_node = "ForecastCache" if forecast else "EasyCache"
        if cache_node not in available_nodes:
            raise H3Error(
                f"{cache_node} was requested, but the native ComfyUI {cache_node} node "
                "is not loaded. Update ComfyUI and restart the service."
            )
        if not 0.0 <= float(easycache_threshold) <= 3.0:
            raise H3Error(f"{cache_node} threshold must be between 0 and 3.")
        if not 0.0 <= float(easycache_start) < float(easycache_end) <= 1.0:
            raise H3Error(f"{cache_node} requires 0 ≤ start percent < end percent ≤ 1.")
        cache = graph.add(
            cache_node,
            model=model_ref,
            reuse_threshold=float(easycache_threshold),
            start_percent=float(easycache_start),
            end_percent=float(easycache_end),
            **({"max_skip": 2} if forecast else {"verbose": bool(easycache_verbose)}),
        )
        model_ref = Graph.out(cache)

    sigma_shifts = turbo_sigma_shifts(turbo_variant, turbo_lora_name)
    if sigma_shifts is not None:
        if H3_SIGMA_SHIFT_NODE not in available_nodes:
            raise H3Error(
                f"{turbo_variant} Turbo requires MiniMaxH3SigmaShift. "
                "Update ComfyUI and restart the service."
            )
        shifted = graph.add(
            H3_SIGMA_SHIFT_NODE,
            model=model_ref,
            shift_video=sigma_shifts[0],
            shift_audio=sigma_shifts[1],
        )
        model_ref = Graph.out(shifted)

    clip = add_h3_clip(graph, text_encoder_name or models.text_encoder)
    if lightvae_decoder not in {"none", "lite", "int8"}:
        raise H3Error("Unsupported LightVAE decoder.")
    if sum((use_crisp_vae, use_sol_vae, use_int8_vae, use_trt_vae, use_lynnreal_vae, lightvae_decoder != "none")) > 1:
        raise H3Error("Select only one video decoder.")
    if use_crisp_vae:
        if "MiniMaxH3CrispVAELoader" not in available_nodes:
            raise H3Error("CrispVAE is unavailable. Run setup_h3.py and restart ComfyUI or rebuild the Modal image.")
        video_vae = graph.add("MiniMaxH3CrispVAELoader", vae_name=models.video_vae_crisp_int8)
    elif use_trt_vae:
        if "MiniMaxH3TRTVAELoader" not in available_nodes:
            raise H3Error(
                "TensorRT VAE is unavailable. Run setup_h3.py and restart ComfyUI."
            )
        if not models.video_vae_trt_decoder:
            raise H3Error("TensorRT VAE is missing from the model catalog.")
        video_vae = graph.add(
            "MiniMaxH3TRTVAELoader",
            decoder=trt_vae_engine_name(models.video_vae_trt_decoder),
            encoder="None",
        )
    else:
        if use_sol_vae:
            video_vae_name = models.video_vae_sol_int8
        elif use_lynnreal_vae:
            if not models.video_vae_lynnreal_int8:
                raise H3Error("LynnReal Light INT8 VAE is not configured. Re-run setup_h3.py.")
            video_vae_name = models.video_vae_lynnreal_int8
        elif use_int8_vae:
            if not models.video_vae_int8:
                raise H3Error("INT8 video VAE is missing from the model catalog.")
            video_vae_name = models.video_vae_int8
        else:
            video_vae_name = models.video_vae
        video_vae = graph.add("VAELoader", vae_name=video_vae_name)
    if lightvae_decoder != "none":
        video_vae = add_lightvae(graph, Graph.out(video_vae), available_nodes,
                                 decoder=lightvae_decoder)
    audio_vae = graph.add("VAELoader", vae_name=models.audio_vae)
    return model_ref, Graph.out(clip), Graph.out(video_vae), Graph.out(audio_vae)


def add_lightvae(graph, base_vae, available_nodes, *, encoder="Original", decoder="none"):
    if "LightVAELoader" not in available_nodes:
        raise H3Error("LightVAE is unavailable. Update setup_h3.py and restart ComfyUI; rebuild/redeploy Modal images.")
    key = "lightvae_decoder_int8" if decoder == "int8" else "lightvae_decoder"
    return graph.add(
        "LightVAELoader", base_vae=base_vae,
        encoder=MODEL_SPECS["lightvae_encoder"].local_name if encoder == "LightVAE Lite" else "none",
        decoder=MODEL_SPECS[key].local_name if decoder != "none" else "none",
    )


def h3_conditioning_video_vae(
    graph: Graph,
    models: ModelConfig,
    decode_vae_ref: list[Any],
    *,
    use_trt_vae: bool,
    has_visual_conditioning: bool,
    video_encoder: str = "Original",
    available_nodes: set[str] | None = None,
) -> list[Any]:
    """Condition through the independently selected original or Lite encoder."""
    if video_encoder not in {"Original", "LightVAE Lite"}:
        raise H3Error("Unsupported video encoder.")
    if not has_visual_conditioning:
        return decode_vae_ref
    node = graph.nodes.get(decode_vae_ref[0], {})
    if video_encoder == "Original" and node.get("class_type") == "MiniMaxH3CrispVAELoader":
        return decode_vae_ref
    if (video_encoder == "Original" and not use_trt_vae
            and node.get("class_type") == "VAELoader"
            and node.get("inputs", {}).get("vae_name") == models.video_vae):
        return decode_vae_ref
    encoder_vae = graph.add("VAELoader", vae_name=models.video_vae)
    if video_encoder == "LightVAE Lite":
        encoder_vae = add_lightvae(graph, Graph.out(encoder_vae), available_nodes or set(),
                                   encoder=video_encoder)
    return Graph.out(encoder_vae)


def h3_conditioning_cache_key(
    mode: str,
    prompt: str,
    text_encoder_name: str,
    media: list[tuple[str, str]],
    *,
    encoder_settings: dict[str, Any] | None = None,
) -> str:
    payload = [
        mode,
        prompt,
        text_encoder_name,
        media,
        encoder_settings or {},
    ]
    serialized = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def add_h3_stage_offload(
    graph: Graph,
    conditioning_ref: list[Any],
    latent_ref: list[Any],
    additional_conditioning_ref: list[Any] | None = None,
    additional_latent_ref: list[Any] | None = None,
    enabled_ref: list[Any] | None = None,
) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    """Insert an execution barrier that unloads one H3 stage before the next."""
    inputs = {
        "conditioning": conditioning_ref,
        "latent": latent_ref,
        "additional_conditioning": additional_conditioning_ref or conditioning_ref,
        "additional_latent": additional_latent_ref or latent_ref,
    }
    if enabled_ref is not None:
        inputs["enabled"] = enabled_ref
    barrier = graph.add(H3_STAGE_OFFLOAD_NODE, **inputs)
    return tuple(Graph.out(barrier, slot) for slot in range(4))  # type: ignore[return-value]


def h3_refinement_attention_model(
    graph: Graph, model_ref: list[Any], *, refine_steps: int = 2,
    veda_dense_tail: bool = False,
) -> list[Any]:
    """Branch sparse attention so the first-step anchor is base-stage only.

    Refinement starts from the generated/upscaled latent at a late sigma, not
    fresh noise. Preserve the dense tail and later model patches, but give the
    refinement sampler independent attention/cache state. Rebuild from the
    attention node's unpatched input rather than stacking two sparse wrappers.
    """
    node = graph.nodes.get(model_ref[0])
    if node is None:
        return model_ref
    inputs = node["inputs"]
    if node["class_type"] == VEDA_ATTENTION_NODE:
        return Graph.out(
            graph.add(
                VEDA_ATTENTION_NODE,
                **{**inputs, "full_attention_steps": (
                    str(max(0, int(refine_steps) - 1)) if veda_dense_tail else ""
                )},
            ),
            model_ref[1],
        )
    if node["class_type"] == SLA_ATTENTION_NODE:
        return Graph.out(
            graph.add(
                SLA_ATTENTION_NODE,
                **{**inputs, "dense_steps": ""},
            ),
            model_ref[1],
        )
    upstream = inputs.get("model")
    if not isinstance(upstream, list) or len(upstream) != 2:
        return model_ref
    replacement = h3_refinement_attention_model(
        graph, upstream, refine_steps=refine_steps, veda_dense_tail=veda_dense_tail
    )
    if replacement == upstream:
        return model_ref
    return Graph.out(
        graph.add(
            node["class_type"],
            **{**inputs, "model": replacement},
        ),
        model_ref[1],
    )


def h3_refinement_lora_model(
    graph: Graph, model_ref: list[Any], *, lora_name: str,
    variant: str, available_nodes: set[str],
) -> list[Any]:
    """Rebuild the model branch with one refinement LoRA on the same base."""
    if variant not in REFINEMENT_LORA_SETTINGS and variant not in H3_REGENERATE_MODELS:
        raise H3Error(f"Unknown refinement LoRA: {variant}")
    node = graph.nodes[model_ref[0]]
    inputs = node["inputs"]
    if node["class_type"] == "UNETLoader":
        if variant in H3_REGENERATE_MODELS:
            return add_regenerate_model(graph, model_ref, variant)
        return add_turbo_model_patch(
            graph, model_ref, lora_name=lora_name, turbo_variant=variant,
            strength=REFINEMENT_LORA_SETTINGS[variant].strength,
            available_nodes=available_nodes,
        )
    upstream = inputs.get("model")
    if not isinstance(upstream, list) or len(upstream) != 2:
        raise H3Error("Cannot locate the base model for the refinement LoRA.")
    replacement = h3_refinement_lora_model(
        graph, upstream, lora_name=lora_name, variant=variant,
        available_nodes=available_nodes,
    )
    # Preserve motion/behavior LoRAs (such as Silent Acting) across Stage-2 refinement swaps.
    if (
        node["class_type"] == CORE_LORA_LOADER_NODE
        and inputs.get("lora_name") in {
            MODEL_SPECS["silent_acting_lora"].local_name,
            MODEL_SPECS["singularity_v3_r32_lora"].local_name,
        }
    ):
        return Graph.out(graph.add(node["class_type"], **{**inputs, "model": replacement}), model_ref[1])
    # These belong to the old LoRA. The replacement adds its own loader,
    # modulation patch, and (below) sigma shift as appropriate.
    if node["class_type"] in {
        CORE_LORA_LOADER_NODE, LARRY_TURBO_LORA_NODE,
        LIGHTX2V_BYPASS_LORA_NODE, FUSED_MODULATION_NODE, H3_SIGMA_SHIFT_NODE,
    }:
        return replacement
    return Graph.out(graph.add(node["class_type"], **{**inputs, "model": replacement}), model_ref[1])


def add_refinement_model(
    graph: Graph, model_ref: list[Any], *, lora_name: str | None,
    variant: str | None, available_nodes: set[str],
) -> list[Any] | None:
    if lora_name is None:
        return None
    if variant is None:
        raise H3Error("A refinement LoRA requires its variant.")
    model = h3_refinement_lora_model(
        graph, model_ref, lora_name=lora_name, variant=variant,
        available_nodes=available_nodes,
    )
    sigma_shifts = None if variant in H3_REGENERATE_MODELS else turbo_sigma_shifts(variant, lora_name)
    if sigma_shifts is not None:
        model = Graph.out(graph.add(
            H3_SIGMA_SHIFT_NODE, model=model,
            shift_video=sigma_shifts[0], shift_audio=sigma_shifts[1],
        ))
    return model


def add_refinement_schedule(
    graph, *, sigmas, steps, sampler, turbo_variant, refinement_lora_name,
    refinement_variant, refinement_model_ref, latent_upscale_refine_steps,
):
    """Use one sampler/sigma policy for native and existing-video refinement."""
    regenerate = refinement_variant in H3_REGENERATE_MODELS
    if regenerate:
        refine_sigmas = graph.add("ManualSigmas", sigmas=H3_REGENERATE_SIGMAS)
        refine_sigmas_ref = Graph.out(refine_sigmas)
    else:
        refine_schedule, refine_total = sigmas, int(steps)
        if refinement_lora_name is not None and refinement_variant == PIKA_FLEX:
            refine_total = 6
            if not 1 <= int(latent_upscale_refine_steps) < refine_total:
                raise H3Error("Refinement steps must be smaller than the selected refinement adapter's schedule.")
            refine_schedule = graph.add("ManualSigmas", sigmas=PIKA_FLEX_SIGMAS)
        elif turbo_variant == PIKA_FLEX and refinement_lora_name is not None:
            # A replacement adapter must not inherit Pika's distilled ladder.
            refine_total = turbo_steps_for(refinement_variant)
            if not 1 <= int(latent_upscale_refine_steps) < refine_total:
                raise H3Error("Refinement steps must be smaller than the selected refinement adapter's schedule.")
            refine_schedule = graph.add(
                "BasicScheduler", model=refinement_model_ref, scheduler="simple",
                steps=refine_total, denoise=1.0,
            )
        refine_sigmas = graph.add(
            "SplitSigmas", sigmas=Graph.out(refine_schedule),
            step=refine_total - int(latent_upscale_refine_steps),
        )
        refine_sigmas_ref = Graph.out(refine_sigmas, 1)
    refinement_sampler = sampler
    if regenerate:
        refinement_sampler = graph.add(CORE_SAMPLER_NODE, sampler_name="euler")
    elif refinement_lora_name is not None:
        refinement_sampler = (
            graph.add(LARRY_TURBO_SAMPLER_NODE)
            if refinement_variant not in STANDARD_TURBO_LORA_SETTINGS
            and turbo_uses_custom_nodes(refinement_variant)
            else graph.add(
                CORE_SAMPLER_NODE,
                sampler_name=turbo_sampler_name(refinement_variant, refinement_lora_name),
            )
        )
    return refine_sigmas_ref, refinement_sampler


def _add_h3_accelerator(
    graph: Graph,
    model_ref: list[Any],
    *,
    preset: str = DEFAULT_H3_ACCELERATOR_PRESET,
    available_nodes: set[str] | None = None,
) -> list[Any]:
    selected = str(preset or DEFAULT_H3_ACCELERATOR_PRESET).strip()
    if selected not in H3_ACCELERATOR_PRESETS:
        raise H3Error(
            "Unknown MiniMax H3 Accelerator preset. Choose one of: "
            + ", ".join(H3_ACCELERATOR_PRESETS)
            + "."
        )
    if available_nodes is not None and H3_ACCELERATOR_NODE not in available_nodes:
        raise H3Error(
            "MiniMax H3 Accelerator was requested, but MiniMaxH3Accelerator is not "
            "loaded. Re-run setup_h3.py and restart ComfyUI."
        )
    return Graph.out(
        graph.add(
            H3_ACCELERATOR_NODE,
            model=model_ref,
            preset=selected,
        )
    )


def _add_context_windows(
    graph: Graph,
    model_ref: list[Any],
    *,
    context_length: int,
    context_overlap: int,
    fuse_method: str,
    sequential_steps: int,
    carry_frames: int,
) -> list[Any]:
    return Graph.out(
        graph.add(
            H3_CONTEXT_WINDOWS_NODE,
            model=model_ref,
            context_length=int(context_length),
            context_overlap=int(context_overlap),
            fuse_method=str(fuse_method),
            freenoise=False,
            split_conds_to_windows=False,
            sequential_steps=int(sequential_steps),
            carry_frames=int(carry_frames),
        )
    )


def _add_temporal_latent_upscale(
    graph: Graph,
    *,
    samples_ref: list[Any],
    conditioning_ref: list[Any],
    model_ref: list[Any],
    seed: int,
    steps: int,
    scheduler: str,
    turbo_variant: str | None,
    sampler: str,
    temporal_upscale_model_name: str,
    temporal_upscale_mode: str,
    temporal_upscale_steps: int,
    veda_dense_tail: bool,
    guard_full_res: bool,
) -> tuple[list[Any], list[Any]]:
    """Run the adaptive 4x temporal de-smear pass directly in latent space."""
    clamped_steps = max(1, min(3, int(temporal_upscale_steps)))
    temporal_up = graph.add(
        H3_TEMPORAL_UPSCALER_NODE,
        samples=samples_ref,
        conditioning=conditioning_ref,
        checkpoint=temporal_upscale_model_name,
        motion_mode=temporal_upscale_mode,
        spatial_scale=1.0,
        spatial_checkpoint="same_as_temporal",
        manual_ranges="",
        four_x_method="auto",
        latent_sharpen=0.0,
    )
    temporal_samples_ref = Graph.out(temporal_up, 0)
    temporal_cond_ref = Graph.out(temporal_up, 1)
    hold_map_ref = Graph.out(temporal_up, 2)

    cropped = graph.add(
        H3_TEMPORAL_CROP_NODE,
        samples=temporal_samples_ref,
        conditioning=temporal_cond_ref,
        handle_blocks=1,
    )
    cropped_samples_ref = Graph.out(cropped, 0)
    cropped_cond_ref = Graph.out(cropped, 1)
    stitch_plan_ref = Graph.out(cropped, 2)

    temporal_model_ref = h3_refinement_attention_model(
        graph,
        model_ref,
        refine_steps=clamped_steps,
        veda_dense_tail=veda_dense_tail,
    )
    if guard_full_res:
        temporal_model_ref = Graph.out(
            graph.add(
                H3_REFINEMENT_COMPILER_GUARD_NODE,
                model=temporal_model_ref,
                min_video_volume=1_500_000,
            )
        )
    temporal_guider = graph.add(
        "BasicGuider",
        model=temporal_model_ref,
        conditioning=cropped_cond_ref,
    )
    if turbo_variant is not None:
        distilled_scheduler = {
            1: "distilled_1step_desmear",
            2: "distilled_2step",
            3: "distilled_3step",
        }[clamped_steps]
        temporal_sigmas = graph.add(
            H3_TEMPORAL_SCHEDULE_NODE,
            model=temporal_model_ref,
            samples=cropped_samples_ref,
            scheduler=distilled_scheduler,
            total_steps=12,
            inject=0.42,
            skip_if_unmasked=True,
        )
        temporal_sampler = graph.add(H3_TEMPORAL_SAMPLER_NODE, s_noise=1.0)
    else:
        normal_inject = {1: 0.28, 2: 0.42, 3: 0.50}[clamped_steps]
        temporal_sigmas = graph.add(
            H3_TEMPORAL_SCHEDULE_NODE,
            model=temporal_model_ref,
            samples=cropped_samples_ref,
            scheduler=scheduler,
            total_steps=max(4, int(steps)),
            inject=normal_inject,
            skip_if_unmasked=True,
        )
        temporal_sampler = sampler
    temporal_noise = Graph.out(
        graph.add("RandomNoise", noise_seed=(int(seed) + 1) % (2**63 - 1))
    )
    temporal_sampled = graph.add(
        "SamplerCustomAdvanced",
        noise=temporal_noise,
        guider=Graph.out(temporal_guider),
        sampler=Graph.out(temporal_sampler),
        sigmas=Graph.out(temporal_sigmas),
        latent_image=cropped_samples_ref,
    )
    merged = graph.add(
        H3_TEMPORAL_MERGE_NODE,
        full_samples=temporal_samples_ref,
        sampled_crop=Graph.out(temporal_sampled),
        stitch_plan=stitch_plan_ref,
    )
    return Graph.out(merged, 0), hold_map_ref


def finish_sampling(
    graph: Graph,
    *,
    model_ref: list[Any],
    conditioning_ref: list[Any],
    latent_ref: list[Any],
    video_vae_ref: list[Any],
    audio_vae_ref: list[Any],
    seed: int,
    steps: int,
    scheduler: str,
    turbo_variant: str | None,
    filename_prefix: str,
    sampler_name: str = "res_multistep",
    result_format: str = DEFAULT_RESULT_FORMAT,
    image_frames: int = DEFAULT_IMAGE_FRAMES,
    image_vae_ref: list[Any] | None = None,
    single_frame_images: bool = False,
    initial_conditioning_ref: list[Any] | None = None,
    initial_latent_ref: list[Any] | None = None,
    latent_upscale_model_name: str | None = None,
    latent_upscale_precision: str = "bf16",
    latent_upscale_width: int | None = None,
    latent_upscale_height: int | None = None,
    latent_upscale_refine_steps: int = 2,
    temporal_upscale_model_name: str | None = None,
    temporal_upscale_mode: str = "auto_adaptive_4x (1x/2x/3x/4x)",
    temporal_upscale_steps: int = 2,
    refinement_lora_name: str | None = None,
    refinement_variant: str | None = None,
    refinement_model_ref: list[Any] | None = None,
    stage_model_offload: bool = False,
    smart_stage_offload: bool = False,
    conditioning_cache_key: str | None = None,
    veda_dense_tail: bool = False,
    continuation_ref: list[Any] | None = None,
    continuation_frames: int = 39,
    latent_output_prefix: str | None = None,
    manual_sigmas: str | None = None,
    noise_ref: list[Any] | None = None,
    prepare_refinement: Callable[[list[Any]], list[Any]] | None = None,
    context_windows: dict[str, Any] | None = None,
    cache_mode: str = "Off",
    accelerator_preset: str = DEFAULT_H3_ACCELERATOR_PRESET,
    available_nodes: set[str] | None = None,
) -> None:
    result_format = normalize_result_format(result_format)
    use_temporal_upscale = temporal_upscale_model_name is not None and result_format == "Video"
    if use_temporal_upscale and (
        context_windows is not None
        or continuation_ref is not None
        or latent_output_prefix is not None
        or prepare_refinement is not None
    ):
        raise H3Error(
            "Temporal latent upscaling is only supported on single-window H3 videos without continuation or Remake holds."
        )
    hold_map_ref: list[Any] | None = None
    stage_offload_enabled_ref: list[Any] | None = None
    if stage_model_offload:
        if smart_stage_offload:
            if not conditioning_cache_key:
                raise H3Error("Smart H3 stage offload requires a conditioning key.")
            policy = graph.add(
                H3_STAGE_OFFLOAD_POLICY_NODE,
                conditioning=conditioning_ref,
                latent=latent_ref,
                additional_conditioning=initial_conditioning_ref or conditioning_ref,
                additional_latent=initial_latent_ref or latent_ref,
                cache_key=conditioning_cache_key,
            )
            conditioning_ref, latent_ref = Graph.out(policy, 0), Graph.out(policy, 1)
            initial_conditioning_ref = Graph.out(policy, 2)
            initial_latent_ref = Graph.out(policy, 3)
            stage_offload_enabled_ref = Graph.out(policy, 4)
        else:
            (
                conditioning_ref,
                latent_ref,
                initial_conditioning_ref,
                initial_latent_ref,
            ) = add_h3_stage_offload(
                graph,
                conditioning_ref,
                latent_ref,
                initial_conditioning_ref,
                initial_latent_ref,
            )
    if refinement_variant in H3_REGENERATE_MODELS:
        latent_upscale_refine_steps = 3
    use_h3_accelerator = str(cache_mode).strip().lower() == "accelerator"
    noise_ref = noise_ref or Graph.out(graph.add("RandomNoise", noise_seed=int(seed)))
    stage1_model_ref = model_ref
    if context_windows is not None:
        stage1_model_ref = _add_context_windows(
            graph,
            model_ref,
            context_length=context_windows["context_length"],
            context_overlap=context_windows["context_overlap"],
            fuse_method=context_windows["fuse_method"],
            sequential_steps=context_windows["sequential_steps"],
            carry_frames=context_windows["carry_frames"],
        )
    if use_h3_accelerator:
        stage1_model_ref = _add_h3_accelerator(
            graph,
            stage1_model_ref,
            preset=accelerator_preset,
            available_nodes=available_nodes,
        )
    refinement_model_ref = (
        h3_refinement_attention_model(
            graph, refinement_model_ref or model_ref,
            refine_steps=latent_upscale_refine_steps, veda_dense_tail=veda_dense_tail,
        )
        if latent_upscale_model_name is not None
        else stage1_model_ref
    )
    if latent_upscale_model_name is not None:
        refinement_guard = graph.add(
            H3_REFINEMENT_COMPILER_GUARD_NODE,
            model=refinement_model_ref,
            min_video_volume=1_500_000,
        )
        refinement_model_ref = Graph.out(refinement_guard)
        if context_windows is not None and context_windows.get("stage2_context_length"):
            refinement_model_ref = _add_context_windows(
                graph,
                refinement_model_ref,
                context_length=context_windows["stage2_context_length"],
                context_overlap=context_windows["context_overlap"],
                fuse_method=context_windows["fuse_method"],
                sequential_steps=0,
                carry_frames=context_windows["carry_frames"],
            )
        # Skip Stage 2 below 3 refine steps: Residual Forecast is inactive <= 6 steps,
        # and Ref-KV captures at step 1 with zero replay steps on a 1–2 step pass.
        if use_h3_accelerator and int(latent_upscale_refine_steps) >= 3:
            refinement_model_ref = _add_h3_accelerator(
                graph,
                refinement_model_ref,
                preset=accelerator_preset,
                available_nodes=available_nodes,
            )
    guider = None
    if not (use_temporal_upscale and latent_upscale_model_name is not None):
        guider = graph.add(
            "BasicGuider", model=refinement_model_ref, conditioning=conditioning_ref
        )
    use_larry_sampler = turbo_variant is not None and turbo_uses_custom_nodes(
        turbo_variant
    )
    sampler = (
        graph.add(LARRY_TURBO_SAMPLER_NODE)
        if use_larry_sampler
        else graph.add(CORE_SAMPLER_NODE, sampler_name=sampler_name)
    )
    if manual_sigmas is not None:
        sigmas = graph.add("ManualSigmas", sigmas=manual_sigmas)
    elif turbo_variant == PIKA_FLEX:
        steps = 6
        sigmas = graph.add("ManualSigmas", sigmas=PIKA_FLEX_SIGMAS)
    else:
        sigmas = graph.add(
            "BasicScheduler",
            model=stage1_model_ref if use_h3_accelerator else model_ref,
            scheduler=scheduler,
            steps=int(steps),
            denoise=1.0,
        )
    if latent_upscale_model_name is not None:
        if initial_conditioning_ref is None or initial_latent_ref is None:
            raise H3Error("H3 latent upscaling requires a low-resolution H3 stage.")
        regenerate = refinement_variant in H3_REGENERATE_MODELS
        refine_sigmas_ref, refinement_sampler = add_refinement_schedule(
            graph, sigmas=sigmas, steps=steps, sampler=sampler, turbo_variant=turbo_variant,
            refinement_lora_name=refinement_lora_name, refinement_variant=refinement_variant,
            refinement_model_ref=refinement_model_ref, latent_upscale_refine_steps=latent_upscale_refine_steps,
        )
        initial_guider = graph.add(
            "BasicGuider",
            model=stage1_model_ref,
            conditioning=initial_conditioning_ref,
        )
        initial_sampled = graph.add(
            "SamplerCustomAdvanced",
            noise=noise_ref,
            guider=Graph.out(initial_guider),
            sampler=Graph.out(sampler),
            sigmas=Graph.out(sigmas),
            latent_image=initial_latent_ref,
        )
        initial_sampled_ref = Graph.out(initial_sampled)
        audio_samples = initial_sampled_ref
        spatial_input_ref = initial_sampled_ref
        if use_temporal_upscale:
            spatial_input_ref, hold_map_ref = _add_temporal_latent_upscale(
                graph,
                samples_ref=initial_sampled_ref,
                conditioning_ref=initial_conditioning_ref,
                model_ref=model_ref,
                seed=seed,
                steps=steps,
                scheduler=scheduler,
                turbo_variant=turbo_variant,
                sampler=sampler,
                temporal_upscale_model_name=temporal_upscale_model_name,
                temporal_upscale_mode=temporal_upscale_mode,
                temporal_upscale_steps=temporal_upscale_steps,
                veda_dense_tail=veda_dense_tail,
                guard_full_res=False,
            )
            remapped_cond = graph.add(
                H3_TEMPORAL_REMAP_CONDITIONING_NODE,
                conditioning=conditioning_ref,
                hold_map=hold_map_ref,
            )
            guider = graph.add(
                "BasicGuider",
                model=refinement_model_ref,
                conditioning=Graph.out(remapped_cond),
            )
        if stage_model_offload:
            (
                _unused_conditioning,
                spatial_input_ref,
                _unused_additional_conditioning,
                _unused_additional_latent,
            ) = add_h3_stage_offload(
                graph,
                conditioning_ref,
                spatial_input_ref,
                enabled_ref=stage_offload_enabled_ref,
            )
            if not use_temporal_upscale:
                audio_samples = spatial_input_ref
        separated = graph.add(
            H3_SEPARATE_AV_LATENT_NODE,
            latent=spatial_input_ref,
        )
        upscaled_video = add_h3_latent_upscale(
            graph, Graph.out(separated, 0),
            model_name=latent_upscale_model_name,
            precision=latent_upscale_precision,
            width=latent_upscale_width, height=latent_upscale_height,
        )
        combined = graph.add(
            H3_COMBINE_AV_LATENT_NODE,
            video_latent=upscaled_video,
            audio_latent=Graph.out(separated, 1),
        )
        combined_ref = Graph.out(combined)
        if continuation_ref is not None:
            if regenerate:
                raise H3Error("Storyboard flow scenes can't use the H3 Regenerate refiner.")
            # Re-pastes the full-resolution tail and replaces the stage-one mask.
            combined_ref = Graph.out(graph.add(
                H3_CONTINUATION_PREFIX_NODE, latent=combined_ref,
                source=continuation_ref, context_frames=int(continuation_frames),
            ))
        if latent_output_prefix is not None:
            graph.add(H3_SAVE_AV_LATENT_NODE, latent=Graph.out(initial_sampled),
                      filename_prefix=f"{latent_output_prefix}_stage1")
        if regenerate:
            combined_ref = Graph.out(graph.add(
                "H3RegeneratePrepareLatent", latent=combined_ref, audio_vae=audio_vae_ref,
            ))
        if prepare_refinement is not None:
            combined_ref = prepare_refinement(combined_ref)
        if stage_model_offload:
            (
                _unused_conditioning,
                combined_ref,
                _unused_additional_conditioning,
                _unused_additional_latent,
            ) = add_h3_stage_offload(
                graph,
                conditioning_ref,
                combined_ref,
                enabled_ref=stage_offload_enabled_ref,
            )
        sampled = graph.add(
            "SamplerCustomAdvanced",
            noise=noise_ref,
            guider=Graph.out(guider),
            sampler=Graph.out(refinement_sampler),
            sigmas=refine_sigmas_ref,
            latent_image=combined_ref,
        )
        sampled_ref = Graph.out(sampled)
    else:
        sampled = graph.add(
            "SamplerCustomAdvanced",
            noise=noise_ref,
            guider=Graph.out(guider),
            sampler=Graph.out(sampler),
            sigmas=Graph.out(sigmas),
            latent_image=latent_ref,
        )
        sampled_ref = Graph.out(sampled)
        audio_samples = sampled_ref
        if use_temporal_upscale:
            sampled_ref, hold_map_ref = _add_temporal_latent_upscale(
                graph,
                samples_ref=sampled_ref,
                conditioning_ref=conditioning_ref,
                model_ref=model_ref,
                seed=seed,
                steps=steps,
                scheduler=scheduler,
                turbo_variant=turbo_variant,
                sampler=sampler,
                temporal_upscale_model_name=temporal_upscale_model_name,
                temporal_upscale_mode=temporal_upscale_mode,
                temporal_upscale_steps=temporal_upscale_steps,
                veda_dense_tail=veda_dense_tail,
                guard_full_res=True,
            )
    if latent_output_prefix is not None:
        graph.add(H3_SAVE_AV_LATENT_NODE, latent=sampled_ref, filename_prefix=latent_output_prefix)
    if stage_model_offload:
        (
            _unused_conditioning,
            sampled_ref,
            _unused_additional_conditioning,
            audio_samples,
        ) = add_h3_stage_offload(
            graph,
            conditioning_ref,
            sampled_ref,
            conditioning_ref,
            audio_samples,
            enabled_ref=stage_offload_enabled_ref,
        )
    if result_format == "Image":
        requested_frames = validate_image_frame_count(image_frames)
        decode_samples = sampled_ref
        if single_frame_images:
            slices = graph.add(
                H3_IMAGE_SLICES_NODE,
                latent=decode_samples,
                frames=requested_frames,
            )
            decode_samples = Graph.out(slices)
        images = graph.add(
            "VAEDecode",
            samples=decode_samples,
            vae=image_vae_ref or video_vae_ref,
        )
        image_ref = Graph.out(images)
        native_frames = image_sampling_length(requested_frames)
        if not single_frame_images and requested_frames != native_frames:
            selected = graph.add(
                "ImageFromBatch",
                image=image_ref,
                batch_index=0,
                length=requested_frames,
            )
            image_ref = Graph.out(selected)
        graph.add(
            "SaveImage",
            images=image_ref,
            filename_prefix=filename_prefix,
        )
        return

    if result_format == "Audio":
        audio = graph.add("VAEDecodeAudio", samples=audio_samples, vae=audio_vae_ref)
        graph.add(
            "SaveAudioMP3",
            audio=Graph.out(audio),
            filename_prefix=filename_prefix,
            quality="V0",
        )
        return

    if hold_map_ref is not None:
        images = graph.add(
            H3_TEMPORAL_DECODE_NODE,
            samples=sampled_ref,
            vae=video_vae_ref,
            hold_map=hold_map_ref,
            trim_tail_padding=True,
            unload_models_first=bool(stage_model_offload),
            post_sharpen=0.0,
        )
    else:
        images = graph.add("VAEDecode", samples=sampled_ref, vae=video_vae_ref)
    audio = graph.add("VAEDecodeAudio", samples=audio_samples, vae=audio_vae_ref)
    video = graph.add(
        "CreateVideo",
        images=Graph.out(images),
        audio=Graph.out(audio),
        fps=24.0,
        bit_depth=8,
    )
    graph.add(
        H3_NVENC_SAVE_NODE,
        video=Graph.out(video),
        filename_prefix=filename_prefix,
        preset="p4",
        constant_quality=23,
    )


@dataclass(frozen=True)
class H3GraphOptions:
    """Everything an H3 graph needs besides its prompt, conditioning media and output naming.

    A new H3 setting becomes one field here; both builders accept it by name.
    """

    width: int
    height: int
    duration: float
    steps: int
    seed: int
    scheduler: str
    turbo_lora_name: str | None
    turbo_variant: str
    turbo_strength: float
    use_sol: bool
    sol_tau: float
    sol_thresh_type: str
    sol_exact_mode: str
    sol_dense_steps: int
    sol_step_off: float
    sol_sink_tokens: int
    cache_mode: str
    fbcache_preset: str
    fbcache_threshold: float
    fbcache_start: float
    fbcache_end: float
    fbcache_max_hits: int
    fbcache_temporal_guard: bool
    easycache_threshold: float
    easycache_start: float
    easycache_end: float
    easycache_verbose: bool
    model_name: str
    models: ModelConfig
    available_nodes: set[str]
    video_encoder: str = "Original"
    lightvae_decoder: str = "none"
    use_lynnreal_vae: bool = False
    use_sol_vae: bool = False
    use_crisp_vae: bool = False
    use_int8_vae: bool = False
    use_trt_vae: bool = False
    use_sage: bool = False
    use_sla: bool = False
    use_veda: bool = False
    sla_preset: str = DEFAULT_SLA_PRESET
    latent_upscale_model_name: str | None = None
    latent_upscale_precision: str = "bf16"
    latent_upscale_refine_steps: int = 2
    temporal_upscale_model_name: str | None = None
    temporal_upscale_mode: str = "auto_adaptive_4x (1x/2x/3x/4x)"
    temporal_upscale_steps: int = 2
    refinement_lora_name: str | None = None
    refinement_variant: str | None = None
    result_format: str = DEFAULT_RESULT_FORMAT
    image_frames: int = DEFAULT_IMAGE_FRAMES
    image_vae: str = DEFAULT_IMAGE_VAE
    text_encoder_name: str | None = None
    encoder_small_input: bool = False
    reuse_unchanged_inputs: bool = True
    stage_model_offload: bool = False
    smart_stage_offload: bool = False
    # FL2VA only: Ref2VA never applies the bridge.
    semantic_bridge: bool = False
    semantic_bridge_alpha: float = 0.10
    # T2VA / I2VA / Ref2VA: SOLRICKS Silent Acting motion LoRA.
    singularity_r32: bool = False
    silent_acting_lora_name: str | None = None
    silent_acting_strength: float = DEFAULT_SILENT_ACTING_STRENGTH
    # Ref2VA only: reference-token codec pruning + reference-row LoRA.
    codecopsd: bool = False
    codecopsd_pruning: str = "default"
    codecopsd_drop_rate: int = 66
    codecopsd_vlm_drop: bool = True
    # Storyboard: output-relative latents of the previous take (full resolution,
    # and stage one when latent upscale is on), and where this take saves its own.
    continuation_source: str | None = None
    continuation_stage_source: str | None = None
    # Instead of saved latents: an input-relative clip (a scene from Media) whose end is
    # encoded here, at each stage's canvas, with this run's own VAEs.
    continuation_video: str | None = None
    continuation_frames: int = 39
    latent_output_prefix: str | None = None
    output_prefix: str | None = None
    accelerator_preset: str = DEFAULT_H3_ACCELERATOR_PRESET


FL2VA_ONLY_OPTIONS = frozenset({"semantic_bridge", "semantic_bridge_alpha"})
REF2VA_ONLY_OPTIONS = frozenset({
    "singularity_r32",
    "codecopsd", "codecopsd_pruning", "codecopsd_drop_rate", "codecopsd_vlm_drop",
})


def _options_signature(mode_parameters, *, exclude=frozenset()):
    """A builder's full keyword signature: its own media parameters, every option, output naming."""
    keyword = inspect.Parameter.KEYWORD_ONLY
    options = [
        inspect.Parameter(
            option.name, keyword, annotation=option.type,
            default=inspect.Parameter.empty if option.default is MISSING else option.default,
        )
        for option in fields(H3GraphOptions)
        if option.name not in exclude
    ]
    naming = [inspect.Parameter("output_stamp", keyword, default="0", annotation=str),
              inspect.Parameter("output_nonce", keyword, default="", annotation=str)]
    return inspect.Signature([*mode_parameters, *options, *naming], return_annotation=dict[str, Any])


def _add_options_model_stack(
    graph: Graph, options: H3GraphOptions, veda_key: str, *, adapter_lora_name: str | None = None,
    use_codecopsd: bool = False,
):
    o = options
    return add_model_stack(
        graph,
        o.model_name,
        o.models,
        turbo_lora_name=o.turbo_lora_name,
        turbo_variant=o.turbo_variant,
        turbo_strength=o.turbo_strength,
        use_sol=o.use_sol,
        sol_tau=o.sol_tau,
        sol_thresh_type=o.sol_thresh_type,
        sol_exact_mode=o.sol_exact_mode,
        sol_dense_steps=o.sol_dense_steps,
        sol_step_off=o.sol_step_off,
        sol_sink_tokens=o.sol_sink_tokens,
        cache_mode=o.cache_mode,
        fbcache_preset=o.fbcache_preset,
        fbcache_threshold=o.fbcache_threshold,
        fbcache_start=o.fbcache_start,
        fbcache_end=o.fbcache_end,
        fbcache_max_hits=o.fbcache_max_hits,
        fbcache_temporal_guard=o.fbcache_temporal_guard,
        easycache_threshold=o.easycache_threshold,
        easycache_start=o.easycache_start,
        easycache_end=o.easycache_end,
        easycache_verbose=o.easycache_verbose,
        available_nodes=o.available_nodes,
        text_encoder_name=o.text_encoder_name,
        use_lynnreal_vae=o.use_lynnreal_vae,
        use_sol_vae=o.use_sol_vae,
        use_crisp_vae=o.use_crisp_vae,
        lightvae_decoder=o.lightvae_decoder,
        use_int8_vae=o.use_int8_vae,
        use_trt_vae=o.use_trt_vae,
        use_sage=o.use_sage,
        use_sla=o.use_sla,
        use_veda=o.use_veda,
        sampling_steps=o.steps,
        veda_predictor=MODEL_SPECS[veda_key].local_name,
        sla_preset=o.sla_preset,
        adapter_lora_name=adapter_lora_name,
        singularity_r32=o.singularity_r32,
        silent_acting_lora_name=o.silent_acting_lora_name,
        silent_acting_strength=o.silent_acting_strength,
        use_codecopsd=use_codecopsd,
    )


def _build_h3_graph(
    task: str,
    prompt: str,
    options: H3GraphOptions,
    *,
    veda_key: str,
    has_visual_conditioning: bool,
    add_conditioning: Callable[[Graph, dict[str, Any], Any], tuple[str, list[tuple[str, str]]]],
    encoder_settings: dict[str, Any],
    semantic_bridge: bool,
    output_stamp: str,
    output_nonce: str,
    use_codecopsd: bool = False,
) -> dict[str, Any]:
    """The graph both H3 tasks share around their conditioning node.

    ``add_conditioning(graph, inputs, audio_vae_ref)`` adds the task's media loaders,
    completes the node ``inputs`` in place, and returns the conditioning node type and
    the media identities for the conditioning cache key.
    """
    o = options
    result_format = normalize_result_format(o.result_format)
    target_width = snap32(o.width)
    target_height = snap32(o.height)
    active_turbo = (
        o.turbo_variant
        if (o.turbo_lora_name or is_builtin_turbo_variant(o.turbo_variant))
        else None
    )
    context_windows = h3_context_window_plan(
        result_format,
        target_width,
        target_height,
        o.duration,
        o.steps,
        latent_upscale=o.latent_upscale_model_name is not None,
        turbo_variant=active_turbo,
    )
    if context_windows is not None and str(o.cache_mode).strip().lower() not in {"off", "accelerator"}:
        o = replace(o, cache_mode="Off")
    graph = Graph()
    model_ref, clip_ref, video_vae_ref, audio_vae_ref = _add_options_model_stack(
        graph, o, veda_key, use_codecopsd=use_codecopsd,
    )
    conditioning_vae_ref = h3_conditioning_video_vae(
        graph,
        o.models,
        video_vae_ref,
        use_trt_vae=o.use_trt_vae,
        video_encoder=o.video_encoder,
        available_nodes=o.available_nodes,
        has_visual_conditioning=has_visual_conditioning,
    )
    normalized_image_vae = normalize_image_vae(o.image_vae)
    single_frame_images = (
        result_format == "Image" and normalized_image_vae == SINGLE_FRAME_IMAGE_VAE
    )
    image_vae_ref = None
    if single_frame_images:
        if not o.models.image_vae_500k:
            raise H3Error("The 500K single-frame image VAE is not configured.")
        image_loader = graph.add(
            H3_SINGLE_FRAME_VAE_LOADER_NODE,
            base_vae_name=o.models.video_vae,
            decoder_name=o.models.image_vae_500k,
        )
        image_vae_ref = Graph.out(image_loader)

    source_width, source_height = target_width, target_height
    if o.latent_upscale_model_name is not None:
        source_width, source_height, target_width, target_height = (
            h3_latent_upscale_dimensions(target_width, target_height)
        )

    inputs: dict[str, Any] = {
        "vae": conditioning_vae_ref,
        "prompt": prompt,
        "length": (
            selected_image_sampling_length(o.image_frames, normalized_image_vae)
            if result_format == "Image"
            else frame_length(o.duration)
        ),
    }
    conditioning_node, conditioning_media = add_conditioning(graph, inputs, audio_vae_ref)

    # Tie the native H3 node's upstream CLIP identity to the actual
    # conditioning inputs. This forces changed prompts/media to execute while
    # unchanged conditioning can still reuse the encoded result.
    conditioning_cache_key = h3_conditioning_cache_key(
        task,
        prompt,
        o.text_encoder_name or o.models.text_encoder,
        conditioning_media,
        encoder_settings=encoder_settings,
    )
    cache_node = graph.add(
        H3_CONDITIONING_CACHE_NODE,
        clip=clip_ref,
        cache_key=conditioning_cache_key,
        encoder_small_input=o.encoder_small_input,
        reuse_conditioning=o.reuse_unchanged_inputs,
    )
    inputs["clip"] = Graph.out(cache_node)

    target_h3 = graph.add(
        conditioning_node,
        **inputs,
        width=target_width,
        height=target_height,
    )
    initial_h3 = target_h3
    if o.latent_upscale_model_name is not None:
        initial_h3 = graph.add(
            conditioning_node,
            **inputs,
            width=source_width,
            height=source_height,
        )
    target_conditioning = Graph.out(target_h3, 0)
    initial_conditioning = Graph.out(initial_h3, 0)
    target_latent = Graph.out(target_h3, 1)
    initial_latent = Graph.out(initial_h3, 1)
    continuation_ref = None
    if o.continuation_source and o.continuation_video:
        raise H3Error("A scene continues either a take's latent or a video, not both.")
    if o.continuation_source or o.continuation_video:
        if result_format != "Video":
            raise H3Error("Storyboard continuation produces video results only.")
        tail_video = tail_vae_ref = None
        if o.continuation_video:
            if H3_ENCODE_AV_TAIL_NODE not in o.available_nodes:
                raise H3Error(f"Missing {H3_ENCODE_AV_TAIL_NODE} node. Update provisioning and restart ComfyUI.")
            tail_video = graph.add("GetVideoComponents",
                                   video=Graph.out(graph.add("LoadVideo", file=o.continuation_video)))
            # A real encoder: without visual conditioning the run may only hold a decoder.
            tail_vae_ref = conditioning_vae_ref if has_visual_conditioning else h3_conditioning_video_vae(
                graph, o.models, video_vae_ref, use_trt_vae=o.use_trt_vae, video_encoder=o.video_encoder,
                available_nodes=o.available_nodes, has_visual_conditioning=True,
            )

        def source_at(saved, width, height):
            """The previous scene's AV latent: loaded from its take, or encoded from its clip."""
            if tail_video is None:
                return Graph.out(graph.add(H3_LOAD_AV_LATENT_NODE, path=saved))
            return Graph.out(graph.add(
                H3_ENCODE_AV_TAIL_NODE, images=Graph.out(tail_video, 0), audio=Graph.out(tail_video, 1),
                vae=tail_vae_ref, audio_vae=audio_vae_ref, width=width, height=height, frames=H3_TAIL_FRAMES,
            ))

        def continue_from(latent, source):
            return Graph.out(graph.add(
                H3_CONTINUATION_PREFIX_NODE, latent=latent, source=source,
                context_frames=int(o.continuation_frames),
            ))

        if o.latent_upscale_model_name is None:
            target_latent = continue_from(
                target_latent, source_at(o.continuation_source, target_width, target_height))
        else:
            if not o.continuation_video and not o.continuation_stage_source:
                raise H3Error("This take has no stage-one latent to continue a latent-upscale scene from.")
            initial_latent = continue_from(
                initial_latent, source_at(o.continuation_stage_source, source_width, source_height))
            # finish_sampling pastes the full-resolution tail again before refinement.
            continuation_ref = source_at(o.continuation_source, target_width, target_height)
    if semantic_bridge and o.semantic_bridge and o.semantic_bridge_alpha != 0:
        if H3_SEMANTIC_BRIDGE_NODE not in o.available_nodes:
            raise H3Error(
                "Missing H3SemanticBridge node. Update provisioning and restart ComfyUI."
            )

        def bridge(conditioning):
            return Graph.out(
                graph.add(
                    H3_SEMANTIC_BRIDGE_NODE,
                    conditioning=conditioning,
                    alpha=o.semantic_bridge_alpha,
                )
            )

        target_conditioning = bridge(target_conditioning)
        initial_conditioning = (
            target_conditioning
            if initial_h3 == target_h3
            else bridge(initial_conditioning)
        )
    finish_sampling(
        graph,
        model_ref=model_ref,
        conditioning_ref=target_conditioning,
        latent_ref=target_latent,
        video_vae_ref=video_vae_ref,
        audio_vae_ref=audio_vae_ref,
        seed=o.seed,
        steps=o.steps,
        scheduler=o.scheduler,
        turbo_variant=active_turbo,
        sampler_name=turbo_sampler_name(active_turbo or "", o.turbo_lora_name),
        filename_prefix=(
            o.output_prefix
            if o.output_prefix
            else f"h3/image_staging/{task}_{output_stamp}_{output_nonce}"
            if result_format == "Image"
            else f"audio/h3_{task}_{output_stamp}"
            if result_format == "Audio"
            else f"h3/{task}_{output_stamp}"
        ),
        result_format=o.result_format,
        image_frames=o.image_frames,
        image_vae_ref=image_vae_ref,
        single_frame_images=single_frame_images,
        initial_conditioning_ref=initial_conditioning,
        initial_latent_ref=initial_latent,
        latent_upscale_model_name=o.latent_upscale_model_name,
        latent_upscale_precision=o.latent_upscale_precision,
        latent_upscale_width=target_width,
        latent_upscale_height=target_height,
        latent_upscale_refine_steps=o.latent_upscale_refine_steps,
        temporal_upscale_model_name=o.temporal_upscale_model_name,
        temporal_upscale_mode=o.temporal_upscale_mode,
        temporal_upscale_steps=o.temporal_upscale_steps,
        refinement_lora_name=o.refinement_lora_name,
        refinement_variant=o.refinement_variant,
        veda_dense_tail=o.use_veda and resolve_sla_preset(o.sla_preset)[0] == "Quality",
        refinement_model_ref=(
            add_refinement_model(
                graph, model_ref, lora_name=o.refinement_lora_name,
                variant=o.refinement_variant, available_nodes=o.available_nodes,
            ) if o.latent_upscale_model_name is not None else None
        ),
        stage_model_offload=o.stage_model_offload,
        smart_stage_offload=o.smart_stage_offload,
        conditioning_cache_key=conditioning_cache_key,
        continuation_ref=continuation_ref,
        continuation_frames=o.continuation_frames,
        latent_output_prefix=o.latent_output_prefix,
        context_windows=context_windows,
        cache_mode=o.cache_mode,
        accelerator_preset=o.accelerator_preset,
        available_nodes=o.available_nodes,
    )
    return graph.nodes


def build_fl2va_graph(
    *,
    prompt: str,
    first_image: str | None,
    last_image: str | None,
    voice_reference_audios: list[str] | None = None,
    output_stamp: str = "0",
    output_nonce: str = "",
    **settings: Any,
) -> dict[str, Any]:
    """Text, first/last-frame and FL2VA voice-reference generation. ``settings`` are :class:`H3GraphOptions`."""
    unexpected = REF2VA_ONLY_OPTIONS & set(settings)
    if unexpected:
        raise TypeError(f"build_fl2va_graph() got unexpected keyword arguments: {', '.join(sorted(unexpected))}")
    options = H3GraphOptions(**settings)

    def add_conditioning(graph, inputs, audio_vae_ref):
        conditioning_media: list[tuple[str, str]] = []
        if first_image:
            conditioning_media.append(("first_image", first_image))
            inputs["first_frame"] = Graph.out(graph.add("LoadImage", image=first_image))
        if last_image:
            conditioning_media.append(("last_image", last_image))
            inputs["last_frame"] = Graph.out(graph.add("LoadImage", image=last_image))
        if not voice_reference_audios:
            return "MiniMaxH3ImageToVideo", conditioning_media
        if not (first_image or last_image):
            raise H3Error("FL2VA voice references require a first or last frame.")
        if len(voice_reference_audios) > MAX_REFERENCE_AUDIOS:
            raise H3Error("FL2VA supports up to three voice references.")
        conditioning_node = "MiniMaxH3AudioConditioningT8"
        missing = {conditioning_node, "LoadAudio"} - options.available_nodes
        if missing:
            raise H3Error(
                "Missing FL2VA voice-reference nodes: "
                + ", ".join(sorted(missing))
                + ". Update provisioning and restart ComfyUI."
            )
        inputs["video_vae"] = inputs.pop("vae")
        inputs.update(
            audio_vae=audio_vae_ref,
            task_type="Hybrid",
            audio_mode="native",
            audio_denoise_strength=0.35,
            add_source_as_reference=False,
            prompt_primary_audio_ordinal=0,
            strict_prompt_tags=True,
            ref_image_size="match",
            reference_video_policy="official_2_to_15s",
        )
        for index, path in enumerate(voice_reference_audios, 1):
            conditioning_media.append((f"fl2va_audio_{index}", path))
            inputs[f"ref_audios.ref_audio_{index}"] = Graph.out(graph.add("LoadAudio", audio=path))
        return conditioning_node, conditioning_media

    return _build_h3_graph(
        "fl2va", prompt, options,
        veda_key="veda_t2va",
        has_visual_conditioning=bool(first_image or last_image),
        add_conditioning=add_conditioning,
        encoder_settings={
            "encoder_small_input": options.encoder_small_input,
            **({"video_encoder": options.video_encoder} if options.video_encoder != "Original" else {}),
        },
        semantic_bridge=True,
        output_stamp=output_stamp,
        output_nonce=output_nonce,
    )


build_fl2va_graph.__signature__ = _options_signature([
    inspect.Parameter("prompt", inspect.Parameter.KEYWORD_ONLY, annotation=str),
    inspect.Parameter("first_image", inspect.Parameter.KEYWORD_ONLY, annotation=str | None),
    inspect.Parameter("last_image", inspect.Parameter.KEYWORD_ONLY, annotation=str | None),
    inspect.Parameter("voice_reference_audios", inspect.Parameter.KEYWORD_ONLY, default=None,
                      annotation=list[str] | None),
], exclude=REF2VA_ONLY_OPTIONS)


def build_ref2va_graph(
    *,
    prompt: str,
    reference_images: list[str],
    reference_videos: list[str],
    reference_audios: list[str],
    ref_image_size: str,
    output_stamp: str = "0",
    output_nonce: str = "",
    **settings: Any,
) -> dict[str, Any]:
    """Reference-media generation. ``settings`` are :class:`H3GraphOptions` except the FL2VA-only ones."""
    unexpected = FL2VA_ONLY_OPTIONS & set(settings)
    if unexpected:
        raise TypeError(f"build_ref2va_graph() got unexpected keyword arguments: {', '.join(sorted(unexpected))}")
    options = H3GraphOptions(**settings)
    use_codecopsd = bool(options.codecopsd and (reference_images or reference_videos))

    def add_conditioning(graph, inputs, audio_vae_ref):
        conditioning_media: list[tuple[str, str]] = []
        if use_codecopsd:
            if H3_CODECOPSD_ENCODE_NODE not in options.available_nodes:
                raise H3Error(
                    "CodecOPSD was requested, but CodecOPSDRef2VAEncode is not loaded. "
                    "Re-run setup_h3.py and restart ComfyUI."
                )
            inputs.update(
                audio_vae=audio_vae_ref,
                codec_pruning=str(options.codecopsd_pruning),
                drop_rate=int(options.codecopsd_drop_rate),
                vlm_drop=bool(options.codecopsd_vlm_drop),
                picture_size="Adjusted (CodecOPSD)",
                video_size="Adjusted (CodecOPSD)",
                vlm_precision="bf16",
            )
        else:
            inputs.update(audio_vae=audio_vae_ref, ref_image_size=ref_image_size)
        for index, path in enumerate(reference_images[:MAX_REFERENCE_IMAGES]):
            conditioning_media.append((f"reference_image_{index}", path))
            inputs[f"ref_images.ref_image_{index}"] = Graph.out(graph.add("LoadImage", image=path))
        for index, path in enumerate(reference_videos[:MAX_REFERENCE_VIDEOS]):
            conditioning_media.append((f"reference_video_{index}", path))
            loaded = graph.add("LoadVideo", file=path)
            components = graph.add("GetVideoComponents", video=Graph.out(loaded))
            # Pass LoadVideo directly into CodecOPSD so it decodes via imageio-ffmpeg
            # bit-exact with training and reuses its decoded-frame cache across prompt edits.
            inputs[f"ref_videos.ref_video_{index}"] = (
                Graph.out(loaded) if use_codecopsd else Graph.out(components, 0)
            )
            inputs[f"ref_video_audios.ref_video_audio_{index}"] = Graph.out(components, 1)
        for index, path in enumerate(reference_audios[:MAX_REFERENCE_AUDIOS]):
            conditioning_media.append((f"reference_audio_{index}", path))
            inputs[f"ref_audios.ref_audio_{index}"] = Graph.out(graph.add("LoadAudio", audio=path))
        return (H3_CODECOPSD_ENCODE_NODE if use_codecopsd else "MiniMaxH3ReferenceToVideo"), conditioning_media

    return _build_h3_graph(
        "ref2va", prompt, options,
        veda_key="veda_r2va",
        has_visual_conditioning=bool(reference_images or reference_videos),
        add_conditioning=add_conditioning,
        encoder_settings={
            **({"video_encoder": options.video_encoder} if options.video_encoder != "Original" else {}),
            "ref_image_size": ref_image_size,
            "encoder_small_input": options.encoder_small_input,
            **(
                {
                    "codecopsd": True,
                    "codecopsd_pruning": str(options.codecopsd_pruning),
                    "codecopsd_drop_rate": int(options.codecopsd_drop_rate),
                    "codecopsd_vlm_drop": bool(options.codecopsd_vlm_drop),
                }
                if use_codecopsd
                else {}
            ),
        },
        semantic_bridge=False,
        output_stamp=output_stamp,
        output_nonce=output_nonce,
        use_codecopsd=use_codecopsd,
    )


build_ref2va_graph.__signature__ = _options_signature([
    inspect.Parameter("prompt", inspect.Parameter.KEYWORD_ONLY, annotation=str),
    inspect.Parameter("reference_images", inspect.Parameter.KEYWORD_ONLY, annotation=list[str]),
    inspect.Parameter("reference_videos", inspect.Parameter.KEYWORD_ONLY, annotation=list[str]),
    inspect.Parameter("reference_audios", inspect.Parameter.KEYWORD_ONLY, annotation=list[str]),
    inspect.Parameter("ref_image_size", inspect.Parameter.KEYWORD_ONLY, annotation=str),
], exclude=FL2VA_ONLY_OPTIONS)


def build_remake_graph(
    *,
    prompt: str,
    source_video: str,
    pictures: list[str],
    pins: tuple[int, ...],
    frames: int,
    lora_name: str,
    sigmas: str,
    keyframe_until: float,
    output_stamp: str = "0",
    output_nonce: str = "",
    held_frames: str | None = None,
    **settings: Any,
) -> dict[str, Any]:
    """Viggle Remake on the selected H3 model stack. ``settings`` are :class:`H3GraphOptions`.

    ``source_video`` is already trimmed to ``frames`` at 24 fps on the sampled canvas. The model,
    encoders, attention, memory and finishing are the regular H3 ones. Latent upscale refines with
    the same conditioning: a reference at the doubled size would quadruple the job.
    ``held_frames`` is a clip of the previous window's render that starts this one, in every pass.
    """
    o = H3GraphOptions(**settings)
    context_windows = remake_context_window_plan(
        int(frames), latent_upscale=o.latent_upscale_model_name is not None,
    )
    if context_windows is not None and str(o.cache_mode).strip().lower() not in {"off", "accelerator"}:
        o = replace(o, cache_mode="Off")
    graph = Graph()
    model_ref, clip_ref, video_vae_ref, audio_vae_ref = _add_options_model_stack(
        graph, o, "veda_t2va", adapter_lora_name=lora_name,
    )
    conditioning_vae_ref = h3_conditioning_video_vae(
        graph, o.models, video_vae_ref, use_trt_vae=o.use_trt_vae, video_encoder=o.video_encoder,
        available_nodes=o.available_nodes, has_visual_conditioning=True,
    )
    model_ref = Graph.out(graph.add("RemakeKeyframeUntil", model=model_ref, keyframe_until=float(keyframe_until)))

    target_width, target_height = snap32(o.width), snap32(o.height)
    source_width, source_height = target_width, target_height
    if o.latent_upscale_model_name is not None:
        source_width, source_height, target_width, target_height = (
            h3_latent_upscale_dimensions(target_width, target_height)
        )
    conditioning_media = [("remake_source", source_video),
                          *((f"remake_picture_{index}", path) for index, path in enumerate(pictures, 1))]
    timestamp_inputs = {}
    if context_windows is not None:
        timestamp_inputs["timestamp_frames"] = context_windows["context_length"]
        if context_windows["stage2_context_length"]:
            timestamp_inputs["refinement_timestamp_frames"] = context_windows["stage2_context_length"]
    conditioning_cache_key = h3_conditioning_cache_key(
        "remake", prompt, o.text_encoder_name or o.models.text_encoder, conditioning_media,
        encoder_settings={
            **({"video_encoder": o.video_encoder} if o.video_encoder != "Original" else {}),
            "frames": int(frames),
            **timestamp_inputs,
            "encoder_small_input": o.encoder_small_input,
        },
    )
    clip_cache = graph.add(
        H3_CONDITIONING_CACHE_NODE, clip=clip_ref, cache_key=conditioning_cache_key,
        encoder_small_input=o.encoder_small_input, reuse_conditioning=o.reuse_unchanged_inputs,
    )
    loaded = graph.add("LoadVideo", file=source_video)
    components = graph.add("GetVideoComponents", video=Graph.out(loaded))
    inputs: dict[str, Any] = {
        "clip": Graph.out(clip_cache),
        "vae": conditioning_vae_ref,
        "audio_vae": audio_vae_ref,
        "audio": Graph.out(components, 1),
        "prompt": prompt,
        "pins": (", ".join("-" if pin is None else str(int(pin)) for pin in pins)
                 if any(pin is not None for pin in pins) else ""),
        "frames": int(frames),
        **timestamp_inputs,
        **{f"ref_{index}": Graph.out(graph.add("LoadImage", image=path))
           for index, path in enumerate(pictures, 1)},
    }

    node = graph.add("RemakeConditioning", **inputs, source=Graph.out(components),
                     short_edge=min(source_width, source_height))
    noise = graph.add("RemakeNoise", positive=Graph.out(node), seed=int(o.seed))
    steps = len(sigmas.split(",")) - 1
    held_ref = None
    if held_frames:
        held_ref = Graph.out(graph.add("GetVideoComponents", video=Graph.out(graph.add("LoadVideo", file=held_frames))))

    def hold_frames(latent_ref):
        if held_ref is None:
            return latent_ref
        return Graph.out(graph.add("RemakeHoldFrames", latent=latent_ref, vae=conditioning_vae_ref, frames=held_ref))

    target_ref = hold_frames(Graph.out(node, 1))
    finish_sampling(
        graph,
        model_ref=model_ref,
        conditioning_ref=Graph.out(node, 2 if "refinement_timestamp_frames" in timestamp_inputs else 0),
        latent_ref=target_ref,
        video_vae_ref=video_vae_ref,
        audio_vae_ref=audio_vae_ref,
        seed=o.seed,
        steps=steps,
        scheduler=o.scheduler,
        turbo_variant=None,
        sampler_name="euler",
        filename_prefix=o.output_prefix or f"h3/remake_{output_stamp}",
        initial_conditioning_ref=Graph.out(node),
        initial_latent_ref=target_ref,
        latent_upscale_model_name=o.latent_upscale_model_name,
        latent_upscale_precision=o.latent_upscale_precision,
        latent_upscale_width=target_width,
        latent_upscale_height=target_height,
        latent_upscale_refine_steps=refine_tail_steps(sigmas, o.latent_upscale_refine_steps),
        veda_dense_tail=o.use_veda and resolve_sla_preset(o.sla_preset)[0] == "Quality",
        stage_model_offload=o.stage_model_offload,
        smart_stage_offload=o.smart_stage_offload,
        conditioning_cache_key=conditioning_cache_key,
        manual_sigmas=sigmas,
        noise_ref=Graph.out(noise),
        prepare_refinement=lambda latent: hold_frames(Graph.out(graph.add("RemakeHoldAudio", latent=latent))),
        context_windows=context_windows,
        cache_mode=o.cache_mode,
        accelerator_preset=o.accelerator_preset,
        available_nodes=o.available_nodes,
    )
    return graph.nodes


def required_nodes_for(
    mode: str,
    use_sol: bool,
    cache_mode: str,
    use_turbo: bool = False,
    turbo_variant: str = LIGHTX2V_4STEP_TURBO,
    model_filename: str = "",
    turbo_lora_filename: str = "",
    use_sage: bool = False,
    use_sla: bool = False,
    use_veda: bool = False,
    latent_upscale: bool = False,
    latent_upscale_method: str = H3_LATENT_UPSCALE_STANDARD,
    temporal_latent_upscale: bool = False,
    result_format: str = DEFAULT_RESULT_FORMAT,
    image_vae: str = DEFAULT_IMAGE_VAE,
    stage_model_offload: bool = False,
    smart_stage_offload: bool = False,
    text_encoder_name: str = "",
    use_codecopsd: bool = False,
    use_silent_acting: bool = False,
    use_context_windows: bool = False,
) -> set[str]:
    result_format = normalize_result_format(result_format)
    common = {
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "RandomNoise",
        "BasicGuider",
        "BasicScheduler",
        "SamplerCustomAdvanced",
    }
    if text_encoder_name in QWEN35_H3_FILENAMES:
        common.add("Qwen35H3Apply")
    if result_format == "Image":
        common |= {"VAEDecode", "SaveImage"}
        if normalize_image_vae(image_vae) == SINGLE_FRAME_IMAGE_VAE:
            common |= {
                H3_SINGLE_FRAME_VAE_LOADER_NODE,
                H3_IMAGE_SLICES_NODE,
            }
        else:
            common.add("ImageFromBatch")
    elif result_format == "Audio":
        common |= {"VAEDecodeAudio", "SaveAudioMP3"}
    else:
        common |= {
            H3_TEMPORAL_DECODE_NODE if temporal_latent_upscale else "VAEDecode",
            "VAEDecodeAudio",
            "CreateVideo",
            H3_NVENC_SAVE_NODE,
        }
    if mode == "Reference media":
        common |= {
            H3_CODECOPSD_ENCODE_NODE if use_codecopsd else "MiniMaxH3ReferenceToVideo",
            "LoadImage",
            "LoadVideo",
            "GetVideoComponents",
            "LoadAudio",
        }
        if use_codecopsd:
            common.add(H3_CODECOPSD_LORA_NODE)
    else:
        common |= {"MiniMaxH3ImageToVideo", "LoadImage"}
    if use_turbo:
        common |= turbo_required_nodes(turbo_variant, turbo_lora_filename)
    else:
        common.add(CORE_SAMPLER_NODE)
    if use_silent_acting or model_filename == MODEL_SPECS["singularity_r32_base"].local_name:
        common.add(CORE_LORA_LOADER_NODE)
    if use_sol:
        common.add(SOL_ATTENTION_NODE)
    if use_sage:
        common.add(SAGE_ATTENTION_NODE)
    if use_sla:
        common.add(SLA_ATTENTION_NODE)
    if use_veda:
        common.add(VEDA_ATTENTION_NODE)
    if latent_upscale:
        common |= {
            "SplitSigmas",
            H3_LATENT_UPSCALER_NODE,
            H3_LATENT_UPSCALER_LOADER_NODE,
            H3_REFINEMENT_COMPILER_GUARD_NODE,
            H3_SEPARATE_AV_LATENT_NODE,
            H3_COMBINE_AV_LATENT_NODE,
        }
        if latent_upscale_method in H3_REGENERATE_MODELS:
            common |= turbo_required_nodes(latent_upscale_method)
    if temporal_latent_upscale and result_format == "Video":
        common |= {
            H3_TEMPORAL_UPSCALER_NODE,
            H3_TEMPORAL_CROP_NODE,
            H3_TEMPORAL_SCHEDULE_NODE,
            H3_TEMPORAL_MERGE_NODE,
            H3_TEMPORAL_DECODE_NODE,
        }
        if use_turbo:
            common.add(H3_TEMPORAL_SAMPLER_NODE)
        if latent_upscale:
            common.add(H3_TEMPORAL_REMAP_CONDITIONING_NODE)
        else:
            common.add(H3_REFINEMENT_COMPILER_GUARD_NODE)
    if stage_model_offload:
        common.add(H3_STAGE_OFFLOAD_NODE)
        if smart_stage_offload:
            common |= {
                H3_CONDITIONING_CACHE_NODE,
                H3_STAGE_OFFLOAD_POLICY_NODE,
            }
    if use_context_windows:
        common.add(H3_CONTEXT_WINDOWS_NODE)
    if "convrot" in model_filename.lower():
        common.add(CHUNK_FEED_FORWARD_NODE)
    if str(cache_mode).strip().lower() == "accelerator":
        common.add(H3_ACCELERATOR_NODE)
    elif str(cache_mode).strip().lower() == "firstblockcache":
        common.add("H3FirstBlockCache")
    elif str(cache_mode).strip().lower() == "spectrum":
        common.add("SpectrumApplyMiniMaxH3")
    elif str(cache_mode).strip().lower() == "easycache":
        common.add("EasyCache")
    elif str(cache_mode).strip().lower() == "forecastcache":
        common.add("ForecastCache")
    return common
