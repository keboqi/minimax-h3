"""Render the execution plan; never independently decide execution policy."""

from __future__ import annotations

import json
from html import escape
from h3_app.decoder_intent import VideoDecoder
from h3_app.policy import h3_context_window_plan
from h3_app.settings import BUILTIN_TURBO, PIKA_FLEX, ResolvedSettings

LABELS = {
    "semantic_bridge": "Semantic Bridge",
    "codecopsd": "CodecOPSD reference pruning",
    "codecopsd_pruning": "CodecOPSD pruning mode",
    "codecopsd_drop_rate": "CodecOPSD video drop rate",
    "codecopsd_vlm_drop": "CodecOPSD VLM drop",
    "silent_acting": "Silent Acting",
    "silent_acting_strength": "Silent Acting strength",
    "steps": "Base sampling steps",
    "text_encoder": "Text encoder",
    "encoder_small_input": "Qwen small input attention",
    "stage_model_offload": "Stage offload",
    "turbo_variant": "Turbo implementation",
    "attention_mode": "Attention",
    "sla_preset": "SLA / Veda preset",
    "scheduler": "Scheduler",
    "latent_upscale_refine_steps": "Refinement steps",
    "latent_upscale_refine_lora": "Refinement LoRA",
    "temporal_latent_upscale": "Temporal latent upscale",
    "temporal_latent_upscale_mode": "Temporal dilation mode",
    "temporal_latent_upscale_steps": "Temporal repair steps",
    "face_refine": "Face refine",
    "face_refine_strength": "Face refine strength",
    "auto_megapixels": "Start-frame cap",
    "image_edit_size": "Image edit size",
    "sol_tau": "Sol tau",
    "sol_thresh_type": "Sol threshold",
    "sol_exact_mode": "Sol prefix mode",
    "sol_dense_steps": "Dense final blocks",
    "cache_mode": "Acceleration",
    "accelerator_preset": "Accelerator preset",
    "dimensions": "Dimensions",
    "image_frames": "Image frames",
}

# The Fine-tune tab holding each recipe setting; the tab strip badges count changes per tab.
FINE_TUNE_TABS = {
    "steps": "Model & sampling",
    "scheduler": "Model & sampling",
    "turbo_variant": "Model & sampling",
    "semantic_bridge": "Model & sampling",
    "auto_megapixels": "Size, seed & canvas",
    "image_edit_size": "Size, seed & canvas",
    "attention_mode": "Speed & attention",
    "sla_preset": "Speed & attention",
    "sol_tau": "Speed & attention",
    "sol_thresh_type": "Speed & attention",
    "sol_exact_mode": "Speed & attention",
    "sol_dense_steps": "Speed & attention",
    "cache_mode": "Speed & attention",
    "accelerator_preset": "Speed & attention",
    "codecopsd": "Speed & attention",
    "codecopsd_pruning": "Speed & attention",
    "codecopsd_drop_rate": "Speed & attention",
    "codecopsd_vlm_drop": "Speed & attention",
    "text_encoder": "Memory & decoding",
    "stage_model_offload": "Memory & decoding",
    "encoder_small_input": "Memory & decoding",
    "latent_upscale_refine_steps": "Upscale & finish",
    "latent_upscale_refine_lora": "Upscale & finish",
    "temporal_latent_upscale": "Upscale & finish",
    "temporal_latent_upscale_mode": "Upscale & finish",
    "temporal_latent_upscale_steps": "Upscale & finish",
    "face_refine": "Upscale & finish",
    "face_refine_strength": "Upscale & finish",
}


def render_settings(
    plan: ResolvedSettings,
    extras: dict | None = None,
    *,
    backend_routing: dict | None = None,
) -> str:
    extras = extras or {}
    effective = plan.effective
    output, sampling, finishing = (
        effective.output,
        effective.sampling,
        effective.finishing,
    )
    routing = backend_routing if isinstance(backend_routing, dict) else extras.get("_backend_routing")
    eff_exec = routing.get("effective") if isinstance(routing, dict) and isinstance(routing.get("effective"), dict) else None
    tela_active = bool(isinstance(routing, dict) and routing.get("active_backend") == "tela" and not routing.get("blocked"))

    def esc(value):
        return escape(str(value), quote=True)

    differences = plan.differences()
    title = effective.preset + (" · Modified" if differences else "")
    fmt = output.result_format
    if fmt == "Image":
        image_seed = "Random seed" if output.seed < 0 else f"Seed {output.seed}"
        return (
            '<section class="h3-setup-card" aria-label="Next run"'
            f' data-settings-ready="{str(bool(extras.get("_settings_ready"))).lower()}" data-changed-tabs="{{}}">'
            '<div class="h3-setup-heading"><strong>Next run · P-H3-Image</strong></div>'
            f'<p>Base model: {esc(effective.model_profile)} · FL2VA + P-H3-Image LoRA</p>'
            f'<p>One image · {output.width}×{output.height} · '
            f'8 steps · Euler · CFG 1 · {esc(image_seed)} · automatic prompt expansion</p>'
            '<p>Dedicated INT8 image text encoder and VAE · BF16 prompt upsampler. '
            'Video sampling, decoder, attention and finishing settings do not apply.</p></section>'
        )
    length = f"{output.duration:g} seconds"
    context_windows = h3_context_window_plan(
        fmt,
        output.width,
        output.height,
        output.duration,
        sampling.steps,
        latent_upscale=finishing.latent_upscale,
        turbo_variant=sampling.turbo_variant if effective.generation_mode == "Turbo" else None,
    )
    if context_windows is not None:
        length += f" · {context_windows['stage1_windows']} sequential windows"
    dimensions = f"{output.width}×{output.height}"
    voice_count = sum(bool(getattr(effective, f"fl2va_audio_{i}")) for i in range(1, 4))
    if effective.mode == "First / last frame" and voice_count:
        length += f" · {voice_count} FL2VA voice reference(s)"
    seed = (
        "Independent random seeds"
        if output.batch_count > 1
        else "Random seed" if output.seed < 0 else f"Seed {output.seed}"
    )

    def detail(label, value):
        return f'<div class="h3-setup-detail"><dt>{esc(label)}</dt><dd>{esc(value)}</dd></div>'

    changes = "".join(
        detail(
            LABELS.get(key, key),
            f"{before} → {after}"
            + (f" · {FINE_TUNE_TABS[key]}" if key in FINE_TUNE_TABS else ""),
        )
        for key, (before, after) in differences.items()
    )
    changed_tabs: dict[str, int] = {}
    for key in differences:
        if key in FINE_TUNE_TABS:
            changed_tabs[FINE_TUNE_TABS[key]] = changed_tabs.get(FINE_TUNE_TABS[key], 0) + 1
    changes = (
        f'<details class="h3-setup-disclosure"><summary>{len(differences)} changes from {esc(effective.preset)}</summary><dl class="h3-setup-changes">{changes}</dl></details>'
        if differences
        else ""
    )
    adjustments = "".join(
        f"<li><strong>{esc(LABELS.get(a.field, a.field))}: {esc(a.effective)}</strong> — {esc(a.reason)}</li>"
        for a in plan.adjustments
    )
    if sampling.text_encoder == "BF16" and not any(
        a.field == "stage_model_offload" for a in plan.adjustments
    ):
        adjustments += "<li><strong>Stage offload: On</strong> — Required by the BF16 text encoder.</li>"
    adjustments = (
        f'<details class="h3-setup-disclosure"><summary>Automatically adjusted / required</summary><ul>{adjustments}</ul></details>'
        if adjustments
        else ""
    )
    issues = "".join(f"<li>{esc(issue)}</li>" for issue in plan.issues)
    issues = (
        f'<div role="alert"><strong>Before generating</strong><ul>{issues}</ul></div>'
        if issues
        else ""
    )
    canvas = (
        f"{output.width // 2}×{output.height // 2}"
        if finishing.latent_upscale
        else dimensions
    )
    builtin_turbo = effective.generation_mode == "Turbo" and sampling.turbo_variant == BUILTIN_TURBO
    enhancement = (
        f"Native 2× refinement · {sampling.latent_upscale_refine_steps} refinement steps"
        + (
            " · Built-in Turbo (no LoRA)"
            if builtin_turbo
            else f" · LoRA {finishing.latent_upscale_refine_lora}"
        )
        if finishing.latent_upscale
        else "Native refinement off"
    )
    if finishing.temporal_latent_upscale:
        temporal_part = (
            f"Temporal de-smear ({finishing.temporal_latent_upscale_mode} · "
            f"{finishing.temporal_latent_upscale_steps} step(s))"
        )
        enhancement = (
            f"{temporal_part} → {enhancement}"
            if finishing.latent_upscale
            else temporal_part
        )
    if finishing.face_refine:
        enhancement += f" · Face refine {finishing.face_refine_strength:g}"
    if finishing.postprocess != "None":
        enhancement += f" · {finishing.postprocess}"
    output_details = detail("Result", f"{fmt} · {length}") + detail("Seed policy", seed)
    if fmt != "Audio":
        output_details += detail("Generation canvas", canvas) + detail(
            "H3 output dimensions", dimensions
        )
        if finishing.postprocess != "None":
            output_details += detail(
                "Finished dimensions", "Resolved during post-processing"
            )
    model_overridden = bool(eff_exec and eff_exec.get("model_overridden"))
    turbo_overridden = bool(eff_exec and eff_exec.get("turbo_overridden"))
    actual_model_label = str(eff_exec["model_label"]) if eff_exec else effective.model_profile
    actual_model_file = str(eff_exec["model_file"]) if eff_exec else ""
    actual_loras = list(eff_exec.get("loras") or []) if eff_exec else []
    actual_turbo = str(eff_exec["turbo_variant"]) if eff_exec and eff_exec.get("turbo_variant") else sampling.turbo_variant
    actual_steps = int(eff_exec["steps"]) if eff_exec and eff_exec.get("steps") is not None else sampling.steps

    if eff_exec:
        model_detail = f"{actual_model_label} ({actual_model_file})"
        if model_overridden:
            model_detail += f" · replaces {effective.model_profile} on Tela"
        technical = detail("Base model (actual)", model_detail)
        if actual_loras:
            lora_detail = ", ".join(
                f"{item['label']} ({item['file']})"
                + (f" [replaces {sampling.turbo_variant} on Tela]" if item.get("overridden") else "")
                for item in actual_loras
            )
        elif builtin_turbo:
            lora_detail = "None (built-in Turbo)"
        else:
            lora_detail = "None"
        technical += detail("LoRAs (actual)", lora_detail)
    else:
        technical = detail("Base model", effective.model_profile)
    technical += detail("Text encoder", sampling.text_encoder)
    technical += detail(
        "Qwen attention",
        (
            "Small input (PyTorch/basic)"
            if sampling.encoder_small_input
            else "Server backend"
        ),
    )
    technical += detail(
        "Stage offload", "On" if sampling.stage_model_offload else "Off"
    )
    gen_detail = effective.generation_mode
    if effective.generation_mode == "Turbo":
        gen_detail += f" / {actual_turbo}"
        if turbo_overridden:
            gen_detail += f" (Tela replaces {sampling.turbo_variant})"
    technical += detail("Generation", gen_detail)
    pika = effective.generation_mode == "Turbo" and actual_turbo == PIKA_FLEX
    technical += detail(
        "Scheduler",
        "Pika fixed sigmas · LCM · 6 steps"
        + (" (Tela)" if turbo_overridden else "")
        if pika
        else f"{sampling.scheduler} · Euler · shifts 12/3 · no LoRA"
        if builtin_turbo
        else sampling.scheduler,
    )
    if pika:
        technical += detail("Pika H3 Flex", "Experimental; deployment GPU validation pending, including native latent upscale/refinement.")
    if builtin_turbo:
        technical += detail("Built-in Turbo", "10Eros v1.0 fuses 8-step Turbo into the base weights (6–12 editable steps); no external Turbo LoRA is loaded.")
    technical += detail(
        "Semantic Bridge",
        (
            f"Experimental v1 · strength {effective.semantic_bridge_alpha:g} · per token"
            if effective.semantic_bridge
            else "Off"
        ),
    )
    technical += detail(
        "Silent Acting",
        (
            f"On · strength {float(effective.silent_acting_strength):g} · SOLRICKS v1 LoRA"
            if effective.silent_acting and float(effective.silent_acting_strength) != 0.0
            else "Off"
        ),
    )
    technical += detail(
        "Attention",
        (
            "Automatic · resolved during preparation"
            if sampling.attention_mode == "Auto"
            else sampling.attention_mode
        ),
    )
    if sampling.attention_mode in {"SLA", "Veda"}:
        technical += detail(f"{sampling.attention_mode} preset", sampling.sla_preset)
    if effective.cache_mode == "Accelerator":
        accel_detail = f"Accelerator · {effective.accelerator_preset}"
        if finishing.latent_upscale:
            accel_detail += (
                " · Stage 1 & 2"
                if sampling.latent_upscale_refine_steps >= 3
                else " · Stage 1"
            )
        technical += detail("Acceleration", accel_detail)
    else:
        technical += detail("Acceleration", effective.cache_mode)
    if context_windows is not None:
        cw_summary = (
            f"{context_windows['stage1_windows']} windows · {context_windows['context_length']}f / "
            f"{context_windows['context_overlap']}f overlap · {context_windows['carry_frames']}f carry · "
            f"{context_windows['sequential_steps']} sequential + {context_windows['joint_steps']} joint steps"
        )
        if context_windows["stage2_context_length"] is not None:
            cw_summary += f" · Stage 2 joint-only {context_windows['stage2_context_length']}f"
        technical += detail("Context windows", cw_summary)
    if effective.mode == "Reference media":
        if effective.codecopsd:
            pruning_summary = (
                f"priority {effective.codecopsd_drop_rate}%"
                if effective.codecopsd_pruning == "priority"
                else effective.codecopsd_pruning
            )
            vlm_summary = "VLM drop on (BF16)" if effective.codecopsd_vlm_drop else "VLM drop off (BF16)"
            technical += detail("CodecOPSD", f"On · {pruning_summary} · {vlm_summary}")
        else:
            technical += detail("CodecOPSD", "Off")
    technical += detail("Video encoder", effective.video_encoder)
    try:
        decoder_label = VideoDecoder.from_flags(
            effective.use_int8_vae, effective.use_lynnreal_vae,
            effective.use_trt_vae, effective.lightvae_decoder, effective.use_sol_vae, effective.use_crisp_vae,
        ).value
    except ValueError:
        decoder_label = "Conflicting decoder selections"
    if fmt == "Audio":
        decoder_label = "Native audio VAE"
    elif fmt == "Image" and "500K" in output.image_vae:
        decoder_label = output.image_vae
    technical += detail("Decoder", decoder_label)
    if finishing.temporal_latent_upscale:
        technical += detail(
            "Temporal upscale",
            f"Native 4x · {finishing.temporal_latent_upscale_mode} · {finishing.temporal_latent_upscale_steps} repair step(s)",
        )
    if finishing.latent_upscale:
        technical += detail(
            "Refinement", extras.get("latent_upscale_method", "Full-frame")
        )
        technical += detail("Latent upscaler", extras.get("latent_upscaler_model", ""))
    metrics = detail("Output", f"{fmt} · {length} · {output.batch_count} variant(s)")
    if fmt != "Audio":
        metrics += detail("H3 output", dimensions)
    metrics += detail(
        "Base sampling",
        f"{effective.generation_mode} · {actual_steps} steps ({eff_exec['sampler']} · Tela)"
        if turbo_overridden and eff_exec
        else f"{effective.generation_mode} · {sampling.steps} steps",
    )
    if eff_exec:
        model_chip_text = (
            f"Model: {actual_model_label} (Tela)"
            if model_overridden
            else f"Base model: {actual_model_label}"
        )
        model_chip_cls = ' class="h3-setup-override"' if model_overridden else ""
        model_chip = f'<span{model_chip_cls} title="{esc(actual_model_file)}">{esc(model_chip_text)}</span>'
        if actual_loras:
            lora_names = " + ".join(str(item["label"]) for item in actual_loras)
            lora_files = ", ".join(str(item["file"]) for item in actual_loras)
            lora_chip_cls = ' class="h3-setup-override"' if any(item.get("overridden") for item in actual_loras) else ""
            lora_prefix = "LoRAs" if len(actual_loras) > 1 else "LoRA"
            lora_suffix = " (Tela)" if any(item.get("overridden") for item in actual_loras) else ""
            lora_chip = f'<span{lora_chip_cls} title="{esc(lora_files)}">{lora_prefix}: {esc(lora_names)}{lora_suffix}</span>'
        elif builtin_turbo:
            lora_chip = '<span>LoRA: Built-in Turbo (none)</span>'
        else:
            lora_chip = '<span>LoRA: None</span>'
        context_chips = model_chip + lora_chip + f"<span>{esc(seed)}</span>"
    else:
        context_chips = f"<span>Base model: {esc(effective.model_profile)}</span><span>{esc(seed)}</span>"
    return (
        f'<section class="h3-setup-card" aria-label="Next run" data-settings-ready="{str(bool(extras.get("_settings_ready"))).lower()}"'
        f' data-changed-tabs="{esc(json.dumps(changed_tabs))}">'
        f'<div class="h3-setup-heading"><strong>Next run</strong><span>{esc(title)}</span></div>'
        f'<dl class="h3-setup-metrics">{metrics}</dl>'
        f'<div class="h3-setup-context">{context_chips}'
        + (f"<span>{esc(enhancement)}</span>" if fmt != "Audio" else "")
        + "</div>"
        + changes
        + adjustments
        + issues
        + '<details class="h3-setup-disclosure"><summary>Execution details</summary>'
        + f'<div class="h3-setup-detail-grid"><dl>{output_details}</dl><dl>{technical}</dl></div></details></section>'
    )
