"""Build the performance section in its existing parent container."""

from __future__ import annotations

from h3_app.catalog import (
    CACHE_MODE_CHOICES,
    CODECOPSD_DROP_RATE_RANGE,
    CODECOPSD_PRUNING_CHOICES,
    H3_ACCELERATOR_PRESETS,
)
from h3_gpu import attention_choices, uses_pytorch_attention

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping

import gradio as gr

if TYPE_CHECKING:
    from ..services import H3ViewServices


@dataclass(frozen=True)
class PerformanceSection:
    accelerator_preset: gr.components.Component
    accelerator_settings: gr.components.Component
    attention_mode: gr.components.Component
    cache_mode: gr.components.Component
    codecopsd: gr.components.Component
    codecopsd_drop_rate: gr.components.Component
    codecopsd_pruning: gr.components.Component
    codecopsd_vlm_drop: gr.components.Component
    easycache_end: gr.components.Component
    easycache_settings: gr.components.Component
    easycache_start: gr.components.Component
    easycache_threshold: gr.components.Component
    easycache_verbose: gr.components.Component
    fbcache_end: gr.components.Component
    fbcache_max_hits: gr.components.Component
    fbcache_preset: gr.components.Component
    fbcache_settings: gr.components.Component
    fbcache_start: gr.components.Component
    fbcache_temporal_guard: gr.components.Component
    fbcache_threshold: gr.components.Component
    scheduler: gr.components.Component
    sla_preset: gr.components.Component
    sla_settings: gr.components.Component
    sol_dense_steps: gr.components.Component
    sol_exact_mode: gr.components.Component
    sol_quality_settings: gr.components.Component
    sol_settings: gr.components.Component
    sol_sink_tokens: gr.components.Component
    sol_step_off: gr.components.Component
    sol_tau: gr.components.Component
    sol_thresh_type: gr.components.Component
    steps: gr.components.Component
    turbo_variant: gr.components.Component


def build_performance_section(
    defaults: Mapping[str, Any],
    services: H3ViewServices,
    performance_section: gr.blocks.BlockContext,
    *,
    sampling_parent=None,
) -> PerformanceSection:
    """Turbo, steps and scheduler in ``sampling_parent``; attention and caching in ``performance_section``."""
    with sampling_parent if sampling_parent is not None else performance_section:
        turbo_variant = gr.Radio(
            list(services.TURBO_SETTINGS),
            value=defaults["turbo_variant"],
            label="Turbo implementation",
            info=(
                "Choose the Turbo adapter. Each variant supplies its trained step count; "
                "steps remain adjustable except Pika H3 Flex's fixed six-step LCM schedule. "
                "Pika downloads the matching FL2VA/Ref2VA adapter on first use; "
                "deployment GPU validation is pending, including native latent upscale. "
                "LightX2V Turbo Fusion v1.0 (4/8-step Full) adapters download on first use, "
                "share weights across T2VA, I2VA, and Ref2VA, and use Euler with video/audio shifts 12/3. "
                "Built-in Turbo (no LoRA) is selected automatically for fused Turbo bases like 10Eros v1.0 "
                "(8-step default, 6–12 editable steps, Euler / shifts 12/3). "
                "Experimental PDMD and DMAD 4-step adapters download on first use "
                "and share weights across conditioning modes. DMAD uses LCM "
                "with video/audio shifts 12/2; reference conditioning is experimental."
            ),
        )
        with gr.Row():
            steps = gr.Slider(4, 30, value=defaults["steps"], step=1, label="Steps")
            scheduler = gr.Radio(
                ["simple", "beta", "normal"],
                value=defaults["scheduler"],
                label="Scheduler",
                info="Controls how sampling steps are distributed across denoising.",
            )
    with performance_section:
        attention_mode = gr.Radio(
            attention_choices(),
            value=defaults["attention_mode"],
            label="Attention",
            interactive=services.SERVER_ATTENTION_BACKEND in {"sol", "sla"},
            info=(
                "This GPU uses SLA sparse attention or PyTorch dense attention. Auto uses PyTorch."
                if uses_pytorch_attention() else
                f"Auto enables Sol-Attn for Reference mode or when estimated "
                f"packed target tokens reach {services.AUTO_SOL_TOKEN_THRESHOLD:,}; "
                "Sage 2 applies the pinned KJNodes model override. Kitchen "
                "selects the global ComfyUI backend. SLA is the default, uses "
                "the selected audio-safe block-sparse preset, and automatically "
                "keeps short sequences dense; it is intended for SLA-distilled "
                "H3 LoRAs. Veda is experimental learned sparse attention with "
                "32 key tiles and full reference attention; its task-specific "
                "predictor downloads on first use. Auto uses Kitchen for "
                "smaller jobs. Sol "
                f"dense/fallback calls use {services.SERVER_DENSE_ATTENTION_BACKEND}."
            ),
        )
        with gr.Accordion(
            "SLA / Veda quality controls",
            open=False,
            visible=defaults["attention_mode"] in {"SLA", "Veda"},
        ) as sla_settings:
            sla_preset = gr.Radio(
                list(services.SLA_PRESET_INPUTS),
                value=defaults["sla_preset"],
                label="SLA / Veda preset",
                info=(
                    "Fast uses validated 0.90 sparsity. Balanced uses the "
                    "LoRA-distilled 0.85 sparsity. Quality also runs the final "
                    "sampling step dense to recover fine detail; in a two-stage "
                    "latent-upscale workflow this applies to both stages. All "
                    "SLA presets use 64-token blocks and protect audio. Veda uses "
                    "32 key tiles in every preset and keeps reference attention "
                    "full; Quality adds the same dense final step to each stage."
                ),
            )

        with gr.Row(
            visible=not uses_pytorch_attention() and defaults["attention_mode"] in {"Sol-Attn", "Auto"}
        ) as sol_settings:
            sol_tau = gr.Slider(
                0.5,
                1.5,
                value=defaults["sol_tau"],
                step=0.1,
                label="Sol-Attn tau",
            )
            sol_thresh_type = gr.Radio(
                ["diag", "exact"],
                value=defaults["sol_thresh_type"],
                label="Sol threshold",
                info="diag is faster; exact calculates a more precise routing threshold.",
            )
        with gr.Accordion(
            "Sol-Attn quality controls",
            open=False,
            visible=not uses_pytorch_attention() and defaults["attention_mode"] in {"Sol-Attn", "Auto"},
        ) as sol_quality_settings:
            sol_exact_mode = gr.Radio(
                ["off", "exact_kv", "exact_kv_and_rows"],
                value=defaults["sol_exact_mode"],
                label="Exact H3 prefix mode",
                info=(
                    "exact_kv preserves text/condition/reference/audio KV "
                    "rows at low cost. exact_kv_and_rows also keeps prefix "
                    "query rows dense for maximum audio/conditioning fidelity."
                ),
            )
            with gr.Row():
                sol_dense_steps = gr.Slider(
                    0,
                    4,
                    value=defaults["sol_dense_steps"],
                    step=1,
                    label="Dense final transformer blocks",
                    info=(
                        "Keep the final N H3 transformer blocks dense. "
                        "The final block is the most approximation-sensitive."
                    ),
                )
            sol_step_off = gr.State(0.0)
            sol_sink_tokens = gr.State(0)
        with gr.Column():
            gr.Markdown("**Sampling acceleration**")
            cache_mode = gr.Radio(
                list(CACHE_MODE_CHOICES),
                value=defaults["cache_mode"],
                label="Acceleration mode",
                info=(
                    "Accelerator (MiniMax H3 Accelerator) is the default: combines Residual Forecast "
                    "with mixed-precision Reference Cache, works with 8-step Turbo, >15 s sequential "
                    "context windows, and Stage 1 of native latent upscale (plus Stage 2 at ≥3 refine steps). "
                    "Spectrum, FirstBlockCache, EasyCache, and experimental ForecastCache remain available as alternatives; modes are "
                    "mutually exclusive and disabled while CodecOPSD reference pruning is active."
                ),
            )
            with gr.Group(visible=defaults["cache_mode"] == "Accelerator") as accelerator_settings:
                accelerator_preset = gr.Radio(
                    list(H3_ACCELERATOR_PRESETS),
                    value=defaults["accelerator_preset"],
                    label="Accelerator preset",
                    info=(
                        "Balanced skips selected steps and caches large references with a halfway refresh. "
                        "Max Speed skips more steps and omits the refresh. Reference Cache Only keeps "
                        "every sampling step and reuses large reference tokens (best with dense or SLA Triton)."
                    ),
                )
            with gr.Group(visible=False) as fbcache_settings:
                fbcache_preset = gr.Radio(
                    ["Safe", "Fast", "Aggressive", "Custom"],
                    value=defaults["fbcache_preset"],
                    label="FirstBlockCache preset",
                    info=(
                        "Fast is the recommended default. Named presets use "
                        "a protected 10–95% denoising window and at most two "
                        "consecutive cache hits."
                    ),
                )
                with gr.Row():
                    fbcache_threshold = gr.Slider(
                        0.0,
                        0.25,
                        value=defaults["fbcache_threshold"],
                        step=0.005,
                        label="FirstBlock threshold",
                        interactive=False,
                    )
                    fbcache_max_hits = gr.Slider(
                        1,
                        8,
                        value=defaults["fbcache_max_hits"],
                        step=1,
                        label="Max consecutive cache hits",
                        interactive=False,
                    )
                with gr.Row():
                    fbcache_start = gr.Slider(
                        0.0,
                        0.90,
                        value=defaults["fbcache_start"],
                        step=0.01,
                        label="Cache start percent",
                        interactive=False,
                    )
                    fbcache_end = gr.Slider(
                        0.10,
                        1.0,
                        value=defaults["fbcache_end"],
                        step=0.01,
                        label="Cache end percent",
                        interactive=False,
                    )
                fbcache_temporal_guard = gr.Checkbox(
                    value=defaults["fbcache_temporal_guard"],
                    label="Temporal frame guard",
                    info=(
                        "Checks the most-changed target-video latent frame "
                        "in addition to the global residual average."
                    ),
                )
            with gr.Group(visible=False) as easycache_settings:
                gr.Markdown("**Cache reuse settings**")
                easycache_threshold = gr.Slider(
                    0.0,
                    0.5,
                    value=defaults["easycache_threshold"],
                    step=0.01,
                    label="Reuse threshold",
                    info=(
                        "Higher skips more steps. Start at 0.10 for H3; "
                        "ComfyUI's generic default is 0.20."
                    ),
                )
                with gr.Row():
                    easycache_start = gr.Slider(
                        0.0,
                        0.9,
                        value=defaults["easycache_start"],
                        step=0.01,
                        label="Start percent",
                    )
                    easycache_end = gr.Slider(
                        0.1,
                        1.0,
                        value=defaults["easycache_end"],
                        step=0.01,
                        label="End percent",
                    )
                easycache_verbose = gr.Checkbox(
                    value=defaults["easycache_verbose"],
                    label="Log EasyCache decisions",
                    info="Logs skipped-step counts and estimated speedup in ComfyUI.",
                )
        with gr.Column():
            gr.Markdown("**Reference token pruning (CodecOPSD)**")
            codecopsd_active = defaults["mode"] == "Reference media" and bool(defaults["codecopsd"])
            codecopsd = gr.Checkbox(
                value=defaults["codecopsd"],
                interactive=defaults["mode"] == "Reference media",
                label="CodecOPSD reference pruning",
                info=(
                    "Prunes ~66–70% of redundant reference tokens with a video codec and applies "
                    "the rank-128 reference-row LoRA (~2.6 GB, downloaded on first use). "
                    "Reference media with a 32B text encoder only."
                ),
            )
            codecopsd_pruning = gr.Radio(
                list(CODECOPSD_PRUNING_CHOICES),
                value=defaults["codecopsd_pruning"],
                visible=codecopsd_active,
                label="CodecOPSD pruning mode",
                info=(
                    "default drops 66% of each video at 480p (70% at 768p) or more where the codec finds redundancy. "
                    "priority drops the exact drop rate below. threshold uses only the codec thresholds."
                ),
            )
            codecopsd_drop_rate = gr.Slider(
                CODECOPSD_DROP_RATE_RANGE[0],
                CODECOPSD_DROP_RATE_RANGE[1],
                step=1,
                value=defaults["codecopsd_drop_rate"],
                visible=codecopsd_active and defaults["codecopsd_pruning"] == "priority",
                label="CodecOPSD video drop rate (%)",
                info="Exact percentage of reference video tokens dropped when pruning mode is priority.",
            )
            codecopsd_vlm_drop = gr.Checkbox(
                value=defaults["codecopsd_vlm_drop"],
                visible=codecopsd_active,
                label="Prune VLM reference tokens",
                info="Let Qwen3-VL 32B read only the kept reference tokens (as trained) in BF16.",
            )

    return PerformanceSection(
        accelerator_preset=accelerator_preset,
        accelerator_settings=accelerator_settings,
        attention_mode=attention_mode,
        cache_mode=cache_mode,
        codecopsd=codecopsd,
        codecopsd_drop_rate=codecopsd_drop_rate,
        codecopsd_pruning=codecopsd_pruning,
        codecopsd_vlm_drop=codecopsd_vlm_drop,
        easycache_end=easycache_end,
        easycache_settings=easycache_settings,
        easycache_start=easycache_start,
        easycache_threshold=easycache_threshold,
        easycache_verbose=easycache_verbose,
        fbcache_end=fbcache_end,
        fbcache_max_hits=fbcache_max_hits,
        fbcache_preset=fbcache_preset,
        fbcache_settings=fbcache_settings,
        fbcache_start=fbcache_start,
        fbcache_temporal_guard=fbcache_temporal_guard,
        fbcache_threshold=fbcache_threshold,
        scheduler=scheduler,
        sla_preset=sla_preset,
        sla_settings=sla_settings,
        sol_dense_steps=sol_dense_steps,
        sol_exact_mode=sol_exact_mode,
        sol_quality_settings=sol_quality_settings,
        sol_settings=sol_settings,
        sol_sink_tokens=sol_sink_tokens,
        sol_step_off=sol_step_off,
        sol_tau=sol_tau,
        sol_thresh_type=sol_thresh_type,
        steps=steps,
        turbo_variant=turbo_variant,
    )
