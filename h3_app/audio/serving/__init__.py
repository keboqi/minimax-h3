"""Unified Breeze-TTS-2 serving package (`vLLM-Omni`, `SGLang-Omni`, and `ComfyUI`)."""

from __future__ import annotations

from .comfy_breeze import ComfyBreezeServer
from .config import (
    BACKEND_CHOICES,
    BACKEND_COMFYUI,
    BACKEND_SGLANG_OMNI,
    BACKEND_VLLM_OMNI,
    BACKENDS,
    BreezeServingSettings,
    default_breeze_settings,
    load_breeze_settings,
    save_breeze_settings,
    validate_breeze_settings,
)
from .omni_client import OmniBreezeServer, release_breeze_for_job, shared_breeze_omni_server, stop_breeze_server
from .s2pro import (
    S2PRO_DEFAULT_PORT,
    S2PRO_DEFAULT_REPETITION_PENALTY,
    S2PRO_DEFAULT_TEMPERATURE,
    S2PRO_DEFAULT_TOP_K,
    S2PRO_DEFAULT_TOP_P,
    S2ProServer,
    S2ProSettings,
    clamp_s2pro_top_k,
    ensure_s2pro_model,
    format_s2pro_text,
    release_s2pro_for_job,
    shared_s2pro_server,
    stop_s2pro_server,
)


def resolve_breeze_server(runtime, settings: BreezeServingSettings | None = None):
    cfg = settings or load_breeze_settings()
    if cfg.backend == BACKEND_COMFYUI:
        return ComfyBreezeServer(runtime, model_key=cfg.comfy_model)
    return shared_breeze_omni_server(runtime, cfg)


__all__ = [
    "BACKENDS",
    "BACKEND_CHOICES",
    "BACKEND_COMFYUI",
    "BACKEND_SGLANG_OMNI",
    "BACKEND_VLLM_OMNI",
    "BreezeServingSettings",
    "ComfyBreezeServer",
    "OmniBreezeServer",
    "S2PRO_DEFAULT_PORT",
    "S2PRO_DEFAULT_REPETITION_PENALTY",
    "S2PRO_DEFAULT_TEMPERATURE",
    "S2PRO_DEFAULT_TOP_K",
    "S2PRO_DEFAULT_TOP_P",
    "S2ProServer",
    "S2ProSettings",
    "clamp_s2pro_top_k",
    "default_breeze_settings",
    "ensure_s2pro_model",
    "format_s2pro_text",
    "load_breeze_settings",
    "release_breeze_for_job",
    "release_s2pro_for_job",
    "resolve_breeze_server",
    "save_breeze_settings",
    "shared_breeze_omni_server",
    "shared_s2pro_server",
    "stop_breeze_server",
    "stop_s2pro_server",
    "validate_breeze_settings",
]
