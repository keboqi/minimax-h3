"""Unified Speech serving package (`ZONOS3-Small` and `Fish S2 Pro`)."""

from __future__ import annotations

from .config import (
    BACKEND_CHOICES,
    BACKEND_REMOTE,
    BACKEND_SGLANG_OMNI,
    BACKEND_ZONOS3_SERVE,
    BACKENDS,
    DEFAULT_ZONOS3_KV_PAGES,
    DEFAULT_ZONOS3_MAX_STREAMS,
    DEFAULT_ZONOS3_MODEL_ID,
    DEFAULT_ZONOS3_PORT,
    PRECISION_BF16,
    PRECISION_CHOICES,
    PRECISION_NVFP4,
    PRECISION_Q8,
    PRECISIONS,
    Zonos3ServingSettings,
    default_zonos3_settings,
    load_zonos3_settings,
    save_zonos3_settings,
    validate_zonos3_settings,
)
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
from .zonos3_client import (
    ZONOS3_AUDIO_RATE,
    Zonos3Server,
    release_zonos3_for_job,
    shared_zonos3_server,
    stop_zonos3_server,
)


def resolve_zonos3_server(runtime, settings: Zonos3ServingSettings | None = None) -> Zonos3Server:
    return shared_zonos3_server(runtime, settings or load_zonos3_settings())


__all__ = [
    "BACKENDS",
    "BACKEND_CHOICES",
    "BACKEND_REMOTE",
    "BACKEND_SGLANG_OMNI",
    "BACKEND_ZONOS3_SERVE",
    "DEFAULT_ZONOS3_KV_PAGES",
    "DEFAULT_ZONOS3_MAX_STREAMS",
    "DEFAULT_ZONOS3_MODEL_ID",
    "DEFAULT_ZONOS3_PORT",
    "PRECISIONS",
    "PRECISION_BF16",
    "PRECISION_CHOICES",
    "PRECISION_NVFP4",
    "PRECISION_Q8",
    "S2PRO_DEFAULT_PORT",
    "S2PRO_DEFAULT_REPETITION_PENALTY",
    "S2PRO_DEFAULT_TEMPERATURE",
    "S2PRO_DEFAULT_TOP_K",
    "S2PRO_DEFAULT_TOP_P",
    "S2ProServer",
    "S2ProSettings",
    "ZONOS3_AUDIO_RATE",
    "Zonos3Server",
    "Zonos3ServingSettings",
    "clamp_s2pro_top_k",
    "default_zonos3_settings",
    "ensure_s2pro_model",
    "format_s2pro_text",
    "load_zonos3_settings",
    "release_s2pro_for_job",
    "release_zonos3_for_job",
    "resolve_zonos3_server",
    "save_zonos3_settings",
    "shared_s2pro_server",
    "shared_zonos3_server",
    "stop_s2pro_server",
    "stop_zonos3_server",
    "validate_zonos3_settings",
]
