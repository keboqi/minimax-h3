"""Unified `h3-serve` FastAPI HTTP + WebSocket gateway (`h3_app.serve.app`).

Exposes OpenAI-compatible and H3 Studio lifecycle, audio, speech, vision, 3D mesh/PBR,
translation, and full-duplex WebSocket endpoints across all 26 registered runner kinds
sharing a single CUDA context and `ModelSupervisor` with `<0.5s` pinned-RAM `/sleep` & `/wake_up`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .http_utils import (
    GatewayContext,
    MediaPathPolicy,
    ModelKindMismatchError,
    NO_AUDIO_FRAMES,
    decode_inline_audio_field,
    float_wav_to_pcm16_bytes,
    parse_multipart_form_data,
)
from .memory import ModelSupervisor


def build_h3_serve_app(
    supervisor: ModelSupervisor,
    *,
    model_kinds: dict[str, str] | None = None,
    allowed_media_dirs: list[Path] | None = None,
    restrict_media_paths: bool = False,
    default_cache_dir: Path | None = None,
    allow_dynamic_register: bool = True,
) -> Any:
    """Construct the unified `h3-serve` FastAPI HTTP + WebSocket application."""
    from fastapi import FastAPI

    from .routes import register_all_routes

    ctx = GatewayContext(
        supervisor,
        model_kinds=model_kinds,
        allowed_media_dirs=allowed_media_dirs,
        restrict_media_paths=restrict_media_paths,
        default_cache_dir=default_cache_dir,
        allow_dynamic_register=allow_dynamic_register,
    )
    app = FastAPI(title="h3-serve", version="1.0.0")
    app.state.supervisor = supervisor
    app.state.media_policy = ctx.media_policy
    app.state.gateway_context = ctx
    register_all_routes(app, ctx)
    return app


__all__ = [
    "GatewayContext",
    "MediaPathPolicy",
    "ModelKindMismatchError",
    "NO_AUDIO_FRAMES",
    "build_h3_serve_app",
    "decode_inline_audio_field",
    "float_wav_to_pcm16_bytes",
    "parse_multipart_form_data",
]
