"""Modular HTTP and WebSocket route installers for `h3-serve` (`h3_app.serve.routes`)."""

from __future__ import annotations

from typing import Any

from ..http_utils import GatewayContext
from .audio import register_audio_routes
from .lifecycle import register_lifecycle_routes
from .speech import register_speech_routes
from .vision_text import register_vision_text_routes


def register_all_routes(app: Any, ctx: GatewayContext) -> None:
    register_lifecycle_routes(app, ctx)
    register_speech_routes(app, ctx)
    register_audio_routes(app, ctx)
    register_vision_text_routes(app, ctx)


__all__ = [
    "register_all_routes",
    "register_audio_routes",
    "register_lifecycle_routes",
    "register_speech_routes",
    "register_vision_text_routes",
]
