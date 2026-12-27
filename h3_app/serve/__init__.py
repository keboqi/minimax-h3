"""Unified lightweight single-process multi-model serving engine (`h3-serve`).

Runs Drama 3, MOSS Transcriber, Fish Audio S2-Pro, Qwen3-TTS VoiceDesign,
Qwen3-ForcedAligner-0.6B, Qwen3-ASR-1.7B, Cohere Transcribe 2.0, Hy-MT2-1.8B,
WeSpeaker ResNet34-LM, Inworld Voice Isolator v1.5, Nemotron 3 Diarization,
Depth Pro 2, MoGe-3, Kandinsky ImageSR 2.0 Flash, Stable Audio 3 Medium,
ZONOS3-Small, Fish Realtime1-Mini, and Haru in one shared CUDA context.
"""

from __future__ import annotations

DEFAULT_H3_SERVE_HOST = "127.0.0.1"
DEFAULT_H3_SERVE_PORT = 8090

__all__ = [
    "DEFAULT_H3_SERVE_HOST",
    "DEFAULT_H3_SERVE_PORT",
]
