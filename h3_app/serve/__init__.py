"""Unified lightweight single-process multi-model serving engine (`h3-serve`).

Co-hosts 26 speech, ASR, alignment, diarization, separation, SFX/music DiT, translation,
vision geometry/SR/SVG/segmentation/3D-mesh-PBR, and full-duplex realtime model kinds in one
shared CUDA context: Drama 3, MOSS Transcriber, Fish Audio S2-Pro, Qwen3-TTS VoiceDesign,
Qwen3-ForcedAligner-0.6B, Qwen3-ASR-1.7B, Cohere Transcribe 2.0, Nemotron 3.5 Transcribe
30B-A4B, Hy-MT2-1.8B, WeSpeaker ResNet34-LM, Inworld Voice Isolator v1.5, SR-CorrNet,
Nemotron 3 Diarization, Depth Pro 2, MoGe-3, Kandinsky ImageSR 2.0 (4B & Flash 2B),
Kandinsky3D Geometry & PBR Texture, SAM 3.1 Multiplex, Unlimited-SVG, Stable Audio 3 Medium,
ZONOS3-Small, Fish Realtime1-Mini, AmphionLive-1.0, Haru Full-Duplex, and MiniCPM-o 5.5.
"""

from __future__ import annotations

DEFAULT_H3_SERVE_HOST = "127.0.0.1"
DEFAULT_H3_SERVE_PORT = 8090

__all__ = [
    "DEFAULT_H3_SERVE_HOST",
    "DEFAULT_H3_SERVE_PORT",
]
