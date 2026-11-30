"""ComfyUI workflow graph builders for Saganaki22/ComfyUI-Breeze-TTS-2."""

from __future__ import annotations

from typing import Any

from h3_models import (
    BREEZE_TTS2_COMFY_CODEC_KEY,
    BREEZE_TTS2_COMFY_LOADER_LABELS,
    BREEZE_TTS2_COMFY_MODELS,
    DEFAULT_BREEZE_TTS2_COMFY_MODEL,
)

BREEZE_COMFY_REQUIRED_NODES = (
    "BreezeTTS2LoadModel",
    "BreezeTTS2VoiceClone",
    "BreezeTTS2VoiceDesign",
    "BreezeTTS2VoiceDirection",
    "SaveAudio",
)


def breeze_comfy_model_keys(model_key: str = DEFAULT_BREEZE_TTS2_COMFY_MODEL) -> tuple[str, ...]:
    resolved = model_key if model_key in BREEZE_TTS2_COMFY_MODELS else DEFAULT_BREEZE_TTS2_COMFY_MODEL
    return (BREEZE_TTS2_COMFY_CODEC_KEY, resolved)


def build_breeze_tts2_comfy_graph(
    *,
    text: str,
    model_key: str = DEFAULT_BREEZE_TTS2_COMFY_MODEL,
    instruction: str = "",
    reference_audio: str | None = None,
    reference_transcript: str = "",
    cfg_scale: float | None = None,
    max_new_tokens: int = 1500,
    temperature: float = 0.9,
    top_p: float = 1.0,
    top_k: int = 50,
    repetition_penalty: float = 1.1,
    seed: int = 42,
    decode_mode: str = "eager",
    filename_prefix: str = "audio/breeze_tts2",
) -> tuple[dict[str, Any], str]:
    """Build a ComfyUI API prompt graph for Breeze-TTS-2 Voice Design, Clone, or Direction.

    Returns ``(graph, save_node_id)``.
    """
    loader_label = BREEZE_TTS2_COMFY_LOADER_LABELS.get(
        model_key, BREEZE_TTS2_COMFY_LOADER_LABELS[DEFAULT_BREEZE_TTS2_COMFY_MODEL]
    )
    clamped_seed = int(seed) % (2**31 - 1)
    if clamped_seed <= 0:
        clamped_seed = 42

    graph: dict[str, Any] = {
        "1": {
            "class_type": "BreezeTTS2LoadModel",
            "inputs": {
                "model": loader_label,
                "dtype": "auto",
                "device": "auto",
                "attention": "auto",
                "decode_mode": decode_mode if decode_mode in {"eager", "cuda_graphs"} else "eager",
                "download_if_missing": True,
            },
        }
    }

    common_controls = {
        "max_new_tokens": max(64, min(3000, int(max_new_tokens))),
        "temperature": max(0.0, min(2.0, float(temperature))),
        "top_k": max(0, min(1024, int(top_k))),
        "top_p": max(0.0, min(1.0, float(top_p))),
        "repetition_penalty": max(0.0, min(2.0, float(repetition_penalty))),
        "depth_temperature": 0.9,
        "depth_top_k": 50,
        "depth_top_p": 1.0,
        "seed": clamped_seed,
    }

    cleaned_instruction = str(instruction or "").strip()
    has_ref = bool(reference_audio and str(reference_audio).strip())

    if has_ref:
        graph["2"] = {
            "class_type": "LoadAudio",
            "inputs": {"audio": str(reference_audio)},
        }
        if cleaned_instruction:
            graph["3"] = {
                "class_type": "BreezeTTS2VoiceDirection",
                "inputs": {
                    "breeze_model": ["1", 0],
                    "text": str(text),
                    "reference_audio": ["2", 0],
                    "reference_text": str(reference_transcript or "").strip(),
                    "instruction": cleaned_instruction,
                    "cfg_scale": float(cfg_scale if cfg_scale is not None else 2.5),
                    "stitch_reference": "none",
                    **common_controls,
                },
            }
        else:
            graph["3"] = {
                "class_type": "BreezeTTS2VoiceClone",
                "inputs": {
                    "breeze_model": ["1", 0],
                    "text": str(text),
                    "reference_audio": ["2", 0],
                    "reference_text": str(reference_transcript or "").strip(),
                    "cfg_scale": float(cfg_scale if cfg_scale is not None else 1.0),
                    **common_controls,
                },
            }
    else:
        graph["3"] = {
            "class_type": "BreezeTTS2VoiceDesign",
            "inputs": {
                "breeze_model": ["1", 0],
                "text": str(text),
                "instruction": cleaned_instruction or "A clear, natural conversational voice with steady pacing.",
                "cfg_scale": float(cfg_scale if cfg_scale is not None else 3.0),
                **common_controls,
            },
        }

    save_node = "4"
    graph[save_node] = {
        "class_type": "SaveAudio",
        "inputs": {
            "audio": ["3", 0],
            "filename_prefix": filename_prefix,
        },
    }
    return graph, save_node
