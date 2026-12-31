"""Neural audio codecs & autoencoders for `h3-serve` (`h3_app.serve.codecs`)."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "FRAME_LENGTH": (".modded_dac", "FRAME_LENGTH"),
    "FRAMES_PER_SECOND": (".modded_dac", "FRAMES_PER_SECOND"),
    "ModdedDACCodec": (".modded_dac", "ModdedDACCodec"),
    "NUM_CODEBOOKS": (".modded_dac", "NUM_CODEBOOKS"),
    "ReferenceCodesCache": (".modded_dac", "ReferenceCodesCache"),
    "SAMPLE_RATE": (".modded_dac", "SAMPLE_RATE"),
    "SEMANTIC_CODEBOOK_SIZE": (".modded_dac", "SEMANTIC_CODEBOOK_SIZE"),
    "decode_audio_bytes_mono": (".modded_dac", "decode_audio_bytes_mono"),
    "encode_float32_wav": (".modded_dac", "encode_float32_wav"),
    "encode_pcm16_wav": (".modded_dac", "encode_pcm16_wav"),
    "ensure_folded_codec_safetensors": (".modded_dac", "ensure_folded_codec_safetensors"),
    "fold_codec_weight_norm": (".modded_dac", "fold_codec_weight_norm"),
    "load_modded_dac_codec": (".modded_dac", "load_modded_dac_codec"),
    "QWEN_TTS_SAMPLE_RATE": (".qwen_12hz", "QWEN_TTS_SAMPLE_RATE"),
    "QWEN_TTS_UPSAMPLE_RATE": (".qwen_12hz", "QWEN_TTS_UPSAMPLE_RATE"),
    "Qwen12HzSpeechDecoder": (".qwen_12hz", "Qwen12HzSpeechDecoder"),
    "STABLE_AUDIO3_DOWNSAMPLE_RATIO": (".taae_v2", "STABLE_AUDIO3_DOWNSAMPLE_RATIO"),
    "STABLE_AUDIO3_SAMPLE_RATE": (".taae_v2", "STABLE_AUDIO3_SAMPLE_RATE"),
    "StableAudio3PretransformDecoder": (".taae_v2", "StableAudio3PretransformDecoder"),
    "TOKEN2WAV_SAMPLE_RATE": (".token2wav", "TOKEN2WAV_SAMPLE_RATE"),
    "TOKEN2WAV_TOKEN_RATE": (".token2wav", "TOKEN2WAV_TOKEN_RATE"),
    "Token2WavCodec": (".token2wav", "Token2WavCodec"),
    "Token2WavFlushPolicy": (".token2wav", "Token2WavFlushPolicy"),
    "Token2WavStreamState": (".token2wav", "Token2WavStreamState"),
    "HARU_FRAME_RATE": (".vibevoice", "HARU_FRAME_RATE"),
    "HARU_FRAME_SAMPLES": (".vibevoice", "HARU_FRAME_SAMPLES"),
    "HARU_SAMPLE_RATE": (".vibevoice", "HARU_SAMPLE_RATE"),
    "VibeVoiceCodec": (".vibevoice", "VibeVoiceCodec"),
    "VibeVoiceCodecState": (".vibevoice", "VibeVoiceCodecState"),
    "ZONOS3_FRAME_RATE": (".zac1", "ZONOS3_FRAME_RATE"),
    "ZONOS3_SAMPLES_PER_FRAME": (".zac1", "ZONOS3_SAMPLES_PER_FRAME"),
    "ZONOS3_SAMPLE_RATE": (".zac1", "ZONOS3_SAMPLE_RATE"),
    "Zonos3CodecDecoder": (".zac1", "Zonos3CodecDecoder"),
    "Zonos3RefComp": (".zac1", "Zonos3RefComp"),
    "Zonos3WaveEncoder": (".zac1", "Zonos3WaveEncoder"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
