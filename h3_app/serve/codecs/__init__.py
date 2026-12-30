"""Neural audio codecs & autoencoders for `h3-serve` (`h3_app.serve.codecs`)."""

from __future__ import annotations

from .modded_dac import (
    FRAME_LENGTH,
    FRAMES_PER_SECOND,
    ModdedDACCodec,
    NUM_CODEBOOKS,
    ReferenceCodesCache,
    SAMPLE_RATE,
    SEMANTIC_CODEBOOK_SIZE,
    decode_audio_bytes_mono,
    encode_float32_wav,
    encode_pcm16_wav,
    ensure_folded_codec_safetensors,
    fold_codec_weight_norm,
    load_modded_dac_codec,
)
from .qwen_12hz import QWEN_TTS_SAMPLE_RATE, QWEN_TTS_UPSAMPLE_RATE, Qwen12HzSpeechDecoder
from .taae_v2 import STABLE_AUDIO3_DOWNSAMPLE_RATIO, STABLE_AUDIO3_SAMPLE_RATE, StableAudio3PretransformDecoder
from .token2wav import (
    TOKEN2WAV_SAMPLE_RATE,
    TOKEN2WAV_TOKEN_RATE,
    Token2WavCodec,
    Token2WavFlushPolicy,
    Token2WavStreamState,
)
from .vibevoice import HARU_FRAME_RATE, HARU_FRAME_SAMPLES, HARU_SAMPLE_RATE, VibeVoiceCodec, VibeVoiceCodecState
from .zac1 import (
    ZONOS3_FRAME_RATE,
    ZONOS3_SAMPLES_PER_FRAME,
    ZONOS3_SAMPLE_RATE,
    Zonos3CodecDecoder,
    Zonos3RefComp,
    Zonos3WaveEncoder,
)

__all__ = [
    "FRAMES_PER_SECOND",
    "FRAME_LENGTH",
    "HARU_FRAME_RATE",
    "HARU_FRAME_SAMPLES",
    "HARU_SAMPLE_RATE",
    "ModdedDACCodec",
    "NUM_CODEBOOKS",
    "QWEN_TTS_SAMPLE_RATE",
    "QWEN_TTS_UPSAMPLE_RATE",
    "Qwen12HzSpeechDecoder",
    "ReferenceCodesCache",
    "SAMPLE_RATE",
    "SEMANTIC_CODEBOOK_SIZE",
    "STABLE_AUDIO3_DOWNSAMPLE_RATIO",
    "STABLE_AUDIO3_SAMPLE_RATE",
    "StableAudio3PretransformDecoder",
    "TOKEN2WAV_SAMPLE_RATE",
    "TOKEN2WAV_TOKEN_RATE",
    "Token2WavCodec",
    "Token2WavFlushPolicy",
    "Token2WavStreamState",
    "VibeVoiceCodec",
    "VibeVoiceCodecState",
    "ZONOS3_FRAME_RATE",
    "ZONOS3_SAMPLES_PER_FRAME",
    "ZONOS3_SAMPLE_RATE",
    "Zonos3CodecDecoder",
    "Zonos3RefComp",
    "Zonos3WaveEncoder",
    "decode_audio_bytes_mono",
    "encode_float32_wav",
    "encode_pcm16_wav",
    "ensure_folded_codec_safetensors",
    "fold_codec_weight_norm",
    "load_modded_dac_codec",
]
