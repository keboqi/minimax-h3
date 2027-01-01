"""Native PyTorch + Triton `MiniCPM-o 5.5` omni full-duplex runner (`h3_app.serve.models.minicpm_o`).

Implements OpenBMB's `MiniCPM-o-5_5` natively inside unified `h3-serve` with **zero**
`transformers`, `onnx`, `onnxruntime`, `torchaudio`, `librosa`, `einops`, `pyyaml`, or
`minicpmo-utils` runtime dependencies:

- **Unified Qwen3.5-MoE backbone (`llm.*`)**: 40 layers (30 GDN linear-attention + 10 gated
  GQA full-attention), 256 routed experts (top-8) + sigmoid-gated shared expert, partial
  Canvas 3D interleaved M-RoPE (`rotary_dim=64/256`, `mrope_section=(11, 11, 10)`).
  Automatically detects and loads:
  1. **ModelOpt mixed precision** (`Xylolabs/MiniCPM-o-5_5-NVFP4` — default): W4A16 NVFP4
     routed + shared experts (`weight_scale_2` multiply convention) and per-tensor FP8
     `linear_attn`/`self_attn` projections dequantized & fused at load time.
  2. **`compressed-tensors` NVFP4** (`prithivMLmods/MiniCPM-o-5_5-NVFP4`,
     `tuevuong/MiniCPM-o-5.5-NVFP4`): W4A16 NVFP4 (`weight_packed` + `1 / weight_global_scale`).
  3. **BF16** (`openbmb/MiniCPM-o-5_5`): fused 3D or per-expert BF16 weights.
- **Vision tower (`vpm.*` + `resampler.*`)**: 27-layer SigLIP/NaViT ViT with layer-6 inline
  2×2 windowed merger (`vpm.vit_merger`) + final 2×2 `DownsampleMLP` (16× downsample) and
  incremental `CanvasStreamPositions`.
- **Streaming Whisper audio encoder (`apm.*` + `audio_projection_layer.*`)**: 24-layer
  Whisper-medium encoder with per-session KV cache, 30 s sliding mel buffer (`1035/1000 ms`
  chunks, 2-frame CNN context trimming), `AvgPool1d(5)`, and 2-layer ReLU projector.
- **TTS Talker (`tts.*`)**: 20-layer Llama acoustic code decoder with folded `weight_norm`
  `head_code[0]`, L2-normalized semantic hidden projection, and chunked per-turn KV cache.
- **Zero-ONNX pure-PyTorch `Token2WavCodec`**: `CAMPPlus` + `S3TokenizerV2` + `CausalMaskedDiffWithXvec`
  + `HiFTGenerator` with OpenBMB turn-start click suppression.
- **Duplex slot protocol (`duplex_slot_protocol=True`)** + `WS /v1/realtime` handler +
  pinned-RAM `<0.5 s` `sleep()` / `wake_up()`.
"""

from __future__ import annotations

import asyncio
import base64
import collections
from dataclasses import dataclass, field
import json
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Sequence
import uuid

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..codecs.token2wav import (
    TOKEN2WAV_SAMPLE_RATE,
    Token2WavCodec,
    Token2WavFlushPolicy,
    Token2WavStreamState,
    load_wav_audio,
    resample_audio_np,
    slaney_mel_filterbank,
)
from ..cuda_graphs import DecodeGraphs
from ..io import PinnedBulkLoader
from ..kernels.moe import (
    bf16_moe_forward,
    dequantize_nvfp4_reference,
    nvfp4_linear_forward,
    nvfp4_moe_forward,
    route_topk_renorm,
)
from ..kernels.norm_rope import (
    HAS_TRITON,
    apply_mrope_3d,
    apply_neox_rope,
    build_rope_cache,
    fused_silu_mul,
    gemma_rms_norm,
    qwen3_rms_norm,
)
from ..kernels.paged_attn import (
    PAGE_SIZE,
    gather_paged_kv,
    paged_gqa_decode,
    paged_kv_write_decode,
    paged_kv_write_prefill,
    supports_paged_decode_graph,
)
from ..memory import (
    EngineOverloadedError,
    HybridRecurrentPool,
    PagedKVPool,
    offload_tensor_refs_to_cpu,
    restore_tensor_refs_to_device,
)
from ._minicpm_vision import (
    CanvasImageSpec,
    CanvasStreamPositions,
    MiniCPMVisionTower,
    compute_llm_grid,
)
from ._qwen35 import Qwen35Backbone

logger = logging.getLogger(__name__)

MINICPM_AUDIO_IN_SR = 16000
MINICPM_AUDIO_OUT_SR = TOKEN2WAV_SAMPLE_RATE  # 24000
MINICPM_DEFAULT_SPEAK_THRESHOLD = 0.3
MINICPM_DEFAULT_MAX_SPEAK_TOKENS = 20
MINICPM_DEFAULT_TTS_MAX_TOKENS = 26


# =============================================================================
# 1. Pure `tokenizers` wrapper & DuplexTokenTable (zero transformers)
# =============================================================================


class _PureTokenizer:
    """Thin wrapper around HuggingFace ``tokenizers.Tokenizer`` (no ``transformers`` import)."""

    def __init__(self, tok: Any, *, eos_token_id: int | None = None, unk_token_id: int | None = None) -> None:
        self._tok = tok
        self.eos_token_id = eos_token_id
        self.unk_token_id = unk_token_id

    @classmethod
    def from_dir(cls, model_dir: Path) -> "_PureTokenizer":
        from tokenizers import Tokenizer

        tok_file = model_dir / "tokenizer.json"
        if not tok_file.is_file():
            raise FileNotFoundError(f"MiniCPM-o tokenizer.json not found in {model_dir}")
        tok = Tokenizer.from_file(str(tok_file))

        eos_id = tok.token_to_id("<|im_end|>")
        unk_id = tok.token_to_id("<unk>")
        cfg_file = model_dir / "tokenizer_config.json"
        if cfg_file.is_file():
            try:
                tcfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                eos_tok = tcfg.get("eos_token")
                if isinstance(eos_tok, dict):
                    eos_tok = eos_tok.get("content")
                if isinstance(eos_tok, str):
                    tid = tok.token_to_id(eos_tok)
                    if tid is not None:
                        eos_id = tid
                unk_tok = tcfg.get("unk_token")
                if isinstance(unk_tok, dict):
                    unk_tok = unk_tok.get("content")
                if isinstance(unk_tok, str):
                    tid = tok.token_to_id(unk_tok)
                    if tid is not None:
                        unk_id = tid
            except Exception:
                pass
        return cls(tok, eos_token_id=eos_id, unk_token_id=unk_id)

    def token_to_id(self, token: str) -> int | None:
        tid = self._tok.token_to_id(token)
        if tid is None or (self.unk_token_id is not None and tid == self.unk_token_id):
            return None
        return int(tid)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return [int(x) for x in self._tok.encode(text, add_special_tokens=False).ids]

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        if not ids:
            return ""
        return str(self._tok.decode([int(x) for x in ids], skip_special_tokens=skip_special_tokens))


@dataclass(frozen=True)
class DuplexTokenTable:
    unit_start: int | None
    unit_end: int | None
    image_start: int | None
    image_end: int | None
    slice_start: int | None
    slice_end: int | None
    newline: int | None
    listen: int | None
    speak: int | None
    tts_bos: int | None
    tts_eos: int | None
    tts_pad: int | None
    chunk_eos: int | None
    chunk_tts_eos: int | None
    turn_eos: int | None
    user_video_slot_start: int | None = None
    user_video_slot_end: int | None = None
    user_audio_slot_start: int | None = None
    user_audio_slot_end: int | None = None
    ai_spoken_slot_start: int | None = None
    ai_spoken_slot_end: int | None = None
    control_token_ids: frozenset[int] = frozenset()
    slot_boundary_ids: tuple[int, ...] = ()

    @classmethod
    def from_tokenizer(cls, tok: _PureTokenizer) -> "DuplexTokenTable":
        def _id(name: str) -> int | None:
            return tok.token_to_id(name)

        nl_ids = tok.encode("\n")
        nl = nl_ids[0] if nl_ids else None

        control_names = (
            "<|listen|>",
            "<|speak|>",
            "<|tts_bos|>",
            "<|tts_eos|>",
            "<|tts_pad|>",
            "<|chunk_eos|>",
            "<|chunk_tts_eos|>",
            "<|turn_eos|>",
            "<|interrupt|>",
            "<|draft|>",
            "<|spk_bos|>",
            "<unit>",
            "</unit>",
            "<user_video_slot>",
            "</user_video_slot>",
            "<user_audio_slot>",
            "</user_audio_slot>",
            "<ai_spoken_slot>",
            "</ai_spoken_slot>",
        )
        ctrl = frozenset(tid for name in control_names if (tid := _id(name)) is not None)
        slot_ids = tuple(
            tid
            for name in (
                "<user_video_slot>",
                "</user_video_slot>",
                "<user_audio_slot>",
                "</user_audio_slot>",
                "<ai_spoken_slot>",
                "</ai_spoken_slot>",
            )
            if (tid := _id(name)) is not None
        )
        return cls(
            unit_start=_id("<unit>"),
            unit_end=_id("</unit>"),
            image_start=_id("<image>"),
            image_end=_id("</image>"),
            slice_start=_id("<slice>"),
            slice_end=_id("</slice>"),
            newline=nl,
            listen=_id("<|listen|>"),
            speak=_id("<|speak|>"),
            tts_bos=_id("<|tts_bos|>"),
            tts_eos=_id("<|tts_eos|>"),
            tts_pad=_id("<|tts_pad|>"),
            chunk_eos=_id("<|chunk_eos|>"),
            chunk_tts_eos=_id("<|chunk_tts_eos|>"),
            turn_eos=_id("<|turn_eos|>"),
            user_video_slot_start=_id("<user_video_slot>"),
            user_video_slot_end=_id("</user_video_slot>"),
            user_audio_slot_start=_id("<user_audio_slot>"),
            user_audio_slot_end=_id("</user_audio_slot>"),
            ai_spoken_slot_start=_id("<ai_spoken_slot>"),
            ai_spoken_slot_end=_id("</ai_spoken_slot>"),
            control_token_ids=ctrl,
            slot_boundary_ids=slot_ids,
        )

    @property
    def has_slot_protocol(self) -> bool:
        return all(
            x is not None
            for x in (
                self.user_video_slot_start,
                self.user_video_slot_end,
                self.user_audio_slot_start,
                self.user_audio_slot_end,
                self.ai_spoken_slot_start,
                self.ai_spoken_slot_end,
            )
        )


# =============================================================================
# 2. Streaming Whisper Audio Encoder (`apm.*` + `audio_projection_layer.*`)
# =============================================================================


class StreamingMelProcessor:
    """Exact pure-PyTorch replica of MiniCPM-o 5.5 ``StreamingMelProcessorExact``."""

    def __init__(
        self,
        *,
        chunk_ms: int = 1000,
        first_chunk_ms: int = 1035,
        cnn_redundancy_ms: int = 20,
        sample_rate: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
        n_mels: int = 80,
        slide_trigger_seconds: float = 30.0,
        slide_stride_seconds: float = 10.0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        self.chunk_samples = int(round(chunk_ms * sample_rate / 1000))
        self.chunk_frames = self.chunk_samples // self.hop_length
        raw_first = int(round(first_chunk_ms * sample_rate / 1000))
        self.first_chunk_samples = max(self.hop_length, (raw_first // self.hop_length) * self.hop_length)
        self.half_window = self.n_fft // 2
        self.cnn_redundancy_frames = max(0, int(cnn_redundancy_ms * sample_rate / 1000) // self.hop_length)
        self.trigger_samples = int(slide_trigger_seconds * sample_rate)
        self.stride_samples = int(slide_stride_seconds * sample_rate)

        self._fb = torch.from_numpy(slaney_mel_filterbank(self.sample_rate, self.n_fft, self.n_mels))
        self._window = torch.hann_window(self.n_fft, dtype=torch.float32)
        self.reset()

    def reset(self) -> None:
        self.buffer = np.zeros(0, dtype=np.float32)
        self.last_emitted_t = 0
        self.base_t = 0
        self.is_first = True

    def needed_samples(self) -> int:
        return self.first_chunk_samples if self.is_first else self.chunk_samples

    def _extract_mel_tensor(self, wav_np: np.ndarray, *, dynamic_norm: bool) -> torch.Tensor:
        wav = torch.from_numpy(np.ascontiguousarray(wav_np, dtype=np.float32))
        if wav.numel() < self.n_fft:
            wav = F.pad(wav, (0, self.n_fft - wav.numel()))
        stft = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self._window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        mag = stft[..., :-1].abs().pow(2)
        mel = self._fb @ mag
        log_spec = torch.clamp(mel, min=1e-10).log10()
        if dynamic_norm:
            log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
        else:
            log_spec = torch.clamp(log_spec, min=-10.0)
        return ((log_spec + 4.0) / 4.0).unsqueeze(0)  # [1, 80, T]

    def extract_offline(self, wav_16k: np.ndarray) -> torch.Tensor:
        return self._extract_mel_tensor(wav_16k, dynamic_norm=True)

    def _maybe_slide(self) -> None:
        n = len(self.buffer)
        if n < self.trigger_samples:
            return
        min_keep = self.sample_rate  # keep >= 1 s continuity
        guard = min(min_keep, max(0, n - self.stride_samples))
        drop = min(self.stride_samples, max(0, n - guard))
        drop = (drop // self.hop_length) * self.hop_length
        if drop > 0:
            self.buffer = self.buffer[drop:]
            self.base_t += drop // self.hop_length

    def process_chunk(self, audio_chunk: np.ndarray, *, is_last_chunk: bool = False) -> tuple[torch.Tensor, int]:
        """Append ``audio_chunk`` (16 kHz float32) and return ``(mel [1, 80, T], emitted_core_frames)``."""
        arr = np.asarray(audio_chunk, dtype=np.float32).reshape(-1)
        self.buffer = arr.copy() if len(self.buffer) == 0 else np.concatenate([self.buffer, arr])
        self._maybe_slide()
        if len(self.buffer) < self.n_fft:
            return torch.zeros(1, self.n_mels, 0, dtype=torch.float32), 0

        dynamic = len(self.buffer) >= 5 * self.sample_rate
        mel_full = self._extract_mel_tensor(self.buffer, dynamic_norm=dynamic)
        t_full = int(mel_full.shape[-1])
        stable_local = min(t_full, max(0, (len(self.buffer) - self.half_window) // self.hop_length + 1))
        stable_global = self.base_t + stable_local

        core_start = self.last_emitted_t
        core_end = core_start + self.chunk_frames
        required_stable = core_end + self.cnn_redundancy_frames
        if stable_global >= required_stable or is_last_chunk:
            emit_start = max(0, min(max(0, core_start - self.cnn_redundancy_frames) - self.base_t, t_full))
            emit_end = max(emit_start, min((core_end + self.cnn_redundancy_frames) - self.base_t, t_full))
            out = mel_full[:, :, emit_start:emit_end]
            self.last_emitted_t = core_end
            self.is_first = False
            return out, self.chunk_frames
        return mel_full[:, :, 0:0], 0


class _WhisperEncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.self_attn_layer_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.self_attn.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.self_attn.v_proj = nn.Linear(d_model, d_model, bias=True)
        self.self_attn.out_proj = nn.Linear(d_model, d_model, bias=True)
        self.final_layer_norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim, bias=True)
        self.fc2 = nn.Linear(ffn_dim, d_model, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        residual = hidden_states
        h = self.self_attn_layer_norm(hidden_states)
        b, t, _ = h.shape
        q = self.self_attn.q_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.self_attn.k_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.self_attn.v_proj(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        if kv_cache is not None:
            k = torch.cat((kv_cache[0], k), dim=2)
            v = torch.cat((kv_cache[1], v), dim=2)
        new_kv = (k, v)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        out = out.transpose(1, 2).reshape(b, t, self.d_model).contiguous()
        hidden_states = residual + self.self_attn.out_proj(out)

        residual = hidden_states
        h = self.final_layer_norm(hidden_states)
        hidden_states = residual + self.fc2(F.gelu(self.fc1(h)))
        return hidden_states, new_kv


class MiniCPMWhisperAudioTower(nn.Module):
    """Whisper-medium audio encoder (`apm.*`) + ReLU MLP (`audio_projection_layer.*`) + `AvgPool1d`."""

    def __init__(
        self,
        *,
        num_mel_bins: int = 80,
        d_model: int = 1024,
        encoder_attention_heads: int = 16,
        encoder_ffn_dim: int = 4096,
        encoder_layers: int = 24,
        max_source_positions: int = 1500,
        audio_pool_step: int = 5,
        llm_hidden_size: int = 2048,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.max_source_positions = int(max_source_positions)
        self.audio_pool_step = int(audio_pool_step)

        self.apm = nn.Module()
        self.apm.conv1 = nn.Conv1d(num_mel_bins, d_model, kernel_size=3, padding=1)
        self.apm.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, stride=2, padding=1)
        self.apm.embed_positions = nn.Embedding(max_source_positions, d_model)
        self.apm.layers = nn.ModuleList(
            [_WhisperEncoderLayer(d_model, encoder_attention_heads, encoder_ffn_dim) for _ in range(encoder_layers)]
        )
        self.apm.layer_norm = nn.LayerNorm(d_model)

        self.audio_projection_layer = nn.Module()
        self.audio_projection_layer.linear1 = nn.Linear(d_model, llm_hidden_size, bias=True)
        self.audio_projection_layer.linear2 = nn.Linear(llm_hidden_size, llm_hidden_size, bias=True)
        self.avg_pooler = nn.AvgPool1d(self.audio_pool_step, stride=self.audio_pool_step)

    @classmethod
    def from_weights(
        cls,
        raw: dict[str, torch.Tensor],
        cfg: dict[str, Any],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "MiniCPMWhisperAudioTower":
        acfg = dict(cfg.get("audio_config") or {})
        tower = cls(
            num_mel_bins=int(acfg.get("num_mel_bins", 80)),
            d_model=int(acfg.get("d_model", 1024)),
            encoder_attention_heads=int(acfg.get("encoder_attention_heads", 16)),
            encoder_ffn_dim=int(acfg.get("encoder_ffn_dim", 4096)),
            encoder_layers=int(acfg.get("encoder_layers", acfg.get("num_hidden_layers", 24))),
            max_source_positions=int(acfg.get("max_source_positions", 1500)),
            audio_pool_step=int(cfg.get("audio_pool_step", 5)),
            llm_hidden_size=int(cfg.get("hidden_size", 2048)),
        )
        sd: dict[str, torch.Tensor] = {}
        for k in list(raw.keys()):
            if k.startswith("apm.") or k.startswith("audio_projection_layer."):
                sd[k] = raw.pop(k).to(device=device, dtype=dtype)
        tower.to(device=device, dtype=dtype)
        tower.load_state_dict(sd, strict=True)
        tower.eval()
        return tower

    def _project_and_pool(self, states: torch.Tensor) -> torch.Tensor:
        proj = self.audio_projection_layer.linear2(F.relu(self.audio_projection_layer.linear1(states)))
        return self.avg_pooler(proj.transpose(1, 2)).transpose(1, 2)

    @torch.inference_mode()
    def encode_streaming_mel(
        self,
        mel: torch.Tensor,
        *,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None,
        prefix_extra_frames: int = 0,
        suffix_extra_frames: int = 0,
        expected_core_mel_frames: int | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Encode one streaming mel chunk `[1, 80, T]` -> `(embeds [N_tok, H], next_kv_cache)`."""
        dev = self.apm.conv1.weight.device
        dt = self.apm.conv1.weight.dtype
        x = F.gelu(self.apm.conv1(mel.to(device=dev, dtype=dt)))
        x = F.gelu(self.apm.conv2(x))
        if prefix_extra_frames > 0:
            trim_pre = (prefix_extra_frames + 1) // 2
            x = x[:, :, trim_pre:]
        if suffix_extra_frames > 0:
            trim_suf = (suffix_extra_frames + 1) // 2
            if 0 < trim_suf < x.shape[2]:
                x = x[:, :, :-trim_suf]
        x = x.permute(0, 2, 1)  # [1, L, D]
        seq_len = int(x.shape[1])

        past_len = int(kv_cache[0][0].shape[2]) if kv_cache else 0
        if past_len + seq_len >= self.max_source_positions:
            kv_cache = None
            past_len = 0

        pos_w = self.apm.embed_positions.weight
        if past_len + seq_len <= pos_w.shape[0]:
            pos = pos_w[past_len : past_len + seq_len]
        else:
            front = pos_w[past_len:]
            rem = seq_len - front.shape[0]
            pos = torch.cat((front, pos_w[-1:].expand(rem, -1)), dim=0)
        h = x + pos.unsqueeze(0)

        next_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.apm.layers):
            prev = kv_cache[idx] if kv_cache is not None else None
            h, nkv = layer(h, kv_cache=prev, attn_mask=None)
            next_cache.append(nkv)
        h = self.apm.layer_norm(h)
        pooled = self._project_and_pool(h)[0]  # [N_tok, H]
        if expected_core_mel_frames is not None:
            after_cnn = (int(expected_core_mel_frames) - 1) // 2 + 1
            n_tok = max(1, (after_cnn - self.audio_pool_step) // self.audio_pool_step + 1)
            pooled = pooled[:n_tok]
        return pooled, next_cache

    @torch.inference_mode()
    def encode_offline_mel(self, mel: torch.Tensor, *, chunk_length_s: float = 1.0) -> torch.Tensor:
        """Encode full reference audio mel `[1, 80, T]` with chunk-causal Whisper mask -> `[N_tok, H]`."""
        dev = self.apm.conv1.weight.device
        dt = self.apm.conv1.weight.dtype
        mel_len = int(mel.shape[-1])
        x = F.gelu(self.apm.conv1(mel.to(device=dev, dtype=dt)))
        x = F.gelu(self.apm.conv2(x))
        x = x.permute(0, 2, 1)  # [1, L, D]
        seq_len = int(x.shape[1])
        pos_w = self.apm.embed_positions.weight
        pos = pos_w[:seq_len] if seq_len <= pos_w.shape[0] else torch.cat((pos_w, pos_w[-1:].expand(seq_len - pos_w.shape[0], -1)), dim=0)
        h = x + pos.unsqueeze(0)

        attn_mask: torch.Tensor | None = None
        if chunk_length_s > 0:
            chunk_frames = max(1, int(round(chunk_length_s * 50)))
            idx = torch.arange(seq_len, device=dev)
            chunk_end = ((idx // chunk_frames) + 1) * chunk_frames
            allow = idx[None, :] < chunk_end[:, None]
            attn_mask = torch.where(allow, torch.zeros((), dtype=dt, device=dev), torch.full((), float("-inf"), dtype=dt, device=dev))
            attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)

        for layer in self.apm.layers:
            h, _ = layer(h, kv_cache=None, attn_mask=attn_mask)
        h = self.apm.layer_norm(h)
        pooled = self._project_and_pool(h)[0]
        after_cnn = (mel_len - 1) // 2 + 1
        n_tok = max(1, (after_cnn - self.audio_pool_step) // self.audio_pool_step + 1)
        return pooled[:n_tok]


# =============================================================================
# 3. Pure-PyTorch MiniCPM TTS Acoustic Code Decoder (`tts.*`)
# =============================================================================


class _TTSKVCache:
    """Pre-allocated per-turn KV cache for `MiniCPMTTSDecoder` (eliminates per-token `torch.cat` churn)."""

    def __init__(
        self,
        num_layers: int,
        n_kv_heads: int,
        head_dim: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        initial_capacity: int = 256,
    ) -> None:
        self.num_layers = int(num_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.device = device
        self.dtype = dtype
        self.capacity = max(64, int(initial_capacity))
        self.seq_len = 0
        self.k_buf = torch.empty(
            (self.num_layers, 1, self.n_kv_heads, self.capacity, self.head_dim), dtype=dtype, device=device
        )
        self.v_buf = torch.empty(
            (self.num_layers, 1, self.n_kv_heads, self.capacity, self.head_dim), dtype=dtype, device=device
        )

    def ensure_capacity(self, needed: int) -> None:
        if needed <= self.capacity:
            return
        new_cap = self.capacity
        while new_cap < needed:
            new_cap *= 2
        new_k = torch.empty(
            (self.num_layers, 1, self.n_kv_heads, new_cap, self.head_dim), dtype=self.dtype, device=self.device
        )
        new_v = torch.empty(
            (self.num_layers, 1, self.n_kv_heads, new_cap, self.head_dim), dtype=self.dtype, device=self.device
        )
        if self.seq_len > 0:
            new_k[:, :, :, : self.seq_len, :].copy_(self.k_buf[:, :, :, : self.seq_len, :])
            new_v[:, :, :, : self.seq_len, :].copy_(self.v_buf[:, :, :, : self.seq_len, :])
        self.k_buf = new_k
        self.v_buf = new_v
        self.capacity = new_cap


class _LlamaTTSLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, n_heads: int, n_kv_heads: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(hidden_size) // self.n_heads
        self.eps = float(eps)
        self.input_layernorm = nn.Parameter(torch.ones(hidden_size))
        self.post_attention_layernorm = nn.Parameter(torch.ones(hidden_size))
        self.q_proj = nn.Linear(hidden_size, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, hidden_size, bias=False)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward_cached(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        positions: torch.Tensor,
        k_layer: torch.Tensor,
        v_layer: torch.Tensor,
        past_len: int,
    ) -> torch.Tensor:
        t = int(x.shape[0])
        u = qwen3_rms_norm(x, self.input_layernorm, eps=self.eps)
        q = self.q_proj(u).view(t, self.n_heads, self.head_dim)
        k = self.k_proj(u).view(t, self.n_kv_heads, self.head_dim)
        v = self.v_proj(u).view(t, self.n_kv_heads, self.head_dim)
        q, k = apply_neox_rope(q, k, cos, sin, positions)
        q = q.transpose(0, 1).unsqueeze(0)
        k_in = k.transpose(0, 1).unsqueeze(0)
        v_in = v.transpose(0, 1).unsqueeze(0)
        tot = past_len + t
        k_layer[:, :, past_len:tot, :].copy_(k_in)
        v_layer[:, :, past_len:tot, :].copy_(v_in)
        k_all = k_layer[:, :, :tot, :]
        v_all = v_layer[:, :, :tot, :]
        k_rep = k_all if self.n_heads == self.n_kv_heads else k_all.repeat_interleave(self.n_heads // self.n_kv_heads, dim=1)
        v_rep = v_all if self.n_heads == self.n_kv_heads else v_all.repeat_interleave(self.n_heads // self.n_kv_heads, dim=1)
        if t == 1:
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=False)
        elif past_len == 0:
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
        else:
            row = torch.arange(past_len, tot, device=x.device)[:, None]
            col = torch.arange(tot, device=x.device)[None, :]
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=(col <= row))
        attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(t, -1).contiguous()
        x = (x.float() + self.o_proj(attn_out).float()).to(x.dtype)

        u = qwen3_rms_norm(x, self.post_attention_layernorm, eps=self.eps)
        mlp_out = self.down_proj(F.silu(self.gate_proj(u)) * self.up_proj(u))
        return (x.float() + mlp_out.float()).to(x.dtype)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # x: [T, H]
        t = int(x.shape[0])
        u = qwen3_rms_norm(x, self.input_layernorm, eps=self.eps)
        q = self.q_proj(u).view(t, self.n_heads, self.head_dim)
        k = self.k_proj(u).view(t, self.n_kv_heads, self.head_dim)
        v = self.v_proj(u).view(t, self.n_kv_heads, self.head_dim)
        q, k = apply_neox_rope(q, k, cos, sin, positions)
        q = q.transpose(0, 1).unsqueeze(0)  # [1, Hq, T, D]
        k = k.transpose(0, 1).unsqueeze(0)  # [1, Hk, T, D]
        v = v.transpose(0, 1).unsqueeze(0)
        if kv_cache is not None:
            k = torch.cat((kv_cache[0], k), dim=2)
            v = torch.cat((kv_cache[1], v), dim=2)
        new_kv = (k, v)
        k_rep = k if self.n_heads == self.n_kv_heads else k.repeat_interleave(self.n_heads // self.n_kv_heads, dim=1)
        v_rep = v if self.n_heads == self.n_kv_heads else v.repeat_interleave(self.n_heads // self.n_kv_heads, dim=1)
        if t == 1:
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=False)
        elif kv_cache is None:
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
        else:
            past_len = int(kv_cache[0].shape[2])
            tot = past_len + t
            row = torch.arange(past_len, tot, device=x.device)[:, None]
            col = torch.arange(tot, device=x.device)[None, :]
            mask = col <= row
            attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask)
        attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(t, -1).contiguous()
        x = (x.float() + self.o_proj(attn_out).float()).to(x.dtype)

        u = qwen3_rms_norm(x, self.post_attention_layernorm, eps=self.eps)
        mlp_out = self.down_proj(F.silu(self.gate_proj(u)) * self.up_proj(u))
        x = (x.float() + mlp_out.float()).to(x.dtype)
        return x, new_kv


def _sample_tts_token(
    logits_1d: torch.Tensor,
    prev_tokens: list[int],
    *,
    temperature: float = 0.8,
    top_k: int = 20,
    top_p: float = 0.7,
    repetition_penalty: float = 1.05,
    past_window: int = 16,
    forbid_eos_id: int | None = None,
) -> int:
    scores = logits_1d.float().clone()
    n_vocab = scores.numel()
    if temperature > 0 and temperature != 1.0:
        scores = scores / float(temperature)
    if repetition_penalty != 1.0 and prev_tokens:
        window = prev_tokens[-past_window:]
        counts: dict[int, int] = {}
        for tid in window:
            if 0 <= tid < n_vocab:
                counts[tid] = counts.get(tid, 0) + 1
        if counts:
            idx = torch.tensor(list(counts.keys()), dtype=torch.long, device=scores.device)
            alphas = torch.tensor(
                [float(repetition_penalty) ** c for c in counts.values()],
                dtype=torch.float32,
                device=scores.device,
            )
            vals = scores.index_select(0, idx)
            scores.index_copy_(0, idx, torch.where(vals < 0.0, vals * alphas, vals / alphas))
    if forbid_eos_id is not None and 0 <= forbid_eos_id < n_vocab:
        scores[forbid_eos_id] = float("-inf")
    if top_k > 0 and top_k < n_vocab:
        k = min(max(top_k, 3), n_vocab)
        top_vals, top_idx = torch.topk(scores, k)
        if 0.0 < top_p < 1.0:
            probs_k = F.softmax(top_vals, dim=-1)
            cum = torch.cumsum(probs_k, dim=-1)
            remove = cum > top_p
            remove[1:] = remove[:-1].clone()
            remove[:3] = False
            top_vals = top_vals.masked_fill(remove, float("-inf"))
        probs = F.softmax(top_vals, dim=-1)
        if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
            return int(torch.argmax(logits_1d).item())
        chosen = int(torch.multinomial(probs, num_samples=1).item())
        return int(top_idx[chosen].item())
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scores, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        remove = cum > top_p
        remove[1:] = remove[:-1].clone()
        remove[:3] = False
        scores[sorted_idx[remove]] = float("-inf")
    probs = F.softmax(scores, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        return int(torch.argmax(logits_1d).item())
    return int(torch.multinomial(probs, num_samples=1).item())


class MiniCPMTTSDecoder(nn.Module):
    """Pure-PyTorch 20-layer Llama acoustic code decoder (`tts.*`)."""

    def __init__(
        self,
        *,
        hidden_size: int = 768,
        intermediate_size: int = 3072,
        num_attention_heads: int = 12,
        num_key_value_heads: int = 12,
        num_hidden_layers: int = 20,
        max_position_embeddings: int = 4096,
        num_audio_tokens: int = 6562,
        num_text_tokens: int = 248144,
        llm_dim: int = 2048,
        llm_intermediate_size: int = 768,
        projector_type: str = "mlp",
        normalize_projected_hidden: bool = True,
        normalize_projected_hidden_type: str = "l2_norm",
        audio_bos_token_id: int = 248100,
        text_eos_token_id: int = 248101,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.head_dim = self.hidden_size // int(num_attention_heads)
        self.max_position_embeddings = int(max_position_embeddings)
        self.num_audio_tokens = int(num_audio_tokens)
        self.num_text_tokens = int(num_text_tokens)
        self.eos_token_id = self.num_audio_tokens - 1
        self.audio_bos_token_id = int(audio_bos_token_id)
        self.text_eos_token_id = int(text_eos_token_id)
        self.normalize_projected_hidden = bool(normalize_projected_hidden)
        self.normalize_projected_hidden_type = str(normalize_projected_hidden_type or "l2_norm")
        self.rope_theta = float(rope_theta)
        self.rms_norm_eps = float(rms_norm_eps)
        self.projector_type = str(projector_type or "mlp")

        self.emb_text = nn.Embedding(self.num_text_tokens, self.hidden_size)
        self.emb_code = nn.Embedding(self.num_audio_tokens, self.hidden_size)
        self.head_code_w = nn.Parameter(torch.empty(self.num_audio_tokens, self.hidden_size))
        self.norm_w = nn.Parameter(torch.ones(self.hidden_size))

        if self.projector_type == "mlp":
            self.proj_l1 = nn.Linear(llm_dim, self.hidden_size, bias=True)
            self.proj_l2 = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        elif self.projector_type == "minicpm":
            self.proj_gate = nn.Linear(llm_dim, llm_intermediate_size, bias=True)
            self.proj_up = nn.Linear(llm_dim, llm_intermediate_size, bias=True)
            self.proj_down = nn.Linear(llm_intermediate_size, self.hidden_size, bias=True)
        else:
            self.proj_linear = nn.Linear(llm_dim, self.hidden_size, bias=False)

        self.projector_semantic_norm = nn.LayerNorm(self.hidden_size, eps=1e-4)
        self.layers = nn.ModuleList(
            [
                _LlamaTTSLayer(
                    self.hidden_size, intermediate_size, num_attention_heads, num_key_value_heads, eps=self.rms_norm_eps
                )
                for _ in range(num_hidden_layers)
            ]
        )
        self.register_buffer("rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("rope_sin", torch.empty(0), persistent=False)

    def rebuild_rope(self, min_len: int = 0) -> None:
        dev = self.emb_text.weight.device
        dt = self.emb_text.weight.dtype
        length = max(self.max_position_embeddings, min_len)
        cos, sin = build_rope_cache(length, self.head_dim, self.rope_theta, dev, dtype=dt)
        self.rope_cos = cos
        self.rope_sin = sin

    @classmethod
    def from_weights(
        cls,
        raw: dict[str, torch.Tensor],
        cfg: dict[str, Any],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "MiniCPMTTSDecoder":
        tcfg = dict(cfg.get("tts_config") or {})
        dec = cls(
            hidden_size=int(tcfg.get("hidden_size", 768)),
            intermediate_size=int(tcfg.get("intermediate_size", 3072)),
            num_attention_heads=int(tcfg.get("num_attention_heads", 12)),
            num_key_value_heads=int(tcfg.get("num_key_value_heads", 12)),
            num_hidden_layers=int(tcfg.get("num_hidden_layers", 20)),
            max_position_embeddings=int(tcfg.get("max_position_embeddings", 4096)),
            num_audio_tokens=int(tcfg.get("num_audio_tokens", 6562)),
            num_text_tokens=int(tcfg.get("num_text_tokens", 248144)),
            llm_dim=int(tcfg.get("llm_dim", cfg.get("hidden_size", 2048))),
            llm_intermediate_size=int(tcfg.get("llm_intermediate_size", 768)),
            projector_type=str(tcfg.get("projector_type", "mlp")),
            normalize_projected_hidden=bool(tcfg.get("normalize_projected_hidden", True)),
            normalize_projected_hidden_type=str(tcfg.get("normalize_projected_hidden_type", "l2_norm")),
            audio_bos_token_id=int(tcfg.get("audio_bos_token_id", 248100)),
            text_eos_token_id=int(tcfg.get("text_eos_token_id", 248101)),
            rope_theta=float(tcfg.get("rope_theta", 10000.0)),
            rms_norm_eps=float(tcfg.get("rms_norm_eps", 1e-6)),
        )

        # Pop all tts.* keys cleanly
        tts_raw = {k[4:]: raw.pop(k) for k in list(raw.keys()) if k.startswith("tts.")}
        dec.to(device=device, dtype=dtype)
        with torch.no_grad():
            dec.emb_text.weight.copy_(tts_raw.pop("emb_text.weight").to(device=device, dtype=dtype))
            dec.emb_code.weight.copy_(tts_raw.pop("emb_code.0.weight").to(device=device, dtype=dtype))
            dec.norm_w.copy_(tts_raw.pop("model.norm.weight").to(device=device, dtype=dtype))

            # Fold weight_norm on head_code.0
            if "head_code.0.parametrizations.weight.original0" in tts_raw:
                g = tts_raw.pop("head_code.0.parametrizations.weight.original0").float()
                v = tts_raw.pop("head_code.0.parametrizations.weight.original1").float()
                w = g * (v / v.norm(dim=1, keepdim=True).clamp_min(1e-12))
            elif "head_code.0.weight_g" in tts_raw:
                g = tts_raw.pop("head_code.0.weight_g").float()
                v = tts_raw.pop("head_code.0.weight_v").float()
                w = g * (v / v.norm(dim=1, keepdim=True).clamp_min(1e-12))
            else:
                w = tts_raw.pop("head_code.0.weight").float()
            dec.head_code_w.copy_(w.to(device=device, dtype=dtype))

            if dec.projector_type == "mlp":
                dec.proj_l1.weight.copy_(tts_raw.pop("projector_semantic.linear1.weight").to(device=device, dtype=dtype))
                dec.proj_l1.bias.copy_(tts_raw.pop("projector_semantic.linear1.bias").to(device=device, dtype=dtype))
                dec.proj_l2.weight.copy_(tts_raw.pop("projector_semantic.linear2.weight").to(device=device, dtype=dtype))
                dec.proj_l2.bias.copy_(tts_raw.pop("projector_semantic.linear2.bias").to(device=device, dtype=dtype))
            elif dec.projector_type == "minicpm":
                dec.proj_gate.weight.copy_(tts_raw.pop("projector_semantic.gate_proj.weight").to(device=device, dtype=dtype))
                dec.proj_gate.bias.copy_(tts_raw.pop("projector_semantic.gate_proj.bias").to(device=device, dtype=dtype))
                dec.proj_up.weight.copy_(tts_raw.pop("projector_semantic.up_proj.weight").to(device=device, dtype=dtype))
                dec.proj_up.bias.copy_(tts_raw.pop("projector_semantic.up_proj.bias").to(device=device, dtype=dtype))
                dec.proj_down.weight.copy_(tts_raw.pop("projector_semantic.down_proj.weight").to(device=device, dtype=dtype))
                dec.proj_down.bias.copy_(tts_raw.pop("projector_semantic.down_proj.bias").to(device=device, dtype=dtype))
            else:
                dec.proj_linear.weight.copy_(tts_raw.pop("projector_semantic.weight").to(device=device, dtype=dtype))

            if "projector_semantic_norm.weight" in tts_raw:
                dec.projector_semantic_norm.weight.copy_(tts_raw.pop("projector_semantic_norm.weight").to(device=device, dtype=dtype))
                dec.projector_semantic_norm.bias.copy_(tts_raw.pop("projector_semantic_norm.bias").to(device=device, dtype=dtype))

            for idx, layer in enumerate(dec.layers):
                lp = f"model.layers.{idx}"
                layer.input_layernorm.copy_(tts_raw.pop(f"{lp}.input_layernorm.weight").to(device=device, dtype=dtype))
                layer.post_attention_layernorm.copy_(tts_raw.pop(f"{lp}.post_attention_layernorm.weight").to(device=device, dtype=dtype))
                layer.q_proj.weight.copy_(tts_raw.pop(f"{lp}.self_attn.q_proj.weight").to(device=device, dtype=dtype))
                layer.k_proj.weight.copy_(tts_raw.pop(f"{lp}.self_attn.k_proj.weight").to(device=device, dtype=dtype))
                layer.v_proj.weight.copy_(tts_raw.pop(f"{lp}.self_attn.v_proj.weight").to(device=device, dtype=dtype))
                layer.o_proj.weight.copy_(tts_raw.pop(f"{lp}.self_attn.o_proj.weight").to(device=device, dtype=dtype))
                layer.gate_proj.weight.copy_(tts_raw.pop(f"{lp}.mlp.gate_proj.weight").to(device=device, dtype=dtype))
                layer.up_proj.weight.copy_(tts_raw.pop(f"{lp}.mlp.up_proj.weight").to(device=device, dtype=dtype))
                layer.down_proj.weight.copy_(tts_raw.pop(f"{lp}.mlp.down_proj.weight").to(device=device, dtype=dtype))

        dec.rebuild_rope()
        dec.eval()
        return dec

    def _project_semantic(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.projector_type == "mlp":
            out = self.proj_l2(F.relu(self.proj_l1(hidden)))
        elif self.projector_type == "minicpm":
            out = self.proj_down(F.silu(self.proj_gate(hidden)) * self.proj_up(hidden))
        else:
            out = self.proj_linear(hidden)
        if self.normalize_projected_hidden:
            if self.normalize_projected_hidden_type == "layer_norm":
                out = self.projector_semantic_norm(out)
            else:
                out = F.normalize(out.float(), p=2, dim=-1).to(out.dtype)
        return out

    def build_condition(
        self,
        token_hidden_pairs: Sequence[tuple[int, torch.Tensor]],
        *,
        end_of_turn: bool,
    ) -> torch.Tensor:
        dev = self.emb_text.weight.device
        dt = self.emb_text.weight.dtype
        parts: list[torch.Tensor] = []
        if token_hidden_pairs:
            tids = torch.tensor(
                [min(max(0, int(tid)), self.num_text_tokens - 1) for tid, _ in token_hidden_pairs],
                dtype=torch.long,
                device=dev,
            )
            hids = torch.stack([h.reshape(-1).to(device=dev, dtype=dt) for _, h in token_hidden_pairs], dim=0)
            parts.append(self.emb_text(tids) + self._project_semantic(hids))
        if end_of_turn:
            eos_t = torch.tensor([min(self.text_eos_token_id, self.num_text_tokens - 1)], dtype=torch.long, device=dev)
            parts.append(self.emb_text(eos_t))
        bos_t = torch.tensor([min(self.audio_bos_token_id, self.num_text_tokens - 1)], dtype=torch.long, device=dev)
        parts.append(self.emb_text(bos_t))
        return torch.cat(parts, dim=0)  # [L, H_tts]

    def _forward_backbone(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: _TTSKVCache | None,
        *,
        max_pos: int,
    ) -> tuple[torch.Tensor, _TTSKVCache]:
        if max_pos > self.rope_cos.shape[0]:
            self.rebuild_rope(max_pos + 256)
        if kv_cache is None:
            n_kv = self.layers[0].n_kv_heads if self.layers else 12
            kv_cache = _TTSKVCache(
                len(self.layers),
                n_kv,
                self.head_dim,
                device=x.device,
                dtype=x.dtype,
                initial_capacity=max(256, int(x.shape[0]) + 64),
            )
        t = int(x.shape[0])
        past_len = kv_cache.seq_len
        kv_cache.ensure_capacity(past_len + t)
        h = x
        for idx, layer in enumerate(self.layers):
            h = layer.forward_cached(
                h, self.rope_cos, self.rope_sin, positions, kv_cache.k_buf[idx], kv_cache.v_buf[idx], past_len
            )
        kv_cache.seq_len = past_len + t
        h = qwen3_rms_norm(h, self.norm_w, eps=self.rms_norm_eps)
        return h, kv_cache

    @torch.inference_mode()
    def generate_chunk(
        self,
        condition: torch.Tensor,
        *,
        kv_cache: _TTSKVCache | None,
        text_start_pos: int,
        end_of_turn: bool,
        max_new_token: int = MINICPM_DEFAULT_TTS_MAX_TOKENS,
        temperature: float = 0.8,
        repetition_penalty: float = 1.05,
        top_k: int = 20,
        top_p: float = 0.7,
    ) -> tuple[list[int], _TTSKVCache | None, int]:
        """Generate up to ``max_new_token`` 25 Hz codec tokens for one unit."""
        dev = self.emb_text.weight.device
        cond_len = int(condition.shape[0])
        min_new = 0 if (end_of_turn or text_start_pos == 0) else int(max_new_token)
        generated: list[int] = []
        cur_cache = kv_cache
        step_tok = torch.empty((1,), dtype=torch.long, device=dev)
        step_pos = torch.empty((1,), dtype=torch.int32, device=dev)

        for t in range(int(max_new_token)):
            if t == 0:
                x_in = condition
                pos = torch.arange(text_start_pos, text_start_pos + cond_len, dtype=torch.int32, device=dev)
                max_pos = text_start_pos + cond_len
            else:
                step_tok.fill_(generated[-1])
                x_in = self.emb_code(step_tok)
                p_val = text_start_pos + cond_len + t - 1
                step_pos.fill_(p_val)
                pos = step_pos
                max_pos = p_val + 1

            hid, cur_cache = self._forward_backbone(x_in, pos, cur_cache, max_pos=max_pos)
            logits = F.linear(hid[-1:], self.head_code_w)[0]  # [num_audio_tokens]
            next_id = _sample_tts_token(
                logits,
                generated if t > 0 else [],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                forbid_eos_id=(self.eos_token_id if t < min_new else None),
            )
            if next_id == self.eos_token_id:
                break
            generated.append(next_id)

        if end_of_turn:
            return generated, None, 0
        next_pos = text_start_pos + cond_len + len(generated)
        return generated, cur_cache, next_pos


# =============================================================================
# 4. Unified Qwen3.5-MoE Backbone (ModelOpt NVFP4+FP8 / compressed-tensors / BF16)
# =============================================================================


@dataclass
class _NVFP4Linear:
    packed: torch.Tensor
    scale: torch.Tensor
    global_scale: torch.Tensor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nvfp4_linear_forward(x, self.packed, self.scale, self.global_scale)

    def tensor_refs(self) -> list[tuple[Any, str]]:
        return [(self, "packed"), (self, "scale"), (self, "global_scale")]


def _nvfp4_global_mult(raw: dict[str, torch.Tensor], prefix: str) -> torch.Tensor:
    gs = raw.pop(f"{prefix}.weight_global_scale", None)
    if gs is not None:
        val = gs.float().reshape(())
        return (1.0 / val.clamp_min(1e-12)).to(dtype=torch.float32, device=val.device)
    s2 = raw.pop(f"{prefix}.weight_scale_2")
    return s2.float().reshape(())


def _pop_proj(
    raw: dict[str, torch.Tensor], prefix: str, dtype: torch.dtype
) -> tuple[torch.Tensor | None, _NVFP4Linear | None]:
    """Pop dense BF16, ModelOpt per-tensor FP8 (upcast to ``dtype``), ModelOpt NVFP4, or compressed-tensors NVFP4."""
    raw.pop(f"{prefix}.input_scale", None)
    raw.pop(f"{prefix}.input_global_scale", None)
    if f"{prefix}.weight_packed" in raw:
        return None, _NVFP4Linear(
            packed=raw.pop(f"{prefix}.weight_packed"),
            scale=raw.pop(f"{prefix}.weight_scale"),
            global_scale=_nvfp4_global_mult(raw, prefix),
        )
    if f"{prefix}.weight_scale_2" in raw:
        return None, _NVFP4Linear(
            packed=raw.pop(f"{prefix}.weight"),
            scale=raw.pop(f"{prefix}.weight_scale"),
            global_scale=_nvfp4_global_mult(raw, prefix),
        )
    w = raw.pop(f"{prefix}.weight")
    ws = raw.pop(f"{prefix}.weight_scale", None)
    if ws is not None:
        # ModelOpt per-tensor FP8: weight_scale = amax / 448 (multiply convention)
        w = (w.to(torch.float32) * ws.to(torch.float32)).to(dtype).contiguous()
    elif w.dtype != dtype:
        w = w.to(dtype).contiguous()
    return w, None


def _lin_or_nvfp4(x: torch.Tensor, w: torch.Tensor | None, q: _NVFP4Linear | None) -> torch.Tensor:
    if q is not None:
        return q.forward(x)
    assert w is not None
    return F.linear(x, w)


def _pop_dense_proj(raw: dict[str, torch.Tensor], prefix: str, dtype: torch.dtype) -> torch.Tensor:
    w, q = _pop_proj(raw, prefix, dtype)
    if w is not None:
        return w
    assert q is not None
    return dequantize_nvfp4_reference(q.packed, q.scale, q.global_scale, out_dtype=dtype).contiguous()


@dataclass
class _MiniCPMLayerWeights:
    layer_idx: int
    is_full_attn: bool
    is_moe: bool
    attn_ord: int
    gdn_ord: int
    in_norm_w: torch.Tensor
    post_norm_w: torch.Tensor
    # Full attention
    qkv_w: torch.Tensor | None = None
    qkv_dims: tuple[int, int, int] | None = None
    q_proj_w: torch.Tensor | None = None
    k_proj_w: torch.Tensor | None = None
    v_proj_w: torch.Tensor | None = None
    o_proj_w: torch.Tensor | None = None
    q_proj_nvfp4: _NVFP4Linear | None = None
    k_proj_nvfp4: _NVFP4Linear | None = None
    v_proj_nvfp4: _NVFP4Linear | None = None
    o_proj_nvfp4: _NVFP4Linear | None = None
    q_norm_w: torch.Tensor | None = None
    k_norm_w: torch.Tensor | None = None
    # Linear attention (GDN)
    in_proj_all_w: torch.Tensor | None = None
    gdn_proj_dims: tuple[int, int, int, int] | None = None
    in_qkv_w: torch.Tensor | None = None
    in_z_w: torch.Tensor | None = None
    in_b_w: torch.Tensor | None = None
    in_a_w: torch.Tensor | None = None
    conv1d_w: torch.Tensor | None = None
    g_decay: torch.Tensor | None = None
    dt_bias: torch.Tensor | None = None
    gdn_norm_w: torch.Tensor | None = None
    gdn_out_w: torch.Tensor | None = None
    # Dense FFN (non-MoE fallback)
    gate_up_w: torch.Tensor | None = None
    down_proj_w: torch.Tensor | None = None
    # MoE + Gated Shared Expert
    router_w: torch.Tensor | None = None
    experts_gate_up: torch.Tensor | None = None
    experts_down: torch.Tensor | None = None
    experts_w13_packed: torch.Tensor | None = None
    experts_w13_scale: torch.Tensor | None = None
    experts_w13_global: torch.Tensor | None = None
    experts_w2_packed: torch.Tensor | None = None
    experts_w2_scale: torch.Tensor | None = None
    experts_w2_global: torch.Tensor | None = None
    sh_gate_up_w: torch.Tensor | None = None
    sh_gate_w: torch.Tensor | None = None
    sh_up_w: torch.Tensor | None = None
    sh_down_w: torch.Tensor | None = None
    sh_gate_nvfp4: _NVFP4Linear | None = None
    sh_up_nvfp4: _NVFP4Linear | None = None
    sh_down_nvfp4: _NVFP4Linear | None = None
    sh_gate_scalar_w: torch.Tensor | None = None

    def project_qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.qkv_w is not None and self.qkv_dims is not None:
            return F.linear(x, self.qkv_w).split(self.qkv_dims, dim=-1)
        return (
            _lin_or_nvfp4(x, self.q_proj_w, self.q_proj_nvfp4),
            _lin_or_nvfp4(x, self.k_proj_w, self.k_proj_nvfp4),
            _lin_or_nvfp4(x, self.v_proj_w, self.v_proj_nvfp4),
        )

    def project_output(self, x: torch.Tensor) -> torch.Tensor:
        return _lin_or_nvfp4(x, self.o_proj_w, self.o_proj_nvfp4)


class _MiniCPMQwen35Backbone(Qwen35Backbone):
    """Qwen3.5-MoE hybrid backbone with 3D partial interleaved Canvas M-RoPE."""

    gdn_qk_eps = 1e-12

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        embed_w: torch.Tensor,
        final_norm_w: torch.Tensor,
        lm_head_w: torch.Tensor,
        layers: list[_MiniCPMLayerWeights],
        kv_pool: PagedKVPool,
        recurrent_pool: HybridRecurrentPool,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rotary_dim: int,
        rope_theta: float,
        mrope_section: tuple[int, int, int],
        interleaved_mrope: bool,
        rms_norm_eps: float,
        lin_key_heads: int,
        lin_val_heads: int,
        lin_head_dim: int,
        moe_topk: int,
        max_streams: int,
        max_seq_len: int,
        capture_graphs: bool = True,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.embed_w = embed_w
        self.final_norm_w = final_norm_w
        self.lm_head_w = lm_head_w
        self.layers = layers
        self.kv_pool = kv_pool
        self.recurrent_pool = recurrent_pool

        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.rotary_dim = int(rotary_dim)
        self.rope_theta = float(rope_theta)
        self.mrope_section = (int(mrope_section[0]), int(mrope_section[1]), int(mrope_section[2]))
        self.interleaved_mrope = bool(interleaved_mrope)
        self.rms_norm_eps = float(rms_norm_eps)
        self.lin_key_heads = int(lin_key_heads)
        self.lin_val_heads = int(lin_val_heads)
        self.lin_head_dim = int(lin_head_dim)
        self.moe_topk = int(moe_topk)
        self.max_streams = int(max_streams)
        self.max_seq_len = int(max_seq_len)
        self._capture_graphs_enabled = bool(capture_graphs)

        self._active_rope_pos_3d: torch.Tensor | None = None
        self._gdn_mixed_buf: torch.Tensor | None = None
        self._gdn_raw_out_buf: torch.Tensor | None = None
        self._moe_act_buf: torch.Tensor | None = None
        self._moe_yr_buf: torch.Tensor | None = None
        self._dec_x: torch.Tensor | None = None
        self._dec_slot: torch.Tensor | None = None
        self._dec_pos: torch.Tensor | None = None
        self._dec_seq: torch.Tensor | None = None
        self._dec_rope: torch.Tensor | None = None
        self._decode_graphs = DecodeGraphs(self.kv_pool, self.recurrent_pool)
        self._init_attention(self.max_streams)
        self._alloc_decode_buffers()

    def _alloc_decode_buffers(self) -> None:
        dev = self.device
        dt = self.dtype
        conv_dim = 2 * self.lin_key_heads * self.lin_head_dim + self.lin_val_heads * self.lin_head_dim
        self._gdn_mixed_buf = torch.empty((1, conv_dim), dtype=dt, device=dev)
        self._gdn_raw_out_buf = torch.empty((1, self.lin_val_heads, self.lin_head_dim), dtype=torch.float32, device=dev)
        first_moe = next(
            (lw for lw in self.layers if lw.is_moe and (lw.experts_w13_packed is not None or lw.experts_gate_up is not None)),
            None,
        )
        if first_moe is not None:
            w13 = first_moe.experts_w13_packed if first_moe.experts_w13_packed is not None else first_moe.experts_gate_up
            assert w13 is not None
            moe_inter = int(w13.shape[1]) // 2
            self._moe_act_buf = torch.empty((self.moe_topk, moe_inter), dtype=torch.float32, device=dev)
            self._moe_yr_buf = torch.empty((self.moe_topk, self.hidden_size), dtype=torch.float32, device=dev)
        else:
            self._moe_act_buf = None
            self._moe_yr_buf = None
        self._dec_x = torch.empty((1, self.hidden_size), dtype=dt, device=dev)
        self._dec_slot = torch.empty((1,), dtype=torch.int32, device=dev)
        self._dec_pos = torch.empty((1,), dtype=torch.int32, device=dev)
        self._dec_seq = torch.empty((1,), dtype=torch.int32, device=dev)
        self._dec_rope = torch.empty((1,), dtype=torch.int32, device=dev)

    def _moe_graph_safe(self) -> bool:
        for lw in self.layers:
            if not lw.is_moe:
                continue
            if not HAS_TRITON:
                return False
            if lw.experts_w13_packed is not None:
                inter = int(lw.experts_w13_packed.shape[1]) // 2
                if self.hidden_size % 128 != 0 or inter % 128 != 0:
                    return False
            elif lw.experts_gate_up is not None:
                inter = int(lw.experts_gate_up.shape[1]) // 2
                if self.hidden_size % 64 != 0 or inter % 64 != 0:
                    return False
            else:
                return False
        return True

    def _can_capture_graphs(self) -> bool:
        return bool(
            self._capture_graphs_enabled
            and self.device.type == "cuda"
            and self._dec_x is not None
            and self.kv_pool.scratch_slot == self.max_streams
            and supports_paged_decode_graph(self.device, self.head_dim, self.num_heads, self.num_kv_heads)
            and self._moe_graph_safe()
        )

    @torch.inference_mode()
    def _decode_one_body(self) -> torch.Tensor:
        assert self._dec_x is not None and self._dec_slot is not None
        assert self._dec_pos is not None and self._dec_seq is not None and self._dec_rope is not None
        self._active_rope_pos_3d = self._dec_rope
        try:
            return self._forward_layers(self._dec_x, self._dec_slot, self._dec_pos, seq_lens=self._dec_seq)
        finally:
            self._active_rope_pos_3d = None

    @torch.inference_mode()
    def _maybe_capture_decode_graph(self) -> None:
        if not self._can_capture_graphs():
            return
        assert self._dec_x is not None and self._dec_slot is not None
        assert self._dec_pos is not None and self._dec_seq is not None and self._dec_rope is not None
        scratch_kv = self.kv_pool.scratch_slot
        scratch_rec = self.recurrent_pool.scratch_slot
        if not self.kv_pool.ensure_slot_tokens(scratch_kv, PAGE_SIZE):
            return
        try:
            self._dec_x.zero_()
            self._dec_slot.fill_(scratch_kv)
            self._dec_pos.fill_(-1)
            self._dec_seq.zero_()
            self._dec_rope.fill_(-1)
            self.recurrent_pool.reset_slot(scratch_rec)
            self._decode_graphs.capture((1,), lambda _sz: {"decode": self._decode_one_body})
        except Exception:
            logger.warning("MiniCPM-o CUDA decode graph capture failed; falling back to eager decode", exc_info=True)
            self._decode_graphs.clear()
            self._capture_graphs_enabled = False
        finally:
            self.kv_pool.free_slot(scratch_kv)
            self.recurrent_pool.reset_slot(scratch_rec)

    def on_sleep(self) -> None:
        self._decode_graphs.clear()
        self._gdn_mixed_buf = None
        self._gdn_raw_out_buf = None
        self._moe_act_buf = None
        self._moe_yr_buf = None
        self._dec_x = None
        self._dec_slot = None
        self._dec_pos = None
        self._dec_seq = None
        self._dec_rope = None

    def on_wake_up(self) -> None:
        self._decode_graphs.clear()
        self._alloc_decode_buffers()

    def _attention(self, lw, u, slots, positions, start, seq_lens) -> torch.Tensor:
        n = len(u)
        qg, k, v = lw.project_qkv(u)
        q, gate = qg.view(n, self.num_heads, 2 * self.head_dim).chunk(2, dim=-1)
        k = k.view(n, self.num_kv_heads, self.head_dim)
        v = v.view(n, self.num_kv_heads, self.head_dim).contiguous()
        q = gemma_rms_norm(q.contiguous(), lw.q_norm_w, eps=self.rms_norm_eps)
        k = gemma_rms_norm(k.contiguous(), lw.k_norm_w, eps=self.rms_norm_eps)

        rope_pos = self._active_rope_pos_3d if self._active_rope_pos_3d is not None else positions
        q, k = apply_mrope_3d(
            q,
            k,
            self.rope_cos,
            self.rope_sin,
            rope_pos,
            self.mrope_section,
            interleaved_mrope=self.interleaved_mrope,
            rotary_dim=self.rotary_dim,
        )

        pool = self.kv_pool
        kp, vp = pool.k_pool[lw.attn_ord], pool.v_pool[lw.attn_ord]
        if seq_lens is None:
            pages = pool.block_table[slots]
            paged_kv_write_prefill(kp, vp, k, v, pages, start_pos=start)
            mask = None
            if start:
                k, v = gather_paged_kv(kp, vp, pages, start + n)
                mask = torch.arange(start + n, device=self.device)[None, :] <= positions[:, None]
            out = (
                F.scaled_dot_product_attention(
                    *(t.transpose(0, 1).unsqueeze(0) for t in (q, k, v)),
                    attn_mask=mask,
                    is_causal=(start == 0),
                    enable_gqa=(self.num_heads != self.num_kv_heads),
                )
                .squeeze(0)
                .transpose(0, 1)
            )
        else:
            paged_kv_write_decode(kp, vp, k, v, pool.block_table, slots, positions)
            out = paged_gqa_decode(
                q,
                kp,
                vp,
                pool.block_table,
                slots,
                seq_lens,
                workspace=(self._splitk_o[:n], self._splitk_lse[:n]),
            )
        gated = out.reshape(n, -1).float() * torch.sigmoid(gate.reshape(n, -1).float())
        return lw.project_output(gated.to(self.dtype))

    def _ffn(self, lw: _MiniCPMLayerWeights, u: torch.Tensor) -> torch.Tensor:
        if not lw.is_moe:
            assert lw.gate_up_w is not None and lw.down_proj_w is not None
            return F.linear(fused_silu_mul(F.linear(u, lw.gate_up_w)), lw.down_proj_w)

        assert lw.router_w is not None
        router_logits = F.linear(u, lw.router_w)
        topk_ids, topk_weights = route_topk_renorm(router_logits, self.moe_topk)
        if lw.experts_w13_packed is not None:
            use_ws = self._moe_act_buf is not None and int(u.shape[0]) == 1
            routed = nvfp4_moe_forward(
                u,
                topk_ids,
                topk_weights,
                lw.experts_w13_packed,
                lw.experts_w13_scale,
                lw.experts_w13_global,
                lw.experts_w2_packed,
                lw.experts_w2_scale,
                lw.experts_w2_global,
                gate_first=True,
                act_buf=(self._moe_act_buf if use_ws else None),
                yr_buf=(self._moe_yr_buf if use_ws else None),
            )
        else:
            assert lw.experts_gate_up is not None and lw.experts_down is not None
            use_ws = self._moe_act_buf is not None and int(u.shape[0]) == 1
            routed = bf16_moe_forward(
                u,
                topk_ids,
                topk_weights,
                lw.experts_gate_up,
                lw.experts_down,
                interleaved=False,
                gate_first=True,
                round_act_dtype=torch.bfloat16,
                act_buf=(self._moe_act_buf if use_ws else None),
                yr_buf=(self._moe_yr_buf if use_ws else None),
            )

        if lw.sh_gate_up_w is not None:
            sh_act = fused_silu_mul(F.linear(u, lw.sh_gate_up_w))
        else:
            sg = _lin_or_nvfp4(u, lw.sh_gate_w, lw.sh_gate_nvfp4)
            su = _lin_or_nvfp4(u, lw.sh_up_w, lw.sh_up_nvfp4)
            sh_act = (F.silu(sg.float()) * su.float()).to(u.dtype)
        sh_out = _lin_or_nvfp4(sh_act, lw.sh_down_w, lw.sh_down_nvfp4)
        assert lw.sh_gate_scalar_w is not None
        sh_gate = torch.sigmoid(F.linear(u, lw.sh_gate_scalar_w).float())
        return (routed.float() + sh_gate * sh_out.float()).to(u.dtype)

    def decode_one(
        self,
        slot: int,
        x_in: torch.Tensor,
        *,
        kv_pos: int,
        rope_pos: int,
    ) -> torch.Tensor:
        """Fast single-token decode for text/audio tokens using pre-allocated scratch buffers & CUDA graphs."""
        kv_end = kv_pos + 1
        self.kv_pool.require_slot_tokens(slot, kv_end)
        need_rope = max(kv_end, rope_pos + 1)
        if need_rope > self.rope_cos.shape[0]:
            self.rebuild_rope(need_rope + 256)
            self._decode_graphs.clear()
        if self._dec_x is None:
            self._alloc_decode_buffers()
        assert self._dec_x is not None and self._dec_slot is not None
        assert self._dec_pos is not None and self._dec_seq is not None and self._dec_rope is not None

        if self._can_capture_graphs() and (not self._decode_graphs.captured or self._decode_graphs.stale):
            self._maybe_capture_decode_graph()

        self._dec_x.copy_(x_in.to(device=self.device, dtype=self.dtype))
        self._dec_slot.fill_(slot)
        self._dec_pos.fill_(kv_pos)
        self._dec_seq.fill_(kv_end)
        self._dec_rope.fill_(rope_pos)
        if self._decode_graphs.select(1) == 1:
            return self._decode_graphs.replay(1)
        return self._decode_one_body()

    def feed_mrope(
        self,
        slot: int,
        x_in: torch.Tensor,
        *,
        kv_start_pos: int,
        rope_pos_3d: torch.Tensor,
        max_rope_pos: int | None = None,
    ) -> torch.Tensor:
        """Prefill or decode ``x_in [L, H]`` into ``slot`` at ``kv_start_pos`` using 1D `[L]` or 3D `[3, L]` RoPE."""
        length = int(x_in.shape[0])
        if length == 0:
            return torch.empty((0, self.hidden_size), dtype=self.dtype, device=self.device)
        if length == 1 and rope_pos_3d.ndim == 1:
            rp = int(max_rope_pos) if max_rope_pos is not None else int(rope_pos_3d[0].item())
            return self.decode_one(slot, x_in, kv_pos=kv_start_pos, rope_pos=rp)

        kv_end = kv_start_pos + length
        self.kv_pool.require_slot_tokens(slot, kv_end)
        max_rope = (
            int(max_rope_pos) + 1
            if max_rope_pos is not None
            else (int(rope_pos_3d.max().item()) + 1 if rope_pos_3d.numel() > 0 else kv_end)
        )
        need_rope = max(kv_end, max_rope)
        if need_rope > self.rope_cos.shape[0]:
            self.rebuild_rope(need_rope + 256)
            self._decode_graphs.clear()

        self._active_rope_pos_3d = rope_pos_3d.to(device=self.device, dtype=torch.int32)
        try:
            if length == 1:
                slot_t = torch.tensor([slot], dtype=torch.int32, device=self.device)
                pos_t = torch.tensor([kv_start_pos], dtype=torch.int32, device=self.device)
                seq_t = torch.tensor([kv_start_pos + 1], dtype=torch.int32, device=self.device)
                return self._forward_layers(x_in, slot_t, pos_t, seq_lens=seq_t)
            pos_t = torch.arange(kv_start_pos, kv_end, dtype=torch.int32, device=self.device)
            return self._forward_layers(x_in, slot, pos_t, start_pos=kv_start_pos)
        finally:
            self._active_rope_pos_3d = None

    def weight_refs(self) -> list[tuple[Any, str]]:
        tied = self.lm_head_w.data_ptr() == self.embed_w.data_ptr()
        refs: list[tuple[Any, str]] = [
            (self, "embed_w"),
            (self, "final_norm_w"),
            (self, "rope_cos"),
            (self, "rope_sin"),
            (self, "_splitk_o"),
            (self, "_splitk_lse"),
        ]
        if not tied:
            refs.append((self, "lm_head_w"))
        for lw in self.layers:
            for attr in (
                "in_norm_w",
                "post_norm_w",
                "qkv_w",
                "q_proj_w",
                "k_proj_w",
                "v_proj_w",
                "o_proj_w",
                "q_norm_w",
                "k_norm_w",
                "in_proj_all_w",
                "in_qkv_w",
                "in_z_w",
                "in_b_w",
                "in_a_w",
                "conv1d_w",
                "g_decay",
                "dt_bias",
                "gdn_norm_w",
                "gdn_out_w",
                "gate_up_w",
                "down_proj_w",
                "router_w",
                "experts_gate_up",
                "experts_down",
                "experts_w13_packed",
                "experts_w13_scale",
                "experts_w13_global",
                "experts_w2_packed",
                "experts_w2_scale",
                "experts_w2_global",
                "sh_gate_up_w",
                "sh_gate_w",
                "sh_up_w",
                "sh_down_w",
                "sh_gate_scalar_w",
            ):
                if getattr(lw, attr) is not None:
                    refs.append((lw, attr))
            for qattr in ("q_proj_nvfp4", "k_proj_nvfp4", "v_proj_nvfp4", "o_proj_nvfp4", "sh_gate_nvfp4", "sh_up_nvfp4", "sh_down_nvfp4"):
                q = getattr(lw, qattr)
                if q is not None:
                    refs.extend(q.tensor_refs())
        return refs

    @classmethod
    def from_weights(
        cls,
        raw: dict[str, torch.Tensor],
        cfg: dict[str, Any],
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_streams: int,
        max_seq_len: int,
        capture_graphs: bool = True,
    ) -> "_MiniCPMQwen35Backbone":
        prefix = "llm.model." if "llm.model.embed_tokens.weight" in raw else "model."
        head_key = "llm.lm_head.weight" if "llm.lm_head.weight" in raw else "lm_head.weight"

        hidden = int(cfg.get("hidden_size", 2048))
        n_layers = int(cfg.get("num_hidden_layers", 40))
        n_heads = int(cfg.get("num_attention_heads", 16))
        n_kv = int(cfg.get("num_key_value_heads", 2))
        head_dim = int(cfg.get("head_dim", 256))
        rope_params = dict(cfg.get("rope_parameters") or {})
        partial_rot = float(rope_params.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 0.25)))
        rotary_dim = int(round(head_dim * partial_rot))
        rope_theta = float(rope_params.get("rope_theta", cfg.get("rope_theta", 10_000_000.0)))
        mrope_sec = tuple(int(x) for x in (rope_params.get("mrope_section") or (11, 11, 10)))
        interleaved_mrope = bool(rope_params.get("mrope_interleaved", True))
        rms_eps = float(cfg.get("rms_norm_eps", 1e-6))

        lin_kh = int(cfg.get("linear_num_key_heads", 16))
        lin_vh = int(cfg.get("linear_num_value_heads", 32))
        lin_hd = int(cfg.get("linear_key_head_dim", 128))
        lin_conv_k = int(cfg.get("linear_conv_kernel_dim", 4))
        moe_topk = int(cfg.get("num_experts_per_tok", 8))
        layer_types = list(cfg.get("layer_types") or [])
        interval = int(cfg.get("full_attention_interval", 4))

        embed_w = raw.pop(f"{prefix}embed_tokens.weight").to(device=device, dtype=dtype)
        final_norm_w = raw.pop(f"{prefix}norm.weight").to(device=device, dtype=dtype)
        lm_head_w = raw.pop(head_key, None)
        lm_head_w = embed_w if lm_head_w is None else lm_head_w.to(device=device, dtype=dtype)

        layers: list[_MiniCPMLayerWeights] = []
        attn_ord = 0
        gdn_ord = 0
        for i in range(n_layers):
            lp = f"{prefix}layers.{i}"
            is_full = (layer_types[i] == "full_attention") if i < len(layer_types) else ((i + 1) % interval == 0)
            is_moe = f"{lp}.mlp.gate.weight" in raw
            lw = _MiniCPMLayerWeights(
                layer_idx=i,
                is_full_attn=is_full,
                is_moe=is_moe,
                attn_ord=attn_ord if is_full else -1,
                gdn_ord=-1 if is_full else gdn_ord,
                in_norm_w=raw.pop(f"{lp}.input_layernorm.weight").to(device=device, dtype=dtype),
                post_norm_w=raw.pop(f"{lp}.post_attention_layernorm.weight").to(device=device, dtype=dtype),
            )
            if is_full:
                wq, lw.q_proj_nvfp4 = _pop_proj(raw, f"{lp}.self_attn.q_proj", dtype)
                wk, lw.k_proj_nvfp4 = _pop_proj(raw, f"{lp}.self_attn.k_proj", dtype)
                wv, lw.v_proj_nvfp4 = _pop_proj(raw, f"{lp}.self_attn.v_proj", dtype)
                if wq is not None and wk is not None and wv is not None:
                    lw.qkv_w = torch.cat((wq, wk, wv), dim=0).contiguous()
                    lw.qkv_dims = (int(wq.shape[0]), int(wk.shape[0]), int(wv.shape[0]))
                    del wq, wk, wv
                else:
                    lw.q_proj_w, lw.k_proj_w, lw.v_proj_w = wq, wk, wv
                lw.o_proj_w, lw.o_proj_nvfp4 = _pop_proj(raw, f"{lp}.self_attn.o_proj", dtype)
                lw.q_norm_w = raw.pop(f"{lp}.self_attn.q_norm.weight").to(device=device, dtype=dtype)
                lw.k_norm_w = raw.pop(f"{lp}.self_attn.k_norm.weight").to(device=device, dtype=dtype)
                attn_ord += 1
            else:
                wqkv = _pop_dense_proj(raw, f"{lp}.linear_attn.in_proj_qkv", dtype)
                wz = _pop_dense_proj(raw, f"{lp}.linear_attn.in_proj_z", dtype)
                wb = _pop_dense_proj(raw, f"{lp}.linear_attn.in_proj_b", dtype)
                wa = _pop_dense_proj(raw, f"{lp}.linear_attn.in_proj_a", dtype)
                lw.in_proj_all_w = torch.cat((wqkv, wz, wb, wa), dim=0).contiguous()
                lw.gdn_proj_dims = (int(wqkv.shape[0]), int(wz.shape[0]), int(wb.shape[0]), int(wa.shape[0]))
                del wqkv, wz, wb, wa
                lw.conv1d_w = raw.pop(f"{lp}.linear_attn.conv1d.weight").squeeze(1).to(device=device, dtype=dtype).contiguous()
                a_log = raw.pop(f"{lp}.linear_attn.A_log").to(device=device)
                lw.g_decay = (-torch.exp(a_log.float())).contiguous()
                lw.dt_bias = raw.pop(f"{lp}.linear_attn.dt_bias").to(device=device, dtype=torch.float32).contiguous()
                lw.gdn_norm_w = raw.pop(f"{lp}.linear_attn.norm.weight").to(device=device, dtype=dtype)
                lw.gdn_out_w = _pop_dense_proj(raw, f"{lp}.linear_attn.out_proj", dtype)
                gdn_ord += 1

            if is_moe:
                lw.router_w = raw.pop(f"{lp}.mlp.gate.weight").to(device=device, dtype=dtype)
                num_ex = int(lw.router_w.shape[0])
                is_ct_nvfp4 = f"{lp}.mlp.experts.0.gate_proj.weight_packed" in raw
                is_mo_nvfp4 = f"{lp}.mlp.experts.0.gate_proj.weight_scale_2" in raw
                if is_ct_nvfp4 or is_mo_nvfp4:
                    w_suffix = "weight_packed" if is_ct_nvfp4 else "weight"
                    g_p, g_s, g_g = [], [], []
                    u_p, u_s, u_g = [], [], []
                    d_p, d_s, d_g = [], [], []
                    for ei in range(num_ex):
                        ep = f"{lp}.mlp.experts.{ei}"
                        for pname in ("gate_proj", "up_proj", "down_proj"):
                            raw.pop(f"{ep}.{pname}.input_scale", None)
                            raw.pop(f"{ep}.{pname}.input_global_scale", None)
                        g_p.append(raw.pop(f"{ep}.gate_proj.{w_suffix}"))
                        g_s.append(raw.pop(f"{ep}.gate_proj.weight_scale"))
                        g_g.append(_nvfp4_global_mult(raw, f"{ep}.gate_proj"))
                        u_p.append(raw.pop(f"{ep}.up_proj.{w_suffix}"))
                        u_s.append(raw.pop(f"{ep}.up_proj.weight_scale"))
                        u_g.append(_nvfp4_global_mult(raw, f"{ep}.up_proj"))
                        d_p.append(raw.pop(f"{ep}.down_proj.{w_suffix}"))
                        d_s.append(raw.pop(f"{ep}.down_proj.weight_scale"))
                        d_g.append(_nvfp4_global_mult(raw, f"{ep}.down_proj"))
                    gp_st = torch.stack(g_p, dim=0)
                    up_st = torch.stack(u_p, dim=0)
                    gs_st = torch.stack(g_s, dim=0)
                    us_st = torch.stack(u_s, dim=0)
                    # Interleave even=gate, odd=up to match nvfp4_moe_forward(..., gate_first=True)
                    lw.experts_w13_packed = (
                        torch.stack((gp_st, up_st), dim=2).reshape(num_ex, 2 * gp_st.shape[1], gp_st.shape[2]).contiguous()
                    )
                    lw.experts_w13_scale = (
                        torch.stack((gs_st, us_st), dim=2).reshape(num_ex, 2 * gs_st.shape[1], gs_st.shape[2]).contiguous()
                    )
                    lw.experts_w13_global = torch.stack((torch.stack(g_g, dim=0), torch.stack(u_g, dim=0)), dim=1).contiguous()
                    lw.experts_w2_packed = torch.stack(d_p, dim=0).contiguous()
                    lw.experts_w2_scale = torch.stack(d_s, dim=0).contiguous()
                    lw.experts_w2_global = torch.stack(d_g, dim=0).contiguous()
                elif f"{lp}.mlp.experts.gate_up_proj" in raw:
                    lw.experts_gate_up = raw.pop(f"{lp}.mlp.experts.gate_up_proj").to(device=device, dtype=dtype).contiguous()
                    lw.experts_down = raw.pop(f"{lp}.mlp.experts.down_proj").to(device=device, dtype=dtype).contiguous()
                else:
                    gu_list, dn_list = [], []
                    for ei in range(num_ex):
                        ep = f"{lp}.mlp.experts.{ei}"
                        gw = raw.pop(f"{ep}.gate_proj.weight").to(device=device, dtype=dtype)
                        uw = raw.pop(f"{ep}.up_proj.weight").to(device=device, dtype=dtype)
                        gu_list.append(torch.cat((gw, uw), dim=0))
                        dn_list.append(raw.pop(f"{ep}.down_proj.weight").to(device=device, dtype=dtype))
                    lw.experts_gate_up = torch.stack(gu_list, dim=0).contiguous()
                    lw.experts_down = torch.stack(dn_list, dim=0).contiguous()

                wsg = _pop_dense_proj(raw, f"{lp}.mlp.shared_expert.gate_proj", dtype)
                wsu = _pop_dense_proj(raw, f"{lp}.mlp.shared_expert.up_proj", dtype)
                lw.sh_gate_up_w = torch.cat((wsg, wsu), dim=0).contiguous()
                del wsg, wsu
                lw.sh_down_w = _pop_dense_proj(raw, f"{lp}.mlp.shared_expert.down_proj", dtype)
                lw.sh_gate_scalar_w = raw.pop(f"{lp}.mlp.shared_expert_gate.weight").to(device=device, dtype=dtype)
            else:
                wg = _pop_dense_proj(raw, f"{lp}.mlp.gate_proj", dtype)
                wu = _pop_dense_proj(raw, f"{lp}.mlp.up_proj", dtype)
                lw.gate_up_w = torch.cat((wg, wu), dim=0).contiguous()
                del wg, wu
                lw.down_proj_w = _pop_dense_proj(raw, f"{lp}.mlp.down_proj", dtype)
            layers.append(lw)

        eff_streams = max(1, int(max_streams))
        eff_max_ctx = max(256, int(max_seq_len))
        kv_pool = PagedKVPool(
            num_layers=attn_ord,
            num_kv_heads=n_kv,
            head_dim=head_dim,
            max_streams=eff_streams,
            max_context_tokens=eff_max_ctx,
            initial_pages=max(8, min(128, eff_streams * 16)),
            dtype=dtype,
            device=device,
            reserve_scratch_slot=True,
        )
        conv_dim = 2 * lin_kh * lin_hd + lin_vh * lin_hd
        rec_pool = HybridRecurrentPool(
            num_layers=gdn_ord,
            max_slots=eff_streams,
            conv_dim=conv_dim,
            conv_kernel=lin_conv_k,
            num_value_heads=lin_vh,
            value_head_dim=lin_hd,
            key_head_dim=lin_hd,
            dtype=dtype,
            device=device,
        )
        return cls(
            device=device,
            dtype=dtype,
            embed_w=embed_w,
            final_norm_w=final_norm_w,
            lm_head_w=lm_head_w,
            layers=layers,
            kv_pool=kv_pool,
            recurrent_pool=rec_pool,
            hidden_size=hidden,
            num_heads=n_heads,
            num_kv_heads=n_kv,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            rope_theta=rope_theta,
            mrope_section=mrope_sec,
            interleaved_mrope=interleaved_mrope,
            rms_norm_eps=rms_eps,
            lin_key_heads=lin_kh,
            lin_val_heads=lin_vh,
            lin_head_dim=lin_hd,
            moe_topk=moe_topk,
            max_streams=eff_streams,
            max_seq_len=max_seq_len,
            capture_graphs=capture_graphs,
        )


# =============================================================================
# 5. Per-session duplex state & MiniCPMOmniRunner
# =============================================================================


@dataclass
class MiniCPMDuplexSession:
    session_id: str
    slot: int
    mel_proc: StreamingMelProcessor = field(default_factory=StreamingMelProcessor)
    canvas_pos: CanvasStreamPositions = field(default_factory=CanvasStreamPositions)
    audio_buffer: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    audio_kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    tts_kv_cache: _TTSKVCache | None = None
    tts_text_start_pos: int = 0
    t2w_state: Token2WavStreamState | None = None
    pending_first_flush: bool = False
    unit_index: int = 0
    current_turn_ended: bool = True
    generated_tokens: list[int] = field(default_factory=list)
    prepared: bool = False
    closed: bool = False
    # Session sampling & protocol settings
    system_prompt: str = "Streaming Omni Conversation."
    speak_threshold: float = MINICPM_DEFAULT_SPEAK_THRESHOLD
    force_listen_count: int = 0
    max_new_speak_tokens: int = MINICPM_DEFAULT_MAX_SPEAK_TOKENS
    temperature: float = 0.7
    top_k: int = 100
    top_p: float = 0.8
    repetition_penalty: float = 1.05
    repetition_window: int = 512
    tts_temperature: float = 0.8
    tts_repetition_penalty: float = 1.05
    generate_audio: bool = True
    max_slice_nums: int = 1
    # Staging buffers for WebSocket clients sending audio/video/text incrementally
    staged_frames: list[Any] = field(default_factory=list)
    staged_texts: list[str] = field(default_factory=list)


def _sample_llm_token(
    logits_1d: torch.Tensor,
    *,
    generated_tokens: list[int],
    forbidden_ids: Sequence[int],
    chunk_eos_id: int | None,
    allow_chunk_eos_presample: bool = True,
    temperature: float = 0.7,
    top_k: int = 100,
    top_p: float = 0.8,
    repetition_penalty: float = 1.05,
    repetition_window: int = 512,
    greedy: bool = False,
) -> int:
    scores = logits_1d.float().clone()
    n_vocab = scores.numel()
    if forbidden_ids:
        valid_f = [tid for tid in forbidden_ids if 0 <= tid < n_vocab]
        if valid_f:
            scores[valid_f] = float("-inf")

    if allow_chunk_eos_presample and chunk_eos_id is not None and 0 <= chunk_eos_id < n_vocab:
        if greedy:
            if int(torch.argmax(scores).item()) == chunk_eos_id:
                return chunk_eos_id
        else:
            lse = torch.logsumexp(scores, dim=-1)
            p_eos = torch.exp(scores[chunk_eos_id] - lse)
            if bool(torch.isfinite(p_eos).item()) and float(torch.rand((), device=scores.device).item()) < float(p_eos.item()):
                return chunk_eos_id
        scores[chunk_eos_id] = float("-inf")

    if repetition_penalty != 1.0 and generated_tokens:
        recent = [tid for tid in set(generated_tokens[-repetition_window:]) if 0 <= tid < n_vocab]
        if recent:
            idx = torch.tensor(recent, dtype=torch.long, device=scores.device)
            vals = scores.index_select(0, idx)
            scores.index_copy_(
                0, idx, torch.where(vals > 0.0, vals / repetition_penalty, vals * repetition_penalty)
            )

    if greedy or temperature <= 0.0:
        return int(torch.argmax(scores).item())
    scores = scores / float(temperature)
    if top_k > 0 and top_k < n_vocab:
        top_vals, top_idx = torch.topk(scores, top_k)
        if 0.0 < top_p < 1.0:
            probs_k = F.softmax(top_vals, dim=-1)
            cum = torch.cumsum(probs_k, dim=-1)
            remove = cum > top_p
            remove[1:] = remove[:-1].clone()
            remove[0] = False
            top_vals = top_vals.masked_fill(remove, float("-inf"))
        probs = F.softmax(top_vals, dim=-1)
        if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
            return int(torch.argmax(scores).item())
        chosen = int(torch.multinomial(probs, num_samples=1).item())
        return int(top_idx[chosen].item())
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scores, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        remove = cum > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        scores[sorted_idx[remove]] = float("-inf")
    probs = F.softmax(scores, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        return int(torch.argmax(scores).item())
    return int(torch.multinomial(probs, num_samples=1).item())


def _module_tensor_refs(module: nn.Module) -> list[tuple[Any, str]]:
    """Return ``(submodule, attr_name)`` refs for VRAM accounting (`resident_weights_mib`)."""
    refs: list[tuple[Any, str]] = []
    for sub in module.modules():
        for name, param in sub._parameters.items():
            if param is not None:
                refs.append((sub, name))
        for name, buf in sub._buffers.items():
            if buf is not None:
                refs.append((sub, name))
    return refs


def _offload_module_to_cpu(module: nn.Module, device: torch.device, *, pin: bool = True) -> None:
    use_pin = bool(pin and device.type == "cuda")
    cpu = torch.device("cpu")
    for sub in module.modules():
        for name, param in list(sub._parameters.items()):
            if param is None or param.device.type == "cpu":
                continue
            t = param.detach().to(cpu, copy=True)
            if use_pin:
                try:
                    t = t.pin_memory()
                except RuntimeError:
                    pass
            param.data = t
        for name, buf in list(sub._buffers.items()):
            if buf is None or buf.device.type == "cpu":
                continue
            t = buf.detach().to(cpu, copy=True)
            if use_pin:
                try:
                    t = t.pin_memory()
                except RuntimeError:
                    pass
            sub._buffers[name] = t


def _restore_module_to_device(module: nn.Module, device: torch.device) -> None:
    non_blocking = device.type == "cuda"
    for sub in module.modules():
        for name, param in list(sub._parameters.items()):
            if param is None or param.device == device:
                continue
            param.data = param.data.to(device, non_blocking=non_blocking)
        for name, buf in list(sub._buffers.items()):
            if buf is None or buf.device == device:
                continue
            sub._buffers[name] = buf.to(device, non_blocking=non_blocking)


class MiniCPMOmniRunner:
    """Native full-duplex MiniCPM-o 5.5 runner for unified `h3-serve`."""

    def __init__(
        self,
        *,
        model_id: str,
        model_dir: Path,
        device: torch.device,
        dtype: torch.dtype,
        tokenizer: _PureTokenizer,
        backbone: _MiniCPMQwen35Backbone,
        vision_tower: MiniCPMVisionTower | None,
        audio_tower: MiniCPMWhisperAudioTower,
        tts_decoder: MiniCPMTTSDecoder | None,
        token2wav: Token2WavCodec | None,
        slot_protocol: bool = True,
        canvas_enabled: bool = True,
        is_nvfp4: bool = True,
        max_sessions: int = 4,
    ) -> None:
        self.model_id = str(model_id)
        self.model_dir = Path(model_dir)
        self.device = device
        self.dtype = dtype
        self.tokenizer = tokenizer
        self.tokens = DuplexTokenTable.from_tokenizer(tokenizer)
        self.backbone = backbone
        self.vision_tower = vision_tower
        self.audio_tower = audio_tower
        self.tts_decoder = tts_decoder
        self.token2wav = token2wav
        self.slot_protocol = bool(slot_protocol and self.tokens.has_slot_protocol)
        self.canvas_enabled = bool(canvas_enabled)
        self.is_nvfp4 = bool(is_nvfp4)
        self.max_sessions = max(1, int(max_sessions))

        self._sessions: dict[str, MiniCPMDuplexSession] = {}
        self._free_slots: collections.deque[int] = collections.deque(range(self.max_sessions))
        self._sess_lock = threading.Lock()
        self._gpu_lock = threading.RLock()
        self._sleeping = False

    # ------------------------------------------------------------------
    # ManagedModelRunner protocol
    # ------------------------------------------------------------------

    @property
    def is_sleeping(self) -> bool:
        return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._sess_lock:
            return len(self._sessions)

    def footprint_mib(self) -> float:
        return (29.5 if self.is_nvfp4 else 76.0) * 1024.0

    def stats(self) -> dict[str, Any]:
        with self._sess_lock:
            n_sess = len(self._sessions)
        return {
            "sleeping": self._sleeping,
            "is_nvfp4": self.is_nvfp4,
            "has_vision": self.vision_tower is not None,
            "has_tts": self.tts_decoder is not None and self.token2wav is not None,
            "slot_protocol": self.slot_protocol,
            "active_sessions": n_sess,
            "max_sessions": self.max_sessions,
            "kv_allocated_pages": self.backbone.kv_pool.num_pages - len(self.backbone.kv_pool.free_pages),
            "kv_total_pages": self.backbone.kv_pool.num_pages,
        }

    def stop(self) -> None:
        with self._sess_lock:
            for sid in list(self._sessions):
                sess = self._sessions.pop(sid)
                sess.closed = True
                if sess.slot >= 0:
                    self.backbone.kv_pool.free_slot(sess.slot)
                    self._free_slots.append(sess.slot)

    def weight_refs(self) -> list[tuple[Any, Any]]:
        refs: list[tuple[Any, Any]] = list(self.backbone.weight_refs())
        if self.vision_tower is not None:
            refs.extend(_module_tensor_refs(self.vision_tower))
        refs.extend(_module_tensor_refs(self.audio_tower))
        if self.tts_decoder is not None:
            refs.extend(_module_tensor_refs(self.tts_decoder))
        if self.token2wav is not None:
            refs.extend(_module_tensor_refs(self.token2wav))
        return refs

    def sleep(self) -> None:
        with self._gpu_lock:
            if self._sleeping:
                return
            if self.active_requests > 0:
                raise RuntimeError("Cannot sleep MiniCPMOmniRunner while duplex sessions are active.")
            if self.token2wav is not None:
                self.token2wav.clear_prompt_cache()
            self.backbone.on_sleep()
            self.backbone.kv_pool.drop_all()
            self.backbone.recurrent_pool.drop_all()
            offload_tensor_refs_to_cpu(self.backbone.weight_refs(), self.device, pin=True, sync_and_empty_cache=False)
            for mod in (self.vision_tower, self.audio_tower, self.tts_decoder, self.token2wav):
                if mod is not None:
                    _offload_module_to_cpu(mod, self.device, pin=True)
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            self._sleeping = True

    def wake_up(self) -> None:
        with self._gpu_lock:
            if not self._sleeping:
                return
            restore_tensor_refs_to_device(self.backbone.weight_refs(), self.device, sync=False)
            for mod in (self.vision_tower, self.audio_tower, self.tts_decoder, self.token2wav):
                if mod is not None:
                    _restore_module_to_device(mod, self.device)
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
            self.backbone.kv_pool.restore_initial(self.device)
            self.backbone.recurrent_pool.restore_initial(self.device)
            self.backbone.rebuild_rope()
            self.backbone.on_wake_up()
            if self.tts_decoder is not None:
                self.tts_decoder.rebuild_rope()
            if self.token2wav is not None:
                self.token2wav.device = self.device
            self._sleeping = False

    # ------------------------------------------------------------------
    # Checkpoint loader (Xylolabs ModelOpt / compressed-tensors / BF16)
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        model_id: str | None = None,
        device: str | torch.device = "cuda",
        dtype: torch.dtype | None = None,
        max_sessions: int = 4,
        max_seq_len: int = 16384,
        load_vision: bool = True,
        load_tts: bool = True,
        load_token2wav: bool = True,
        n_timesteps: int = 10,
        capture_graphs: bool = True,
    ) -> "MiniCPMOmniRunner":
        root = Path(model_dir)
        dev = torch.device(device)
        dt = dtype if dtype is not None else (torch.bfloat16 if dev.type == "cuda" else torch.float32)

        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        preproc_cfg: dict[str, Any] = {}
        pp_path = root / "preprocessor_config.json"
        if pp_path.is_file():
            try:
                preproc_cfg = json.loads(pp_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        tokenizer = _PureTokenizer.from_dir(root)

        def _should_load(name: str) -> bool:
            if name.startswith("mtp."):
                return False
            if not load_vision and (name.startswith("vpm.") or name.startswith("resampler.") or name.startswith("vit_merger.")):
                return False
            if not load_tts and name.startswith("tts."):
                return False
            return True

        with PinnedBulkLoader(dev) as loader:
            raw = loader.load_all_from_dir(root, keep=_should_load)

        is_nvfp4 = any(k.endswith(".weight_scale_2") or k.endswith(".weight_packed") for k in raw)
        backbone = _MiniCPMQwen35Backbone.from_weights(
            raw,
            cfg,
            device=dev,
            dtype=dt,
            max_streams=max_sessions,
            max_seq_len=max_seq_len,
            capture_graphs=capture_graphs,
        )
        vision_tower = (
            MiniCPMVisionTower.from_weights(raw, cfg, device=dev, dtype=dt, preprocessor_cfg=preproc_cfg)
            if (load_vision and bool(cfg.get("init_vision", True)) and any(k.startswith("vpm.") for k in raw))
            else None
        )
        audio_tower = MiniCPMWhisperAudioTower.from_weights(raw, cfg, device=dev, dtype=dt)
        tts_decoder = (
            MiniCPMTTSDecoder.from_weights(raw, cfg, device=dev, dtype=dt)
            if (load_tts and bool(cfg.get("init_tts", True)) and any(k.startswith("tts.") for k in raw))
            else None
        )
        token2wav: Token2WavCodec | None = None
        if load_tts and load_token2wav and tts_decoder is not None:
            token2wav = Token2WavCodec.from_model_dir(
                root,
                device=dev,
                flow_dtype=(torch.bfloat16 if dev.type == "cuda" else torch.float32),
                n_timesteps=n_timesteps,
            )

        raw.clear()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        return cls(
            model_id=model_id or root.name,
            model_dir=root,
            device=dev,
            dtype=dt,
            tokenizer=tokenizer,
            backbone=backbone,
            vision_tower=vision_tower,
            audio_tower=audio_tower,
            tts_decoder=tts_decoder,
            token2wav=token2wav,
            slot_protocol=bool(cfg.get("duplex_slot_protocol", True)),
            canvas_enabled=str(cfg.get("mrope_mode", "canvas")).strip().lower() == "canvas",
            is_nvfp4=is_nvfp4,
            max_sessions=max_sessions,
        )

    # ------------------------------------------------------------------
    # Low-level embedding & backbone feed helpers
    # ------------------------------------------------------------------

    def _embed_ids(self, ids: Sequence[int]) -> torch.Tensor:
        if not ids:
            return torch.empty((0, self.backbone.hidden_size), dtype=self.dtype, device=self.device)
        t = torch.tensor([int(x) for x in ids], dtype=torch.long, device=self.device)
        return self.backbone.embed_w.index_select(0, t)

    def _feed_text_embeds(
        self, sess: MiniCPMDuplexSession, embeds: torch.Tensor, *, return_logits: bool = False
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        length = int(embeds.shape[0])
        if length == 0:
            return None, None
        kv_start = sess.canvas_pos.text_pos
        pos_4d = sess.canvas_pos.text(length)
        # For text/audio tokens, Canvas M-RoPE has identical (T, H, W) = pos_4d[1] (or pos_4d[0] if non-canvas),
        # so passing 1D positions hits the fused Triton apply_partial_rope kernel and batch=1 CUDA decode graph.
        rope_1d = pos_4d[1] if self.canvas_enabled else pos_4d[0]
        max_rp = int(rope_1d[-1].item())
        if length == 1:
            hidden = self.backbone.decode_one(sess.slot, embeds, kv_pos=kv_start, rope_pos=max_rp)
        else:
            hidden = self.backbone.feed_mrope(
                sess.slot, embeds, kv_start_pos=kv_start, rope_pos_3d=rope_1d, max_rope_pos=max_rp
            )
        if not return_logits:
            return None, hidden
        logits = F.linear(hidden[-1:], self.backbone.lm_head_w)[0]
        return logits, hidden[-1:]

    def _feed_image_group(
        self, sess: MiniCPMDuplexSession, embeds: torch.Tensor, spec: CanvasImageSpec, *, return_logits: bool = False
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        kv_start = sess.canvas_pos.text_pos
        pos_4d = sess.canvas_pos.image(spec) if self.canvas_enabled else sess.canvas_pos.text(int(embeds.shape[0]))
        rope_3d = pos_4d[1:] if self.canvas_enabled else pos_4d[0].unsqueeze(0).expand(3, -1)
        hidden = self.backbone.feed_mrope(sess.slot, embeds, kv_start_pos=kv_start, rope_pos_3d=rope_3d)
        if not return_logits:
            return None, hidden
        logits = F.linear(hidden[-1:], self.backbone.lm_head_w)[0]
        return logits, hidden[-1:]

    # ------------------------------------------------------------------
    # Session management & Duplex unit stepping
    # ------------------------------------------------------------------

    def open_session(self, **kwargs: Any) -> MiniCPMDuplexSession:
        with self._sess_lock:
            if self._sleeping:
                raise EngineOverloadedError("MiniCPMOmniRunner is sleeping; wake_up() first.")
            if not self._free_slots:
                raise EngineOverloadedError(
                    f"MiniCPMOmniRunner at max_sessions={self.max_sessions}; close an existing session first."
                )
            slot = self._free_slots.popleft()
            sid = f"mcpm-{uuid.uuid4().hex[:12]}"
            sess = MiniCPMDuplexSession(session_id=sid, slot=slot)
            for k, v in kwargs.items():
                if hasattr(sess, k) and v is not None:
                    setattr(sess, k, v)
            self._sessions[sid] = sess
        self.backbone.kv_pool.free_slot(slot)
        self.backbone.recurrent_pool.reset_slot(slot)
        return sess

    def close_session(self, session_id: str) -> None:
        with self._sess_lock:
            sess = self._sessions.pop(session_id, None)
            if sess is None:
                return
            sess.closed = True
            slot = sess.slot
            sess.slot = -1
        if slot >= 0:
            with self._gpu_lock:
                self.backbone.kv_pool.free_slot(slot)
                self.backbone.recurrent_pool.reset_slot(slot)
            with self._sess_lock:
                self._free_slots.append(slot)

    @torch.inference_mode()
    def prepare_session(
        self,
        session_id: str,
        *,
        system_prompt: str | None = None,
        ref_audio: np.ndarray | bytes | str | Path | None = None,
        ref_audio_sr: int | None = None,
        prompt_wav: bytes | str | Path | np.ndarray | None = None,
        prompt_wav_sr: int | None = None,
        speak_threshold: float | None = None,
        force_listen_count: int | None = None,
        generate_audio: bool | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        tts_temperature: float | None = None,
        max_new_speak_tokens: int | None = None,
        max_slice_nums: int | None = None,
    ) -> dict[str, Any]:
        with self._sess_lock:
            sess = self._sessions.get(session_id)
        if sess is None or sess.closed:
            raise KeyError(f"Unknown or closed MiniCPM session: {session_id}")

        if system_prompt is not None:
            sess.system_prompt = str(system_prompt)
        if speak_threshold is not None:
            sess.speak_threshold = float(min(max(speak_threshold, 1e-4), 1.0 - 1e-4))
        if force_listen_count is not None:
            sess.force_listen_count = max(0, int(force_listen_count))
        if generate_audio is not None:
            sess.generate_audio = bool(generate_audio)
        if temperature is not None:
            sess.temperature = float(temperature)
        if top_k is not None:
            sess.top_k = int(top_k)
        if top_p is not None:
            sess.top_p = float(top_p)
        if tts_temperature is not None:
            sess.tts_temperature = float(tts_temperature)
        if max_new_speak_tokens is not None:
            sess.max_new_speak_tokens = max(2, int(max_new_speak_tokens))
        if max_slice_nums is not None:
            sess.max_slice_nums = max(1, min(9, int(max_slice_nums)))

        # Decode reference audio for both LLM system conditioning (16 kHz) and Token2wav voice cloning
        ref_wav_16k: np.ndarray | None = None
        if ref_audio is not None:
            audio_ct, sr = load_wav_audio(ref_audio, sample_rate=ref_audio_sr)
            ref_wav_16k = resample_audio_np(audio_ct[0], sr, MINICPM_AUDIO_IN_SR)

        t2w_source = prompt_wav if prompt_wav is not None else ref_audio
        t2w_sr = prompt_wav_sr if prompt_wav is not None else ref_audio_sr

        with self._gpu_lock:
            self.backbone.kv_pool.free_slot(sess.slot)
            self.backbone.recurrent_pool.reset_slot(sess.slot)
            sess.canvas_pos.reset()
            sess.mel_proc.reset()
            sess.audio_buffer = np.zeros(0, dtype=np.float32)
            sess.audio_kv_cache = None
            sess.tts_kv_cache = None
            sess.tts_text_start_pos = 0
            sess.pending_first_flush = False
            sess.unit_index = 0
            sess.current_turn_ended = True
            sess.generated_tokens.clear()

            if sess.generate_audio and self.token2wav is not None:
                prompt = self.token2wav.prepare_prompt(t2w_source, sample_rate=t2w_sr)
                sess.t2w_state = self.token2wav.open_stream(prompt, policy=Token2WavFlushPolicy())

            prefix = "<|im_start|>system\n" + (sess.system_prompt or "Streaming Omni Conversation.")
            suffix = "<|im_end|>"
            if ref_wav_16k is not None and ref_wav_16k.size > 0:
                prefix += "\n<|audio_start|>"
                suffix = "<|audio_end|>" + suffix

            sys_parts: list[torch.Tensor] = []
            pre_ids = self.tokenizer.encode(prefix)
            if pre_ids:
                sys_parts.append(self._embed_ids(pre_ids))
            if ref_wav_16k is not None and ref_wav_16k.size > 0:
                ref_mel = sess.mel_proc.extract_offline(ref_wav_16k)
                ref_embeds = self.audio_tower.encode_offline_mel(ref_mel, chunk_length_s=1.0)
                sys_parts.append(ref_embeds)
            suf_ids = self.tokenizer.encode(suffix)
            if suf_ids:
                sys_parts.append(self._embed_ids(suf_ids))
            if sys_parts:
                self._feed_text_embeds(sess, torch.cat(sys_parts, dim=0) if len(sys_parts) > 1 else sys_parts[0])
            sess.prepared = True

        return {
            "session_id": sess.session_id,
            "slot": sess.slot,
            "slot_protocol": self.slot_protocol,
            "has_vision": self.vision_tower is not None,
            "has_tts": sess.t2w_state is not None,
            "kv_tokens": sess.canvas_pos.text_pos,
        }

    def _prefill_frames_in_unit(
        self, sess: MiniCPMDuplexSession, frames: Sequence[Any], *, need_logits: bool
    ) -> torch.Tensor | None:
        if not frames or self.vision_tower is None:
            return None
        toks = self.tokens
        pending_logits: torch.Tensor | None = None
        if self.slot_protocol and toks.user_video_slot_start is not None:
            self._feed_text_embeds(sess, self._embed_ids([toks.user_video_slot_start]))

        for fi, frame in enumerate(frames):
            embeds_list, tgt_sizes, (grid_rows, grid_cols) = self.vision_tower.encode_frame(
                frame, max_slice_nums=sess.max_slice_nums
            )
            slice_count = len(embeds_list) - 1
            emit_row_sep = self.canvas_enabled and toks.newline is not None and slice_count > 0
            thumb_grid = compute_llm_grid(int(embeds_list[0].shape[0]), int(tgt_sizes[0, 0]), int(tgt_sizes[0, 1]))
            if slice_count > 0:
                slice_grid = compute_llm_grid(int(embeds_list[1].shape[0]), int(tgt_sizes[1, 0]), int(tgt_sizes[1, 1]))
                spec = CanvasImageSpec(
                    thumb_tokens=int(embeds_list[0].shape[0]),
                    thumb_grid=thumb_grid,
                    rows=grid_rows,
                    cols=grid_cols,
                    slice_tokens=int(embeds_list[1].shape[0]),
                    slice_grid=slice_grid,
                    row_sep_len=1 if emit_row_sep else 0,
                )
            else:
                spec = CanvasImageSpec(thumb_tokens=int(embeds_list[0].shape[0]), thumb_grid=thumb_grid)

            parts: list[torch.Tensor] = []
            if toks.image_start is not None:
                parts.append(self._embed_ids([toks.image_start]))
            parts.append(embeds_list[0].to(device=self.device, dtype=self.dtype))
            if toks.image_end is not None:
                parts.append(self._embed_ids([toks.image_end]))
            for s_idx, s_emb in enumerate(embeds_list[1:]):
                if toks.slice_start is not None:
                    parts.append(self._embed_ids([toks.slice_start]))
                parts.append(s_emb.to(device=self.device, dtype=self.dtype))
                if toks.slice_end is not None:
                    parts.append(self._embed_ids([toks.slice_end]))
                if emit_row_sep and grid_cols > 0 and (s_idx + 1) % grid_cols == 0 and (s_idx + 1) < slice_count:
                    assert toks.newline is not None
                    parts.append(self._embed_ids([toks.newline]))

            group_emb = torch.cat(parts, dim=0)
            is_last = fi == len(frames) - 1
            want = need_logits and is_last and not self.slot_protocol
            lg, _ = self._feed_image_group(sess, group_emb, spec, return_logits=want)
            if want:
                pending_logits = lg

        if self.slot_protocol and toks.user_video_slot_end is not None:
            self._feed_text_embeds(sess, self._embed_ids([toks.user_video_slot_end]))
        return pending_logits

    @torch.inference_mode()
    def step_unit(
        self,
        session_id: str,
        *,
        audio_16k: np.ndarray | None = None,
        frames: Sequence[Any] | None = None,
        text_list: Sequence[str] | None = None,
        force_listen: bool | None = None,
        speak_threshold: float | None = None,
        greedy: bool = False,
    ) -> dict[str, Any]:
        """Run one complete 1-second full-duplex `<unit>...</unit>` (prefill + LLM + TTS + Token2wav)."""
        t_start = time.perf_counter()
        with self._sess_lock:
            sess = self._sessions.get(session_id)
        if sess is None or sess.closed:
            raise KeyError(f"Unknown or closed MiniCPM session: {session_id}")
        if not sess.prepared:
            self.prepare_session(session_id)

        toks = self.tokens
        use_frames = list(frames) if frames else []
        use_texts = [str(x) for x in (text_list or []) if str(x)]
        has_audio = audio_16k is not None and len(audio_16k) > 0
        has_frames = len(use_frames) > 0
        has_text = len(use_texts) > 0
        if not (has_audio or has_frames or has_text):
            return {
                "unit_index": sess.unit_index,
                "is_listen": True,
                "end_of_turn": False,
                "text": "",
                "audio_waveform": np.zeros(MINICPM_AUDIO_OUT_SR, dtype=np.float32),
                "sample_rate": MINICPM_AUDIO_OUT_SR,
                "p_speak": None,
                "ls_decision": "empty_unit",
                "n_tokens": 0,
                "n_tts_tokens": 0,
                "elapsed_ms": 0.0,
            }

        with self._gpu_lock:
            pending_logits: torch.Tensor | None = None
            pre_parts: list[torch.Tensor] = []

            # 1. <unit> (+ optional Vision frames which need 3D Canvas M-RoPE)
            if has_frames:
                if toks.unit_start is not None:
                    self._feed_text_embeds(sess, self._embed_ids([toks.unit_start]))
                lg = self._prefill_frames_in_unit(sess, use_frames, need_logits=(not has_audio and not has_text))
                if lg is not None:
                    pending_logits = lg
            elif toks.unit_start is not None:
                pre_parts.append(self._embed_ids([toks.unit_start]))

            # 3. Optional 16 kHz Audio chunk (1030 ms first chunk, 1000 ms subsequent chunks)
            has_audio_embeds = False
            if has_audio:
                assert audio_16k is not None
                wav = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
                sess.audio_buffer = np.concatenate([sess.audio_buffer, wav])
                need = sess.mel_proc.needed_samples()
                if sess.unit_index == 0 and len(sess.audio_buffer) < need:
                    pad = np.zeros(need - len(sess.audio_buffer), dtype=np.float32)
                    sess.audio_buffer = np.concatenate([pad, sess.audio_buffer])
                elif len(sess.audio_buffer) < need:
                    pad = np.zeros(need - len(sess.audio_buffer), dtype=np.float32)
                    sess.audio_buffer = np.concatenate([sess.audio_buffer, pad])
                chunk = sess.audio_buffer[:need]
                sess.audio_buffer = sess.audio_buffer[need:]

                mel, core_frames = sess.mel_proc.process_chunk(chunk, is_last_chunk=False)
                if mel.shape[-1] > 0:
                    prefix_extra = 0 if sess.unit_index == 0 else sess.mel_proc.cnn_redundancy_frames
                    suffix_extra = sess.mel_proc.cnn_redundancy_frames
                    audio_embeds, sess.audio_kv_cache = self.audio_tower.encode_streaming_mel(
                        mel,
                        kv_cache=sess.audio_kv_cache,
                        prefix_extra_frames=prefix_extra,
                        suffix_extra_frames=suffix_extra,
                        expected_core_mel_frames=core_frames,
                    )
                    has_audio_embeds = True
                    if self.slot_protocol and toks.user_audio_slot_start is not None:
                        pre_parts.append(self._embed_ids([toks.user_audio_slot_start]))
                    pre_parts.append(audio_embeds)
                    if not self.slot_protocol:
                        # Non-slot protocol: logits come directly from the end of audio_embeds
                        lg, _ = self._feed_text_embeds(
                            sess, torch.cat(pre_parts, dim=0) if len(pre_parts) > 1 else pre_parts[0], return_logits=True
                        )
                        pre_parts.clear()
                        if lg is not None:
                            pending_logits = lg
                    elif toks.user_audio_slot_end is not None:
                        pre_parts.append(self._embed_ids([toks.user_audio_slot_end]))

            # 4. Optional injected text (timed director beat / user chat)
            if has_text:
                txt_ids = self.tokenizer.encode("".join(use_texts))
                if txt_ids:
                    pre_parts.append(self._embed_ids(txt_ids))
                    if not self.slot_protocol:
                        want_lg = not has_audio_embeds
                        lg, _ = self._feed_text_embeds(
                            sess,
                            torch.cat(pre_parts, dim=0) if len(pre_parts) > 1 else pre_parts[0],
                            return_logits=want_lg,
                        )
                        pre_parts.clear()
                        if lg is not None:
                            pending_logits = lg

            # 5. <ai_spoken_slot> produces listen/speak decision logits under slot_protocol.
            #    Fuse all contiguous unit-start tokens into ONE prefill pass instead of 5 separate passes.
            if self.slot_protocol and toks.ai_spoken_slot_start is not None:
                pre_parts.append(self._embed_ids([toks.ai_spoken_slot_start]))
                pending_logits, _ = self._feed_text_embeds(
                    sess, torch.cat(pre_parts, dim=0) if len(pre_parts) > 1 else pre_parts[0], return_logits=True
                )
                pre_parts.clear()
            elif pre_parts:
                self._feed_text_embeds(sess, torch.cat(pre_parts, dim=0) if len(pre_parts) > 1 else pre_parts[0])
                pre_parts.clear()

            sess.unit_index += 1
            if pending_logits is None:
                close_ids = [
                    tid
                    for tid in (
                        toks.ai_spoken_slot_end if self.slot_protocol else None,
                        toks.unit_end,
                    )
                    if tid is not None
                ]
                if close_ids:
                    self._feed_text_embeds(sess, self._embed_ids(close_ids))
                return {
                    "unit_index": sess.unit_index,
                    "is_listen": True,
                    "end_of_turn": False,
                    "text": "",
                    "audio_waveform": np.zeros(MINICPM_AUDIO_OUT_SR, dtype=np.float32),
                    "sample_rate": MINICPM_AUDIO_OUT_SR,
                    "p_speak": None,
                    "ls_decision": "no_logits",
                    "n_tokens": 0,
                    "n_tts_tokens": 0,
                    "elapsed_ms": (time.perf_counter() - t_start) * 1000.0,
                }

            # 6. Binary listen/speak decision + chunk text generation
            eff_force_listen = (
                bool(force_listen) if force_listen is not None else ((sess.unit_index - 1) < sess.force_listen_count)
            )
            eff_threshold = sess.speak_threshold if speak_threshold is None else float(speak_threshold)
            p_speak: float | None = None
            if toks.listen is not None and toks.speak is not None:
                pair = torch.stack((pending_logits[toks.listen], pending_logits[toks.speak])).float()
                p_speak = float(torch.softmax(pair, dim=-1)[1].item())

            terminators = {x for x in (toks.listen, toks.chunk_eos, toks.chunk_tts_eos) if x is not None}
            base_forbidden = list(toks.slot_boundary_ids)
            if toks.tts_pad is not None:
                base_forbidden.append(toks.tts_pad)
            in_chunk_forbidden = base_forbidden + [x for x in (toks.listen, toks.speak) if x is not None]

            logits = pending_logits
            is_listen = False
            end_of_turn = False
            ls_decision = "binary_listen"
            token_hidden_pairs: list[tuple[int, torch.Tensor]] = []
            unit_token_ids: list[int] = []
            closing_ids: list[int] = []

            for step_i in range(sess.max_new_speak_tokens):
                if step_i == sess.max_new_speak_tokens - 1:
                    if toks.chunk_eos is not None:
                        closing_ids.append(toks.chunk_eos)
                    break

                if step_i == 0:
                    if eff_force_listen and toks.listen is not None:
                        next_id = toks.listen
                        ls_decision = "forced_listen"
                    elif toks.listen is not None and toks.speak is not None and p_speak is not None:
                        if not sess.current_turn_ended:
                            next_id = toks.speak
                            ls_decision = "binary_locked_speak"
                        elif p_speak > eff_threshold:
                            next_id = toks.speak
                            ls_decision = "binary_speak"
                        else:
                            next_id = toks.listen
                            ls_decision = "binary_listen"
                    else:
                        next_id = _sample_llm_token(
                            logits,
                            generated_tokens=sess.generated_tokens,
                            forbidden_ids=base_forbidden,
                            chunk_eos_id=toks.chunk_eos,
                            allow_chunk_eos_presample=False,
                            temperature=sess.temperature,
                            top_k=sess.top_k,
                            top_p=sess.top_p,
                            repetition_penalty=sess.repetition_penalty,
                            repetition_window=sess.repetition_window,
                            greedy=greedy,
                        )
                        ls_decision = "sampled_listen" if next_id == toks.listen else "sampled_speak"
                else:
                    next_id = _sample_llm_token(
                        logits,
                        generated_tokens=sess.generated_tokens,
                        forbidden_ids=in_chunk_forbidden,
                        chunk_eos_id=toks.chunk_eos,
                        allow_chunk_eos_presample=True,
                        temperature=sess.temperature,
                        top_k=sess.top_k,
                        top_p=sess.top_p,
                        repetition_penalty=sess.repetition_penalty,
                        repetition_window=sess.repetition_window,
                        greedy=greedy,
                    )

                if next_id not in toks.control_token_ids:
                    sess.generated_tokens.append(next_id)

                if next_id == toks.listen:
                    is_listen = True
                if next_id in terminators:
                    closing_ids.append(next_id)
                    break

                sess.current_turn_ended = False
                logits_next, hid_next = self._feed_text_embeds(sess, self._embed_ids([next_id]), return_logits=True)
                assert logits_next is not None and hid_next is not None
                logits = logits_next
                if toks.turn_eos is not None and next_id == toks.turn_eos:
                    end_of_turn = True
                    sess.current_turn_ended = True
                if step_i > 0:
                    token_hidden_pairs.append((next_id, hid_next[0]))
                    unit_token_ids.append(next_id)

            # Close [terminator?]</ai_spoken_slot></unit> in ONE single prefill pass instead of 3
            if self.slot_protocol and toks.ai_spoken_slot_end is not None:
                closing_ids.append(toks.ai_spoken_slot_end)
            if toks.unit_end is not None:
                closing_ids.append(toks.unit_end)
            if closing_ids:
                self._feed_text_embeds(sess, self._embed_ids(closing_ids))

            if is_listen:
                return {
                    "unit_index": sess.unit_index,
                    "is_listen": True,
                    "end_of_turn": end_of_turn,
                    "text": "",
                    "audio_waveform": np.zeros(MINICPM_AUDIO_OUT_SR, dtype=np.float32),
                    "sample_rate": MINICPM_AUDIO_OUT_SR,
                    "p_speak": p_speak,
                    "ls_decision": ls_decision,
                    "n_tokens": 0,
                    "n_tts_tokens": 0,
                    "elapsed_ms": (time.perf_counter() - t_start) * 1000.0,
                }

            spoken_text = self.tokenizer.decode(unit_token_ids, skip_special_tokens=True) if unit_token_ids else ""
            audio_wav: np.ndarray | None = None
            n_tts_tokens = 0
            if sess.generate_audio and self.tts_decoder is not None and self.token2wav is not None:
                if sess.t2w_state is None:
                    prompt = self.token2wav.prepare_prompt(None)
                    sess.t2w_state = self.token2wav.open_stream(prompt, policy=Token2WavFlushPolicy())
                if sess.tts_text_start_pos == 0:
                    sess.pending_first_flush = True
                cond = self.tts_decoder.build_condition(token_hidden_pairs, end_of_turn=end_of_turn)
                tts_codes, sess.tts_kv_cache, sess.tts_text_start_pos = self.tts_decoder.generate_chunk(
                    cond,
                    kv_cache=sess.tts_kv_cache,
                    text_start_pos=sess.tts_text_start_pos,
                    end_of_turn=end_of_turn,
                    max_new_token=MINICPM_DEFAULT_TTS_MAX_TOKENS,
                    temperature=sess.tts_temperature,
                    repetition_penalty=sess.tts_repetition_penalty,
                )
                n_tts_tokens = len(tts_codes)
                force_flush = sess.pending_first_flush and (not end_of_turn)
                audio_wav = self.token2wav.push_tokens(
                    sess.t2w_state,
                    tts_codes,
                    is_last_chunk=end_of_turn,
                    force_flush=force_flush,
                )
                if audio_wav is not None or end_of_turn:
                    sess.pending_first_flush = False
                if end_of_turn:
                    sess.t2w_state.reset_turn()

            return {
                "unit_index": sess.unit_index,
                "is_listen": False,
                "end_of_turn": end_of_turn,
                "text": spoken_text,
                "audio_waveform": audio_wav if audio_wav is not None else np.zeros(0, dtype=np.float32),
                "sample_rate": MINICPM_AUDIO_OUT_SR,
                "p_speak": p_speak,
                "ls_decision": ls_decision,
                "n_tokens": len(unit_token_ids),
                "n_tts_tokens": n_tts_tokens,
                "elapsed_ms": (time.perf_counter() - t_start) * 1000.0,
            }

    # ------------------------------------------------------------------
    # Realtime WebSocket Handler (`WS /v1/realtime` & `WS /ws/minicpmo`)
    # ------------------------------------------------------------------

    async def handle_realtime_websocket(self, websocket: Any) -> None:
        """Full-duplex WebSocket endpoint for Podcast Studio & Virtual Hosts."""
        await websocket.accept()
        sess: MiniCPMDuplexSession | None = None
        try:
            sess = self.open_session()
            await websocket.send_json(
                {
                    "type": "session.created",
                    "session": {
                        "id": sess.session_id,
                        "model": self.model_id,
                        "has_vision": self.vision_tower is not None,
                        "has_tts": self.tts_decoder is not None and self.token2wav is not None,
                        "sample_rate_in": MINICPM_AUDIO_IN_SR,
                        "sample_rate_out": MINICPM_AUDIO_OUT_SR,
                    },
                }
            )
            loop = asyncio.get_running_loop()
            pending_pcm16k = np.zeros(0, dtype=np.float32)

            while True:
                raw_msg = await websocket.receive_text()
                try:
                    evt = json.loads(raw_msg)
                except Exception:
                    await websocket.send_json({"type": "error", "error": {"message": "Invalid JSON message"}})
                    continue
                etype = str(evt.get("type") or "").strip()

                if etype in ("session.update", "session.start"):
                    cfg = dict(evt.get("session") or evt)
                    ref_b64 = cfg.get("ref_audio_b64") or cfg.get("prompt_wav_b64")
                    ref_bytes = base64.b64decode(ref_b64) if ref_b64 else None
                    ref_path = cfg.get("ref_audio_path") or cfg.get("prompt_wav_path")
                    ref_src = ref_bytes if ref_bytes is not None else ref_path
                    info = await loop.run_in_executor(
                        None,
                        lambda: self.prepare_session(
                            sess.session_id,
                            system_prompt=cfg.get("instructions") or cfg.get("system_prompt"),
                            ref_audio=ref_src,
                            prompt_wav=ref_src,
                            speak_threshold=cfg.get("speak_threshold"),
                            force_listen_count=cfg.get("force_listen_count"),
                            generate_audio=cfg.get("generate_audio"),
                            temperature=cfg.get("temperature"),
                            top_k=cfg.get("top_k"),
                            top_p=cfg.get("top_p"),
                            tts_temperature=cfg.get("tts_temperature"),
                            max_new_speak_tokens=cfg.get("max_new_speak_tokens"),
                            max_slice_nums=cfg.get("max_slice_nums"),
                        ),
                    )
                    pending_pcm16k = np.zeros(0, dtype=np.float32)
                    await websocket.send_json({"type": "session.updated", "session": info})

                elif etype == "input_video_frame":
                    frame_data = evt.get("frame") or evt.get("image") or evt.get("data")
                    if frame_data:
                        sess.staged_frames.append(frame_data)
                        if len(sess.staged_frames) > 4:
                            sess.staged_frames = sess.staged_frames[-4:]

                elif etype in ("input.text", "conversation.item.create"):
                    txt = str(evt.get("text") or "").strip()
                    if not txt and isinstance(evt.get("item"), dict):
                        for part in evt["item"].get("content") or []:
                            if isinstance(part, dict) and part.get("text"):
                                txt = (txt + " " + str(part["text"])).strip()
                    if txt:
                        sess.staged_texts.append(txt)

                elif etype == "input_audio_buffer.append":
                    audio_b64 = evt.get("audio") or ""
                    if audio_b64:
                        pcm_bytes = base64.b64decode(audio_b64)
                        pcm = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
                        sr_in = int(evt.get("sample_rate") or MINICPM_AUDIO_IN_SR)
                        if sr_in != MINICPM_AUDIO_IN_SR:
                            pcm = resample_audio_np(pcm, sr_in, MINICPM_AUDIO_IN_SR)
                        pending_pcm16k = np.concatenate([pending_pcm16k, pcm])
                    if bool(evt.get("auto_step", True)):
                        need = sess.mel_proc.needed_samples()
                        while len(pending_pcm16k) >= need:
                            chunk = pending_pcm16k[:need]
                            pending_pcm16k = pending_pcm16k[need:]
                            frames_arg = list(sess.staged_frames)
                            texts_arg = list(sess.staged_texts)
                            sess.staged_frames.clear()
                            sess.staged_texts.clear()
                            res = await loop.run_in_executor(
                                None,
                                lambda c=chunk, f=frames_arg, t=texts_arg: self.step_unit(
                                    sess.session_id, audio_16k=c, frames=f, text_list=t
                                ),
                            )
                            await self._send_unit_events(websocket, res)
                            need = sess.mel_proc.needed_samples()

                elif etype in ("unit.step", "session.step"):
                    chunk: np.ndarray | None = None
                    audio_b64 = evt.get("audio") or evt.get("audio_b64")
                    if audio_b64:
                        pcm = np.frombuffer(base64.b64decode(audio_b64), dtype="<i2").astype(np.float32) / 32768.0
                        sr_in = int(evt.get("sample_rate") or MINICPM_AUDIO_IN_SR)
                        if sr_in != MINICPM_AUDIO_IN_SR:
                            pcm = resample_audio_np(pcm, sr_in, MINICPM_AUDIO_IN_SR)
                        chunk = np.concatenate([pending_pcm16k, pcm]) if len(pending_pcm16k) else pcm
                        pending_pcm16k = np.zeros(0, dtype=np.float32)
                    elif len(pending_pcm16k):
                        chunk = pending_pcm16k
                        pending_pcm16k = np.zeros(0, dtype=np.float32)

                    frames_arg = list(sess.staged_frames)
                    sess.staged_frames.clear()
                    if evt.get("frames"):
                        frames_arg.extend(evt["frames"])
                    elif evt.get("image") or evt.get("frame"):
                        frames_arg.append(evt.get("image") or evt.get("frame"))

                    texts_arg = list(sess.staged_texts)
                    sess.staged_texts.clear()
                    if evt.get("text"):
                        texts_arg.append(str(evt["text"]))
                    elif evt.get("text_list"):
                        texts_arg.extend(str(x) for x in evt["text_list"])

                    fl = evt.get("force_listen")
                    st = evt.get("speak_threshold")
                    greedy = bool(evt.get("greedy", False))
                    res = await loop.run_in_executor(
                        None,
                        lambda: self.step_unit(
                            sess.session_id,
                            audio_16k=chunk,
                            frames=frames_arg,
                            text_list=texts_arg,
                            force_listen=fl,
                            speak_threshold=st,
                            greedy=greedy,
                        ),
                    )
                    await self._send_unit_events(websocket, res)

                elif etype in ("session.close", "close"):
                    break
        except Exception as exc:
            if type(exc).__name__ not in ("WebSocketDisconnect", "ConnectionClosedOK", "ConnectionClosedError"):
                logger.warning("MiniCPM-o WebSocket error: %s", exc, exc_info=True)
                try:
                    await websocket.send_json({"type": "error", "error": {"message": str(exc)}})
                except Exception:
                    pass
        finally:
            if sess is not None:
                self.close_session(sess.session_id)

    @staticmethod
    async def _send_unit_events(websocket: Any, res: dict[str, Any]) -> None:
        wav = res.get("audio_waveform")
        audio_b64 = ""
        if isinstance(wav, np.ndarray) and wav.size > 0:
            pcm16 = (np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2")
            audio_b64 = base64.b64encode(pcm16.tobytes()).decode("ascii")
            await websocket.send_json(
                {
                    "type": "response.output_audio.delta",
                    "delta": audio_b64,
                    "sample_rate": int(res.get("sample_rate") or MINICPM_AUDIO_OUT_SR),
                    "unit_index": int(res.get("unit_index") or 0),
                }
            )
        text = str(res.get("text") or "")
        if text:
            await websocket.send_json(
                {
                    "type": "response.output_audio_transcript.delta",
                    "delta": text,
                    "unit_index": int(res.get("unit_index") or 0),
                }
            )
        await websocket.send_json(
            {
                "type": "unit.done",
                "unit_index": int(res.get("unit_index") or 0),
                "is_listen": bool(res.get("is_listen", True)),
                "end_of_turn": bool(res.get("end_of_turn", False)),
                "text": text,
                "audio_b64": audio_b64,
                "sample_rate": int(res.get("sample_rate") or MINICPM_AUDIO_OUT_SR),
                "p_speak": res.get("p_speak"),
                "ls_decision": res.get("ls_decision"),
                "n_tokens": int(res.get("n_tokens") or 0),
                "n_tts_tokens": int(res.get("n_tts_tokens") or 0),
                "elapsed_ms": float(res.get("elapsed_ms") or 0.0),
            }
        )


__all__ = [
    "DuplexTokenTable",
    "MINICPM_AUDIO_IN_SR",
    "MINICPM_AUDIO_OUT_SR",
    "MINICPM_DEFAULT_MAX_SPEAK_TOKENS",
    "MINICPM_DEFAULT_SPEAK_THRESHOLD",
    "MINICPM_DEFAULT_TTS_MAX_TOKENS",
    "MiniCPMDuplexSession",
    "MiniCPMOmniRunner",
    "MiniCPMTTSDecoder",
    "MiniCPMWhisperAudioTower",
    "StreamingMelProcessor",
]
