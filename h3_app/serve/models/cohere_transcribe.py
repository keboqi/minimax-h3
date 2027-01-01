"""Zero-`transformers` Cohere Transcribe 2.0 (`CohereLabs/cohere-transcribe-2.0`) runner (`h3_app.serve.models.cohere_transcribe`).

Implements `CohereAsrV2ForConditionalGeneration` natively on PyTorch + Rust `tokenizers`:
- Exact `CohereAsrFeatureExtractor` (energy chunking, length-seeded dither, preemphasis 0.97,
  512-FFT / 400-win / 160-hop 128-bin Slaney log-mel, masked per-feature standardization).
- Exact Macaron Conformer encoder (`CohereAsrV2Encoder`: depthwise-separable 8× Conv2D subsampler,
  SwiGLU FFN × 0.5, bidirectional attention with QK-RMSNorm before RoPE, GLU depthwise conv module,
  final RMSNorm) + `multi_modal_projector`.
- Exact Transformer decoder (`CohereAsrV2Decoder`: GQA causal self-attention with QK-RMSNorm + RoPE
  + KV cache, cached cross-attention with QK-RMSNorm, SwiGLU MLP, tied `proj_out`).
- Exact FP32 `CohereAsrV2AlignmentHead` (CTC `word_timestamp_head` + dilated-conv `word_boundary_head`
  with masked GroupNorm + DP `_place_word_boundaries` 10 ms word timing).
- `PinnedBulkLoader` DMA safetensors loading and `<0.3s` pinned-RAM `/sleep` & `/wake_up`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import threading
import unicodedata
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from h3_app.dubbing.cohere_transcribe import (
    DEFAULT_TRANSCRIPT_MODE,
    SAMPLE_RATE,
    join_chunk_texts,
    normalize_word_chunks,
    parse_language as resolve_language,
    validate_transcript_mode as normalize_transcript_mode,
)
from h3_app.serve.audio_io import build_slaney_mel_filters, decode_audio_to_mono_16k
from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.models._common import (
    offload_module_to_pinned_cpu as _offload_module_to_pinned_cpu,
    restore_module_to_device as _restore_module_to_device,
)

DEFAULT_COHERE_TRANSCRIBE_MODEL_ID = "CohereLabs/cohere-transcribe-2.0"
_EPSILON = 1e-5
_LOG_ZERO_GUARD = 2.0**-24
_NO_SPACE_LANGS = frozenset({"ja", "zh"})


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CohereAsrV2Config:
    # Encoder
    enc_hidden_size: int = 1280
    enc_num_layers: int = 48
    enc_num_heads: int = 8
    enc_head_dim: int = 160
    enc_intermediate_size: int = 3840
    enc_attention_bias: bool = False
    enc_convolution_bias: bool = True
    enc_conv_kernel_size: int = 9
    enc_subsampling_factor: int = 8
    enc_subsampling_conv_channels: int = 256
    enc_subsampling_conv_kernel_size: int = 3
    enc_subsampling_conv_stride: int = 2
    enc_num_mel_bins: int = 128
    enc_mlp_bias: bool = True
    enc_rms_norm_eps: float = 2.44140625e-10
    enc_rope_theta: float = 10000.0
    enc_max_pos: int = 5000

    # Decoder
    vocab_size: int = 16384
    dec_hidden_size: int = 1024
    dec_intermediate_size: int = 3072
    dec_num_layers: int = 8
    dec_num_heads: int = 8
    dec_num_kv_heads: int = 4
    dec_head_dim: int = 128
    dec_attention_bias: bool = False
    dec_mlp_bias: bool = False
    dec_rms_norm_eps: float = 2.44140625e-10
    dec_rope_theta: float = 10000.0
    dec_max_pos: int = 4096
    pad_token_id: int = 2
    bos_token_id: int = 4
    eos_token_id: int = 3
    decoder_start_token_id: int = 13764
    tie_word_embeddings: bool = True

    # Alignment head
    has_alignment_head: bool = True
    word_timestamp_layer: int = 8
    align_vocab_size: int = 14965
    word_boundary_layer: int = 24
    align_hidden_size: int = 256
    align_kernel_size: int = 5
    align_dilations: tuple[int, ...] = (1, 2, 4, 8)

    # Feature extractor
    sampling_rate: int = SAMPLE_RATE
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    preemphasis: float = 0.97
    dither: float = 1e-5
    max_audio_clip_s: float = 35.0
    overlap_chunk_second: float = 5.0
    min_energy_window_samples: int = 1600

    @classmethod
    def from_dir(cls, model_dir: Path) -> "CohereAsrV2Config":
        folder = Path(model_dir)
        raw = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        proc_path = folder / "processor_config.json"
        pre_path = folder / "preprocessor_config.json"
        fe: dict[str, Any] = {}
        if pre_path.is_file():
            fe = json.loads(pre_path.read_text(encoding="utf-8"))
        elif proc_path.is_file():
            pdata = json.loads(proc_path.read_text(encoding="utf-8"))
            fe = pdata.get("feature_extractor") or pdata
        return cls.from_dicts(raw, feature_cfg=fe)

    @classmethod
    def from_dicts(cls, raw: dict[str, Any], *, feature_cfg: dict[str, Any] | None = None) -> "CohereAsrV2Config":
        fe = feature_cfg or {}
        ec = raw.get("encoder_config") or {}
        dc = raw.get("decoder_config") or {}
        ac = raw.get("alignment_head_config")

        enc_h = int(ec.get("hidden_size", 1280))
        enc_nh = int(ec.get("num_attention_heads", 8))
        enc_hd = int(ec.get("head_dim") or (enc_h // enc_nh))
        enc_rp = ec.get("rope_parameters") or {}
        enc_theta = float(enc_rp.get("rope_theta", ec.get("rope_theta", 10000.0)))

        dec_h = int(dc.get("hidden_size", 1024))
        dec_nh = int(dc.get("num_attention_heads", 8))
        dec_hd = int(dc.get("head_dim") or (dec_h // dec_nh))
        dec_rp = dc.get("rope_parameters") or {}
        dec_theta = float(dec_rp.get("rope_theta", dc.get("rope_theta", 10000.0)))

        has_align = ac is not None
        ac = ac or {}

        return cls(
            enc_hidden_size=enc_h,
            enc_num_layers=int(ec.get("num_hidden_layers", 48)),
            enc_num_heads=enc_nh,
            enc_head_dim=enc_hd,
            enc_intermediate_size=int(ec.get("intermediate_size", 3840)),
            enc_attention_bias=bool(ec.get("attention_bias", False)),
            enc_convolution_bias=bool(ec.get("convolution_bias", True)),
            enc_conv_kernel_size=int(ec.get("conv_kernel_size", 9)),
            enc_subsampling_factor=int(ec.get("subsampling_factor", 8)),
            enc_subsampling_conv_channels=int(ec.get("subsampling_conv_channels", 256)),
            enc_subsampling_conv_kernel_size=int(ec.get("subsampling_conv_kernel_size", 3)),
            enc_subsampling_conv_stride=int(ec.get("subsampling_conv_stride", 2)),
            enc_num_mel_bins=int(fe.get("feature_size", ec.get("num_mel_bins", 128))),
            enc_mlp_bias=bool(ec.get("mlp_bias", True)),
            enc_rms_norm_eps=float(ec.get("rms_norm_eps", 2.44140625e-10)),
            enc_rope_theta=enc_theta,
            enc_max_pos=int(ec.get("max_position_embeddings", 5000)),
            vocab_size=int(dc.get("vocab_size", raw.get("vocab_size", 16384))),
            dec_hidden_size=dec_h,
            dec_intermediate_size=int(dc.get("intermediate_size", 3072)),
            dec_num_layers=int(dc.get("num_hidden_layers", 8)),
            dec_num_heads=dec_nh,
            dec_num_kv_heads=int(dc.get("num_key_value_heads", 4)),
            dec_head_dim=dec_hd,
            dec_attention_bias=bool(dc.get("attention_bias", False)),
            dec_mlp_bias=bool(dc.get("mlp_bias", False)),
            dec_rms_norm_eps=float(dc.get("rms_norm_eps", 2.44140625e-10)),
            dec_rope_theta=dec_theta,
            dec_max_pos=int(dc.get("max_position_embeddings", 4096)),
            pad_token_id=int(raw.get("pad_token_id", dc.get("pad_token_id", 2))),
            bos_token_id=int(raw.get("bos_token_id", dc.get("bos_token_id", 4))),
            eos_token_id=int(raw.get("eos_token_id", dc.get("eos_token_id", 3))),
            decoder_start_token_id=int(raw.get("decoder_start_token_id", 13764)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", True)),
            has_alignment_head=has_align,
            word_timestamp_layer=int(ac.get("word_timestamp_layer", 8)),
            align_vocab_size=int(ac.get("vocab_size", 14965)),
            word_boundary_layer=int(ac.get("word_boundary_layer", 24)),
            align_hidden_size=int(ac.get("hidden_size", 256)),
            align_kernel_size=int(ac.get("kernel_size", 5)),
            align_dilations=tuple(int(d) for d in ac.get("word_boundary_dilations", (1, 2, 4, 8))),
            sampling_rate=int(fe.get("sampling_rate", SAMPLE_RATE)),
            n_fft=int(fe.get("n_fft", 512)),
            win_length=int(fe.get("win_length", 400)),
            hop_length=int(fe.get("hop_length", 160)),
            preemphasis=float(fe.get("preemphasis", 0.97)),
            dither=float(fe.get("dither", 1e-5)),
            max_audio_clip_s=float(fe.get("max_audio_clip_s", 35.0)),
            overlap_chunk_second=float(fe.get("overlap_chunk_second", 5.0)),
            min_energy_window_samples=int(fe.get("min_energy_window_samples", 1600)),
        )


# ---------------------------------------------------------------------------
# Pure-PyTorch CohereAsrV2 Modules (Exact Upstream Key Layout)
# ---------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, H, T, D]; cos, sin: [B, 1, T, D]
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def _build_inv_freq(head_dim: int, theta: float) -> torch.Tensor:
    return 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))


def _compute_cos_sin(inv_freq: torch.Tensor, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = position_ids[..., None].float() * inv_freq.to(device=position_ids.device, dtype=torch.float32)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype=dtype).unsqueeze(1), emb.sin().to(dtype=dtype).unsqueeze(1)


class _RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return self.weight * out.to(orig_dtype)


class _SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, bias: bool) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _SubsamplingConv2D(nn.Module):
    def __init__(self, cfg: CohereAsrV2Config) -> None:
        super().__init__()
        k = cfg.enc_subsampling_conv_kernel_size
        s = cfg.enc_subsampling_conv_stride
        c = cfg.enc_subsampling_conv_channels
        pad = (k - 1) // 2
        num_layers = int(math.log2(cfg.enc_subsampling_factor))

        self.layers = nn.ModuleList()
        self.layers.append(nn.Conv2d(1, c, kernel_size=k, stride=s, padding=pad))
        self.layers.append(nn.SiLU())
        for _ in range(num_layers - 1):
            self.layers.append(nn.Conv2d(c, c, kernel_size=k, stride=s, padding=pad, groups=c))
            self.layers.append(nn.Conv2d(c, c, kernel_size=1))
            self.layers.append(nn.SiLU())

        out_len = cfg.enc_num_mel_bins // (s**num_layers)
        self.linear = nn.Linear(c * out_len, cfg.enc_hidden_size, bias=True)

    @staticmethod
    def _conv_out_len(lengths: torch.Tensor, conv: nn.Conv2d) -> torch.Tensor:
        if conv.stride != (1, 1):
            p = conv.padding[0]
            k = conv.kernel_size[0]
            s = conv.stride[0]
            return (lengths + 2 * p - k) // s + 1
        return lengths

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if attention_mask is not None:
            x = x * attention_mask[:, :, None].to(x.dtype)
        h = x.unsqueeze(1)
        cur_lens = attention_mask.sum(-1) if attention_mask is not None else None
        for layer in self.layers:
            h = layer(h)
            if isinstance(layer, nn.Conv2d) and attention_mask is not None and cur_lens is not None:
                cur_lens = self._conv_out_len(cur_lens, layer)
                seq_len = h.shape[2]
                mask = torch.arange(seq_len, device=h.device) < cur_lens[:, None]
                h = h * mask[:, None, :, None]
        h = h.transpose(1, 2).reshape(h.shape[0], h.shape[2], -1)
        return self.linear(h)


class _EncoderAttention(nn.Module):
    def __init__(self, cfg: CohereAsrV2Config) -> None:
        super().__init__()
        self.num_heads = cfg.enc_num_heads
        self.head_dim = cfg.enc_head_dim
        dim = self.num_heads * self.head_dim
        self.q_proj = nn.Linear(cfg.enc_hidden_size, dim, bias=cfg.enc_attention_bias)
        self.k_proj = nn.Linear(cfg.enc_hidden_size, dim, bias=cfg.enc_attention_bias)
        self.v_proj = nn.Linear(cfg.enc_hidden_size, dim, bias=cfg.enc_attention_bias)
        self.o_proj = nn.Linear(dim, cfg.enc_hidden_size, bias=True)
        self.q_norm = _RMSNorm(self.head_dim, cfg.enc_rms_norm_eps)
        self.k_norm = _RMSNorm(self.head_dim, cfg.enc_rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, t, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, t, self.num_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, -1))


class _ConformerConvModule(nn.Module):
    def __init__(self, cfg: CohereAsrV2Config) -> None:
        super().__init__()
        c = cfg.enc_hidden_size
        k = cfg.enc_conv_kernel_size
        pad = (k - 1) // 2
        self.pointwise_conv1 = nn.Conv1d(c, 2 * c, kernel_size=1, bias=cfg.enc_convolution_bias)
        self.depthwise_conv = nn.Conv1d(c, c, kernel_size=k, padding=pad, groups=c, bias=cfg.enc_convolution_bias)
        self.norm = nn.BatchNorm1d(c)
        self.pointwise_conv2 = nn.Conv1d(c, c, kernel_size=1, bias=cfg.enc_convolution_bias)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = F.glu(self.pointwise_conv1(x.transpose(1, 2)), dim=1)
        if valid_mask is not None:
            h = h.masked_fill(~valid_mask[:, None, :], 0.0)
        h = self.pointwise_conv2(F.silu(self.norm(self.depthwise_conv(h))))
        return h.transpose(1, 2)


class _EncoderBlock(nn.Module):
    def __init__(self, cfg: CohereAsrV2Config) -> None:
        super().__init__()
        self.feed_forward1 = _SwiGLU(cfg.enc_hidden_size, cfg.enc_intermediate_size, bias=cfg.enc_mlp_bias)
        self.self_attn = _EncoderAttention(cfg)
        self.conv = _ConformerConvModule(cfg)
        self.feed_forward2 = _SwiGLU(cfg.enc_hidden_size, cfg.enc_intermediate_size, bias=cfg.enc_mlp_bias)
        self.norm_feed_forward1 = _RMSNorm(cfg.enc_hidden_size, cfg.enc_rms_norm_eps)
        self.norm_self_att = _RMSNorm(cfg.enc_hidden_size, cfg.enc_rms_norm_eps)
        self.norm_conv = _RMSNorm(cfg.enc_hidden_size, cfg.enc_rms_norm_eps)
        self.norm_feed_forward2 = _RMSNorm(cfg.enc_hidden_size, cfg.enc_rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), cos, sin, attn_mask)
        x = x + self.conv(self.norm_conv(x), valid_mask)
        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        return x


class _CohereEncoder(nn.Module):
    def __init__(self, cfg: CohereAsrV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.subsampler = _SubsamplingConv2D(cfg)
        self.layers = nn.ModuleList([_EncoderBlock(cfg) for _ in range(cfg.enc_num_layers)])
        self.out_norm = _RMSNorm(cfg.enc_hidden_size, cfg.enc_rms_norm_eps)
        self.register_buffer("_inv_freq", _build_inv_freq(cfg.enc_head_dim, cfg.enc_rope_theta), persistent=False)

    def subsampling_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        k = self.cfg.enc_subsampling_conv_kernel_size
        s = self.cfg.enc_subsampling_conv_stride
        n = int(math.log2(self.cfg.enc_subsampling_factor))
        add_pad = ((k - 1) // 2) * 2 - k
        lengths = input_lengths.float()
        for _ in range(n):
            lengths = torch.floor((lengths + add_pad) / float(s) + 1.0)
        return lengths.to(torch.long)

    def forward(
        self,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        capture_layers: set[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict[int, torch.Tensor]]:
        h = self.subsampler(input_features, attention_mask)
        t = h.shape[1]
        pos = torch.arange(t, device=h.device).unsqueeze(0)
        cos, sin = _compute_cos_sin(self._inv_freq, pos, h.dtype)

        valid_mask: torch.Tensor | None = None
        attn_mask: torch.Tensor | None = None
        if attention_mask is not None:
            out_lens = self.subsampling_output_lengths(attention_mask.sum(-1))
            valid_mask = torch.arange(t, device=h.device)[None, :] < out_lens[:, None]
            # Additive SDPA mask [B, 1, 1, T]
            attn_mask = torch.zeros((h.shape[0], 1, 1, t), dtype=h.dtype, device=h.device)
            attn_mask = attn_mask.masked_fill(~valid_mask[:, None, None, :], float("-inf"))

        captured: dict[int, torch.Tensor] = {}
        for idx, layer in enumerate(self.layers):
            h = layer(h, cos, sin, attn_mask=attn_mask, valid_mask=valid_mask)
            if capture_layers and idx in capture_layers:
                captured[idx] = h

        h = self.out_norm(h)
        return h, valid_mask, captured


class _DecoderSelfAttention(nn.Module):
    def __init__(self, cfg: CohereAsrV2Config) -> None:
        super().__init__()
        self.num_heads = cfg.dec_num_heads
        self.num_kv_heads = cfg.dec_num_kv_heads
        self.head_dim = cfg.dec_head_dim
        self.repeat_kv = self.num_heads // self.num_kv_heads
        self.q_proj = nn.Linear(cfg.dec_hidden_size, self.num_heads * self.head_dim, bias=cfg.dec_attention_bias)
        self.k_proj = nn.Linear(cfg.dec_hidden_size, self.num_kv_heads * self.head_dim, bias=cfg.dec_attention_bias)
        self.v_proj = nn.Linear(cfg.dec_hidden_size, self.num_kv_heads * self.head_dim, bias=cfg.dec_attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.dec_hidden_size, bias=cfg.dec_attention_bias)
        self.q_norm = _RMSNorm(self.head_dim, cfg.dec_rms_norm_eps)
        self.k_norm = _RMSNorm(self.head_dim, cfg.dec_rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, t, self.num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, t, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)
        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        new_kv = (k, v)
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=(t > 1 and past_kv is None), enable_gqa=self.repeat_kv > 1,
        )
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, -1)), new_kv


class _DecoderCrossAttention(nn.Module):
    def __init__(self, cfg: CohereAsrV2Config) -> None:
        super().__init__()
        self.num_heads = cfg.dec_num_heads
        self.head_dim = cfg.dec_head_dim
        dim = self.num_heads * self.head_dim
        self.q_proj = nn.Linear(cfg.dec_hidden_size, dim, bias=cfg.dec_attention_bias)
        self.k_proj = nn.Linear(cfg.dec_hidden_size, dim, bias=cfg.dec_attention_bias)
        self.v_proj = nn.Linear(cfg.dec_hidden_size, dim, bias=cfg.dec_attention_bias)
        self.o_proj = nn.Linear(dim, cfg.dec_hidden_size, bias=cfg.dec_attention_bias)
        self.q_norm = _RMSNorm(self.head_dim, cfg.dec_rms_norm_eps)
        self.k_norm = _RMSNorm(self.head_dim, cfg.dec_rms_norm_eps)

    def project_kv(self, enc_hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, s, _ = enc_hidden.shape
        k = self.k_norm(self.k_proj(enc_hidden).view(b, s, self.num_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(enc_hidden).view(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        cross_kv: tuple[torch.Tensor, torch.Tensor],
        enc_attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, t, self.num_heads, self.head_dim)).transpose(1, 2)
        k, v = cross_kv
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=enc_attn_mask, is_causal=False)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, -1))


class _DecoderLayer(nn.Module):
    def __init__(self, cfg: CohereAsrV2Config) -> None:
        super().__init__()
        self.self_attn = _DecoderSelfAttention(cfg)
        self.encoder_attn = _DecoderCrossAttention(cfg)
        self.mlp = _SwiGLU(cfg.dec_hidden_size, cfg.dec_intermediate_size, bias=cfg.dec_mlp_bias)
        self.input_layernorm = _RMSNorm(cfg.dec_hidden_size, cfg.dec_rms_norm_eps)
        self.post_attention_layernorm = _RMSNorm(cfg.dec_hidden_size, cfg.dec_rms_norm_eps)
        self.final_layernorm = _RMSNorm(cfg.dec_hidden_size, cfg.dec_rms_norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cross_kv: tuple[torch.Tensor, torch.Tensor],
        enc_attn_mask: torch.Tensor | None = None,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        sa, new_kv = self.self_attn(self.input_layernorm(x), cos, sin, past_kv)
        x = x + sa
        x = x + self.encoder_attn(self.post_attention_layernorm(x), cross_kv, enc_attn_mask)
        x = x + self.mlp(self.final_layernorm(x))
        return x, new_kv


class _CohereDecoder(nn.Module):
    def __init__(self, cfg: CohereAsrV2Config) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.dec_hidden_size, padding_idx=cfg.pad_token_id)
        self.layers = nn.ModuleList([_DecoderLayer(cfg) for _ in range(cfg.dec_num_layers)])
        self.norm = _RMSNorm(cfg.dec_hidden_size, cfg.dec_rms_norm_eps)
        self.register_buffer("_inv_freq", _build_inv_freq(cfg.dec_head_dim, cfg.dec_rope_theta), persistent=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        cross_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        enc_attn_mask: torch.Tensor | None = None,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        pos_offset: int = 0,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        x = self.embed_tokens(input_ids)
        t = x.shape[1]
        pos = torch.arange(pos_offset, pos_offset + t, device=x.device).unsqueeze(0)
        cos, sin = _compute_cos_sin(self._inv_freq, pos, x.dtype)
        next_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            pkv = past_kvs[idx] if past_kvs is not None else None
            x, nkv = layer(x, cos, sin, cross_kvs[idx], enc_attn_mask=enc_attn_mask, past_kv=pkv)
            next_kvs.append(nkv)
        return self.norm(x), next_kvs


class _MultiModalProjector(nn.Module):
    def __init__(self, cfg: CohereAsrV2Config) -> None:
        super().__init__()
        self.linear = nn.Linear(cfg.enc_hidden_size, cfg.dec_hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _MaskedGroupNorm(nn.GroupNorm):
    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        if padding_mask is None:
            return super().forward(x)
        b, c, seq_len = x.shape
        g_sz = c // self.num_groups
        xg = x.view(b, self.num_groups, g_sz, seq_len)
        mg = padding_mask.reshape(b, self.num_groups, g_sz, seq_len).bool()
        denom = mg.sum(dim=(2, 3), keepdim=True).clamp(min=1)
        mean = (xg * mg).sum(dim=(2, 3), keepdim=True) / denom
        var = (((xg - mean) ** 2) * mg).sum(dim=(2, 3), keepdim=True) / denom
        out = ((xg - mean) / torch.sqrt(var + self.eps)).view(b, c, seq_len)
        if self.affine:
            out = out * self.weight.view(1, -1, 1) + self.bias.view(1, -1, 1)
        return out * padding_mask


class _WordBoundaryBlock(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.norm = _MaskedGroupNorm(num_groups=1, num_channels=hidden_size)
        self.conv = nn.Conv1d(
            hidden_size,
            hidden_size,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=dilation * (kernel_size // 2),
        )
        self.pointwise_conv = nn.Conv1d(hidden_size, hidden_size, kernel_size=1)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        return x + self.pointwise_conv(F.gelu(self.conv(self.norm(x, padding_mask=padding_mask))))


class _AlignmentHeadProjector(nn.Module):
    def __init__(self, cfg: CohereAsrV2Config) -> None:
        super().__init__()
        self.encoder_projection = nn.Linear(cfg.enc_hidden_size, cfg.align_hidden_size)
        self.subframe_embeddings = nn.Parameter(torch.zeros(cfg.enc_subsampling_factor, cfg.align_hidden_size))
        self.mel_projection = nn.Conv1d(cfg.enc_num_mel_bins, cfg.align_hidden_size, kernel_size=5, padding=2)

    def forward(self, enc_h: torch.Tensor, input_features: torch.Tensor) -> torch.Tensor:
        n_frames = input_features.shape[1]
        h = self.encoder_projection(enc_h)[:, :, None] + self.subframe_embeddings
        h = h.flatten(start_dim=1, end_dim=2)
        if h.shape[1] < n_frames:
            h = F.pad(h, (0, 0, 0, n_frames - h.shape[1]))
        h = h[:, :n_frames].transpose(1, 2)
        return h + self.mel_projection(input_features.transpose(1, 2))


class _WordBoundaryHead(nn.Module):
    def __init__(self, cfg: CohereAsrV2Config) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [_WordBoundaryBlock(cfg.align_hidden_size, cfg.align_kernel_size, d) for d in cfg.align_dilations]
        )
        self.classifier = nn.Conv1d(cfg.align_hidden_size, 2, kernel_size=1)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        pm = padding_mask[:, None, :].expand_as(x) if padding_mask is not None else None
        for block in self.blocks:
            x = block(x, padding_mask=pm)
        return self.classifier(x).transpose(1, 2)


class _CohereAlignmentHead(nn.Module):
    def __init__(self, cfg: CohereAsrV2Config) -> None:
        super().__init__()
        self.word_timestamp_layer = cfg.word_timestamp_layer
        self.word_boundary_layer = cfg.word_boundary_layer
        self.word_timestamp_head = nn.ModuleDict(
            {str(cfg.word_timestamp_layer): nn.Conv1d(cfg.enc_hidden_size, cfg.align_vocab_size, kernel_size=1)}
        )
        self.projector = _AlignmentHeadProjector(cfg)
        self.word_boundary_head = _WordBoundaryHead(cfg)

    def forward(
        self,
        captured: dict[int, torch.Tensor],
        input_features: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctc_head = self.word_timestamp_head[str(self.word_timestamp_layer)]
        ts_h = captured[self.word_timestamp_layer].to(ctc_head.weight.dtype)
        ts_logits = ctc_head(ts_h.transpose(1, 2)).transpose(1, 2)

        wb_h = captured[self.word_boundary_layer].to(self.word_boundary_head.classifier.weight.dtype)
        proj = self.projector(wb_h, input_features.to(wb_h.dtype))
        wb_logits = self.word_boundary_head(proj, padding_mask=attention_mask)
        if attention_mask is not None:
            wb_logits = wb_logits * attention_mask[..., None]
        return ts_logits, wb_logits


class _CohereAsrV2Inner(nn.Module):
    def __init__(self, cfg: CohereAsrV2Config) -> None:
        super().__init__()
        self.encoder = _CohereEncoder(cfg)
        self.decoder = _CohereDecoder(cfg)
        self.multi_modal_projector = _MultiModalProjector(cfg)


class CohereAsrV2Module(nn.Module):
    """Exact state-dict-compatible `CohereAsrV2ForConditionalGeneration` without `transformers`."""

    def __init__(self, cfg: CohereAsrV2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = _CohereAsrV2Inner(cfg)
        self.proj_out = nn.Linear(cfg.dec_hidden_size, cfg.vocab_size, bias=False)
        self.alignment_head = _CohereAlignmentHead(cfg) if cfg.has_alignment_head else None
        if cfg.tie_word_embeddings:
            self.proj_out.weight = self.model.decoder.embed_tokens.weight


# ---------------------------------------------------------------------------
# Feature Extraction & DP Word Boundary Placement
# ---------------------------------------------------------------------------


def _split_audio_chunks_energy_with_offsets(
    waveform: torch.Tensor,
    *,
    sampling_rate: int = SAMPLE_RATE,
    max_audio_clip_s: float = 35.0,
    overlap_chunk_second: float = 5.0,
    min_energy_window_samples: int = 1600,
) -> list[tuple[torch.Tensor, float, float]]:
    total = int(waveform.shape[0])
    sr_f = float(sampling_rate)
    fast_thresh = max(0.0, max_audio_clip_s - overlap_chunk_second)
    if total / sr_f <= fast_thresh:
        return [(waveform, 0.0, total / sr_f)] if total > 0 else []
    chunk_size = max(1, int(round(max_audio_clip_s * sampling_rate)))
    ctx_size = max(1, int(round(overlap_chunk_second * sampling_rate)))
    chunks: list[tuple[torch.Tensor, float, float]] = []
    idx = 0
    while idx < total:
        if idx + chunk_size >= total:
            chunks.append((waveform[idx:total], idx / sr_f, total / sr_f))
            break
        s0 = max(idx, idx + chunk_size - ctx_size)
        s1 = min(idx + chunk_size, total)
        seg = waveform[s0:s1]
        if seg.shape[0] <= min_energy_window_samples:
            split_pt = (s0 + s1) // 2
        else:
            min_e = float("inf")
            split_pt = s0
            upper = seg.shape[0] - min_energy_window_samples
            for i in range(0, upper, min_energy_window_samples):
                w = seg[i : i + min_energy_window_samples]
                e = float(torch.sqrt(torch.mean(w * w)).item())
                if e < min_e:
                    min_e = e
                    split_pt = s0 + i
        split_pt = max(idx + 1, min(split_pt, total))
        chunks.append((waveform[idx:split_pt], idx / sr_f, split_pt / sr_f))
        idx = split_pt
    return [(c, s, e) for c, s, e in chunks if c.shape[0] > 0]


def _split_audio_chunks_energy(
    waveform: torch.Tensor,
    *,
    sampling_rate: int = SAMPLE_RATE,
    max_audio_clip_s: float = 35.0,
    overlap_chunk_second: float = 5.0,
    min_energy_window_samples: int = 1600,
) -> list[torch.Tensor]:
    return [
        c
        for c, _s, _e in _split_audio_chunks_energy_with_offsets(
            waveform,
            sampling_rate=sampling_rate,
            max_audio_clip_s=max_audio_clip_s,
            overlap_chunk_second=overlap_chunk_second,
            min_energy_window_samples=min_energy_window_samples,
        )
    ]


def _is_chinese_or_japanese_char(char: str) -> bool:
    cp = ord(char)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2A6DF)
        or (0x2A700 <= cp <= 0x2B73F)
        or (0x2B820 <= cp <= 0x2CEAF)
        or (0x2B740 <= cp <= 0x2B81F)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
        or (0x3040 <= cp <= 0x30FF)
        or (0x31F0 <= cp <= 0x31FF)
        or (0xFF66 <= cp <= 0xFF9F)
    )


def _is_chinese_or_japanese_script(text: str) -> bool:
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    return 2 * sum(_is_chinese_or_japanese_char(ch) for ch in letters) > len(letters)


def place_word_boundaries(
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    anchors: list[tuple[float, float]],
    *,
    window: float = 48.0,
    penalty: float = 0.05,
    min_duration: int = 6,
) -> list[tuple[int, int]] | None:
    """Exact DP boundary refinement from `CohereAsrV2Processor._place_word_boundaries`."""
    if not anchors:
        return []
    num_pos = len(start_scores)
    unreachable = -1e18
    prev_start = prev_vals = prev_best = prev_best_idx = None
    backpointers: list[Any] = []
    for b in range(2 * len(anchors)):
        anchor = anchors[b // 2][b % 2]
        low = int(max(0, math.floor(anchor - window)))
        high = int(min(num_pos - 1, math.ceil(anchor + window)))
        if low > high:
            return None
        positions = np.arange(low, high + 1)
        scores = (start_scores if b % 2 == 0 else end_scores)[low : high + 1] - penalty * np.abs(positions - anchor)
        if prev_vals is None:
            vals = scores
            backpointers.append(None)
        else:
            gap = min_duration if b % 2 == 1 else 0
            latest = np.minimum(positions - gap, prev_start + len(prev_vals) - 1) - prev_start
            reachable = latest >= 0
            latest = np.clip(latest, 0, None)
            best = np.where(reachable, prev_best[latest], unreachable)
            vals = np.where(best > unreachable / 2, scores + best, unreachable)
            backpointers.append((prev_start, np.where(reachable, prev_best_idx[latest], 0)))
        if vals.max() < unreachable / 2:
            return None
        prev_start, prev_vals = low, vals
        prev_best = np.maximum.accumulate(vals)
        indices = np.arange(len(vals))
        prev_best_idx = np.maximum.accumulate(np.where(vals >= prev_best, indices, 0))

    pos = prev_start + int(np.argmax(prev_vals))
    path = [pos]
    w_start = prev_start
    for b in range(2 * len(anchors) - 1, 0, -1):
        st, idx_arr = backpointers[b]
        pos = st + int(idx_arr[pos - w_start])
        w_start = st
        path.append(pos)
    path.reverse()
    return [(path[2 * w], path[2 * w + 1]) for w in range(len(anchors))]


# ---------------------------------------------------------------------------
# Native Runner (`ManagedModelRunner`)
# ---------------------------------------------------------------------------


_COHERE_KEY_RENAMES: tuple[tuple[str, str], ...] = (
    (r"^encoder\.pre_encode\.conv\.", "model.encoder.subsampler.layers."),
    (r"^encoder\.pre_encode\.out\.", "model.encoder.subsampler.linear."),
    (r"^encoder\.final_norm\.", "model.encoder.out_norm."),
    (r"^encoder\.(.+)\.self_attn\.linear_q", r"model.encoder.\1.self_attn.q_proj"),
    (r"^encoder\.(.+)\.self_attn\.linear_k", r"model.encoder.\1.self_attn.k_proj"),
    (r"^encoder\.(.+)\.self_attn\.linear_v", r"model.encoder.\1.self_attn.v_proj"),
    (r"^encoder\.(.+)\.self_attn\.linear_out", r"model.encoder.\1.self_attn.o_proj"),
    (r"^encoder\.", "model.encoder."),
    (r"\.conv\.batch_norm", ".conv.norm"),
    (r"^transf_decoder\._decoder\.embedding\.token_embedding", "model.decoder.embed_tokens"),
    (r"^transf_decoder\._decoder\.encoder_bridge", "model.multi_modal_projector.linear"),
    (r"^transf_decoder\._decoder\.final_norm", "model.decoder.norm"),
    (r"^transf_decoder\._decoder\.layers", "model.decoder.layers"),
    (r"^model\.decoder\.layers\.(\d+)\.self_norm", r"model.decoder.layers.\1.input_layernorm"),
    (r"^model\.decoder\.layers\.(\d+)\.self_attention", r"model.decoder.layers.\1.self_attn"),
    (r"^model\.decoder\.layers\.(\d+)\.cross_norm", r"model.decoder.layers.\1.post_attention_layernorm"),
    (r"^model\.decoder\.layers\.(\d+)\.cross_attention", r"model.decoder.layers.\1.encoder_attn"),
    (r"^model\.decoder\.layers\.(\d+)\.ffn_norm", r"model.decoder.layers.\1.final_layernorm"),
    (r"^model\.decoder\.layers\.(\d+)\.ffn\.", r"model.decoder.layers.\1.mlp."),
    (r"^aux_ctc\.heads\.(\d+)\.net\.1\.", r"alignment_head.word_timestamp_head.\1."),
    (r"^aux_ctc\.boundary_head\.enc_proj\.", "alignment_head.projector.encoder_projection."),
    (r"^aux_ctc\.boundary_head\.sub$", "alignment_head.projector.subframe_embeddings"),
    (r"^aux_ctc\.boundary_head\.mel_proj\.", "alignment_head.projector.mel_projection."),
    (r"^aux_ctc\.boundary_head\.blocks\.(\d+)\.norm\.", r"alignment_head.word_boundary_head.blocks.\1.norm."),
    (r"^aux_ctc\.boundary_head\.blocks\.(\d+)\.conv\.", r"alignment_head.word_boundary_head.blocks.\1.conv."),
    (r"^aux_ctc\.boundary_head\.blocks\.(\d+)\.pw\.", r"alignment_head.word_boundary_head.blocks.\1.pointwise_conv."),
    (r"^aux_ctc\.boundary_head\.out\.", "alignment_head.word_boundary_head.classifier."),
)


def _rename_cohere_key(key: str) -> str:
    k = key
    for pat, repl in _COHERE_KEY_RENAMES:
        k = re.sub(pat, repl, k)
    return k


class CohereTranscribeRunner:
    """Resident `h3-serve` runner for `CohereLabs/cohere-transcribe-2.0` (`CohereAsrV2`)."""

    model_id: str = DEFAULT_COHERE_TRANSCRIBE_MODEL_ID

    def __init__(
        self,
        cfg: CohereAsrV2Config,
        module: CohereAsrV2Module,
        *,
        encode_fn: Callable[[str], list[int]],
        decode_fn: Callable[[list[int]], str],
        token_to_id_fn: Callable[[str], int | None],
        tokenizer: Any | None = None,
        alignment_tokenizer: Any | None = None,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        model_id: str = DEFAULT_COHERE_TRANSCRIBE_MODEL_ID,
        max_batch_size: int = 8,
        capture_graphs: bool = True,
    ) -> None:
        self._capture_graphs_enabled = capture_graphs
        self.cfg = cfg
        self.module = module
        self.encode_fn = encode_fn
        self.decode_fn = decode_fn
        self.token_to_id_fn = token_to_id_fn
        self.tokenizer = tokenizer
        self.alignment_tokenizer = alignment_tokenizer
        self.model_id = model_id
        self.device = torch.device(device)
        if dtype is not None:
            self.dtype = dtype
        elif self.device.type == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.dtype = torch.float32
        self.max_batch_size = max(1, int(max_batch_size))

        self._mel_filters: torch.Tensor | None = None
        self._hann_window: torch.Tensor | None = None
        self._init_fe_buffers(self.device)
        self._dec_graph: torch.cuda.CUDAGraph | None = None
        self._dec_graph_state: dict[str, Any] | None = None

        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sleeping = False
        self._active_requests = 0
        self._total_transcriptions = 0

    def _init_fe_buffers(self, device: torch.device) -> None:
        mel_np = build_slaney_mel_filters(
            num_frequency_bins=self.cfg.n_fft // 2 + 1,
            num_mel_filters=self.cfg.enc_num_mel_bins,
            min_frequency=0.0,
            max_frequency=float(self.cfg.sampling_rate // 2),
            sampling_rate=self.cfg.sampling_rate,
        )
        self._mel_filters = torch.from_numpy(mel_np.T.copy()).to(device=device, dtype=torch.float32)
        self._hann_window = torch.hann_window(self.cfg.win_length, periodic=False, dtype=torch.float32, device=device)

    @property
    def is_sleeping(self) -> bool:
        with self._state_lock:
            return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return self._active_requests

    def footprint_mib(self) -> float:
        # ~4.3 GB BF16 weights + encoder/decoder working room
        return 6.0 * 1024.0

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "active_requests": int(self._active_requests),
                "total_transcriptions": int(self._total_transcriptions),
                "max_batch_size": int(self.max_batch_size),
            }

    def sleep(self) -> None:
        with self._lock:
            with self._state_lock:
                if self._sleeping:
                    return
                if self._active_requests > 0:
                    raise RuntimeError("Cannot sleep CohereTranscribeRunner while requests are active")
            self._mel_filters = None
            self._hann_window = None
            self._clear_decoder_graph()
            _offload_module_to_pinned_cpu(self.module, self.device)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            with self._state_lock:
                self._sleeping = True

    def wake_up(self) -> None:
        with self._lock:
            with self._state_lock:
                if not self._sleeping:
                    return
            _restore_module_to_device(self.module, self.device)
            self._init_fe_buffers(self.device)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            with self._state_lock:
                self._sleeping = False

    def stop(self) -> None:
        with self._lock:
            self._mel_filters = None
            self._hann_window = None
            self._clear_decoder_graph()
            self.module = None  # type: ignore[assignment]
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        model_id: str = DEFAULT_COHERE_TRANSCRIBE_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        max_batch_size: int = 8,
        capture_graphs: bool = True,
        encode_fn: Callable[[str], list[int]] | None = None,
        decode_fn: Callable[[list[int]], str] | None = None,
        token_to_id_fn: Callable[[str], int | None] | None = None,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "CohereTranscribeRunner":
        folder = Path(model_dir).resolve()
        dev = torch.device(device)
        if dtype is not None:
            prec = dtype
        elif dev.type == "cuda":
            prec = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            prec = torch.float32

        cfg = CohereAsrV2Config.from_dir(folder)

        tok = None
        align_tok = None
        try:
            from tokenizers import Tokenizer

            tok_path = folder / "tokenizer.json"
            if tok_path.is_file():
                try:
                    tok = Tokenizer.from_file(str(tok_path))
                except Exception:
                    tok = None
            align_tok_path = folder / "alignment_tokenizer" / "tokenizer.json"
            if align_tok_path.is_file():
                try:
                    align_tok = Tokenizer.from_file(str(align_tok_path))
                except Exception:
                    align_tok = None
        except Exception:
            pass

        if encode_fn is None or decode_fn is None or token_to_id_fn is None:
            if tok is None:
                from tokenizers import Tokenizer

                tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
            if encode_fn is None:
                encode_fn = lambda s, _t=tok: list(_t.encode(s, add_special_tokens=False).ids)
            if decode_fn is None:
                decode_fn = lambda ids, _t=tok: _t.decode([int(i) for i in ids], skip_special_tokens=True)
            if token_to_id_fn is None:
                token_to_id_fn = lambda s, _t=tok: _t.token_to_id(s)

        stamp(f"DMA-streaming Cohere Transcribe 2.0 ({cfg.enc_num_layers}L enc + {cfg.dec_num_layers}L dec)")
        module = CohereAsrV2Module(cfg)
        with PinnedBulkLoader(dev) as bulk:
            sd = bulk.load_all_from_dir(
                folder,
                keep=lambda k: not k.startswith("preprocessor.featurizer."),
                rename=_rename_cohere_key,
                dtype_for=lambda k, d: torch.float32
                if (k.startswith("alignment_head.") or k.startswith("aux_ctc."))
                else (prec if getattr(d, "is_floating_point", False) else d),
            )

        if cfg.tie_word_embeddings and "proj_out.weight" not in sd and "model.decoder.embed_tokens.weight" in sd:
            sd["proj_out.weight"] = sd["model.decoder.embed_tokens.weight"]

        module.load_state_dict(sd, strict=True, assign=True)
        if cfg.tie_word_embeddings:
            module.proj_out.weight = module.model.decoder.embed_tokens.weight
        module.eval()
        # Ensure non-persistent buffers sit on `dev`
        module.model.encoder._inv_freq = module.model.encoder._inv_freq.to(dev)
        module.model.decoder._inv_freq = module.model.decoder._inv_freq.to(dev)

        return cls(
            cfg,
            module,
            encode_fn=encode_fn,
            decode_fn=decode_fn,
            token_to_id_fn=token_to_id_fn,
            tokenizer=tok,
            alignment_tokenizer=align_tok,
            device=dev,
            dtype=prec,
            model_id=model_id,
            max_batch_size=max_batch_size,
            capture_graphs=capture_graphs,
        )

    # ------------------------------------------------------------------
    # Feature Extraction & Prompt Building
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def _extract_features(self, chunks: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._mel_filters is not None and self._hann_window is not None
        cfg = self.cfg
        lengths = torch.tensor([int(c.shape[0]) for c in chunks], dtype=torch.long, device=self.device)
        max_len = int(lengths.max().item())
        batch = torch.zeros((len(chunks), max_len), dtype=torch.float32, device=self.device)
        for i, c in enumerate(chunks):
            batch[i, : c.shape[0]] = c.to(device=self.device, dtype=torch.float32)

        # Length-seeded deterministic dither
        if cfg.dither > 0.0:
            gen = torch.Generator(device=self.device)
            for i in range(batch.shape[0]):
                n_valid = int(lengths[i].item())
                if n_valid > 0:
                    gen.manual_seed(n_valid)
                    batch[i, :n_valid] += cfg.dither * torch.randn(n_valid, dtype=torch.float32, device=self.device, generator=gen)

        # Preemphasis
        if cfg.preemphasis and cfg.preemphasis > 0.0:
            tmask = torch.arange(max_len, device=self.device)[None, :] < lengths[:, None]
            batch = torch.cat((batch[:, :1], batch[:, 1:] - cfg.preemphasis * batch[:, :-1]), dim=1)
            batch = batch.masked_fill(~tmask, 0.0)

        stft = torch.stft(
            batch,
            cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            window=self._hann_window,
            return_complex=True,
            pad_mode="constant",
        )
        mags = stft.abs().pow(2.0)
        mel = torch.matmul(self._mel_filters, mags)
        mel = torch.log(mel + _LOG_ZERO_GUARD).permute(0, 2, 1)  # [B, T, M]

        feat_lens = torch.floor_divide(lengths + (cfg.n_fft // 2) * 2 - cfg.n_fft, cfg.hop_length).clamp(min=1)
        attn_mask = torch.arange(mel.shape[1], device=self.device)[None, :] < feat_lens[:, None]

        m = attn_mask.unsqueeze(-1).float()
        masked = mel * m
        mean = (masked.sum(dim=1) / feat_lens.unsqueeze(-1).float()).unsqueeze(1)
        denom = (feat_lens - 1).clamp(min=1).unsqueeze(-1).float()
        var = (((masked - mean) ** 2) * m).sum(dim=1) / denom
        std = torch.sqrt(var).unsqueeze(1)
        mel = ((mel - mean) / (std + _EPSILON)) * m
        return mel.to(dtype=self.dtype), attn_mask

    def _build_decoder_prompt_ids(self, language_code: str | None, transcript_mode: str) -> list[int]:
        """Build `[decoder_start, prompt_tokens...]` matching Cohere Transcribe 2.0's chat template."""
        start_id = self.token_to_id_fn("▁")
        if start_id is None:
            start_id = self.cfg.decoder_start_token_id
        if language_code:
            lang_candidates: tuple[str, ...] = (f"<|{language_code}|>",)
        else:
            lang_candidates = ("<|unklang|>", "<|lang_auto|>")
        mode_tag = "<|clean|>" if transcript_mode == "clean" else "<|verbatim|>"
        prompt_ids = [int(start_id)]
        for tok_str in ("<|startofcontext|>", "<|startoftranscript|>"):
            tid = self.token_to_id_fn(tok_str)
            if tid is not None:
                prompt_ids.append(int(tid))
        for lang_tag in lang_candidates:
            tid = self.token_to_id_fn(lang_tag)
            if tid is not None:
                prompt_ids.append(int(tid))
                break
        mode_tid = self.token_to_id_fn(mode_tag)
        if mode_tid is not None:
            prompt_ids.append(int(mode_tid))
        if len(prompt_ids) == 1:
            # Fallback to encoding text if special tokens are not in synthetic test vocabs
            prompt_ids.extend(self.encode_fn(f"{language_code or 'auto'} {transcript_mode}"))
        return prompt_ids

    def _split_words_for_alignment(self, text: str, *, no_space: bool) -> list[str]:
        if self.tokenizer is None:
            return [ch for ch in text if not ch.isspace()] if no_space else text.split()
        dec = getattr(self.tokenizer, "decoder", None)
        if no_space:
            pieces = list(self.tokenizer.encode(text, add_special_tokens=False).tokens)
        else:
            from tokenizers import pre_tokenizers

            splitter = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="never", split=True)
            norm = getattr(self.tokenizer, "normalizer", None)
            normalized = norm.normalize_str(text) if norm is not None else text
            pieces = [w for w, _ in splitter.pre_tokenize_str(normalized)]
        out: list[str] = []
        for piece in pieces:
            if dec is not None:
                out.append(dec.decode([piece]))
            else:
                out.append(piece.replace("▁", " ").strip() or piece)
        return out

    def _align_row_words(
        self,
        text: str,
        language_code: str | None,
        ts_logits_1d: torch.Tensor,
        wb_logits_1d: torch.Tensor | None,
        valid_mel_frames: int,
    ) -> list[dict[str, Any]]:
        if not text or self.alignment_tokenizer is None or valid_mel_frames <= 0:
            return []
        try:
            from torchaudio.functional import forced_align, merge_tokens
        except Exception:
            return []

        blank_id = self.alignment_tokenizer.token_to_id("▁")
        if blank_id is None:
            blank_id = int(ts_logits_1d.shape[-1]) - 1

        no_space = language_code in _NO_SPACE_LANGS or (
            language_code is None and _is_chinese_or_japanese_script(text)
        )
        words_with_labels: list[tuple[str, list[int]]] = []
        for word in self._split_words_for_alignment(text, no_space=no_space):
            folded = unicodedata.normalize("NFKC", word).casefold()
            lbls = [
                int(lbl)
                for lbl in self.alignment_tokenizer.encode(folded, add_special_tokens=False).ids
                if int(lbl) != int(blank_id)
            ]
            words_with_labels.append((word, lbls))

        labels = [lbl for _, w_lbls in words_with_labels for lbl in w_lbls]
        if not labels:
            return []
        repeats = sum(a == b for a, b in zip(labels, labels[1:]))
        sub = self.cfg.enc_subsampling_factor
        num_frames = min(int(ts_logits_1d.shape[0]), -(-int(valid_mel_frames) // sub))
        split = next((parts for parts in (1, 2) if num_frames * parts >= len(labels) + repeats), None)
        if split is None or num_frames <= 0:
            return []

        log_probs = ts_logits_1d[:num_frames].detach().float().log_softmax(-1).cpu()
        if split > 1:
            log_probs = log_probs.repeat_interleave(split, dim=0)
        try:
            frame_labels, frame_scores = forced_align(
                log_probs[None], torch.tensor([labels], dtype=torch.long), blank=int(blank_id)
            )
            step = sub // split
            label_spans = [
                (span.start * step, span.end * step)
                for span in merge_tokens(frame_labels[0], frame_scores[0], blank=int(blank_id))
            ]
        except Exception:
            return []

        span_iter = iter(label_spans)
        word_spans: list[tuple[str, int, int]] = []
        for word, w_lbls in words_with_labels:
            spans = [next(span_iter) for _ in w_lbls]
            if spans:
                word_spans.append((word, spans[0][0], spans[-1][1]))
        if not word_spans:
            return []

        hop_duration = self.cfg.hop_length / float(self.cfg.sampling_rate)
        ctc_timed = [
            (word, start * hop_duration, min(end, valid_mel_frames) * hop_duration)
            for word, start, end in word_spans
        ]
        timed = ctc_timed
        if wb_logits_1d is not None and valid_mel_frames > 0:
            wb_slice = wb_logits_1d[: min(int(wb_logits_1d.shape[0]), valid_mel_frames)]
            if wb_slice.shape[0] > 0:
                scores = F.logsigmoid(wb_slice.detach().float()).cpu().numpy().astype(np.float64)
                scores = np.concatenate([scores, scores[-1:]], axis=0)
                boundaries = place_word_boundaries(
                    scores[:, 0],
                    scores[:, 1],
                    [(float(st), float(en)) for _, st, en in word_spans],
                    window=48.0,
                    penalty=0.05,
                    min_duration=6,
                )
                if boundaries is not None and len(boundaries) == len(word_spans):
                    timed = [
                        (word, st * hop_duration, en * hop_duration)
                        for (word, _, _), (st, en) in zip(word_spans, boundaries)
                    ]
        return [{"text": w, "timestamp": (round(st, 2), round(en, 2))} for w, st, en in timed]

    def _clear_decoder_graph(self) -> None:
        self._dec_graph = None
        self._dec_graph_state = None

    def _ensure_decoder_graph(self, max_dec: int = 1152, max_enc: int = 512) -> dict[str, Any] | None:
        if not self._capture_graphs_enabled or self.device.type != "cuda" or not torch.cuda.is_available():
            return None
        if self._dec_graph is not None and self._dec_graph_state is not None:
            if self._dec_graph_state["max_dec"] >= max_dec and self._dec_graph_state["max_enc"] >= max_enc:
                return self._dec_graph_state
        self._clear_decoder_graph()
        try:
            return self._build_decoder_graph(max_dec, max_enc)
        except torch.cuda.OutOfMemoryError:
            # Release partially allocated caches before resuming eager decode.
            self._clear_decoder_graph()
            return None

    def _build_decoder_graph(self, max_dec: int, max_enc: int) -> dict[str, Any] | None:
        cfg = self.cfg
        dec = self.module.model.decoder
        n_layers = len(dec.layers)
        dev = self.device
        dt = self.dtype
        eff_dec = max(max_dec, 1152)
        eff_enc = max(max_enc, 512)
        pos_arange = torch.arange(eff_dec, dtype=torch.long, device=dev)
        cos_tbl, sin_tbl = _compute_cos_sin(dec._inv_freq, pos_arange.unsqueeze(0), dt)
        # [eff_dec, D]
        cos_tbl = cos_tbl[0, 0].contiguous()
        sin_tbl = sin_tbl[0, 0].contiguous()
        k_caches = [
            torch.zeros((1, cfg.dec_num_kv_heads, eff_dec, cfg.dec_head_dim), dtype=dt, device=dev)
            for _ in range(n_layers)
        ]
        v_caches = [
            torch.zeros((1, cfg.dec_num_kv_heads, eff_dec, cfg.dec_head_dim), dtype=dt, device=dev)
            for _ in range(n_layers)
        ]
        cross_k = [
            torch.zeros((1, cfg.dec_num_heads, eff_enc, cfg.dec_head_dim), dtype=dt, device=dev)
            for _ in range(n_layers)
        ]
        cross_v = [
            torch.zeros((1, cfg.dec_num_heads, eff_enc, cfg.dec_head_dim), dtype=dt, device=dev)
            for _ in range(n_layers)
        ]
        enc_mask = torch.zeros((1, 1, 1, eff_enc), dtype=dt, device=dev)
        tok_in = torch.zeros((1, 1), dtype=torch.long, device=dev)
        pos_in = torch.zeros((1,), dtype=torch.long, device=dev)
        zero_val = torch.zeros((), dtype=dt, device=dev)
        neg_inf_val = torch.tensor(float("-inf"), dtype=dt, device=dev)

        def step_body() -> torch.Tensor:
            x = dec.embed_tokens(tok_in)
            cos = cos_tbl.index_select(0, pos_in).view(1, 1, 1, cfg.dec_head_dim)
            sin = sin_tbl.index_select(0, pos_in).view(1, 1, 1, cfg.dec_head_dim)
            self_mask = torch.where(pos_arange <= pos_in, zero_val, neg_inf_val).view(1, 1, 1, eff_dec)
            for idx, layer in enumerate(dec.layers):
                sa = layer.self_attn
                xn = layer.input_layernorm(x)
                q = sa.q_norm(sa.q_proj(xn).view(1, 1, sa.num_heads, sa.head_dim)).transpose(1, 2)
                k = sa.k_norm(sa.k_proj(xn).view(1, 1, sa.num_kv_heads, sa.head_dim)).transpose(1, 2)
                v = sa.v_proj(xn).view(1, 1, sa.num_kv_heads, sa.head_dim).transpose(1, 2)
                q, k = _apply_rope(q, k, cos, sin)
                k_caches[idx].index_copy_(2, pos_in, k)
                v_caches[idx].index_copy_(2, pos_in, v)
                ao = F.scaled_dot_product_attention(
                    q, k_caches[idx], v_caches[idx], attn_mask=self_mask, is_causal=False,
                    enable_gqa=sa.repeat_kv > 1,
                )
                x = x + sa.o_proj(ao.transpose(1, 2).contiguous().view(1, 1, -1))
                x = x + layer.encoder_attn(
                    layer.post_attention_layernorm(x), (cross_k[idx], cross_v[idx]), enc_mask,
                )
                x = x + layer.mlp(layer.final_layernorm(x))
            hid = dec.norm(x)
            return self.module.proj_out(hid).argmax(dim=-1)

        try:
            with torch.cuda.device(dev):
                side = torch.cuda.Stream(device=dev)
                parent = torch.cuda.current_stream(dev)
                side.wait_stream(parent)
                try:
                    with torch.cuda.stream(side):
                        for _ in range(2):
                            step_body()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=side):
                            tok_out = step_body()
                finally:
                    parent.wait_stream(side)
            state = {
                "max_dec": eff_dec,
                "max_enc": eff_enc,
                "pos_arange": pos_arange,
                "cos_tbl": cos_tbl,
                "sin_tbl": sin_tbl,
                "zero_val": zero_val,
                "neg_inf_val": neg_inf_val,
                "step_body": step_body,
                "k_caches": k_caches,
                "v_caches": v_caches,
                "cross_k": cross_k,
                "cross_v": cross_v,
                "enc_mask": enc_mask,
                "tok_in": tok_in,
                "pos_in": pos_in,
                "tok_out": tok_out,
            }
            self._dec_graph = graph
            self._dec_graph_state = state
            return state
        except Exception:
            self._clear_decoder_graph()
            return None

    @torch.inference_mode()
    def _generate_batch(
        self,
        input_features: torch.Tensor,
        attention_mask: torch.Tensor,
        prompt_ids: list[int],
        *,
        max_new_tokens: int = 1024,
        return_alignment: bool = False,
    ) -> tuple[list[list[int]], tuple[torch.Tensor, torch.Tensor] | None]:
        cfg = self.cfg
        capture: set[int] | None = None
        if return_alignment and self.module.alignment_head is not None:
            capture = {cfg.word_timestamp_layer, cfg.word_boundary_layer}

        enc_h, valid_mask, captured = self.module.model.encoder(
            input_features, attention_mask=attention_mask, capture_layers=capture
        )
        align_out: tuple[torch.Tensor, torch.Tensor] | None = None
        if return_alignment and self.module.alignment_head is not None and captured:
            align_out = self.module.alignment_head(captured, input_features, attention_mask)

        proj_enc = self.module.model.multi_modal_projector(enc_h)
        cross_kvs = [layer.encoder_attn.project_kv(proj_enc) for layer in self.module.model.decoder.layers]

        enc_attn_mask: torch.Tensor | None = None
        if valid_mask is not None:
            enc_attn_mask = torch.zeros((enc_h.shape[0], 1, 1, enc_h.shape[1]), dtype=proj_enc.dtype, device=self.device)
            enc_attn_mask = enc_attn_mask.masked_fill(~valid_mask[:, None, None, :], float("-inf"))

        bsz = int(input_features.shape[0])
        dec_ids = torch.tensor(prompt_ids, dtype=torch.long, device=self.device).unsqueeze(0).expand(bsz, -1)
        hidden, past_kvs = self.module.model.decoder(
            dec_ids, cross_kvs, enc_attn_mask=enc_attn_mask, past_kvs=None, pos_offset=0
        )
        logits = self.module.proj_out(hidden[:, -1:, :])  # [B, 1, V]
        next_tok = logits.argmax(dim=-1)  # [B, 1]

        generated: list[list[int]] = [[] for _ in range(bsz)]
        finished = [False] * bsz
        pos_offset = dec_ids.shape[1]
        max_steps = max(1, int(max_new_tokens))
        enc_len = int(enc_h.shape[1])

        if (
            bsz == 1
            and self.device.type == "cuda"
            and enc_len <= 512
            and pos_offset + max_steps <= 1152
        ):
            state = self._ensure_decoder_graph(max_dec=1152, max_enc=512)
            if state is not None and self._dec_graph is not None:
                for idx, (pk, pv) in enumerate(past_kvs):
                    state["k_caches"][idx][:, :, :pos_offset, :].copy_(pk)
                    state["v_caches"][idx][:, :, :pos_offset, :].copy_(pv)
                for idx, (ck, cv) in enumerate(cross_kvs):
                    state["cross_k"][idx][:, :, :enc_len, :].copy_(ck)
                    state["cross_v"][idx][:, :, :enc_len, :].copy_(cv)
                state["enc_mask"].fill_(float("-inf"))
                if enc_attn_mask is not None:
                    state["enc_mask"][:, :, :, :enc_len].copy_(enc_attn_mask)
                else:
                    state["enc_mask"][:, :, :, :enc_len].zero_()
                pos_arange = state["pos_arange"]
                tok_in = state["tok_in"]
                pos_in = state["pos_in"]
                tok_out = state["tok_out"]
                cur_tok = next_tok
                for step in range(max_steps):
                    tid = int(cur_tok.item())
                    if tid == cfg.eos_token_id:
                        break
                    generated[0].append(tid)
                    if step + 1 >= max_steps:
                        break
                    tok_in.copy_(cur_tok)
                    pos_in.copy_(pos_arange[pos_offset : pos_offset + 1])
                    self._dec_graph.replay()
                    pos_offset += 1
                    cur_tok = tok_out
                return generated, align_out

        for step in range(max_steps):
            tok_list = next_tok.squeeze(1).tolist()
            all_done = True
            for i, tid in enumerate(tok_list):
                if finished[i]:
                    continue
                if tid == cfg.eos_token_id:
                    finished[i] = True
                else:
                    generated[i].append(int(tid))
                    all_done = False
            if all_done or step + 1 >= max_steps:
                break
            hidden, past_kvs = self.module.model.decoder(
                next_tok, cross_kvs, enc_attn_mask=enc_attn_mask, past_kvs=past_kvs, pos_offset=pos_offset
            )
            pos_offset += 1
            logits = self.module.proj_out(hidden)
            next_tok = logits.argmax(dim=-1)

        return generated, align_out

    # ------------------------------------------------------------------
    # Public Transcription APIs
    # ------------------------------------------------------------------

    def transcribe_waveform(
        self,
        samples: np.ndarray,
        *,
        language: str | None = None,
        transcript_mode: str = DEFAULT_TRANSCRIPT_MODE,
        align_words: bool = False,
        max_new_tokens: int = 1024,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        lang_code, supported = resolve_language(language)
        if not supported:
            raise ValueError(f"Unsupported Cohere Transcribe 2.0 language: {language!r}")
        mode = normalize_transcript_mode(transcript_mode)
        wav_t = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32))
        chunk_specs = _split_audio_chunks_energy_with_offsets(
            wav_t,
            sampling_rate=self.cfg.sampling_rate,
            max_audio_clip_s=self.cfg.max_audio_clip_s,
            overlap_chunk_second=self.cfg.overlap_chunk_second,
            min_energy_window_samples=self.cfg.min_energy_window_samples,
        )
        prompt_ids = self._build_decoder_prompt_ids(lang_code, mode)
        want_align = bool(align_words and self.module.alignment_head is not None and self.alignment_tokenizer is not None)

        with self._state_lock:
            self._active_requests += 1
        try:
            chunk_texts: list[str] = []
            all_words: list[dict[str, Any]] = []
            out_chunks: list[dict[str, Any]] = []
            with self._lock:
                if self._sleeping:
                    raise RuntimeError("CohereTranscribeRunner is sleeping; wake_up() before inference")
                for b0 in range(0, len(chunk_specs), self.max_batch_size):
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    sub_specs = chunk_specs[b0 : b0 + self.max_batch_size]
                    sub_wavs = [c for c, _s, _e in sub_specs]
                    feats, mask = self._extract_features(sub_wavs)
                    seqs, align_out = self._generate_batch(
                        feats,
                        mask,
                        prompt_ids,
                        max_new_tokens=max_new_tokens,
                        return_alignment=want_align,
                    )
                    valid_lens = mask.sum(-1).tolist()
                    for local_i, ids in enumerate(seqs):
                        c_text = self.decode_fn(ids).strip()
                        chunk_texts.append(c_text)
                        _, c_start, c_end = sub_specs[local_i]
                        c_words: list[dict[str, Any]] = []
                        if want_align and align_out is not None and c_text:
                            ts_logits, wb_logits = align_out
                            raw_chunks = self._align_row_words(
                                c_text,
                                lang_code,
                                ts_logits[local_i],
                                wb_logits[local_i] if wb_logits is not None else None,
                                int(valid_lens[local_i]),
                            )
                            c_words = normalize_word_chunks(raw_chunks, offset=c_start, duration_limit=c_end)
                            all_words.extend(c_words)
                        if align_words:
                            out_chunks.append({
                                "start": round(c_start, 3),
                                "end": round(c_end, 3),
                                "text": c_text,
                                "words": c_words,
                            })
            with self._state_lock:
                self._total_transcriptions += 1
            res: dict[str, Any] = {
                "text": join_chunk_texts(chunk_texts, lang_code),
                "language": lang_code or "",
                "transcript_mode": mode,
            }
            if align_words:
                res["words"] = all_words
                res["chunks"] = out_chunks
            return res
        finally:
            with self._state_lock:
                self._active_requests = max(0, self._active_requests - 1)

    def transcribe_http(
        self,
        *,
        audio_bytes: bytes | None = None,
        audio_path: Path | None = None,
        clips: list[dict[str, Any]] | None = None,
        language: str | None = None,
        transcript_mode: str = DEFAULT_TRANSCRIPT_MODE,
        align_words: bool = False,
        max_new_tokens: int = 1024,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        if clips is not None:
            out_clips: list[dict[str, Any]] = []
            for clip in clips:
                if cancel_event is not None and cancel_event.is_set():
                    break
                raw = clip.get("audio_bytes")
                if raw is None and clip.get("audio_path"):
                    raw = Path(clip["audio_path"]).read_bytes()
                if not raw:
                    empty: dict[str, Any] = {"text": "", "language": ""}
                    if align_words or clip.get("align_words"):
                        empty["words"] = []
                        empty["chunks"] = []
                    out_clips.append(empty)
                    continue
                samples, _dur = decode_audio_to_mono_16k(raw)
                out_clips.append(
                    self.transcribe_waveform(
                        samples,
                        language=clip.get("language", language),
                        transcript_mode=str(clip.get("transcript_mode", transcript_mode) or DEFAULT_TRANSCRIPT_MODE),
                        align_words=bool(clip.get("align_words", align_words)),
                        max_new_tokens=int(clip.get("max_new_tokens", max_new_tokens)),
                        cancel_event=cancel_event,
                    )
                )
            return {"clips": out_clips, "text": "\n".join(c["text"] for c in out_clips if c.get("text"))}

        raw = audio_bytes
        if raw is None and audio_path is not None:
            raw = Path(audio_path).read_bytes()
        if not raw:
            raise ValueError("Missing audio input for Cohere Transcribe 2.0")
        samples, _dur = decode_audio_to_mono_16k(raw)
        return self.transcribe_waveform(
            samples,
            language=language,
            transcript_mode=transcript_mode,
            align_words=align_words,
            max_new_tokens=max_new_tokens,
            cancel_event=cancel_event,
        )


__all__ = [
    "CohereAsrV2Config",
    "CohereAsrV2Module",
    "CohereTranscribeRunner",
    "DEFAULT_COHERE_TRANSCRIBE_MODEL_ID",
    "place_word_boundaries",
]
