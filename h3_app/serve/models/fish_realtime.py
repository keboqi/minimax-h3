"""Native PyTorch + Triton `Fish Audio Realtime1-Mini` (`Thinker` + `ATD`) runner (`h3_app.serve.models.fish_realtime`).

Implements bit-exact numerical parity with `fishaudio/realtime1-mini-thinker` (`ef956067ef3e`)
and `fishaudio/realtime1-mini-atd` (`86d58f08907d`) with zero `sglang_omni`, `transformers`,
or dynamic `trust_checkpoint_code` imports:
- `FishLogMelFrontend`: `16 kHz` `center=False` Slaney area-normalized `log10` mel spectrogram
  (`(clamp(log10(clamp(mel, 1e-10)), min=-6.558402478694916) + 4.0) / 4.0`).
- `FishCausalAudioEncoder`: 100-frame block packing (`13` tokens / 100 mel frames), 3-stage
  `stride=2` `Conv2d` + exact `GELU` stem, 32-layer `LayerNorm` + interleaved-RoPE + `[255, 0]`
  past-only sliding-window causal transformer, and 2-layer `GELU` MLP projector.
- `_FishQwen35Backbone`: shared Qwen3.5 hybrid backbone supporting both 32-layer dense ATD
  and 40-layer sparse-MoE Thinker (`Gemma (1+w)` RMSNorm everywhere except unit-centered
  `linear_attn.norm`, per-head `[Q(256), Gate(256)]` in `q_proj`, NeoX partial 64-dim RoPE
  `theta=1e7`, 3D stacked `[gate; up]` top-8 routed experts + sigmoid-gated shared expert).
- `TwoChunkAggregator` -> `TurnStateMachine` -> `SessionResetPolicy` ATD decode chain +
  4-chunk silence preroll + `[35:39]` 300-frame mel window scatter.
- Continuous batching Thinker scheduler (`/v1/chat/completions` JSON & SSE streaming,
  `640`-sample right-pad + `13`-token `<|audio_start|><|audio_pad|>...<|audio_end|>` scatter at
  `248076`, optional in-process synthesis via co-resident `S2ProModelRunner`, and `<0.5s`
  pinned-RAM `sleep()` & `wake_up()`).
"""

from __future__ import annotations

import base64
import collections
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Callable, Iterator
import uuid

import numpy as np
import torch
import torch.nn.functional as F

from ..codecs.modded_dac import decode_audio_bytes_mono
from ..io import PinnedBulkLoader
from ..kernels.linear_attn import gdn_decode_step, gdn_prefill_slot
from ..kernels.moe import bf16_moe_forward, dequantize_nvfp4_reference, nvfp4_moe_forward, route_topk_renorm
from ..kernels.norm_rope import apply_partial_rope, build_rope_cache, gemma_rms_norm
from ..kernels.paged_attn import (
    PAGE_SIZE,
    gather_paged_kv,
    paged_gqa_decode,
    paged_kv_write_decode,
    paged_kv_write_prefill,
)
from ..kernels.sampling import sample_top_k_top_p_gpu
from ..memory import (
    EngineOverloadedError,
    HybridRecurrentPool,
    ModelSupervisor,
    PagedKVPool,
    offload_tensor_refs_to_cpu,
    restore_tensor_refs_to_device,
)

FISH_SAMPLE_RATE = 16000
FISH_IM_START_ID = 248045
FISH_IM_END_ID = 248046
FISH_AUDIO_START_ID = 248070
FISH_AUDIO_END_ID = 248071
FISH_AUDIO_PAD_ID = 248076

TURN_TOKEN_ORDER: tuple[str, ...] = (
    "<|background_user_silent|>",   # 0 (252230)
    "<|background_user_speak|>",    # 1 (252221)
    "<|background_third_party|>",   # 2 (252231)
    "<|user_turn_taken|>",          # 3 (252232)
    "<|user_backchannel|>",         # 4 (252227)
    "<|user_turn_end_eager|>",      # 5 (252233)
    "<|user_turn_resumed|>",        # 6 (252234)
    "<|user_turn_end|>",            # 7 (252229)
)
DEFAULT_TURN_TOKEN_IDS: tuple[int, ...] = (252230, 252221, 252231, 252232, 252227, 252233, 252234, 252229)
BACKGROUND_TOKENS: frozenset[str] = frozenset(TURN_TOKEN_ORDER[:3])
EVENT_INDICES: tuple[int, ...] = (3, 4, 5, 6, 7)
VOICE_TOKENS: frozenset[str] = frozenset(
    {
        "<|background_user_speak|>",
        "<|user_turn_taken|>",
        "<|user_turn_resumed|>",
        "<|user_backchannel|>",
    }
)
CLASS_BACKGROUND: dict[str, str] = {
    "<|user_turn_end|>": "<|background_user_silent|>",
    "<|user_turn_end_eager|>": "<|background_user_silent|>",
    "<|user_turn_taken|>": "<|background_user_speak|>",
    "<|user_turn_resumed|>": "<|background_user_speak|>",
    "<|user_backchannel|>": "<|background_user_speak|>",
}


# ---------------------------------------------------------------------------
# 1. Shared Slaney `center=False` Log10-Mel Frontend & Causal Audio Encoder
# ---------------------------------------------------------------------------


def build_slaney_mel_filterbank(
    *,
    sample_rate: int = 16000,
    n_fft: int = 400,
    n_mels: int = 128,
    f_min: float = 0.0,
    f_max: float | None = None,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Build exact Slaney area-normalized mel filterbank `[n_fft // 2 + 1, n_mels]` in `float32`."""
    eff_fmax = float(f_max) if f_max is not None else float(sample_rate) / 2.0
    n_freqs = n_fft // 2 + 1
    all_freqs = torch.linspace(0.0, float(sample_rate) / 2.0, n_freqs, dtype=torch.float64)

    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp  # 15.0
    logstep = math.log(6.4) / 27.0

    def _hz_to_mel(hz: float) -> float:
        if hz < min_log_hz:
            return hz / f_sp
        return min_log_mel + math.log(hz / min_log_hz) / logstep

    m_pts = torch.linspace(_hz_to_mel(float(f_min)), _hz_to_mel(eff_fmax), n_mels + 2, dtype=torch.float64)
    f_pts = torch.where(
        m_pts < min_log_mel,
        f_sp * m_pts,
        min_log_hz * torch.exp(logstep * (m_pts - min_log_mel)),
    )

    f_diff = f_pts[1:] - f_pts[:-1]  # [n_mels + 1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)  # [n_freqs, n_mels + 2]
    down_slopes = (-slopes[:, :-2]) / f_diff[:-1].unsqueeze(0)
    up_slopes = slopes[:, 2:] / f_diff[1:].unsqueeze(0)
    fb = torch.maximum(torch.zeros_like(down_slopes), torch.minimum(down_slopes, up_slopes))
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    fb = fb * enorm.unsqueeze(0)
    return fb.to(device=device, dtype=torch.float32).contiguous()


class FishLogMelFrontend:
    """Pure-PyTorch `center=False` Slaney `log10` mel extractor (`audio_mel.py`)."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        n_fft: int = 400,
        win_length: int = 400,
        hop_length: int = 160,
        n_mels: int = 128,
        f_min: float = 0.0,
        f_max: float = 8000.0,
        floor: float = -6.558402478694916,
        norm_offset: float = 4.0,
        norm_scale: float = 4.0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.win_length = int(win_length)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        self.floor = float(floor)
        self.norm_offset = float(norm_offset)
        self.norm_scale = float(norm_scale)
        self.fb = build_slaney_mel_filterbank(
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            n_mels=self.n_mels,
            f_min=f_min,
            f_max=f_max,
            device=self.device,
        )
        self.window = torch.hann_window(self.win_length, periodic=True, dtype=torch.float32, device=self.device)

    def weight_refs(self) -> list[tuple[Any, str]]:
        return [(self, "fb"), (self, "window")]

    def raw_log10_mel(self, pcm_1d: torch.Tensor) -> torch.Tensor:
        """Compute unnormalized `log10` mel `[n_mels, F]` (`F = (N - win_length) // hop_length + 1`)."""
        x = pcm_1d.to(device=self.device, dtype=torch.float32).reshape(-1)
        if int(x.numel()) < self.win_length:
            x = F.pad(x, (0, self.win_length - int(x.numel())))
        stft = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=False,
            return_complex=True,
        )
        power = stft.abs().pow(2)  # [n_freqs, F]
        mel = self.fb.T @ power  # [n_mels, F]
        return torch.clamp(mel, min=1e-10).log10()

    def normalize(self, raw_log10: torch.Tensor) -> torch.Tensor:
        return (torch.clamp(raw_log10, min=self.floor) + self.norm_offset) / self.norm_scale

    def __call__(self, pcm_1d: torch.Tensor) -> torch.Tensor:
        return self.normalize(self.raw_log10_mel(pcm_1d))


def _cnn_3x_len(frames: int) -> int:
    f1 = (frames - 1) // 2 + 1
    f2 = (f1 - 1) // 2 + 1
    return (f2 - 1) // 2 + 1


def get_feat_extract_output_lengths(mel_frames: int, *, block_window: int = 100) -> int:
    """Exact token count produced by 100-frame `Conv2d` stem (`100 -> 13`, `300 -> 39`, `4 -> 1`)."""
    if mel_frames <= 0:
        return 0
    per_full = _cnn_3x_len(block_window)
    leave = mel_frames % block_window
    return _cnn_3x_len(leave) + (mel_frames // block_window) * per_full


@dataclass
class _FishAudioEncLayerWeights:
    attn_ln_w: torch.Tensor
    attn_ln_b: torch.Tensor
    q_w: torch.Tensor
    q_b: torch.Tensor
    k_w: torch.Tensor
    k_b: torch.Tensor
    v_w: torch.Tensor
    v_b: torch.Tensor
    out_w: torch.Tensor
    out_b: torch.Tensor
    ffn_ln_w: torch.Tensor
    ffn_ln_b: torch.Tensor
    fc1_w: torch.Tensor
    fc1_b: torch.Tensor
    fc2_w: torch.Tensor
    fc2_b: torch.Tensor


class FishCausalAudioEncoder:
    """32-layer causal `[255, 0]` sliding-window interleaved-RoPE audio encoder (`FishAtdAudioEncoder`)."""

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        d_model: int,
        n_heads: int,
        n_window: int,
        window_left: int,
        rope_base: float,
        conv1_w: torch.Tensor,
        conv1_b: torch.Tensor,
        conv2_w: torch.Tensor,
        conv2_b: torch.Tensor,
        conv3_w: torch.Tensor,
        conv3_b: torch.Tensor,
        conv_out_w: torch.Tensor,
        layers: list[_FishAudioEncLayerWeights],
        ln_post_w: torch.Tensor,
        ln_post_b: torch.Tensor,
        proj1_w: torch.Tensor,
        proj1_b: torch.Tensor,
        proj2_w: torch.Tensor,
        proj2_b: torch.Tensor,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.n_window = int(n_window)
        self.block_window = 2 * self.n_window
        self.window_left = int(window_left)
        self.rope_base = float(rope_base)
        self.output_dim = int(proj2_w.shape[0])

        self.conv1_w = conv1_w
        self.conv1_b = conv1_b
        self.conv2_w = conv2_w
        self.conv2_b = conv2_b
        self.conv3_w = conv3_w
        self.conv3_b = conv3_b
        self.conv_out_w = conv_out_w
        self.layers = layers
        self.ln_post_w = ln_post_w
        self.ln_post_b = ln_post_b
        self.proj1_w = proj1_w
        self.proj1_b = proj1_b
        self.proj2_w = proj2_w
        self.proj2_b = proj2_b

        self.rope_cos, self.rope_sin = self._build_interleaved_cache(2048)

    def _build_interleaved_cache(self, max_pos: int) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (
            self.rope_base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=self.device) / float(self.head_dim))
        )
        pos = torch.arange(max_pos, dtype=torch.float32, device=self.device)
        angles = torch.outer(pos, inv_freq)
        # Upstream caches `freqs_cis` in `BF16` (`self.dtype`), rotates in `FP32`, and casts back to `self.dtype`!
        return torch.cos(angles).to(self.dtype), torch.sin(angles).to(self.dtype)

    def rebuild_rope(self, min_len: int = 2048) -> None:
        self.rope_cos, self.rope_sin = self._build_interleaved_cache(max(2048, int(min_len)))

    def weight_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            (self, "conv1_w"),
            (self, "conv1_b"),
            (self, "conv2_w"),
            (self, "conv2_b"),
            (self, "conv3_w"),
            (self, "conv3_b"),
            (self, "conv_out_w"),
            (self, "ln_post_w"),
            (self, "ln_post_b"),
            (self, "proj1_w"),
            (self, "proj1_b"),
            (self, "proj2_w"),
            (self, "proj2_b"),
            (self, "rope_cos"),
            (self, "rope_sin"),
        ]
        for lw in self.layers:
            refs.extend(
                (lw, a)
                for a in (
                    "attn_ln_w",
                    "attn_ln_b",
                    "q_w",
                    "q_b",
                    "k_w",
                    "k_b",
                    "v_w",
                    "v_b",
                    "out_w",
                    "out_b",
                    "ffn_ln_w",
                    "ffn_ln_b",
                    "fc1_w",
                    "fc1_b",
                    "fc2_w",
                    "fc2_b",
                )
            )
        return refs

    @classmethod
    def from_weights(
        cls,
        raw: dict[str, torch.Tensor],
        ecfg: dict[str, Any],
        *,
        device: torch.device,
        dtype: torch.dtype,
        prefix: str = "audio_encoder.",
    ) -> "FishCausalAudioEncoder":
        d_model = int(ecfg.get("d_model", 1280))
        n_heads = int(ecfg.get("encoder_attention_heads", 20))
        n_layers = int(ecfg.get("encoder_layers", 32))
        n_window = int(ecfg.get("n_window", 50))
        win_pair = ecfg.get("attention_window_size") or [255, 0]
        win_left = int(win_pair[0])
        rope_base = float(ecfg.get("rope_base", 10000.0))

        layers: list[_FishAudioEncLayerWeights] = []
        for i in range(n_layers):
            lp = f"{prefix}layers.{i}"
            layers.append(
                _FishAudioEncLayerWeights(
                    attn_ln_w=raw.pop(f"{lp}.self_attn_layer_norm.weight"),
                    attn_ln_b=raw.pop(f"{lp}.self_attn_layer_norm.bias"),
                    q_w=raw.pop(f"{lp}.self_attn.q_proj.weight"),
                    q_b=raw.pop(f"{lp}.self_attn.q_proj.bias"),
                    k_w=raw.pop(f"{lp}.self_attn.k_proj.weight"),
                    k_b=raw.pop(f"{lp}.self_attn.k_proj.bias"),
                    v_w=raw.pop(f"{lp}.self_attn.v_proj.weight"),
                    v_b=raw.pop(f"{lp}.self_attn.v_proj.bias"),
                    out_w=raw.pop(f"{lp}.self_attn.out_proj.weight"),
                    out_b=raw.pop(f"{lp}.self_attn.out_proj.bias"),
                    ffn_ln_w=raw.pop(f"{lp}.final_layer_norm.weight"),
                    ffn_ln_b=raw.pop(f"{lp}.final_layer_norm.bias"),
                    fc1_w=raw.pop(f"{lp}.fc1.weight"),
                    fc1_b=raw.pop(f"{lp}.fc1.bias"),
                    fc2_w=raw.pop(f"{lp}.fc2.weight"),
                    fc2_b=raw.pop(f"{lp}.fc2.bias"),
                )
            )

        return cls(
            device=device,
            dtype=dtype,
            d_model=d_model,
            n_heads=n_heads,
            n_window=n_window,
            window_left=win_left,
            rope_base=rope_base,
            conv1_w=raw.pop(f"{prefix}conv2d1.weight"),
            conv1_b=raw.pop(f"{prefix}conv2d1.bias"),
            conv2_w=raw.pop(f"{prefix}conv2d2.weight"),
            conv2_b=raw.pop(f"{prefix}conv2d2.bias"),
            conv3_w=raw.pop(f"{prefix}conv2d3.weight"),
            conv3_b=raw.pop(f"{prefix}conv2d3.bias"),
            conv_out_w=raw.pop(f"{prefix}conv_out.weight"),
            layers=layers,
            ln_post_w=raw.pop(f"{prefix}ln_post.weight"),
            ln_post_b=raw.pop(f"{prefix}ln_post.bias"),
            proj1_w=raw.pop(f"{prefix}proj1.weight"),
            proj1_b=raw.pop(f"{prefix}proj1.bias"),
            proj2_w=raw.pop(f"{prefix}proj2.weight"),
            proj2_b=raw.pop(f"{prefix}proj2.bias"),
        )

    def _apply_interleaved_rope(self, x_thd: torch.Tensor, seq_len: int) -> torch.Tensor:
        if seq_len > self.rope_cos.shape[0]:
            self.rebuild_rope(seq_len + 512)
        cos = self.rope_cos[:seq_len].float().unsqueeze(1)  # [T, 1, D//2]
        sin = self.rope_sin[:seq_len].float().unsqueeze(1)
        xf = x_thd.float()
        x0, x1 = xf[..., 0::2], xf[..., 1::2]
        o0 = x0 * cos - x1 * sin
        o1 = x0 * sin + x1 * cos
        return torch.stack((o0, o1), dim=-1).flatten(-2).to(self.dtype)

    @torch.inference_mode()
    def encode_mel(self, norm_mel: torch.Tensor) -> torch.Tensor:
        """Encode normalized mel `[n_mels, L]` -> `[N_tok, output_dim]` in `self.dtype`."""
        mel = norm_mel.to(device=self.device, dtype=self.dtype)
        n_mels, total_frames = mel.shape
        if total_frames <= 0:
            return torch.zeros((0, self.output_dim), dtype=self.dtype, device=self.device)

        blk_w = self.block_window
        num_blocks = (total_frames + blk_w - 1) // blk_w
        pad_width = min(total_frames, blk_w)
        padded = torch.zeros((num_blocks, 1, n_mels, pad_width), dtype=self.dtype, device=self.device)
        blk_valid_tokens: list[int] = []
        for b_idx in range(num_blocks):
            s0 = b_idx * blk_w
            s1 = min(total_frames, s0 + blk_w)
            blen = s1 - s0
            padded[b_idx, 0, :, :blen] = mel[:, s0:s1]
            blk_valid_tokens.append(_cnn_3x_len(blen))

        # 3-stage stride-2 Conv2d stem (batched in chunks of <= 500 blocks)
        stem_outs: list[torch.Tensor] = []
        for c0 in range(0, num_blocks, 500):
            x = padded[c0 : c0 + 500]
            x = F.gelu(F.conv2d(x, self.conv1_w, self.conv1_b, stride=2, padding=1))
            x = F.gelu(F.conv2d(x, self.conv2_w, self.conv2_b, stride=2, padding=1))
            x = F.gelu(F.conv2d(x, self.conv3_w, self.conv3_b, stride=2, padding=1))
            # (B_blk, C, Freq_out, T_blk) -> (B_blk, T_blk, C * Freq_out)
            b_cur, ch_out, f_out, t_out = x.shape
            flat = x.permute(0, 3, 1, 2).reshape(b_cur, t_out, ch_out * f_out)
            stem_outs.append(F.linear(flat, self.conv_out_w))
        all_stem = torch.cat(stem_outs, dim=0)  # [num_blocks, T_blk, d_model]

        packed_parts = [all_stem[b_idx, : blk_valid_tokens[b_idx]] for b_idx in range(num_blocks)]
        h = torch.cat(packed_parts, dim=0)  # [N_tok, d_model]
        n_tok = int(h.shape[0])

        # Past-only causal sliding window `[window_left, 0]`: `max(0, t - window_left) <= s <= t`
        pos = torch.arange(n_tok, device=self.device)
        diff = pos[:, None] - pos[None, :]  # t - s
        allow = (diff >= 0) & (diff <= self.window_left)
        attn_mask = torch.where(
            allow,
            torch.zeros((n_tok, n_tok), dtype=self.dtype, device=self.device),
            torch.full((n_tok, n_tok), float("-inf"), dtype=self.dtype, device=self.device),
        )

        for lw in self.layers:
            ln1 = F.layer_norm(h.float(), (self.d_model,), lw.attn_ln_w.float(), lw.attn_ln_b.float(), eps=1e-5).to(
                self.dtype
            )
            q = F.linear(ln1, lw.q_w, lw.q_b).view(n_tok, self.n_heads, self.head_dim)
            k = F.linear(ln1, lw.k_w, lw.k_b).view(n_tok, self.n_heads, self.head_dim)
            v = F.linear(ln1, lw.v_w, lw.v_b).view(n_tok, self.n_heads, self.head_dim)
            qr = self._apply_interleaved_rope(q, n_tok).transpose(0, 1).unsqueeze(0)
            kr = self._apply_interleaved_rope(k, n_tok).transpose(0, 1).unsqueeze(0)
            vh = v.transpose(0, 1).unsqueeze(0)
            ao = F.scaled_dot_product_attention(qr, kr, vh, attn_mask=attn_mask, dropout_p=0.0)
            ao_flat = ao.squeeze(0).transpose(0, 1).reshape(n_tok, self.d_model)
            h = (h.float() + F.linear(ao_flat, lw.out_w, lw.out_b).float()).to(self.dtype)

            ln2 = F.layer_norm(h.float(), (self.d_model,), lw.ffn_ln_w.float(), lw.ffn_ln_b.float(), eps=1e-5).to(
                self.dtype
            )
            ffn = F.linear(F.gelu(F.linear(ln2, lw.fc1_w, lw.fc1_b)), lw.fc2_w, lw.fc2_b)
            h = (h.float() + ffn.float()).to(self.dtype)

        post = F.layer_norm(h.float(), (self.d_model,), self.ln_post_w.float(), self.ln_post_b.float(), eps=1e-5).to(
            self.dtype
        )
        return F.linear(F.gelu(F.linear(post, self.proj1_w, self.proj1_b)), self.proj2_w, self.proj2_b)


# ---------------------------------------------------------------------------
# 2. Exact ATD Decode Chain (`TwoChunkAggregator` -> `TurnStateMachine` -> `SessionResetPolicy`)
# ---------------------------------------------------------------------------


class TwoChunkAggregator:
    """Stage 1 of `decode_chain.py`: 2-chunk sliding probability sum with cooldown & voice re-arm."""

    def __init__(
        self,
        *,
        theta: float = 0.6,
        theta_ev: float = 0.2,
        tol: int = 2,
        voice_rearm: tuple[str, ...] = ("<|user_turn_end_eager|>",),
    ) -> None:
        self.theta = float(theta)
        self.theta_ev = float(theta_ev)
        self.tol = int(tol)
        self.voice_rearm = frozenset(voice_rearm)
        self.reset()

    def reset(self) -> None:
        self.k = 0
        self.prev_probs: list[float] | None = None
        self.anchor: dict[int, int | None] = {e: None for e in EVENT_INDICES}
        self.ref: dict[int, int] = {e: 0 for e in EVENT_INDICES}
        self.voice_since: dict[int, bool] = {e: False for e in EVENT_INDICES}

    def _is_open(self, e_idx: int, k: int) -> bool:
        anc = self.anchor[e_idx]
        if anc is None or (k - self.ref[e_idx]) > self.tol:
            return False
        name = TURN_TOKEN_ORDER[e_idx]
        if name in self.voice_rearm and self.voice_since[e_idx]:
            return False
        return True

    def step(self, raw_token: str, probs: list[float]) -> str:
        out = CLASS_BACKGROUND.get(raw_token, raw_token)
        k = self.k
        cands: list[tuple[float, float, int]] = []
        for e_idx in EVENT_INDICES:
            score = float(probs[e_idx]) + (float(self.prev_probs[e_idx]) if self.prev_probs is not None else 0.0)
            is_open = self._is_open(e_idx, k)
            if score >= self.theta and not is_open:
                cands.append((score, float(probs[e_idx]), e_idx))
            elif is_open and float(probs[e_idx]) >= self.theta_ev:
                self.ref[e_idx] = k

        if cands:
            chosen = max(cands)[2]
            out = TURN_TOKEN_ORDER[chosen]
            self.anchor[chosen] = k
            self.ref[chosen] = k
            self.voice_since[chosen] = False

        if out in VOICE_TOKENS:
            for e_idx in EVENT_INDICES:
                anc = self.anchor[e_idx]
                if anc is not None and k > anc:
                    self.voice_since[e_idx] = True

        self.prev_probs = list(probs)
        self.k += 1
        return out


class TurnStateMachine:
    """Stage 2 of `decode_chain.py`: turn-ownership & eager-confirmation FSM."""

    SILENT = "<|background_user_silent|>"
    SPEAK = "<|background_user_speak|>"
    TAKEN = "<|user_turn_taken|>"
    BACKCHANNEL = "<|user_backchannel|>"
    EAGER = "<|user_turn_end_eager|>"
    RESUMED = "<|user_turn_resumed|>"
    TURN_END = "<|user_turn_end|>"

    def __init__(
        self,
        *,
        k_confirm: int = 2,
        confirm_extra_chunks: int = 1,
        max_silent_chunks: int = 6,
    ) -> None:
        self.confirm_limit = int(k_confirm) + int(confirm_extra_chunks)
        self.max_silent_chunks = int(max_silent_chunks)
        self.reset()

    def _commit(self) -> None:
        self.turn = False
        self.pending = False
        self.n_no_onset = 0
        self.n_since_eager = 0
        self.voice_since_commit = False

    def reset(self) -> None:
        self._commit()

    def step(self, agg_token: str) -> str:
        voice = agg_token in VOICE_TOKENS
        if voice:
            self.voice_since_commit = True

        if not self.turn:
            if agg_token == self.TAKEN:
                self.turn = True
                self.n_no_onset = 0
                return self.TAKEN
            if agg_token in (self.EAGER, self.TURN_END) and not self.voice_since_commit:
                return self.SILENT
            if agg_token == self.RESUMED:
                self.turn = True
                self.n_no_onset = 0
                return self.SPEAK
            if agg_token == self.EAGER:
                self.turn = True
                self.pending = True
                self.n_since_eager = 0
                return self.EAGER
            if agg_token == self.TURN_END:
                self._commit()
                return self.TURN_END
            return agg_token

        if self.pending:
            if voice:
                self.n_no_onset = 0
                self.pending = False
                return self.RESUMED
            if agg_token == self.TURN_END:
                self._commit()
                return self.TURN_END
            self.n_since_eager += 1
            self.n_no_onset += 1
            if self.n_since_eager >= self.confirm_limit:
                self._commit()
                return self.TURN_END
            if agg_token == self.EAGER:
                return self.SILENT
            return agg_token

        # `self.turn and not self.pending`
        if agg_token == self.EAGER:
            self.pending = True
            self.n_since_eager = 0
            return self.EAGER
        if agg_token in (self.TAKEN, self.BACKCHANNEL, self.RESUMED):
            self.n_no_onset = 0
            return self.SPEAK
        if agg_token == self.TURN_END:
            self._commit()
            return self.TURN_END
        if voice:
            self.n_no_onset = 0
            return self.SPEAK
        self.n_no_onset += 1
        if self.n_no_onset >= self.max_silent_chunks:
            self._commit()
            return self.TURN_END
        return agg_token


class SessionResetPolicy:
    """Stage 3 of `decode_chain.py`: quiet (`>906` chunks) and hard (`>=2000` chunks) context reset."""

    def __init__(
        self,
        *,
        soft_limit: int = 906,
        hard_limit: int = 2000,
        quiet_chunks: int = 6,
    ) -> None:
        self.soft_limit = int(soft_limit)
        self.hard_limit = int(hard_limit)
        self.quiet_chunks = int(quiet_chunks)
        self.ctx_chunks = 0
        self.n_no_onset = 0
        self.last_background = "<|background_user_silent|>"

    def observe(self, raw_token: str, decoded_token: str, *, in_turn: bool) -> str | None:
        if raw_token in BACKGROUND_TOKENS:
            self.last_background = raw_token
        if decoded_token in VOICE_TOKENS or decoded_token == TurnStateMachine.TURN_END:
            self.n_no_onset = 0
        else:
            self.n_no_onset += 1
        self.ctx_chunks += 1
        if self.ctx_chunks >= self.hard_limit:
            self.ctx_chunks = 0
            return "hard"
        if self.ctx_chunks > self.soft_limit and (not in_turn) and self.n_no_onset >= self.quiet_chunks:
            self.ctx_chunks = 0
            return "quiet"
        return None


# ---------------------------------------------------------------------------
# 3. Shared Hybrid Qwen3.5 Backbone (`ATD` Dense & `Thinker` Sparse MoE)
# ---------------------------------------------------------------------------


@dataclass
class _NVFP4Linear:
    """W4A16 NVFP4 linear projection (`compressed-tensors` or `modelopt`)."""

    packed: torch.Tensor       # [out, in // 2] uint8
    scale: torch.Tensor        # [out, in // 16] float8_e4m3fn
    global_scale: torch.Tensor # scalar float32 multiplier (1 / weight_global_scale for compressed-tensors)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = dequantize_nvfp4_reference(self.packed, self.scale, self.global_scale, out_dtype=x.dtype)
        return F.linear(x, w)

    def tensor_refs(self) -> list[tuple[Any, str]]:
        return [(self, "packed"), (self, "scale"), (self, "global_scale")]


def _nvfp4_global_mult(raw: dict[str, torch.Tensor], prefix: str) -> torch.Tensor:
    """Return scalar FP32 multiplier: `1 / weight_global_scale` (compressed-tensors) or `weight_scale_2` (ModelOpt)."""
    gs = raw.pop(f"{prefix}.weight_global_scale", None)
    if gs is not None:
        val = gs.float().reshape(())
        return (1.0 / val.clamp_min(1e-12)).to(dtype=torch.float32, device=val.device)
    s2 = raw.pop(f"{prefix}.weight_scale_2")
    return s2.float().reshape(())


def _take_dense_or_nvfp4(
    raw: dict[str, torch.Tensor],
    prefix: str,
) -> tuple[torch.Tensor | None, _NVFP4Linear | None]:
    """Pop either a dense `weight` tensor or an NVFP4 `(weight_packed, weight_scale, global_scale)` projection."""
    if f"{prefix}.weight_packed" in raw:
        raw.pop(f"{prefix}.input_global_scale", None)
        return None, _NVFP4Linear(
            packed=raw.pop(f"{prefix}.weight_packed"),
            scale=raw.pop(f"{prefix}.weight_scale"),
            global_scale=_nvfp4_global_mult(raw, prefix),
        )
    return raw.pop(f"{prefix}.weight"), None


def _lin_or_nvfp4(x: torch.Tensor, w: torch.Tensor | None, q: _NVFP4Linear | None) -> torch.Tensor:
    if q is not None:
        return q.forward(x)
    assert w is not None
    return F.linear(x, w)


@dataclass
class _FishQwen35LayerWeights:
    layer_idx: int
    is_full_attn: bool
    is_moe: bool
    attn_ord: int
    gdn_ord: int
    in_norm_w: torch.Tensor
    post_norm_w: torch.Tensor
    # Full-attention (`is_full_attn == True`)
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
    # Linear-attention (`is_full_attn == False`)
    in_qkv_w: torch.Tensor | None = None
    in_z_w: torch.Tensor | None = None
    in_b_w: torch.Tensor | None = None
    in_a_w: torch.Tensor | None = None
    conv1d_w: torch.Tensor | None = None
    g_decay: torch.Tensor | None = None
    dt_bias: torch.Tensor | None = None
    gdn_norm_w: torch.Tensor | None = None
    gdn_out_w: torch.Tensor | None = None
    # Dense FFN (`is_moe == False`, ATD)
    gate_proj_w: torch.Tensor | None = None
    up_proj_w: torch.Tensor | None = None
    down_proj_w: torch.Tensor | None = None
    # Sparse MoE + Gated Shared Expert (`is_moe == True`, Thinker)
    router_w: torch.Tensor | None = None
    experts_gate_up: torch.Tensor | None = None
    experts_down: torch.Tensor | None = None
    # Stacked NVFP4 routed experts (`compressed-tensors` `nvfp4-pack-quantized`)
    experts_w13_packed: torch.Tensor | None = None
    experts_w13_scale: torch.Tensor | None = None
    experts_w13_global: torch.Tensor | None = None
    experts_w2_packed: torch.Tensor | None = None
    experts_w2_scale: torch.Tensor | None = None
    experts_w2_global: torch.Tensor | None = None
    sh_gate_w: torch.Tensor | None = None
    sh_up_w: torch.Tensor | None = None
    sh_down_w: torch.Tensor | None = None
    sh_gate_nvfp4: _NVFP4Linear | None = None
    sh_up_nvfp4: _NVFP4Linear | None = None
    sh_down_nvfp4: _NVFP4Linear | None = None
    sh_gate_scalar_w: torch.Tensor | None = None


class _FishQwen35Backbone:
    """Shared Qwen3.5 hybrid GDN + gated-GQA backbone for ATD (32L dense) and Thinker (40L MoE)."""

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        embed_w: torch.Tensor,
        final_norm_w: torch.Tensor,
        lm_head_w: torch.Tensor,
        layers: list[_FishQwen35LayerWeights],
        kv_pool: PagedKVPool,
        recurrent_pool: HybridRecurrentPool,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rotary_dim: int,
        rope_theta: float,
        rms_norm_eps: float,
        lin_key_heads: int,
        lin_val_heads: int,
        lin_head_dim: int,
        moe_topk: int,
        max_streams: int,
        max_seq_len: int,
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
        self.rms_norm_eps = float(rms_norm_eps)
        self.lin_key_heads = int(lin_key_heads)
        self.lin_val_heads = int(lin_val_heads)
        self.lin_head_dim = int(lin_head_dim)
        self.moe_topk = int(moe_topk)
        self.max_streams = int(max_streams)
        self.max_seq_len = int(max_seq_len)

        self.rope_cos, self.rope_sin = build_rope_cache(
            self.max_seq_len + 64,
            self.rotary_dim,
            self.rope_theta,
            self.device,
            dtype=self.dtype,
        )
        max_splits = 32
        self._splitk_o = torch.empty(
            (self.max_streams, self.num_heads, max_splits, self.head_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self._splitk_lse = torch.empty(
            (self.max_streams, self.num_heads, max_splits),
            dtype=torch.float32,
            device=self.device,
        )

    def rebuild_rope(self, min_len: int | None = None) -> None:
        target = max(self.max_seq_len + 64, int(min_len or 0))
        self.rope_cos, self.rope_sin = build_rope_cache(
            target, self.rotary_dim, self.rope_theta, self.device, dtype=self.dtype
        )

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
                "q_proj_w",
                "k_proj_w",
                "v_proj_w",
                "o_proj_w",
                "q_norm_w",
                "k_norm_w",
                "in_qkv_w",
                "in_z_w",
                "in_b_w",
                "in_a_w",
                "conv1d_w",
                "g_decay",
                "dt_bias",
                "gdn_norm_w",
                "gdn_out_w",
                "gate_proj_w",
                "up_proj_w",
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
                "sh_gate_w",
                "sh_up_w",
                "sh_down_w",
                "sh_gate_scalar_w",
            ):
                if getattr(lw, attr) is not None:
                    refs.append((lw, attr))
            for q_attr in (
                "q_proj_nvfp4",
                "k_proj_nvfp4",
                "v_proj_nvfp4",
                "o_proj_nvfp4",
                "sh_gate_nvfp4",
                "sh_up_nvfp4",
                "sh_down_nvfp4",
            ):
                q_lin = getattr(lw, q_attr)
                if q_lin is not None:
                    refs.extend(q_lin.tensor_refs())
        return refs

    @classmethod
    def from_weights(
        cls,
        raw: dict[str, torch.Tensor],
        tcfg: dict[str, Any],
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_streams: int,
        max_seq_len: int,
        initial_kv_pages: int,
        prefix: str = "model.language_model.",
    ) -> "_FishQwen35Backbone":
        hidden = int(tcfg.get("hidden_size", 2048))
        n_layers = int(tcfg.get("num_hidden_layers", 40))
        n_heads = int(tcfg.get("num_attention_heads", 16))
        n_kv = int(tcfg.get("num_key_value_heads", 2))
        head_dim = int(tcfg.get("head_dim", 256))
        eps = float(tcfg.get("rms_norm_eps", 1e-6))

        rope_params = tcfg.get("rope_parameters") or {}
        partial_factor = float(rope_params.get("partial_rotary_factor", tcfg.get("partial_rotary_factor", 0.25)))
        rotary_dim = max(2, int(round(head_dim * partial_factor)))
        rope_theta = float(rope_params.get("rope_theta", tcfg.get("rope_theta", 10_000_000.0)))

        lin_kh = int(tcfg.get("linear_num_key_heads", 16))
        lin_vh = int(tcfg.get("linear_num_value_heads", 32))
        lin_hd = int(tcfg.get("linear_key_head_dim", 128))
        lin_conv_dim = 2 * lin_kh * lin_hd + lin_vh * lin_hd
        moe_topk = int(tcfg.get("num_experts_per_tok", 8))

        layer_types = tcfg.get("layer_types") or []
        mlp_types = tcfg.get("mlp_layer_types") or []

        embed_w = raw.pop(f"{prefix}embed_tokens.weight")
        final_norm_w = raw.pop(f"{prefix}norm.weight")
        lm_head_w = raw.pop("lm_head.weight", None)
        if lm_head_w is None:
            lm_head_w = embed_w

        layers: list[_FishQwen35LayerWeights] = []
        attn_ord = 0
        gdn_ord = 0
        for i in range(n_layers):
            lp = f"{prefix}layers.{i}"
            is_full = (
                (str(layer_types[i]).lower() == "full_attention")
                if i < len(layer_types)
                else ((i + 1) % 4 == 0)
            )
            is_moe = (
                (str(mlp_types[i]).lower() == "moe")
                if i < len(mlp_types)
                else (f"{lp}.mlp.gate.weight" in raw)
            )
            lw = _FishQwen35LayerWeights(
                layer_idx=i,
                is_full_attn=is_full,
                is_moe=is_moe,
                attn_ord=(attn_ord if is_full else -1),
                gdn_ord=(-1 if is_full else gdn_ord),
                in_norm_w=raw.pop(f"{lp}.input_layernorm.weight"),
                post_norm_w=raw.pop(f"{lp}.post_attention_layernorm.weight"),
            )
            if is_full:
                lw.q_proj_w, lw.q_proj_nvfp4 = _take_dense_or_nvfp4(raw, f"{lp}.self_attn.q_proj")
                lw.k_proj_w, lw.k_proj_nvfp4 = _take_dense_or_nvfp4(raw, f"{lp}.self_attn.k_proj")
                lw.v_proj_w, lw.v_proj_nvfp4 = _take_dense_or_nvfp4(raw, f"{lp}.self_attn.v_proj")
                lw.o_proj_w, lw.o_proj_nvfp4 = _take_dense_or_nvfp4(raw, f"{lp}.self_attn.o_proj")
                lw.q_norm_w = raw.pop(f"{lp}.self_attn.q_norm.weight")
                lw.k_norm_w = raw.pop(f"{lp}.self_attn.k_norm.weight")
                attn_ord += 1
            else:
                lw.in_qkv_w = raw.pop(f"{lp}.linear_attn.in_proj_qkv.weight")
                lw.in_z_w = raw.pop(f"{lp}.linear_attn.in_proj_z.weight")
                lw.in_b_w = raw.pop(f"{lp}.linear_attn.in_proj_b.weight")
                lw.in_a_w = raw.pop(f"{lp}.linear_attn.in_proj_a.weight")
                lw.conv1d_w = raw.pop(f"{lp}.linear_attn.conv1d.weight").squeeze(1).contiguous()
                a_log = raw.pop(f"{lp}.linear_attn.A_log")
                lw.g_decay = (-torch.exp(a_log.float())).contiguous()
                lw.dt_bias = raw.pop(f"{lp}.linear_attn.dt_bias").float().contiguous()
                lw.gdn_norm_w = raw.pop(f"{lp}.linear_attn.norm.weight")
                lw.gdn_out_w = raw.pop(f"{lp}.linear_attn.out_proj.weight")
                gdn_ord += 1

            if is_moe:
                lw.router_w = raw.pop(f"{lp}.mlp.gate.weight")
                if f"{lp}.mlp.experts.0.gate_proj.weight_packed" in raw:
                    num_ex = int(lw.router_w.shape[0])
                    g_p, g_s, g_g = [], [], []
                    u_p, u_s, u_g = [], [], []
                    d_p, d_s, d_g = [], [], []
                    for ei in range(num_ex):
                        ep = f"{lp}.mlp.experts.{ei}"
                        raw.pop(f"{ep}.gate_proj.input_global_scale", None)
                        raw.pop(f"{ep}.up_proj.input_global_scale", None)
                        raw.pop(f"{ep}.down_proj.input_global_scale", None)
                        g_p.append(raw.pop(f"{ep}.gate_proj.weight_packed"))
                        g_s.append(raw.pop(f"{ep}.gate_proj.weight_scale"))
                        g_g.append(_nvfp4_global_mult(raw, f"{ep}.gate_proj"))
                        u_p.append(raw.pop(f"{ep}.up_proj.weight_packed"))
                        u_s.append(raw.pop(f"{ep}.up_proj.weight_scale"))
                        u_g.append(_nvfp4_global_mult(raw, f"{ep}.up_proj"))
                        d_p.append(raw.pop(f"{ep}.down_proj.weight_packed"))
                        d_s.append(raw.pop(f"{ep}.down_proj.weight_scale"))
                        d_g.append(_nvfp4_global_mult(raw, f"{ep}.down_proj"))
                    # Interleave even=gate, odd=up along row dim to match `nvfp4_moe_forward(..., gate_first=True)`
                    gp_st = torch.stack(g_p, dim=0)
                    up_st = torch.stack(u_p, dim=0)
                    gs_st = torch.stack(g_s, dim=0)
                    us_st = torch.stack(u_s, dim=0)
                    lw.experts_w13_packed = torch.stack((gp_st, up_st), dim=2).reshape(
                        num_ex, 2 * gp_st.shape[1], gp_st.shape[2]
                    ).contiguous()
                    lw.experts_w13_scale = torch.stack((gs_st, us_st), dim=2).reshape(
                        num_ex, 2 * gs_st.shape[1], gs_st.shape[2]
                    ).contiguous()
                    lw.experts_w13_global = torch.stack(
                        (torch.stack(g_g, dim=0), torch.stack(u_g, dim=0)), dim=1
                    ).contiguous()
                    lw.experts_w2_packed = torch.stack(d_p, dim=0).contiguous()
                    lw.experts_w2_scale = torch.stack(d_s, dim=0).contiguous()
                    lw.experts_w2_global = torch.stack(d_g, dim=0).contiguous()
                else:
                    lw.experts_gate_up = raw.pop(f"{lp}.mlp.experts.gate_up_proj")
                    lw.experts_down = raw.pop(f"{lp}.mlp.experts.down_proj")
                lw.sh_gate_w, lw.sh_gate_nvfp4 = _take_dense_or_nvfp4(raw, f"{lp}.mlp.shared_expert.gate_proj")
                lw.sh_up_w, lw.sh_up_nvfp4 = _take_dense_or_nvfp4(raw, f"{lp}.mlp.shared_expert.up_proj")
                lw.sh_down_w, lw.sh_down_nvfp4 = _take_dense_or_nvfp4(raw, f"{lp}.mlp.shared_expert.down_proj")
                lw.sh_gate_scalar_w = raw.pop(f"{lp}.mlp.shared_expert_gate.weight")
            else:
                lw.gate_proj_w = raw.pop(f"{lp}.mlp.gate_proj.weight")
                lw.up_proj_w = raw.pop(f"{lp}.mlp.up_proj.weight")
                lw.down_proj_w = raw.pop(f"{lp}.mlp.down_proj.weight")
            layers.append(lw)

        eff_streams = max(1, int(max_streams))
        kv_pool = PagedKVPool(
            num_layers=max(1, attn_ord),
            num_kv_heads=n_kv,
            head_dim=head_dim,
            max_streams=eff_streams,
            max_context_tokens=int(max_seq_len),
            initial_pages=max(16, int(initial_kv_pages)),
            dtype=dtype,
            device=device,
        )
        rec_pool = HybridRecurrentPool(
            num_layers=max(1, gdn_ord),
            max_slots=eff_streams,
            conv_dim=lin_conv_dim,
            conv_kernel=4,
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
            rms_norm_eps=eps,
            lin_key_heads=lin_kh,
            lin_val_heads=lin_vh,
            lin_head_dim=lin_hd,
            moe_topk=moe_topk,
            max_streams=max(1, int(max_streams)),
            max_seq_len=int(max_seq_len),
        )

    def _ffn(self, lw: _FishQwen35LayerWeights, u: torch.Tensor) -> torch.Tensor:
        if not lw.is_moe:
            assert lw.gate_proj_w is not None and lw.up_proj_w is not None and lw.down_proj_w is not None
            return F.linear(F.silu(F.linear(u, lw.gate_proj_w)) * F.linear(u, lw.up_proj_w), lw.down_proj_w)

        assert lw.router_w is not None and lw.sh_gate_scalar_w is not None
        k_eff = min(self.moe_topk, int(lw.router_w.shape[0]))
        topk_ids, topk_weights = route_topk_renorm(F.linear(u, lw.router_w), k_eff)
        if lw.experts_w13_packed is not None:
            assert (
                lw.experts_w13_scale is not None
                and lw.experts_w13_global is not None
                and lw.experts_w2_packed is not None
                and lw.experts_w2_scale is not None
                and lw.experts_w2_global is not None
            )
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
            )
        else:
            assert lw.experts_gate_up is not None and lw.experts_down is not None
            routed = bf16_moe_forward(
                u,
                topk_ids,
                topk_weights,
                lw.experts_gate_up,
                lw.experts_down,
                interleaved=False,
                gate_first=True,
            )
        sh_gate = torch.sigmoid(F.linear(u, lw.sh_gate_scalar_w).float()).to(u.dtype)
        sh_h = F.silu(_lin_or_nvfp4(u, lw.sh_gate_w, lw.sh_gate_nvfp4)) * _lin_or_nvfp4(u, lw.sh_up_w, lw.sh_up_nvfp4)
        shared = sh_gate * _lin_or_nvfp4(sh_h, lw.sh_down_w, lw.sh_down_nvfp4)
        return (routed.float() + shared.float()).to(u.dtype)

    def prefill_slot(
        self,
        slot: int,
        x_in: torch.Tensor,
        *,
        start_pos: int = 0,
    ) -> torch.Tensor:
        """Prefill `x_in` `[T, hidden]` into `slot`, returning post-final-norm `[T, hidden]`."""
        seq_len = int(x_in.shape[0])
        if seq_len == 0:
            return torch.empty((0, self.hidden_size), dtype=self.dtype, device=self.device)
        end_pos = start_pos + seq_len
        if end_pos > self.rope_cos.shape[0]:
            self.rebuild_rope(end_pos + 256)

        if not self.kv_pool.ensure_slot_tokens(slot, end_pos):
            raise EngineOverloadedError("Fish Realtime PagedKVPool capacity exhausted during prefill")
        slot_pages = self.kv_pool.block_table[slot]
        pos = torch.arange(start_pos, end_pos, dtype=torch.int32, device=self.device)
        x = x_in.to(device=self.device, dtype=self.dtype)
        q_total = self.num_heads * self.head_dim
        assert self.kv_pool.k_pool is not None and self.kv_pool.v_pool is not None
        assert self.recurrent_pool.conv is not None and self.recurrent_pool.recurrent is not None

        for lw in self.layers:
            u = gemma_rms_norm(x, lw.in_norm_w, eps=self.rms_norm_eps)
            if lw.is_full_attn:
                assert lw.q_norm_w is not None and lw.k_norm_w is not None
                # Per-head `[Q(head_dim), Gate(head_dim)]` interleaving!
                qg = _lin_or_nvfp4(u, lw.q_proj_w, lw.q_proj_nvfp4).view(seq_len, self.num_heads, 2 * self.head_dim)
                q_raw, gate = qg.chunk(2, dim=-1)
                k_raw = _lin_or_nvfp4(u, lw.k_proj_w, lw.k_proj_nvfp4).view(seq_len, self.num_kv_heads, self.head_dim)
                v_raw = _lin_or_nvfp4(u, lw.v_proj_w, lw.v_proj_nvfp4).view(seq_len, self.num_kv_heads, self.head_dim).contiguous()

                qn = gemma_rms_norm(q_raw.contiguous(), lw.q_norm_w, eps=self.rms_norm_eps)
                kn = gemma_rms_norm(k_raw.contiguous(), lw.k_norm_w, eps=self.rms_norm_eps)
                qr = apply_partial_rope(qn, self.rope_cos, self.rope_sin, pos, self.rotary_dim, interleaved=False)
                kr = apply_partial_rope(kn, self.rope_cos, self.rope_sin, pos, self.rotary_dim, interleaved=False)

                k_pool = self.kv_pool.k_pool[lw.attn_ord]
                v_pool = self.kv_pool.v_pool[lw.attn_ord]
                paged_kv_write_prefill(k_pool, v_pool, kr, v_raw, slot_pages, start_pos=start_pos)

                if start_pos == 0:
                    k_full, v_full = kr, v_raw
                else:
                    k_full, v_full = gather_paged_kv(k_pool, v_pool, slot_pages, end_pos)

                if self.num_kv_heads != self.num_heads:
                    rep = self.num_heads // self.num_kv_heads
                    k_exp = k_full.repeat_interleave(rep, dim=1)
                    v_exp = v_full.repeat_interleave(rep, dim=1)
                else:
                    k_exp, v_exp = k_full, v_full

                qh = qr.transpose(0, 1).unsqueeze(0)
                kh = k_exp.transpose(0, 1).unsqueeze(0)
                vh = v_exp.transpose(0, 1).unsqueeze(0)
                if start_pos == 0:
                    ao = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, dropout_p=0.0)
                else:
                    q_p = torch.arange(start_pos, end_pos, device=self.device)[:, None]
                    k_p = torch.arange(0, end_pos, device=self.device)[None, :]
                    cmask = torch.where(
                        k_p <= q_p,
                        torch.zeros((seq_len, end_pos), dtype=self.dtype, device=self.device),
                        torch.full((seq_len, end_pos), float("-inf"), dtype=self.dtype, device=self.device),
                    )
                    ao = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=cmask, dropout_p=0.0)
                ao_flat = ao.squeeze(0).transpose(0, 1).reshape(seq_len, q_total)
                gated = (ao_flat.float() * torch.sigmoid(gate.reshape(seq_len, q_total).float())).to(self.dtype)
                attn_delta = _lin_or_nvfp4(gated, lw.o_proj_w, lw.o_proj_nvfp4)
            else:
                assert lw.in_qkv_w is not None and lw.in_z_w is not None and lw.in_b_w is not None and lw.in_a_w is not None
                assert lw.conv1d_w is not None and lw.g_decay is not None and lw.dt_bias is not None
                assert lw.gdn_norm_w is not None and lw.gdn_out_w is not None
                qkv = F.linear(u, lw.in_qkv_w)
                z = F.linear(u, lw.in_z_w)
                b_in = F.linear(u, lw.in_b_w)
                a_in = F.linear(u, lw.in_a_w)
                gdn_o = gdn_prefill_slot(
                    qkv,
                    z,
                    b_in,
                    a_in,
                    self.recurrent_pool.conv[lw.gdn_ord],
                    self.recurrent_pool.recurrent[lw.gdn_ord],
                    slot,
                    lw.conv1d_w,
                    lw.g_decay,
                    lw.dt_bias,
                    lw.gdn_norm_w,
                    num_key_heads=self.lin_key_heads,
                    num_value_heads=self.lin_val_heads,
                    head_dim=self.lin_head_dim,
                    eps=self.rms_norm_eps,
                )
                attn_delta = F.linear(gdn_o, lw.gdn_out_w)

            x = (x.float() + attn_delta.float()).to(self.dtype)
            u_ffn = gemma_rms_norm(x, lw.post_norm_w, eps=self.rms_norm_eps)
            ffn_delta = self._ffn(lw, u_ffn)
            x = (x.float() + ffn_delta.float()).to(self.dtype)

        return gemma_rms_norm(x, self.final_norm_w, eps=self.rms_norm_eps)

    def decode_step_batch(
        self,
        x_in: torch.Tensor,
        *,
        slot_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Batched 1-token decode step for `B` streams (`[B, hidden]` -> `[B, hidden]`)."""
        bsz = int(x_in.shape[0])
        max_p = int(positions.max().item()) + 1
        if max_p > self.rope_cos.shape[0]:
            self.rebuild_rope(max_p + 256)
        for s_val, p_val in zip(slot_ids.tolist(), positions.tolist()):
            if not self.kv_pool.ensure_slot_tokens(int(s_val), int(p_val) + 1):
                raise EngineOverloadedError("Fish Realtime PagedKVPool capacity exhausted during decode")

        seq_lens = (positions + 1).to(torch.int32)
        x = x_in.to(device=self.device, dtype=self.dtype)
        q_total = self.num_heads * self.head_dim
        assert self.kv_pool.k_pool is not None and self.kv_pool.v_pool is not None
        assert self.recurrent_pool.conv is not None and self.recurrent_pool.recurrent is not None

        for lw in self.layers:
            u = gemma_rms_norm(x, lw.in_norm_w, eps=self.rms_norm_eps)
            if lw.is_full_attn:
                assert lw.q_norm_w is not None and lw.k_norm_w is not None
                qg = _lin_or_nvfp4(u, lw.q_proj_w, lw.q_proj_nvfp4).view(bsz, self.num_heads, 2 * self.head_dim)
                q_raw, gate = qg.chunk(2, dim=-1)
                k_raw = _lin_or_nvfp4(u, lw.k_proj_w, lw.k_proj_nvfp4).view(bsz, self.num_kv_heads, self.head_dim)
                v_raw = _lin_or_nvfp4(u, lw.v_proj_w, lw.v_proj_nvfp4).view(bsz, self.num_kv_heads, self.head_dim).contiguous()

                qn = gemma_rms_norm(q_raw.contiguous(), lw.q_norm_w, eps=self.rms_norm_eps)
                kn = gemma_rms_norm(k_raw.contiguous(), lw.k_norm_w, eps=self.rms_norm_eps)
                qr = apply_partial_rope(qn, self.rope_cos, self.rope_sin, positions, self.rotary_dim, interleaved=False)
                kr = apply_partial_rope(kn, self.rope_cos, self.rope_sin, positions, self.rotary_dim, interleaved=False)

                k_pool = self.kv_pool.k_pool[lw.attn_ord]
                v_pool = self.kv_pool.v_pool[lw.attn_ord]
                paged_kv_write_decode(k_pool, v_pool, kr, v_raw, self.kv_pool.block_table, slot_ids, positions)
                ao = paged_gqa_decode(
                    qr,
                    k_pool,
                    v_pool,
                    self.kv_pool.block_table,
                    slot_ids,
                    seq_lens,
                    workspace=(self._splitk_o[:bsz], self._splitk_lse[:bsz]),
                )
                ao_flat = ao.reshape(bsz, q_total)
                gated = (ao_flat.float() * torch.sigmoid(gate.reshape(bsz, q_total).float())).to(self.dtype)
                attn_delta = _lin_or_nvfp4(gated, lw.o_proj_w, lw.o_proj_nvfp4)
            else:
                assert lw.in_qkv_w is not None and lw.in_z_w is not None and lw.in_b_w is not None and lw.in_a_w is not None
                assert lw.conv1d_w is not None and lw.g_decay is not None and lw.dt_bias is not None
                assert lw.gdn_norm_w is not None and lw.gdn_out_w is not None
                qkv = F.linear(u, lw.in_qkv_w)
                z = F.linear(u, lw.in_z_w)
                b_in = F.linear(u, lw.in_b_w)
                a_in = F.linear(u, lw.in_a_w)
                gdn_o = gdn_decode_step(
                    qkv,
                    z,
                    b_in,
                    a_in,
                    self.recurrent_pool.conv[lw.gdn_ord],
                    self.recurrent_pool.recurrent[lw.gdn_ord],
                    slot_ids,
                    lw.conv1d_w,
                    lw.g_decay,
                    lw.dt_bias,
                    lw.gdn_norm_w,
                    num_key_heads=self.lin_key_heads,
                    num_value_heads=self.lin_val_heads,
                    head_dim=self.lin_head_dim,
                    eps=self.rms_norm_eps,
                )
                attn_delta = F.linear(gdn_o, lw.gdn_out_w)

            x = (x.float() + attn_delta.float()).to(self.dtype)
            u_ffn = gemma_rms_norm(x, lw.post_norm_w, eps=self.rms_norm_eps)
            ffn_delta = self._ffn(lw, u_ffn)
            x = (x.float() + ffn_delta.float()).to(self.dtype)

        return gemma_rms_norm(x, self.final_norm_w, eps=self.rms_norm_eps)


# ---------------------------------------------------------------------------
# 4. `FishAtdTurnDetector` & Stateful `FishAtdSession`
# ---------------------------------------------------------------------------


@dataclass
class AtdStepResult:
    raw_token: str
    agg_token: str
    decoded_token: str
    probs: dict[str, float]
    in_turn: bool
    pending_eager: bool
    reset_reason: str | None = None


class FishAtdTurnDetector:
    """Native `fishaudio/realtime1-mini-atd` turn detector (`320 ms` / 8-token streaming step)."""

    def __init__(
        self,
        *,
        mel_frontend: FishLogMelFrontend,
        audio_encoder: FishCausalAudioEncoder,
        backbone: _FishQwen35Backbone,
        turn_token_ids: tuple[int, ...],
        state_playing_id: int = 252235,
        state_idle_id: int = 252236,
        turn_slot_id: int = 252237,
        audio_start_id: int = FISH_AUDIO_START_ID,
        audio_end_id: int = FISH_AUDIO_END_ID,
        audio_pad_id: int = FISH_AUDIO_PAD_ID,
        chunk_mel_frames: int = 32,
        window_mel_frames: int = 300,
        encoder_slice: tuple[int, int] = (35, 39),
        preroll_chunks: int = 4,
    ) -> None:
        self.mel_frontend = mel_frontend
        self.audio_encoder = audio_encoder
        self.backbone = backbone
        self.turn_token_ids = tuple(int(i) for i in turn_token_ids)
        self.turn_to_id = dict(zip(TURN_TOKEN_ORDER, self.turn_token_ids))
        self.state_playing_id = int(state_playing_id)
        self.state_idle_id = int(state_idle_id)
        self.turn_slot_id = int(turn_slot_id)
        self.audio_start_id = int(audio_start_id)
        self.audio_end_id = int(audio_end_id)
        self.audio_pad_id = int(audio_pad_id)
        self.chunk_mel_frames = int(chunk_mel_frames)
        self.window_mel_frames = int(window_mel_frames)
        self.encoder_slice = (int(encoder_slice[0]), int(encoder_slice[1]))
        self.preroll_chunks = int(preroll_chunks)
        self.chunk_samples = self.chunk_mel_frames * self.mel_frontend.hop_length  # 5120
        self.overhang_samples = self.mel_frontend.win_length - self.mel_frontend.hop_length  # 240

    def weight_refs(self) -> list[tuple[Any, str]]:
        return [
            *self.mel_frontend.weight_refs(),
            *self.audio_encoder.weight_refs(),
            *self.backbone.weight_refs(),
        ]

    @classmethod
    def load(
        cls,
        atd_dir: str | Path,
        *,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        max_sessions: int = 4,
        bulk: PinnedBulkLoader | None = None,
    ) -> "FishAtdTurnDetector":
        folder = Path(atd_dir).resolve()
        dev = torch.device(device)
        target_dtype = dtype or (torch.bfloat16 if dev.type == "cuda" else torch.float32)

        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        ecfg = cfg.get("audio_encoder_config") or {}
        tcfg = cfg.get("text_config") or {}
        td = cfg.get("turn_detection") or {}

        mel_cfg: dict[str, Any] = {}
        mel_cal_p = folder / "mel_calibration.json"
        if mel_cal_p.is_file():
            mel_cfg = json.loads(mel_cal_p.read_text(encoding="utf-8"))

        own_bulk = bulk is None
        loader = bulk if bulk is not None else PinnedBulkLoader(dev)
        try:
            idx_p = folder / "model.safetensors.index.json"
            if idx_p.is_file():
                raw, _ = loader.load_sharded_dir_to_device(
                    folder,
                    dtype_for=lambda _n, src_dt: target_dtype if src_dt.is_floating_point else src_dt,
                )
            else:
                st_p = folder / "model.safetensors"
                _, hdr, _ = loader.read_header(st_p)
                raw, _ = loader.load_tensors_to_device(
                    st_p,
                    [k for k in hdr if k != "__metadata__"],
                    dtype_for=lambda _n, src_dt: target_dtype if src_dt.is_floating_point else src_dt,
                )
        finally:
            if own_bulk:
                loader.close()

        mel_fe = FishLogMelFrontend(
            sample_rate=int(mel_cfg.get("sample_rate", 16000)),
            n_fft=int(mel_cfg.get("n_fft", 400)),
            win_length=int(mel_cfg.get("win_length", 400)),
            hop_length=int(mel_cfg.get("hop_length", 160)),
            n_mels=int(mel_cfg.get("n_mels", ecfg.get("num_mel_bins", 128))),
            f_min=float(mel_cfg.get("f_min", 0.0)),
            f_max=float(mel_cfg.get("f_max", 8000.0)),
            floor=float(mel_cfg.get("floor", -6.558402478694916)),
            norm_offset=float(mel_cfg.get("norm_offset", 4.0)),
            norm_scale=float(mel_cfg.get("norm_scale", 4.0)),
            device=dev,
        )
        audio_enc = FishCausalAudioEncoder.from_weights(raw, ecfg, device=dev, dtype=target_dtype)
        max_chunks = int(td.get("max_chunks", 2000))
        tokens_per_chunk = int(td.get("tokens_per_chunk", 8))
        backbone = _FishQwen35Backbone.from_weights(
            raw,
            tcfg,
            device=dev,
            dtype=target_dtype,
            max_streams=max(1, int(max_sessions)),
            max_seq_len=max(256, (max_chunks + 8) * tokens_per_chunk),
            initial_kv_pages=32,
        )

        turn_ids = tuple(int(i) for i in (td.get("turn_token_ids") or DEFAULT_TURN_TOKEN_IDS))
        st_ids = td.get("state_token_ids") or {}
        enc_slice_raw = td.get("chunk_encoder_frames") or ecfg.get("chunk_encoder_frames") or [35, 39]
        win_frames = int(td.get("chunk_frames", ecfg.get("chunk_frames", 300)))
        chunk_mel = max(1, int(round(float(td.get("chunk_duration_sec", 0.32)) * mel_fe.sample_rate / mel_fe.hop_length)))

        return cls(
            mel_frontend=mel_fe,
            audio_encoder=audio_enc,
            backbone=backbone,
            turn_token_ids=turn_ids,
            state_playing_id=int(st_ids.get("playing", 252235)),
            state_idle_id=int(st_ids.get("idle", 252236)),
            turn_slot_id=int(td.get("turn_slot_token_id", 252237)),
            audio_start_id=int(td.get("audio_start_token_id", FISH_AUDIO_START_ID)),
            audio_end_id=int(td.get("audio_end_token_id", FISH_AUDIO_END_ID)),
            audio_pad_id=int(td.get("audio_pad_token_id", FISH_AUDIO_PAD_ID)),
            chunk_mel_frames=chunk_mel,
            window_mel_frames=win_frames,
            encoder_slice=(int(enc_slice_raw[0]), int(enc_slice_raw[1])),
            preroll_chunks=int(td.get("preroll_chunks", 4)),
        )

    def create_session(self, slot: int = 0) -> "FishAtdSession":
        return FishAtdSession(self, slot=slot)


class FishAtdSession:
    """Stateful ATD streaming session implementing exact 4-chunk silence preroll & 8-token chunk scatter."""

    def __init__(self, detector: FishAtdTurnDetector, *, slot: int = 0) -> None:
        self.det = detector
        self.slot = int(slot)
        self.aggregator = TwoChunkAggregator()
        self.fsm = TurnStateMachine()
        self.reset_policy = SessionResetPolicy()
        self.block_table: list[int] = []
        self._pcm_history = torch.zeros((0,), dtype=torch.float32)
        self._dropped_mel_frames = 0
        self._engine_chunk = 0
        self._ctx_start_chunk = 0
        self._ctx_chunk = 0
        self._next_slot0_id = self.det.turn_to_id["<|background_user_silent|>"]
        self._prerolled = False
        self.last_used_monotonic = time.monotonic()
        self.det.backbone.kv_pool.free_slot(self.slot)
        self.det.backbone.recurrent_pool.reset_slot(self.slot)

    def reset(self) -> None:
        self.aggregator.reset()
        self.fsm.reset()
        self.reset_policy = SessionResetPolicy()
        self._pcm_history = torch.zeros((0,), dtype=torch.float32)
        self._dropped_mel_frames = 0
        self._engine_chunk = 0
        self._ctx_start_chunk = 0
        self._ctx_chunk = 0
        self._next_slot0_id = self.det.turn_to_id["<|background_user_silent|>"]
        self._prerolled = False
        self.last_used_monotonic = time.monotonic()
        self.det.backbone.kv_pool.free_slot(self.slot)
        self.det.backbone.recurrent_pool.reset_slot(self.slot)

    def close(self) -> None:
        self._pcm_history = torch.zeros((0,), dtype=torch.float32)
        self.det.backbone.kv_pool.free_slot(self.slot)
        self.det.backbone.recurrent_pool.reset_slot(self.slot)

    def _step_one_engine_chunk(self, *, playing: bool) -> torch.Tensor:
        c = self._engine_chunk
        cm = self.det.chunk_mel_frames
        end_mel = (c + 1) * cm
        first_mel = max(end_mel - self.det.window_mel_frames, self._ctx_start_chunk * cm)

        # Keep only the active `<= window_mel_frames` (`300`-frame = `3.015 s`) PCM tail so per-chunk STFT is O(1)!
        hop = self.det.mel_frontend.hop_length
        ov = self.det.overhang_samples
        if first_mel > self._dropped_mel_frames:
            drop_frames = first_mel - self._dropped_mel_frames
            drop_samples = drop_frames * hop
            if drop_samples < int(self._pcm_history.numel()):
                self._pcm_history = self._pcm_history[drop_samples:].contiguous()
                self._dropped_mel_frames = first_mel

        local_first = max(0, first_mel - self._dropped_mel_frames)
        local_end = max(local_first, end_mel - self._dropped_mel_frames)
        needed_samples = local_end * hop + ov
        raw_log10 = self.det.mel_frontend.raw_log10_mel(self._pcm_history[:needed_samples])
        norm_slice = self.det.mel_frontend.normalize(raw_log10[:, local_first:local_end])
        if int(norm_slice.shape[1]) < self.det.window_mel_frames:
            pad_left = self.det.window_mel_frames - int(norm_slice.shape[1])
            norm_slice = F.pad(norm_slice, (pad_left, 0), value=0.0)

        enc_all = self.det.audio_encoder.encode_mel(norm_slice)  # [39, 2560]
        s0, s1 = self.det.encoder_slice
        audio_4 = enc_all[s0:s1]
        n_slots = int(audio_4.shape[0])

        slot0 = self._next_slot0_id if self._ctx_chunk == 0 else self.det.turn_slot_id
        state_tok = self.det.state_playing_id if playing else self.det.state_idle_id
        chunk_ids = torch.tensor(
            [slot0, self.det.audio_start_id, *([self.det.audio_pad_id] * n_slots), self.det.audio_end_id, state_tok],
            dtype=torch.long,
            device=self.det.backbone.device,
        )
        tok_len = int(chunk_ids.numel())
        start_pos = self._ctx_chunk * tok_len
        if not self.det.backbone.kv_pool.ensure_slot_tokens(self.slot, start_pos + tok_len):
            raise EngineOverloadedError("Fish ATD PagedKVPool capacity exhausted")

        x = F.embedding(chunk_ids, self.det.backbone.embed_w).clone()
        x[2 : 2 + n_slots] = audio_4.to(x.dtype)
        h_chunk = self.det.backbone.prefill_slot(self.slot, x, start_pos=start_pos)
        h_last = h_chunk[-1].float()  # [hidden]

        turn_rows = self.det.backbone.embed_w.index_select(
            0, torch.tensor(self.det.turn_token_ids, dtype=torch.long, device=self.det.backbone.device)
        ).float()
        turn_logits = turn_rows @ h_last  # [8] float32

        self._engine_chunk += 1
        self._ctx_chunk += 1
        return turn_logits

    def step_chunk_pcm(self, pcm_f32: np.ndarray | torch.Tensor, *, playing: bool = False) -> AtdStepResult:
        """Feed one `320 ms` chunk (`5,360` samples on first call, `5,120` samples thereafter) and return decision."""
        arr = (
            torch.from_numpy(np.asarray(pcm_f32, dtype=np.float32).reshape(-1))
            if not isinstance(pcm_f32, torch.Tensor)
            else pcm_f32.detach().cpu().float().reshape(-1)
        )
        cs = self.det.chunk_samples
        ov = self.det.overhang_samples

        if not self._prerolled and self.det.preroll_chunks > 0:
            # 4-chunk digital silence preroll (`preroll_tail` includes caller's first `ov = 240` samples)
            first_ov = arr[:ov] if int(arr.numel()) >= ov else F.pad(arr, (0, ov - int(arr.numel())))
            zeros_preroll = torch.zeros((self.det.preroll_chunks * cs,), dtype=torch.float32)
            self._pcm_history = torch.cat((zeros_preroll, first_ov), dim=0)
            for _ in range(self.det.preroll_chunks):
                self._step_one_engine_chunk(playing=False)
            self._prerolled = True
            tail_new = arr[ov:]
            if int(tail_new.numel()) < cs:
                tail_new = F.pad(tail_new, (0, cs - int(tail_new.numel())))
            self._pcm_history = torch.cat((self._pcm_history, tail_new[:cs]), dim=0)
        else:
            if int(self._pcm_history.numel()) == 0 and int(arr.numel()) < cs + ov:
                arr = F.pad(arr, (0, cs + ov - int(arr.numel())))
            elif int(self._pcm_history.numel()) > 0 and int(arr.numel()) < cs:
                arr = F.pad(arr, (0, cs - int(arr.numel())))
            self._pcm_history = torch.cat((self._pcm_history, arr), dim=0)

        logits = self._step_one_engine_chunk(playing=playing)
        raw_idx = int(torch.argmax(logits).item())
        raw_token = TURN_TOKEN_ORDER[raw_idx]
        probs_f = torch.softmax(logits, dim=-1).detach().cpu().tolist()
        # Upstream rounds `probs` to 5 decimal places before `TwoChunkAggregator`!
        rounded = [round(float(p), 5) for p in probs_f]

        agg_tok = self.aggregator.step(raw_token, rounded)
        dec_tok = self.fsm.step(agg_tok)
        reset_reason = self.reset_policy.observe(raw_token, dec_tok, in_turn=self.fsm.turn)
        if reset_reason is not None:
            self.det.backbone.kv_pool.free_slot(self.slot)
            self.det.backbone.recurrent_pool.reset_slot(self.slot)
            self._ctx_start_chunk = self._engine_chunk
            self._ctx_chunk = 0
            self._next_slot0_id = self.det.turn_to_id[self.reset_policy.last_background]
            if not self.fsm.turn:
                self.aggregator.reset()
                self.fsm.reset()

        return AtdStepResult(
            raw_token=raw_token,
            agg_token=agg_tok,
            decoded_token=dec_tok,
            probs=dict(zip(TURN_TOKEN_ORDER, rounded)),
            in_turn=self.fsm.turn,
            pending_eager=self.fsm.pending,
            reset_reason=reset_reason,
        )


# ---------------------------------------------------------------------------
# 5. `FishRealtimeRunner` (`Thinker` + Optional Co-Resident `ATD` & `S2-Pro`)
# ---------------------------------------------------------------------------


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_UNSPEAKABLE_MARKERS: tuple[str, ...] = (
    "<think",
    "</think",
    "<tool",
    "</tool",
    "<function",
    "</function",
    "<parameter",
    "</parameter",
    "<|",
)


def extract_speakable_thinker_reply(generated: str) -> str:
    """Exact `thinker_client.py` speakable reply extraction & unspeakable-markup guard."""
    txt = str(generated or "")
    if "</think>" in txt:
        txt = txt.rpartition("</think>")[2]
    elif "<think>" in txt:
        return ""
    low = txt.lower()
    if any(m in low for m in _UNSPEAKABLE_MARKERS):
        return ""
    return txt.strip()


@dataclass
class _FishThinkerRequest:
    req_id: str
    prompt_embeds: torch.Tensor  # device dtype [T, hidden]
    max_new_tokens: int
    temperature: float
    top_p: float
    top_k: int
    eos_token_id: int
    seed: int | None = None
    cancel_event: threading.Event | None = None
    on_token: Callable[[int], None] | None = None

    slot: int = -1
    block_table: list[int] = field(default_factory=list)
    seq_len: int = 0
    next_token_id: int = 0
    generated_ids: list[int] = field(default_factory=list)
    rng: torch.Generator | None = None
    done_event: threading.Event = field(default_factory=threading.Event)
    error: BaseException | None = None


class FishRealtimeRunner:
    """Unified `h3-serve` runner for `fishaudio/realtime1-mini-thinker` (+ optional `ATD` & co-resident `S2-Pro`)."""

    def __init__(
        self,
        *,
        model_id: str,
        model_dir: Path,
        device: torch.device,
        dtype: torch.dtype,
        mel_frontend: FishLogMelFrontend,
        audio_encoder: FishCausalAudioEncoder,
        backbone: _FishQwen35Backbone,
        encode_text_fn: Callable[[str], list[int]],
        decode_tokens_fn: Callable[[list[int]], str],
        eos_token_id: int = FISH_IM_END_ID,
        audio_pad_token_id: int = FISH_AUDIO_PAD_ID,
        pad_multiple: int = 640,
        audio_tokens_per_block: int = 13,
        default_enable_thinking: bool = False,
        atd_detector: FishAtdTurnDetector | None = None,
        atd_session_ttl_s: float = 300.0,
        supervisor: ModelSupervisor | None = None,
        s2pro_model_id: str = "fishaudio/s2-pro",
    ) -> None:
        self.model_id = model_id
        self.model_dir = model_dir
        self.device = device
        self.dtype = dtype
        self.mel_frontend = mel_frontend
        self.audio_encoder = audio_encoder
        self.backbone = backbone
        self._encode_text = encode_text_fn
        self._decode_tokens = decode_tokens_fn

        self.eos_token_id = int(eos_token_id)
        self.audio_pad_token_id = int(audio_pad_token_id)
        self.pad_multiple = int(pad_multiple)
        self.audio_tokens_per_block = int(audio_tokens_per_block)
        self.default_enable_thinking = bool(default_enable_thinking)
        self.atd_detector = atd_detector
        self.atd_session_ttl_s = max(0.0, float(atd_session_ttl_s))
        self.supervisor = supervisor
        self.s2pro_model_id = str(s2pro_model_id)

        self._pending: queue.Queue[_FishThinkerRequest] = queue.Queue()
        self._active: list[_FishThinkerRequest] = []
        self._free_slots: collections.deque[int] = collections.deque(range(self.backbone.max_streams))
        self._atd_sessions: dict[str, FishAtdSession] = {}
        self._atd_free_slots: collections.deque[int] = (
            collections.deque(range(self.atd_detector.backbone.max_streams))
            if self.atd_detector is not None
            else collections.deque()
        )
        self._gpu_lock = threading.RLock()
        self._stop_ev = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._sleeping = False

    # ------------------------------------------------------------------
    # `ManagedModelRunner` Protocol & `<0.5s` Pinned-RAM Sleep/Wake
    # ------------------------------------------------------------------

    @property
    def is_sleeping(self) -> bool:
        return self._sleeping

    @property
    def active_requests(self) -> int:
        return len(self._active) + self._pending.qsize()

    def footprint_mib(self) -> float:
        base = 69.5 * 1024.0
        if self.atd_detector is not None:
            base += 9.5 * 1024.0
        return base

    def stats(self) -> dict[str, Any]:
        return {
            "sleeping": self._sleeping,
            "active_streams": len(self._active),
            "queued_requests": self._pending.qsize(),
            "has_atd": self.atd_detector is not None,
            "atd_sessions": len(self._atd_sessions),
            "kv_allocated_pages": self.backbone.kv_pool.num_pages - len(self.backbone.kv_pool.free_pages),
            "kv_total_pages": self.backbone.kv_pool.num_pages,
        }

    def start_worker(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_ev.clear()
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name=f"h3-serve-fish-rt-{self.model_id}",
            daemon=True,
        )
        self._worker_thread.start()

    def _reset_all_atd_sessions(self) -> None:
        for sess in list(self._atd_sessions.values()):
            sess.close()
        self._atd_sessions.clear()
        self._atd_free_slots = (
            collections.deque(range(self.atd_detector.backbone.max_streams))
            if self.atd_detector is not None
            else collections.deque()
        )

    def _close_atd_session(self, sess_id: str) -> bool:
        sess = self._atd_sessions.pop(sess_id, None)
        if sess is None:
            return False
        slot = sess.slot
        sess.close()
        if slot >= 0 and slot not in self._atd_free_slots:
            self._atd_free_slots.append(slot)
        return True

    def _expire_idle_atd_sessions(self, now: float | None = None) -> int:
        if not self._atd_sessions or self.atd_session_ttl_s <= 0.0:
            return 0
        ts = time.monotonic() if now is None else float(now)
        expired_ids = [
            sid
            for sid, s in self._atd_sessions.items()
            if (ts - s.last_used_monotonic) > self.atd_session_ttl_s
        ]
        for sid in expired_ids:
            self._close_atd_session(sid)
        return len(expired_ids)

    def stop(self) -> None:
        self._stop_ev.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=3.0)
        self._worker_thread = None
        self._reset_all_atd_sessions()

    def _weight_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            *self.mel_frontend.weight_refs(),
            *self.audio_encoder.weight_refs(),
            *self.backbone.weight_refs(),
        ]
        if self.atd_detector is not None:
            refs.extend(self.atd_detector.weight_refs())
        return refs

    def sleep(self) -> None:
        with self._gpu_lock:
            if self._sleeping:
                return
            if self.active_requests > 0:
                raise RuntimeError("Cannot sleep FishRealtimeRunner while requests are active.")
            self._reset_all_atd_sessions()
            self.backbone.kv_pool.drop_all()
            self.backbone.recurrent_pool.drop_all()
            if self.atd_detector is not None:
                self.atd_detector.backbone.kv_pool.drop_all()
                self.atd_detector.backbone.recurrent_pool.drop_all()
            offload_tensor_refs_to_cpu(self._weight_refs(), self.device, pin=True)
            self._sleeping = True

    def wake_up(self) -> None:
        with self._gpu_lock:
            if not self._sleeping:
                return
            restore_tensor_refs_to_device(self._weight_refs(), self.device)
            self.backbone.kv_pool.restore_initial(self.device)
            self.backbone.recurrent_pool.restore_initial(self.device)
            self.backbone.rebuild_rope()
            self.audio_encoder.rebuild_rope()
            if self.atd_detector is not None:
                self.atd_detector.backbone.kv_pool.restore_initial(self.device)
                self.atd_detector.backbone.recurrent_pool.restore_initial(self.device)
                self.atd_detector.backbone.rebuild_rope()
                self.atd_detector.audio_encoder.rebuild_rope()
            self._sleeping = False

    # ------------------------------------------------------------------
    # Checkpoint Loading
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        atd_model_dir: str | Path | None = None,
        load_atd: bool | None = None,
        model_id: str = "fishaudio/realtime1-mini-thinker",
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        max_streams: int = 4,
        max_seq_len: int = 16384,
        initial_kv_pages: int = 128,
        default_enable_thinking: bool = False,
        atd_session_ttl_s: float = 300.0,
        supervisor: ModelSupervisor | None = None,
        s2pro_model_id: str = "fishaudio/s2-pro",
        capture_graphs: bool = True,
        start_worker: bool = True,
        stamp: Callable[[str], None] = lambda _m: None,
        encode_text_fn: Callable[[str], list[int]] | None = None,
        decode_tokens_fn: Callable[[list[int]], str] | None = None,
    ) -> "FishRealtimeRunner":
        del capture_graphs
        folder = Path(model_dir).resolve()
        dev = torch.device(device)
        target_dtype = dtype or (torch.bfloat16 if dev.type == "cuda" else torch.float32)

        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        ecfg = cfg.get("audio_encoder_config") or {}
        tcfg = cfg.get("text_config") or {}
        fcfg = cfg.get("fish_audio_frontend") or {}

        eos_id = int(cfg.get("eos_token_id", tcfg.get("eos_token_id", FISH_IM_END_ID)))
        audio_pad_id = int(cfg.get("audio_pad_token_id", FISH_AUDIO_PAD_ID))
        pad_multiple = int(fcfg.get("pad_multiple", 640))
        n_win = int(ecfg.get("n_window", 50))
        audio_tokens_per_block = int(cfg.get("audio_tokens_per_block", _cnn_3x_len(2 * n_win)))

        if encode_text_fn is None or decode_tokens_fn is None:
            from tokenizers import Tokenizer

            tk = Tokenizer.from_file(str(folder / "tokenizer.json"))
            encode_text_fn = lambda s: [int(i) for i in tk.encode(s, add_special_tokens=False).ids]
            decode_tokens_fn = lambda ids: tk.decode([int(i) for i in ids], skip_special_tokens=False)

        def _fish_dtype_for(name: str, src_dt: torch.dtype) -> torch.dtype:
            if name.endswith(".weight_scale") or src_dt == getattr(torch, "float8_e4m3fn", None):
                return src_dt
            if name.endswith(".weight_global_scale") or name.endswith(".weight_scale_2"):
                return torch.float32
            return target_dtype if src_dt.is_floating_point else src_dt

        stamp("DMA-streaming Fish Realtime1-Mini Thinker (40L Qwen3.5-MoE + 32L Causal Audio Encoder)")
        with PinnedBulkLoader(dev) as bulk:
            # Skip `mtp.*` 783 tensors unless explicitly needed (saves ~1.65 GiB VRAM & load I/O)
            idx_p = folder / "model.safetensors.index.json"
            if idx_p.is_file():
                wm = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map") or {}
                keep_keys = [k for k in wm if not k.startswith("mtp.")]
                raw, _ = bulk.load_sharded_dir_to_device(
                    folder,
                    keys=keep_keys,
                    dtype_for=_fish_dtype_for,
                )
            else:
                st_p = folder / "model.safetensors"
                _, hdr, _ = bulk.read_header(st_p)
                keep_keys = [k for k in hdr if k != "__metadata__" and not k.startswith("mtp.")]
                raw, _ = bulk.load_tensors_to_device(
                    st_p,
                    keep_keys,
                    dtype_for=_fish_dtype_for,
                )

            mel_fe = FishLogMelFrontend(
                sample_rate=int(fcfg.get("sample_rate", 16000)),
                n_fft=int(fcfg.get("n_fft", 400)),
                win_length=int(fcfg.get("win_length", 400)),
                hop_length=int(fcfg.get("hop_length", 160)),
                n_mels=int(fcfg.get("n_mels", ecfg.get("num_mel_bins", 128))),
                device=dev,
            )
            audio_enc = FishCausalAudioEncoder.from_weights(raw, ecfg, device=dev, dtype=target_dtype)
            backbone = _FishQwen35Backbone.from_weights(
                raw,
                tcfg,
                device=dev,
                dtype=target_dtype,
                max_streams=max(1, int(max_streams)),
                max_seq_len=int(max_seq_len),
                initial_kv_pages=initial_kv_pages,
            )
            raw.clear()

            atd_det: FishAtdTurnDetector | None = None
            should_load_atd = bool(atd_model_dir is not None) if load_atd is None else bool(load_atd)
            if atd_model_dir is not None and should_load_atd and Path(atd_model_dir).is_dir():
                stamp("DMA-streaming companion Fish Realtime1-Mini ATD turn detector")
                atd_det = FishAtdTurnDetector.load(
                    atd_model_dir,
                    device=dev,
                    dtype=target_dtype,
                    max_sessions=max(2, int(max_streams)),
                    bulk=bulk,
                )

        runner = cls(
            model_id=model_id,
            model_dir=folder,
            device=dev,
            dtype=target_dtype,
            mel_frontend=mel_fe,
            audio_encoder=audio_enc,
            backbone=backbone,
            encode_text_fn=encode_text_fn,
            decode_tokens_fn=decode_tokens_fn,
            eos_token_id=eos_id,
            audio_pad_token_id=audio_pad_id,
            pad_multiple=pad_multiple,
            audio_tokens_per_block=audio_tokens_per_block,
            default_enable_thinking=default_enable_thinking,
            atd_detector=atd_det,
            atd_session_ttl_s=atd_session_ttl_s,
            supervisor=supervisor,
            s2pro_model_id=s2pro_model_id,
        )
        if start_worker:
            runner.start_worker()
        return runner

    # ------------------------------------------------------------------
    # Exact Audio `640`-Pad + `13`-Token Block Wrapping + ChatML Scatter
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_audio_bytes(part: dict[str, Any]) -> bytes:
        if "input_audio" in part and isinstance(part["input_audio"], dict):
            raw = str(part["input_audio"].get("data") or "")
        elif "audio_url" in part and isinstance(part["audio_url"], dict):
            raw = str(part["audio_url"].get("url") or "")
        else:
            raw = str(part.get("data") or part.get("audio") or "")
        raw = raw.strip()
        if raw.startswith("data:") and "," in raw:
            raw = raw.split(",", 1)[1]
        return base64.b64decode(raw)

    def encode_utterance_audio(self, audio_bytes: bytes) -> tuple[str, torch.Tensor]:
        """Decode audio to 16 kHz float32, right-pad to `pad_multiple=640`, run encoder, and wrap 13-token blocks."""
        wav_16k = decode_audio_bytes_mono(audio_bytes, self.mel_frontend.sample_rate)
        pcm = torch.from_numpy(wav_16k).to(device=self.device, dtype=torch.float32)
        if self.pad_multiple > 1:
            rem = (-int(pcm.numel())) % self.pad_multiple
            if rem > 0:
                pcm = F.pad(pcm, (0, rem))
        norm_mel = self.mel_frontend(pcm)
        emb = self.audio_encoder.encode_mel(norm_mel)  # [N_tok, hidden]
        blocks = emb.split(self.audio_tokens_per_block, dim=0)
        placeholder = "".join(
            "<|audio_start|>" + ("<|audio_pad|>" * int(blk.shape[0])) + "<|audio_end|>"
            for blk in blocks
            if int(blk.shape[0]) > 0
        )
        return placeholder, emb

    def build_prompt_embeddings(
        self,
        messages: list[dict[str, Any]],
        *,
        enable_thinking: bool | None = None,
    ) -> tuple[torch.Tensor, int]:
        """Render exact Thinker ChatML prompt and scatter audio embeddings at `audio_pad_token_id` (`248076`)."""
        use_think = self.default_enable_thinking if enable_thinking is None else bool(enable_thinking)

        last_user_idx = -1
        for idx, m in enumerate(messages):
            if str(m.get("role") or "").lower() == "user":
                last_user_idx = idx

        rendered_parts: list[str] = []
        audio_embs: list[torch.Tensor] = []

        for idx, msg in enumerate(messages):
            role = str(msg.get("role") or "user").strip().lower()
            content = msg.get("content")
            if role == "system":
                sys_txt = str(content or "").strip()
                rendered_parts.append(f"<|im_start|>system\n{sys_txt}<|im_end|>\n")
                continue

            if role == "assistant":
                asst_txt = (
                    "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
                    if isinstance(content, list)
                    else str(content or "")
                )
                if idx <= last_user_idx:
                    asst_txt = _THINK_BLOCK_RE.sub("", asst_txt)
                rendered_parts.append(f"<|im_start|>assistant\n{asst_txt.strip()}<|im_end|>\n")
                continue

            # User turn (may contain `input_audio`, `audio_url`, and `text` parts)
            if isinstance(content, str):
                user_str = content.strip()
            elif isinstance(content, list):
                pieces: list[str] = []
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = str(part.get("type") or "").lower()
                    if ptype in {"input_audio", "audio_url", "audio"}:
                        raw_audio = self._extract_audio_bytes(part)
                        span_str, utt_emb = self.encode_utterance_audio(raw_audio)
                        if int(utt_emb.shape[0]) > 0:
                            pieces.append(span_str)
                            audio_embs.append(utt_emb)
                    elif ptype == "text":
                        ptxt = str(part.get("text") or "").strip()
                        if ptxt:
                            pieces.append(ptxt)
                user_str = "\n".join(p for p in pieces if p).strip()
            else:
                user_str = ""
            rendered_parts.append(f"<|im_start|>user\n{user_str}<|im_end|>\n")

        if use_think:
            rendered_parts.append("<|im_start|>assistant\n<think>\n")
        else:
            rendered_parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")

        full_prompt = "".join(rendered_parts)
        input_ids = self._encode_text(full_prompt)
        ids_t = torch.tensor(input_ids, dtype=torch.long, device=self.device)
        x = F.embedding(ids_t, self.backbone.embed_w).clone()

        if audio_embs:
            cat_audio = torch.cat(audio_embs, dim=0).to(device=self.device, dtype=x.dtype)
            pad_mask = ids_t == self.audio_pad_token_id
            n_mask = int(pad_mask.sum().item())
            if n_mask != int(cat_audio.shape[0]):
                raise ValueError(
                    f"Audio scatter mismatch: prompt has {n_mask} <|audio_pad|> tokens vs {cat_audio.shape[0]} audio frames"
                )
            x[pad_mask] = cat_audio

        return x, len(input_ids)

    # ------------------------------------------------------------------
    # Continuous Batching Worker Loop
    # ------------------------------------------------------------------

    def _sample_next_token(self, logits_1_v: torch.Tensor, req: _FishThinkerRequest) -> int:
        if req.temperature <= 0.0:
            return int(torch.argmax(logits_1_v[0]).item())
        assert req.rng is not None
        u = float(torch.rand((1,), generator=req.rng, dtype=torch.float32).item())
        # Use deterministic CPU RNG uniform via `sample_top_k_top_p_gpu` or sorted top-k/top-p
        scaled = (logits_1_v[0].float() / max(req.temperature, 1e-6)).unsqueeze(0)
        if req.top_k > 0 and req.top_k < int(scaled.shape[-1]):
            vals, idxs = torch.topk(scaled, k=req.top_k, dim=-1)
        else:
            vals, idxs = torch.sort(scaled, dim=-1, descending=True)
        probs = torch.softmax(vals, dim=-1)
        if req.top_p < 1.0:
            csum = torch.cumsum(probs, dim=-1)
            keep = (csum - probs) <= req.top_p
            keep[:, 0] = True
            probs = torch.where(keep, probs, torch.zeros_like(probs))
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        cdf = torch.cumsum(probs, dim=-1)
        hit = (cdf >= u) & (probs > 0)
        pick_col = int(torch.argmax(hit.to(torch.int32), dim=-1).item()) if bool(hit.any()) else 0
        return int(idxs[0, pick_col].item())

    def _release_req(self, req: _FishThinkerRequest) -> None:
        if req.slot >= 0:
            self.backbone.kv_pool.free_slot(req.slot)
            self._free_slots.append(req.slot)
            req.slot = -1

    def _admit_req(self, req: _FishThinkerRequest) -> bool:
        if not self._free_slots:
            return False
        if req.cancel_event is not None and req.cancel_event.is_set():
            req.error = RuntimeError("Cancelled before prefill")
            req.done_event.set()
            return True

        plen = int(req.prompt_embeds.shape[0])
        if self._active:
            est_toks = min(self.backbone.max_seq_len, plen + min(128, req.max_new_tokens))
            est_pages = (est_toks + PAGE_SIZE - 1) // PAGE_SIZE
            if not self.backbone.kv_pool.can_satisfy(est_pages):
                return False

        slot = self._free_slots.popleft()
        req.slot = slot
        try:
            seed_val = int(req.seed) if req.seed is not None else int(uuid.uuid4().int & 0x7FFFFFFF)
            rng = torch.Generator(device="cpu")
            rng.manual_seed(seed_val)
            req.rng = rng

            self.backbone.kv_pool.free_slot(slot)
            self.backbone.recurrent_pool.reset_slot(slot)
            if not self.backbone.kv_pool.ensure_slot_tokens(slot, plen):
                if self._active:
                    self._release_req(req)
                    return False
                raise EngineOverloadedError("Fish Realtime PagedKVPool capacity exhausted during admission")
            hid = self.backbone.prefill_slot(slot, req.prompt_embeds, start_pos=0)
            req.seq_len = plen

            logits = F.linear(hid[-1:], self.backbone.lm_head_w)
            tok = self._sample_next_token(logits, req)
            if tok == req.eos_token_id:
                self._release_req(req)
                req.done_event.set()
                return True
            req.generated_ids.append(tok)
            if req.on_token is not None:
                req.on_token(tok)
            if len(req.generated_ids) >= req.max_new_tokens or (req.seq_len + 1) >= self.backbone.max_seq_len:
                self._release_req(req)
                req.done_event.set()
                return True
            req.next_token_id = tok
            self._active.append(req)
        except BaseException as exc:
            self._release_req(req)
            req.error = exc
            req.done_event.set()
        return True

    def _step_active_batch(self) -> None:
        if not self._active:
            return
        try:
            live: list[_FishThinkerRequest] = []
            for req in list(self._active):
                if req.cancel_event is not None and req.cancel_event.is_set():
                    self._active.remove(req)
                    self._release_req(req)
                    req.error = RuntimeError("Request cancelled")
                    req.done_event.set()
                    continue
                if not self.backbone.kv_pool.ensure_slot_tokens(req.slot, req.seq_len + 1):
                    self._active.remove(req)
                    self._release_req(req)
                    req.error = EngineOverloadedError("Fish Realtime PagedKVPool capacity exhausted during decode")
                    req.done_event.set()
                    continue
                live.append(req)

            if not live:
                return

            tok_ids = torch.tensor([r.next_token_id for r in live], dtype=torch.long, device=self.device)
            x_in = F.embedding(tok_ids, self.backbone.embed_w)
            slot_t = torch.tensor([r.slot for r in live], dtype=torch.int32, device=self.device)
            pos_t = torch.tensor([r.seq_len for r in live], dtype=torch.int32, device=self.device)

            hid = self.backbone.decode_step_batch(x_in, slot_ids=slot_t, positions=pos_t)
            logits = F.linear(hid, self.backbone.lm_head_w)

            for idx, req in enumerate(live):
                req.seq_len += 1
                tok = self._sample_next_token(logits[idx : idx + 1], req)
                if tok == req.eos_token_id:
                    self._active.remove(req)
                    self._release_req(req)
                    req.done_event.set()
                    continue
                req.generated_ids.append(tok)
                if req.on_token is not None:
                    req.on_token(tok)
                if len(req.generated_ids) >= req.max_new_tokens or (req.seq_len + 1) >= self.backbone.max_seq_len:
                    self._active.remove(req)
                    self._release_req(req)
                    req.done_event.set()
                    continue
                req.next_token_id = tok
        except BaseException as exc:
            for req in list(self._active):
                self._active.remove(req)
                self._release_req(req)
                req.error = exc
                req.done_event.set()

    def _worker_loop(self) -> None:
        deferred: list[_FishThinkerRequest] = []
        while not self._stop_ev.is_set():
            if not self._active and not deferred:
                try:
                    deferred.append(self._pending.get(timeout=0.05))
                except queue.Empty:
                    continue
            while True:
                try:
                    deferred.append(self._pending.get_nowait())
                except queue.Empty:
                    break

            with self._gpu_lock:
                if self._sleeping:
                    self.wake_up()
                still: list[_FishThinkerRequest] = []
                for idx, req in enumerate(deferred):
                    if not self._admit_req(req):
                        still.extend(deferred[idx:])
                        break
                deferred = still
                if self._active:
                    self._step_active_batch()
            if deferred and not self._active:
                time.sleep(0.002)

    def _run_thinker_request(self, req: _FishThinkerRequest) -> _FishThinkerRequest:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            if self._pending.qsize() >= 64:
                raise EngineOverloadedError("FishRealtimeRunner request queue is full")
            self._pending.put(req)
            req.done_event.wait()
        else:
            with self._gpu_lock:
                if self._sleeping:
                    self.wake_up()
                if not self._admit_req(req):
                    raise EngineOverloadedError("No stream slots available in FishRealtimeRunner")
                while self._active:
                    self._step_active_batch()
        if req.error is not None:
            raise req.error
        return req

    # ------------------------------------------------------------------
    # HTTP & In-Process Co-Resident `S2-Pro` Entrypoints
    # ------------------------------------------------------------------

    def chat_completions_http(
        self,
        *,
        body: dict[str, Any],
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")

        ct_kw = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
        enable_thinking = body.get("enable_thinking", ct_kw.get("enable_thinking"))
        max_tokens = max(1, min(8192, int(body.get("max_tokens") or 512)))
        temperature = float(body.get("temperature", 0.6))
        top_p = float(body.get("top_p", 1.0))
        top_k = int(body.get("top_k", -1) or -1)
        raw_seed = body.get("seed")
        seed = int(raw_seed) if raw_seed is not None and int(raw_seed) >= 0 else None

        with self._gpu_lock:
            if self._sleeping:
                self.wake_up()
            prompt_embeds, prompt_len = self.build_prompt_embeddings(
                messages,
                enable_thinking=bool(enable_thinking) if enable_thinking is not None else None,
            )

        req = _FishThinkerRequest(
            req_id=uuid.uuid4().hex[:12],
            prompt_embeds=prompt_embeds,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            eos_token_id=self.eos_token_id,
            seed=seed,
            cancel_event=cancel_event,
        )
        self._run_thinker_request(req)
        text_out = self._decode_tokens(req.generated_ids)
        return {
            "id": f"chatcmpl-{req.req_id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text_out},
                    "finish_reason": "length" if len(req.generated_ids) >= max_tokens else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": len(req.generated_ids),
                "total_tokens": prompt_len + len(req.generated_ids),
            },
        }

    def chat_completions_stream_http(
        self,
        *,
        body: dict[str, Any],
        cancel_event: threading.Event | None = None,
    ) -> Iterator[str]:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        ct_kw = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
        enable_thinking = body.get("enable_thinking", ct_kw.get("enable_thinking"))
        max_tokens = max(1, min(8192, int(body.get("max_tokens") or 512)))
        temperature = float(body.get("temperature", 0.6))
        top_p = float(body.get("top_p", 1.0))
        top_k = int(body.get("top_k", -1) or -1)

        with self._gpu_lock:
            if self._sleeping:
                self.wake_up()
            prompt_embeds, _ = self.build_prompt_embeddings(
                messages,
                enable_thinking=bool(enable_thinking) if enable_thinking is not None else None,
            )

        tok_q: queue.Queue[int | None] = queue.Queue()
        req_id = uuid.uuid4().hex[:12]
        req = _FishThinkerRequest(
            req_id=req_id,
            prompt_embeds=prompt_embeds,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            eos_token_id=self.eos_token_id,
            cancel_event=cancel_event,
            on_token=tok_q.put,
        )

        def _bg() -> None:
            try:
                self._run_thinker_request(req)
            finally:
                tok_q.put(None)

        threading.Thread(target=_bg, daemon=True).start()
        created = int(time.time())
        emitted = ""
        seen: list[int] = []
        while True:
            tid = tok_q.get()
            if tid is None:
                break
            seen.append(tid)
            full_now = self._decode_tokens(seen)
            if len(full_now) > len(emitted):
                delta = full_now[len(emitted) :]
                emitted = full_now
                yield json.dumps(
                    {
                        "id": f"chatcmpl-{req_id}",
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": self.model_id,
                        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                    }
                )
        if req.error is not None:
            raise req.error
        yield json.dumps(
            {
                "id": f"chatcmpl-{req_id}",
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
        )

    def synthesize_reply_with_coresident_s2pro(
        self,
        messages: list[dict[str, Any]],
        *,
        references: list[tuple[Path | bytes, str]] | None = None,
        max_tokens: int = 384,
        temperature: float = 0.6,
        tts_temperature: float = 0.8,
        tts_top_p: float = 0.8,
        tts_top_k: int = 30,
        cancel_event: threading.Event | None = None,
    ) -> tuple[str, bytes]:
        """Run Thinker reasoning + in-process co-resident `S2ProModelRunner` synthesis with zero IPC overhead."""
        res = self.chat_completions_http(
            body={"messages": messages, "max_tokens": max_tokens, "temperature": temperature},
            cancel_event=cancel_event,
        )
        raw_reply = str(((res.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        spoken = extract_speakable_thinker_reply(raw_reply)
        if not spoken or self.supervisor is None:
            return spoken, b""
        s2_runner = self.supervisor.acquire(self.s2pro_model_id)
        wav_bytes = s2_runner.synthesize_wav(  # type: ignore[attr-defined]
            text=spoken,
            references=references or [],
            max_new_tokens=min(2048, max(256, len(spoken) * 6)),
            temperature=tts_temperature,
            top_p=tts_top_p,
            top_k=tts_top_k,
            cancel_event=cancel_event,
        )
        return spoken, wav_bytes

    def step_atd_http(self, body: dict[str, Any]) -> dict[str, Any]:
        """HTTP/in-process helper for ATD turn detection (`session_id`, `pcm_base64`, `playing`, `close`, `reset`)."""
        if self.atd_detector is None:
            raise ValueError("Companion ATD checkpoint is not loaded on this FishRealtimeRunner")
        sess_id = str(body.get("session_id") or "default")
        if bool(body.get("close", False)):
            with self._gpu_lock:
                closed = self._close_atd_session(sess_id)
            return {"session_id": sess_id, "closed": closed}

        playing = bool(body.get("playing", False))
        want_reset = bool(body.get("reset", False))
        raw_b64 = str(body.get("pcm_base64") or body.get("audio") or "").strip()
        if raw_b64.startswith("data:") and "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        pcm_bytes = base64.b64decode(raw_b64)
        pcm_f32 = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0

        with self._gpu_lock:
            if self._sleeping:
                self.wake_up()
            self._expire_idle_atd_sessions()
            sess = self._atd_sessions.get(sess_id)
            if sess is None:
                if not self._atd_free_slots:
                    raise EngineOverloadedError(
                        f"All {self.atd_detector.backbone.max_streams} Fish ATD turn-detection session slots are busy"
                    )
                slot = self._atd_free_slots.popleft()
                sess = self.atd_detector.create_session(slot=slot)
                self._atd_sessions[sess_id] = sess
            elif want_reset:
                sess.reset()
            sess.last_used_monotonic = time.monotonic()
            out = sess.step_chunk_pcm(pcm_f32, playing=playing)
            sess.last_used_monotonic = time.monotonic()

        return {
            "session_id": sess_id,
            "raw_token": out.raw_token,
            "agg_token": out.agg_token,
            "decoded_token": out.decoded_token,
            "probs": out.probs,
            "in_turn": out.in_turn,
            "pending_eager": out.pending_eager,
            "reset_reason": out.reset_reason,
        }


__all__ = [
    "AtdStepResult",
    "CLASS_BACKGROUND",
    "DEFAULT_TURN_TOKEN_IDS",
    "FISH_AUDIO_END_ID",
    "FISH_AUDIO_PAD_ID",
    "FISH_AUDIO_START_ID",
    "FISH_IM_END_ID",
    "FISH_IM_START_ID",
    "FISH_SAMPLE_RATE",
    "FishAtdSession",
    "FishAtdTurnDetector",
    "FishCausalAudioEncoder",
    "FishLogMelFrontend",
    "FishRealtimeRunner",
    "SessionResetPolicy",
    "TURN_TOKEN_ORDER",
    "TurnStateMachine",
    "TwoChunkAggregator",
    "build_slaney_mel_filterbank",
    "extract_speakable_thinker_reply",
    "get_feat_extract_output_lengths",
]
