"""Zero-`inworld` Inworld Voice Isolator v1.5 runner (`h3_app.serve.models.voice_isolator`).

Implements the 48 kHz band-split DualPathAttention + DualPathMamba voice isolator natively on PyTorch:
- Reads embedded JSON architecture config from `.safetensors` metadata (exact upstream format)
  and streams weights via `PinnedBulkLoader`.
- Float32 selective state-space scan with a Triton CUDA path and PyTorch fallback.
- Exact complex mask + bounded residual per-band decoder and overlapping crossfade `enhance()`.
- Serves `POST /v1/audio/separate` (`vocals` + optional `backing` residual WAV, or batched `clips`).
- `<0.15s` pinned-RAM `/sleep` & `/wake_up`.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import math
from pathlib import Path
import threading
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from h3_app.serve.audio_io import decode_audio_bytes_mono, encode_pcm16_wav
from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.kernels.norm_rope import HAS_TRITON, can_use_triton, tl, triton
from h3_app.serve.models._common import (
    offload_module_to_pinned_cpu as _offload_module_to_pinned_cpu,
    restore_module_to_device as _restore_module_to_device,
)

DEFAULT_VOICE_ISOLATOR_MODEL_ID = "inworld/voice-isolator-v1.5"
DEFAULT_BAND_PLAN: tuple[tuple[int, int], ...] = (
    (100, 1000),
    (250, 4000),
    (500, 8000),
    (1000, 16000),
    (2000, 24000),
)
_STATE_PREFIXES = ("_forward_module.", "module.", "model.", "isolator.")
_TRAINING_ONLY_PREFIXES = (
    "discriminator.",
    "disc.",
    "ema.",
    "optimizer.",
    "scheduler.",
    "enhance_decoder.",
    "decision_head.",
    "accompaniment_decoder.",
    "vocals_decoder.",
    "vocals_adapters.",
    "vocals_refiner.",
    "vocals_refiner_gates",
    "vocals_refiner_stereo.",
    "stereo_adapters.",
    "policy_embedding.",
    "vocals_policy_embedding",
)


# ---------------------------------------------------------------------------
# Configuration & Pure-PyTorch Band-Split Network (Exact Upstream Key Layout)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class VoiceIsolatorConfig:
    width: int = 320
    block_types: tuple[str, ...] = ("transformer", "mamba", "transformer", "mamba", "transformer", "mamba", "transformer")
    num_heads: int = 8
    n_fft: int = 2048
    hop_length: int = 480
    sample_rate: int = 48000
    band_plan: tuple[tuple[int, int], ...] = DEFAULT_BAND_PLAN
    correction_bound: float = 0.5
    chunk_seconds: float = 12.0
    overlap_seconds: float = 2.0
    exclusive_self_attention: bool = True
    exclusive_axes: str = "time"
    mamba_state: int = 16
    mamba_conv: int = 4
    mamba_expand: int = 2
    causal: bool = False
    lookahead_frames: int = 0
    lookahead_frames_choices: tuple[int, ...] = ()
    dual_mode: bool = False
    mode_film: bool = False
    attention_window_frames: int = 0
    offline_passes: int = 1

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "VoiceIsolatorConfig":
        known = {f.name for f in dataclasses.fields(cls)}
        kwargs = {k: v for k, v in raw.items() if k in known}
        if "block_types" in kwargs:
            kwargs["block_types"] = tuple(kwargs["block_types"])
        if "band_plan" in kwargs:
            kwargs["band_plan"] = tuple(tuple(int(x) for x in p) for p in kwargs["band_plan"])
        if "lookahead_frames_choices" in kwargs:
            kwargs["lookahead_frames_choices"] = tuple(int(x) for x in kwargs["lookahead_frames_choices"])
        return cls(**kwargs)


def _band_edges(cfg: VoiceIsolatorConfig) -> list[tuple[int, int]]:
    n_bins = cfg.n_fft // 2 + 1
    hz_per_bin = cfg.sample_rate / float(cfg.n_fft)
    edges: list[tuple[int, int]] = []
    start = 0
    for width_hz, upto_hz in cfg.band_plan:
        w = max(1, round(width_hz / hz_per_bin))
        upto = min(n_bins, round(upto_hz / hz_per_bin))
        while start < upto:
            end = min(start + w, upto)
            edges.append((start, end))
            start = end
    if start < n_bins:
        edges.append((start, n_bins))
    return edges


if HAS_TRITON:
    @triton.jit
    def _fused_selective_scan_kernel(
        u_ptr,
        dt_ptr,
        a_ptr,
        b_ptr,
        c_ptr,
        d_ptr,
        z_ptr,
        y_ptr,
        su0,
        su1,
        sdt0,
        sdt1,
        sb0,
        sb1,
        sc0,
        sc1,
        sz0,
        sz1,
        sy0,
        sy1,
        frames,
        channels,
        HAS_Z: tl.constexpr,
        D_STATE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Register-resident float32 selective scan across all time steps without 4D intermediates."""
        batch = tl.program_id(1)
        c_offs = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < channels
        n_offs = tl.arange(0, D_STATE)

        a_cn = tl.load(a_ptr + c_offs[:, None] * D_STATE + n_offs[None, :], mask=c_mask[:, None], other=0.0).to(tl.float32)
        d_c = tl.load(d_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        h = tl.zeros((BLOCK_C, D_STATE), dtype=tl.float32)

        u_base = u_ptr + batch * su0
        dt_base = dt_ptr + batch * sdt0
        b_base = b_ptr + batch * sb0
        c_base = c_ptr + batch * sc0
        y_base = y_ptr + batch * sy0
        z_base = z_ptr + batch * sz0

        for t in range(frames):
            u_t = tl.load(u_base + t * su1 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            dt_t = tl.load(dt_base + t * sdt1 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            b_t = tl.load(b_base + t * sb1 + n_offs).to(tl.float32)
            c_t = tl.load(c_base + t * sc1 + n_offs).to(tl.float32)
            decay = tl.math.exp(dt_t[:, None] * a_cn)
            driven = (dt_t * u_t)[:, None] * b_t[None, :]
            h = decay * h + driven
            y_t = tl.sum(h * c_t[None, :], axis=1) + u_t * d_c
            if HAS_Z:
                z_t = tl.load(z_base + t * sz1 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                y_t = y_t * (z_t * tl.sigmoid(z_t))
            tl.store(y_base + t * sy1 + c_offs, y_t, mask=c_mask)


def _selective_scan(
    u: torch.Tensor,
    delta: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    z: torch.Tensor | None = None,
) -> torch.Tensor:
    batch, frames, channels = u.shape
    d_state = int(a.shape[-1])
    if (
        can_use_triton(u)
        and not torch.is_grad_enabled()
        and frames > 0
        and channels > 0
        and d_state in (1, 2, 4, 8, 16, 32, 64)
    ):
        u_in = u if u.stride(-1) == 1 else u.contiguous()
        dt_in = delta if delta.stride(-1) == 1 else delta.contiguous()
        a_in = a.float().contiguous()
        b_in = b if b.stride(-1) == 1 else b.contiguous()
        c_in = c if c.stride(-1) == 1 else c.contiguous()
        d_in = d.float().contiguous()
        has_z = z is not None
        z_in = (z if z.stride(-1) == 1 else z.contiguous()) if z is not None else u_in
        y = torch.empty((batch, frames, channels), dtype=torch.float32, device=u.device)
        block_c = 32 if d_state >= 16 else 64
        with torch.cuda.device(u.device):
            _fused_selective_scan_kernel[(triton.cdiv(channels, block_c), batch)](
                u_in,
                dt_in,
                a_in,
                b_in,
                c_in,
                d_in,
                z_in,
                y,
                u_in.stride(0),
                u_in.stride(1),
                dt_in.stride(0),
                dt_in.stride(1),
                b_in.stride(0),
                b_in.stride(1),
                c_in.stride(0),
                c_in.stride(1),
                z_in.stride(0),
                z_in.stride(1),
                y.stride(0),
                y.stride(1),
                frames,
                channels,
                HAS_Z=has_z,
                D_STATE=d_state,
                BLOCK_C=block_c,
                enable_fp_fusion=False,
            )
        return y

    u, delta, b, c = u.float(), delta.float(), b.float(), c.float()
    a, d = a.float(), d.float()
    h = u.new_zeros(batch, channels, d_state)
    outputs: list[torch.Tensor] = []
    for start in range(0, frames, 64):
        stop = min(start + 64, frames)
        step = delta[:, start:stop]
        decay = torch.exp(step[..., None] * a)
        driven = (step * u[:, start:stop])[..., None] * b[:, start:stop, None, :]
        readout = c[:, start:stop, None, :]
        for t in range(stop - start):
            h = decay[:, t] * h + driven[:, t]
            outputs.append((h * readout[:, t]).sum(-1))
    y = torch.stack(outputs, dim=1) + u * d
    if z is not None:
        y = y * F.silu(z.float())
    return y


def _exclusive(output: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    o32, v32 = output.float(), value.float()
    coeff = (o32 * v32).sum(-1, keepdim=True) / (v32 * v32).sum(-1, keepdim=True).clamp_min(1e-6)
    return (o32 - coeff * v32).to(output.dtype)


class _TimeAttention(nn.Module):
    def __init__(self, width: int, num_heads: int, exclusive: bool, window: int = 0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = width // num_heads
        self.exclusive = exclusive
        self.window = window
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, causal: bool) -> torch.Tensor:
        b, frames, w = x.shape
        qkv = self.qkv(x).view(b, frames, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        half = self.head_dim // 2
        inv = 10000.0 ** (-torch.arange(0, half, device=x.device, dtype=torch.float32) / half)
        angles = torch.outer(torch.arange(frames, device=x.device, dtype=torch.float32), inv)
        cos, sin = angles.cos().to(q.dtype)[None, None], angles.sin().to(q.dtype)[None, None]
        q = torch.cat((q[..., :half] * cos - q[..., half:] * sin, q[..., :half] * sin + q[..., half:] * cos), dim=-1)
        k = torch.cat((k[..., :half] * cos - k[..., half:] * sin, k[..., :half] * sin + k[..., half:] * cos), dim=-1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        if self.exclusive:
            out = _exclusive(out, v)
        return self.proj(out.transpose(1, 2).reshape(b, frames, w))


class _TimeBlock(nn.Module):
    def __init__(self, cfg: VoiceIsolatorConfig, exclusive: bool) -> None:
        super().__init__()
        w = cfg.width
        self.norm1 = nn.LayerNorm(w)
        self.attn = _TimeAttention(w, cfg.num_heads, exclusive, cfg.attention_window_frames)
        self.norm2 = nn.LayerNorm(w)
        self.ffn = nn.Sequential(nn.Linear(w, 4 * w), nn.GELU(), nn.Identity(), nn.Linear(4 * w, w))

    def forward(self, x: torch.Tensor, causal: bool) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), causal)
        return x + self.ffn(self.norm2(x))


class _BandTransformer(nn.Module):
    def __init__(self, cfg: VoiceIsolatorConfig, exclusive: bool) -> None:
        super().__init__()
        w = cfg.width
        self.exclusive = exclusive
        self.self_attn = nn.MultiheadAttention(w, cfg.num_heads, batch_first=True)
        self.linear1 = nn.Linear(w, 4 * w)
        self.linear2 = nn.Linear(4 * w, w)
        self.norm1 = nn.LayerNorm(w)
        self.norm2 = nn.LayerNorm(w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, bands, w = x.shape
        heads = self.self_attn.num_heads
        qkv = F.linear(self.norm1(x), self.self_attn.in_proj_weight, self.self_attn.in_proj_bias)
        q, k, v = qkv.view(b, bands, 3, heads, w // heads).permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(q, k, v)
        if self.exclusive:
            out = _exclusive(out, v)
        x = x + self.self_attn.out_proj(out.transpose(1, 2).reshape(b, bands, w))
        return x + self.linear2(F.gelu(self.linear1(self.norm2(x))))


class _DualPathAttention(nn.Module):
    def __init__(self, cfg: VoiceIsolatorConfig) -> None:
        super().__init__()
        on_time = cfg.exclusive_self_attention and cfg.exclusive_axes in ("both", "time")
        on_band = cfg.exclusive_self_attention and cfg.exclusive_axes in ("both", "band")
        self.time_transformer = _TimeBlock(cfg, on_time)
        self.band_transformer = _BandTransformer(cfg, on_band)

    def forward(self, x: torch.Tensor, causal: bool) -> torch.Tensor:
        b, bands, frames, w = x.shape
        x = self.time_transformer(x.reshape(b * bands, frames, w), causal)
        x = x.reshape(b, bands, frames, w).permute(0, 2, 1, 3)
        x = self.band_transformer(x.reshape(b * frames, bands, w))
        return x.reshape(b, frames, bands, w).permute(0, 2, 1, 3)


class _Mamba(nn.Module):
    def __init__(self, width: int, state: int, conv_k: int, expand: int) -> None:
        super().__init__()
        inner = expand * width
        self.d_state = state
        self.dt_rank = math.ceil(width / 16)
        self.in_proj = nn.Linear(width, 2 * inner, bias=False)
        self.conv1d = nn.Conv1d(inner, inner, conv_k, groups=inner, padding=conv_k - 1)
        self.x_proj = nn.Linear(inner, self.dt_rank + 2 * state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, inner)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, state + 1, dtype=torch.float32)).repeat(inner, 1))
        self.D = nn.Parameter(torch.ones(inner))
        self.out_proj = nn.Linear(inner, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        frames = x.shape[1]
        xz = self.in_proj(x)
        u, z = xz.chunk(2, dim=-1)
        conv = F.conv1d(
            u.transpose(1, 2),
            self.conv1d.weight.to(u.dtype),
            self.conv1d.bias.to(u.dtype),
            padding=self.conv1d.padding[0],
            groups=self.conv1d.groups,
        )[..., :frames]
        u = F.silu(conv).transpose(1, 2)
        dt, b, c = torch.split(self.x_proj(u), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(F.linear(dt, self.dt_proj.weight).float() + self.dt_proj.bias.float())
        y = _selective_scan(u, delta, -torch.exp(self.A_log.float()), b, c, self.D, z)
        return self.out_proj(y.to(xz.dtype))


class _BidirectionalMamba(nn.Module):
    def __init__(self, width: int, state: int, conv_k: int, expand: int, causal: bool) -> None:
        super().__init__()
        self.causal = causal
        self.forward_blocks = _Mamba(width, state, conv_k, expand)
        self.backward_blocks = None if causal else _Mamba(width, state, conv_k, expand)
        self.output_proj = nn.Linear(width if causal else 2 * width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor, causal: bool = False) -> torch.Tensor:
        fwd = self.forward_blocks(x)
        if self.causal:
            return self.norm(self.output_proj(fwd + x))
        if causal or self.backward_blocks is None:
            return self.norm(self.output_proj(torch.cat((fwd + x, torch.zeros_like(x)), dim=-1)))
        bwd = self.backward_blocks(x.flip(1)).flip(1)
        return self.norm(self.output_proj(torch.cat((fwd + x, bwd + x), dim=-1)))


class _DualPathMamba(nn.Module):
    def __init__(self, cfg: VoiceIsolatorConfig) -> None:
        super().__init__()
        args = (cfg.width, cfg.mamba_state, cfg.mamba_conv, cfg.mamba_expand)
        self.time_mamba = _BidirectionalMamba(*args, causal=cfg.causal)
        self.freq_mamba = _BidirectionalMamba(*args, causal=False)

    def forward(self, x: torch.Tensor, causal: bool) -> torch.Tensor:
        b, bands, frames, w = x.shape
        t_in = x.reshape(b * bands, frames, w)
        t_out = t_in + self.time_mamba(t_in, causal)
        f_in = t_out.reshape(b, bands, frames, w).transpose(1, 2).reshape(b * frames, bands, w)
        f_out = f_in + self.freq_mamba(f_in)
        return f_out.reshape(b, frames, bands, w).transpose(1, 2).contiguous()


class _Decoder(nn.Module):
    def __init__(self, width: int, edges: list[tuple[int, int]]) -> None:
        super().__init__()
        self.edges = edges
        self.condition = nn.Linear(2, 2 * width)
        self.register_buffer("controls", torch.tensor([1.0, 0.0]), persistent=False)
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(width),
                    nn.Linear(width, width),
                    nn.GELU(),
                    nn.Linear(width, 4 * (end - start)),
                )
                for start, end in edges
            ]
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        b, _, frames, _ = features.shape
        scale, shift = self.condition(self.controls.to(features.dtype)).chunk(2, dim=-1)
        features = features * (1.0 + scale) + shift
        return torch.cat(
            [
                head(features[:, idx]).float().reshape(b, frames, end - start, 4)
                for idx, ((start, end), head) in enumerate(zip(self.edges, self.heads))
            ],
            dim=2,
        ).permute(0, 2, 1, 3)


class VoiceIsolatorModule(nn.Module):
    """Exact state-dict-compatible Inworld `VoiceIsolatorNetwork`."""

    def __init__(self, cfg: VoiceIsolatorConfig) -> None:
        super().__init__()
        self.config = cfg
        self.edges = _band_edges(cfg)
        self.encoders = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(2 * (e - s)), nn.Linear(2 * (e - s), cfg.width)) for s, e in self.edges]
        )
        self.band_embedding = nn.Parameter(torch.randn(len(self.edges), cfg.width) * 0.02)
        choices = cfg.lookahead_frames_choices
        if choices:
            positions = len(choices) + (1 if cfg.dual_mode else 0)
            self.lookahead_embedding = nn.Embedding(positions, cfg.width)
            default_idx = len(choices) if cfg.dual_mode else choices.index(cfg.lookahead_frames)
            self.register_buffer("lookahead_index", torch.tensor(default_idx), persistent=False)
            if cfg.mode_film:
                self.mode_film = nn.Embedding(positions, 2 * len(cfg.block_types) * cfg.width)
        self.blocks = nn.ModuleList(
            [_DualPathAttention(cfg) if kind == "transformer" else _DualPathMamba(cfg) for kind in cfg.block_types]
        )
        self.denoise_decoder = _Decoder(cfg.width, self.edges)
        self.register_buffer("window", torch.hann_window(cfg.n_fft), persistent=False)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        with torch.autocast(device_type=audio.device.type, enabled=False):
            spec = torch.stft(
                audio.float(),
                n_fft=cfg.n_fft,
                hop_length=cfg.hop_length,
                window=self.window.float(),
                center=True,
                pad_mode="reflect" if audio.shape[-1] > cfg.n_fft // 2 else "constant",
                return_complex=True,
            )
        comp = torch.view_as_real(spec).permute(0, 2, 1, 3)
        feats = torch.stack(
            [enc(comp[:, :, s:e].flatten(2)) for (s, e), enc in zip(self.edges, self.encoders)],
            dim=1,
        )
        feats = feats + self.band_embedding[None, :, None]
        if cfg.lookahead_frames_choices:
            feats = feats + self.lookahead_embedding(self.lookahead_index)[None, None, None]
        film = (
            self.mode_film(self.lookahead_index).view(len(self.blocks), 2, cfg.width)
            if (cfg.lookahead_frames_choices and cfg.mode_film)
            else None
        )
        for idx, block in enumerate(self.blocks):
            feats = block(feats, cfg.causal)
            if film is not None:
                feats = feats * (1.0 + film[idx, 0]) + film[idx, 1]
        raw = self.denoise_decoder(feats)
        mask_delta = torch.view_as_complex((2.0 * torch.tanh(raw[..., :2])).contiguous())
        r_comp = torch.tanh(raw[..., 2:].float())
        r_norm = torch.linalg.vector_norm(r_comp, dim=-1, keepdim=True).clamp(min=1.0)
        residual = r_comp / r_norm * (cfg.correction_bound * spec.abs()[..., None])
        corr = spec * mask_delta + torch.view_as_complex(residual.contiguous())
        with torch.autocast(device_type=audio.device.type, enabled=False):
            delta_wav = torch.istft(
                corr,
                n_fft=cfg.n_fft,
                hop_length=cfg.hop_length,
                window=self.window.float(),
                center=True,
                length=audio.shape[-1],
            )
        return audio.float() + delta_wav

    @torch.inference_mode()
    def enhance(self, audio: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        chunk = max(cfg.hop_length, int(cfg.chunk_seconds * cfg.sample_rate))
        overlap = min(int(cfg.overlap_seconds * cfg.sample_rate), chunk // 2)
        squeeze = audio.ndim == 1
        if squeeze:
            audio = audio.unsqueeze(0)
        n = audio.shape[-1]
        if n <= chunk:
            out = self(audio)
        else:
            out = audio.new_zeros(audio.shape[0], n, dtype=torch.float32)
            weight = audio.new_zeros(n, dtype=torch.float32)
            starts = list(range(0, n - chunk, chunk - overlap)) + [n - chunk]
            for idx, st in enumerate(starts):
                end = st + chunk
                w = torch.ones(chunk, device=audio.device)
                if idx > 0:
                    fade_in = starts[idx - 1] + chunk - overlap - st
                    w[:fade_in] = 0.0
                    if overlap > 0:
                        w[fade_in : fade_in + overlap] = torch.linspace(0.0, 1.0, overlap, device=audio.device)
                if overlap > 0 and end < n:
                    w[-overlap:] = torch.linspace(1.0, 0.0, overlap, device=audio.device)
                out[:, st:end] += self(audio[:, st:end]) * w
                weight[st:end] += w
            out = out / weight.clamp(min=1e-6)
        return out[0] if squeeze else out


# ---------------------------------------------------------------------------
# Native Runner (`ManagedModelRunner`)
# ---------------------------------------------------------------------------


class VoiceIsolatorRunner:
    """Resident `h3-serve` runner for Inworld Voice Isolator v1.5 (48 kHz speech denoising & stems)."""

    model_id: str = DEFAULT_VOICE_ISOLATOR_MODEL_ID

    def __init__(
        self,
        module: VoiceIsolatorModule,
        *,
        model_id: str = DEFAULT_VOICE_ISOLATOR_MODEL_ID,
        device: torch.device | str = "cuda:0",
    ) -> None:
        self.module = module
        self.model_id = model_id
        self.device = torch.device(device)
        self.sample_rate = int(module.config.sample_rate)

        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sleeping = False
        self._active_requests = 0
        self._processed_clips = 0

    @property
    def is_sleeping(self) -> bool:
        with self._state_lock:
            return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return self._active_requests

    def footprint_mib(self) -> float:
        return 1.2 * 1024.0

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "active_requests": int(self._active_requests),
                "processed_clips": int(self._processed_clips),
                "sample_rate": self.sample_rate,
            }

    def sleep(self) -> None:
        with self._lock:
            with self._state_lock:
                if self._sleeping:
                    return
                if self._active_requests > 0:
                    raise RuntimeError("Cannot sleep VoiceIsolatorRunner while requests are active")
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
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            with self._state_lock:
                self._sleeping = False

    def stop(self) -> None:
        with self._lock:
            self.module = None  # type: ignore[assignment]
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    @classmethod
    def load(
        cls,
        model_path: str | Path,
        *,
        model_id: str = DEFAULT_VOICE_ISOLATOR_MODEL_ID,
        device: torch.device | str = "cuda:0",
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "VoiceIsolatorRunner":
        dev = torch.device(device)
        src = Path(model_path).resolve()
        if src.is_dir():
            cands = sorted(src.glob("*.safetensors"))
            if not cands:
                raise FileNotFoundError(f"No Voice Isolator safetensors found in {src}")
            ckpt_file = cands[0]
        else:
            ckpt_file = src

        stamp(f"DMA-streaming Voice Isolator weights from {ckpt_file.name}")
        with PinnedBulkLoader(dev) as bulk:
            _, hdr, meta = bulk.read_header(ckpt_file)
            if "config" not in meta:
                raise ValueError(f"{ckpt_file}: safetensors metadata is missing embedded 'config'")
            cfg = VoiceIsolatorConfig.from_dict(json.loads(meta["config"]))
            raw_sd, _ = bulk.load_tensors_to_device(ckpt_file, list(hdr.keys()))

        state = raw_sd
        for p in _STATE_PREFIXES:
            if any(k.startswith(p) for k in state):
                state = {(k[len(p) :] if k.startswith(p) else k): v for k, v in state.items()}
        state = {k: v for k, v in state.items() if not k.startswith(_TRAINING_ONLY_PREFIXES)}

        module = VoiceIsolatorModule(cfg)
        module.load_state_dict(state, strict=True, assign=True)
        module.to(dev).eval()
        return cls(module, model_id=model_id, device=dev)

    @torch.inference_mode()
    def isolate_waveform(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        wav_t = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)).to(self.device)
        with self._lock:
            if self._sleeping:
                raise RuntimeError("VoiceIsolatorRunner is sleeping; wake_up() before inference")
            voice_t = self.module.enhance(wav_t)
        voice_np = voice_t.detach().float().cpu().numpy()
        if voice_np.shape[0] > samples.shape[0]:
            voice_np = voice_np[: samples.shape[0]]
        elif voice_np.shape[0] < samples.shape[0]:
            voice_np = np.pad(voice_np, (0, samples.shape[0] - voice_np.shape[0]))
        backing_np = (samples.astype(np.float32) - voice_np).astype(np.float32)
        return voice_np, backing_np

    def separate_http(
        self,
        *,
        audio_sources: list[Path | bytes],
        return_backing: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        with self._state_lock:
            self._active_requests += 1
        try:
            outputs: list[dict[str, Any]] = []
            for src in audio_sources:
                if cancel_event is not None and cancel_event.is_set():
                    break
                raw = src.read_bytes() if isinstance(src, Path) else src
                wav_np = decode_audio_bytes_mono(raw, target_sr=self.sample_rate)
                vocals_np, backing_np = self.isolate_waveform(wav_np)
                entry: dict[str, Any] = {
                    "vocals_wav_base64": base64.b64encode(encode_pcm16_wav(vocals_np, self.sample_rate)).decode("ascii"),
                    "sample_rate": self.sample_rate,
                }
                if return_backing:
                    entry["backing_wav_base64"] = base64.b64encode(
                        encode_pcm16_wav(backing_np, self.sample_rate)
                    ).decode("ascii")
                outputs.append(entry)
            with self._state_lock:
                self._processed_clips += len(outputs)
            if len(outputs) == 1:
                return {**outputs[0], "clips": outputs}
            return {"clips": outputs}
        finally:
            with self._state_lock:
                self._active_requests = max(0, self._active_requests - 1)


__all__ = [
    "DEFAULT_VOICE_ISOLATOR_MODEL_ID",
    "VoiceIsolatorConfig",
    "VoiceIsolatorModule",
    "VoiceIsolatorRunner",
]
