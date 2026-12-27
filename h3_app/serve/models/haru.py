"""Native PyTorch + Triton `Haru Full-Duplex` (`Haru-4B` & `Haru-122B-A10B-Preview-NVFP4`) runner (`h3_app.serve.models.haru`).

Implements bit-exact numerical parity with `higurashi-ai/Haru` and `Ryu1845/vllm-omni` (`haru/`)
with zero `vllm_omni` or `transformers` dependencies:
- Supports both 32-layer dense `Haru-4B` (`H=2560`, tied embeddings) and 48-layer Qwen3.5-MoE
  `Haru-122B-A10B-Preview-NVFP4` (`H=3072`, ModelOpt NVFP4 routed experts + added `expert_bias`
  top-8 selection + unbiased softmax + sigmoid-gated shared expert + untied `lm_head`).
- Exact RMSNorm split: zero-centered `(1 + w)` `gemma_rms_norm` on `lm.layers.*.{input_layernorm,
  post_attention_layernorm, self_attn.q_norm, self_attn.k_norm}` and `lm.norm`, vs 1-centered `w`
  `qwen3_rms_norm` on `linear_attn.norm`, `{model,user}_audio_proj.norm`, `head.layers.*.norm`,
  and `VibeVoiceCodec`.
- 3-stream input fusion (`embed_tokens[tok] + model_audio_proj(scale(m_lat)) + user_audio_proj(scale(u_lat))`),
  float32 `stream_weight` recomputation on `[PAD=248076, EOP=248071]` + `eop_bias`, DRY n-gram
  repetition penalty, and single-pass 1-step `MeanFlowHead` with distilled `omega_embed(1 - 1 / w)`.
- 33-state causal `VibeVoiceCodec` (`24 kHz`, `3200` samples/frame = `7.5 Hz`).
- `DuplexFrameScheduler` coalescing dual-host cross-wired podcast ticks into a single `B = 2` GPU
  step while interleaving 64-token chunked reference prefills so live 7.5 Hz ticks never stall.
- Full OpenAI-Realtime-compatible `WS /v1/realtime` (`?duplex=1`) handler + `<0.5s` pinned-RAM
  `sleep()` & `wake_up()`.
"""

from __future__ import annotations

import asyncio
import base64
import collections
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import threading
from typing import Any, Callable
import uuid

import numpy as np
import torch
import torch.nn.functional as F

from ..codecs.modded_dac import decode_audio_bytes_mono
from ..codecs.vibevoice import HARU_FRAME_SAMPLES, HARU_SAMPLE_RATE, VibeVoiceCodec, VibeVoiceCodecState
from ..io import PinnedBulkLoader
from ..kernels.linear_attn import gdn_decode_step, gdn_prefill_slot
from ..kernels.moe import nvfp4_moe_forward
from ..kernels.norm_rope import apply_partial_rope, build_rope_cache, gemma_rms_norm, qwen3_rms_norm
from ..kernels.paged_attn import (
    gather_paged_kv,
    paged_gqa_decode,
    paged_kv_write_decode,
    paged_kv_write_prefill,
)
from ..memory import (
    EngineOverloadedError,
    HybridRecurrentPool,
    PagedKVPool,
    offload_tensor_refs_to_cpu,
    restore_tensor_refs_to_device,
)
from ..sched.duplex import (
    DryRepetitionState,
    DuplexFrameScheduler,
    FixedFramePcmAppendBuffer,
    HaruStreamDetokenizer,
)

HARU_DEFAULT_PAD_ID = 248076
HARU_DEFAULT_EOP_ID = 248071
HARU_DEFAULT_EOS_ID = 248044
PREFILL_CHUNK_TOKENS = 64


# ---------------------------------------------------------------------------
# Sub-Module Weights (`AudioProjector`, `MeanFlowHead`, `HaruLayer`)
# ---------------------------------------------------------------------------


@dataclass
class _AudioProjectorWeights:
    fc1_w: torch.Tensor
    fc1_b: torch.Tensor
    norm_w: torch.Tensor  # 1-centered RMSNorm (`eps=1e-6`)
    fc2_w: torch.Tensor
    fc2_b: torch.Tensor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.linear(x, self.fc1_w, self.fc1_b)
        h = qwen3_rms_norm(h, self.norm_w, eps=1e-6)
        return F.linear(h, self.fc2_w, self.fc2_b)


@dataclass
class _ScalarEmbedWeights:
    fc1_w: torch.Tensor
    fc2_w: torch.Tensor

    def forward(self, values: torch.Tensor, freqs_128: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        args = values.float().reshape(-1, 1) * freqs_128.unsqueeze(0)  # [B, 128]
        feats = torch.cat((torch.cos(args), torch.sin(args)), dim=-1).to(dtype)  # [B, 256]
        return F.linear(F.silu(F.linear(feats, self.fc1_w)), self.fc2_w)


@dataclass
class _MeanFlowLayerWeights:
    norm_w: torch.Tensor  # 1-centered RMSNorm (`eps=1e-5`)
    ada_w: torch.Tensor   # [3*H, H], no bias
    gate_w: torch.Tensor  # [3*H, H], no bias
    up_w: torch.Tensor    # [3*H, H], no bias
    down_w: torch.Tensor  # [H, 3*H], no bias


class HaruMeanFlowHead:
    """Single-pass 1-step `MeanFlowHead` with distilled `omega_embed(1 - 1 / guidance_scale)` CFG."""

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        hidden_size: int,
        latent_dim: int,
        norm_eps: float,
        interval_embed: float,
        latent_proj_w: torch.Tensor,
        cond_proj_w: torch.Tensor,
        t_embed: _ScalarEmbedWeights,
        dt_embed: _ScalarEmbedWeights,
        h_embed: _ScalarEmbedWeights,
        omega_embed: _ScalarEmbedWeights,
        layers: list[_MeanFlowLayerWeights],
        final_ada_w: torch.Tensor,
        final_proj_w: torch.Tensor,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.hidden_size = int(hidden_size)
        self.latent_dim = int(latent_dim)
        self.norm_eps = float(norm_eps)
        self.interval_embed = float(interval_embed)

        self.latent_proj_w = latent_proj_w
        self.cond_proj_w = cond_proj_w
        self.t_embed = t_embed
        self.dt_embed = dt_embed
        self.h_embed = h_embed
        self.omega_embed = omega_embed
        self.layers = layers
        self.final_ada_w = final_ada_w
        self.final_proj_w = final_proj_w

        self.freqs_128 = torch.exp(
            -math.log(10000.0) * torch.arange(128, dtype=torch.float32, device=self.device) / 128.0
        )
        self.const_tdh = self._compute_const_tdh()

    def _compute_const_tdh(self) -> torch.Tensor:
        z0 = torch.tensor([0.0], dtype=torch.float32, device=self.device)
        dt = torch.tensor([self.interval_embed], dtype=torch.float32, device=self.device)
        h1 = torch.tensor([1.0], dtype=torch.float32, device=self.device)
        return (
            self.t_embed.forward(z0, self.freqs_128, self.dtype).float()
            + self.dt_embed.forward(dt, self.freqs_128, self.dtype).float()
            + self.h_embed.forward(h1, self.freqs_128, self.dtype).float()
        ).to(self.dtype)

    def rebuild_constants(self) -> None:
        self.freqs_128 = torch.exp(
            -math.log(10000.0) * torch.arange(128, dtype=torch.float32, device=self.device) / 128.0
        )
        self.const_tdh = self._compute_const_tdh()

    def weight_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            (self, "latent_proj_w"),
            (self, "cond_proj_w"),
            (self, "final_ada_w"),
            (self, "final_proj_w"),
            (self, "freqs_128"),
            (self, "const_tdh"),
            (self.t_embed, "fc1_w"),
            (self.t_embed, "fc2_w"),
            (self.dt_embed, "fc1_w"),
            (self.dt_embed, "fc2_w"),
            (self.h_embed, "fc1_w"),
            (self.h_embed, "fc2_w"),
            (self.omega_embed, "fc1_w"),
            (self.omega_embed, "fc2_w"),
        ]
        for lw in self.layers:
            refs.extend((lw, a) for a in ("norm_w", "ada_w", "gate_w", "up_w", "down_w"))
        return refs

    @classmethod
    def from_weights(
        cls,
        raw: dict[str, torch.Tensor],
        hcfg: dict[str, Any],
        *,
        device: torch.device,
        dtype: torch.dtype,
        prefix: str = "head.",
    ) -> "HaruMeanFlowHead":
        hidden = int(hcfg.get("hidden_size", 2560))
        lat_dim = int(hcfg.get("latent_dim", 64))
        n_layers = int(hcfg.get("num_layers", 4))
        norm_eps = float(hcfg.get("norm_eps", 1e-5))
        interval_embed = float(hcfg.get("interval_embed", 7.0))

        def _pop_se(name: str) -> _ScalarEmbedWeights:
            return _ScalarEmbedWeights(
                fc1_w=raw.pop(f"{prefix}{name}.fc1.weight"),
                fc2_w=raw.pop(f"{prefix}{name}.fc2.weight"),
            )

        layers: list[_MeanFlowLayerWeights] = []
        for i in range(n_layers):
            lp = f"{prefix}layers.{i}"
            layers.append(
                _MeanFlowLayerWeights(
                    norm_w=raw.pop(f"{lp}.norm.weight"),
                    ada_w=raw.pop(f"{lp}.ada.weight"),
                    gate_w=raw.pop(f"{lp}.ffn.gate_proj.weight"),
                    up_w=raw.pop(f"{lp}.ffn.up_proj.weight"),
                    down_w=raw.pop(f"{lp}.ffn.down_proj.weight"),
                )
            )

        return cls(
            device=device,
            dtype=dtype,
            hidden_size=hidden,
            latent_dim=lat_dim,
            norm_eps=norm_eps,
            interval_embed=interval_embed,
            latent_proj_w=raw.pop(f"{prefix}latent_proj.weight"),
            cond_proj_w=raw.pop(f"{prefix}cond_proj.weight"),
            t_embed=_pop_se("t_embed"),
            dt_embed=_pop_se("dt_embed"),
            h_embed=_pop_se("h_embed"),
            omega_embed=_pop_se("omega_embed"),
            layers=layers,
            final_ada_w=raw.pop(f"{prefix}final.ada.weight"),
            final_proj_w=raw.pop(f"{prefix}final.proj.weight"),
        )

    @torch.inference_mode()
    def sample(
        self,
        hidden: torch.Tensor,
        noise: torch.Tensor,
        guidance_scales: torch.Tensor,
    ) -> torch.Tensor:
        """1-step MeanFlow Euler step: `hidden [B, H]`, `noise [B, 64]`, `guidance_scales [B]` -> `z_norm [B, 64]` fp32."""
        omega = 1.0 - 1.0 / guidance_scales.float().clamp(min=1e-3)
        omega_emb = self.omega_embed.forward(omega, self.freqs_128, self.dtype)
        c = F.silu(
            (
                F.linear(hidden.to(self.dtype), self.cond_proj_w).float()
                + self.const_tdh.float()
                + omega_emb.float()
            ).to(self.dtype)
        )

        x = F.linear(noise.to(self.dtype), self.latent_proj_w)
        for lw in self.layers:
            shift, scale, gate = F.linear(c, lw.ada_w).chunk(3, dim=-1)
            # 1-centered `lw.norm_w`, modulated by `(1 + scale) + shift`
            u = qwen3_rms_norm(x, lw.norm_w, eps=self.norm_eps)
            u = (u.float() * (1.0 + scale.float()) + shift.float()).to(self.dtype)
            ffn = F.linear(F.silu(F.linear(u, lw.gate_w)) * F.linear(u, lw.up_w), lw.down_w)
            x = (x.float() + gate.float() * ffn.float()).to(self.dtype)

        shift_f, scale_f = F.linear(c, self.final_ada_w).chunk(2, dim=-1)
        xf = x.float()
        x_non_affine = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)
        mod_f = (x_non_affine * (1.0 + scale_f.float()) + shift_f.float()).to(self.dtype)
        velocity = F.linear(mod_f, self.final_proj_w)
        return noise.float() + velocity.float()


@dataclass
class _HaruBackboneLayerWeights:
    layer_idx: int
    is_full_attn: bool
    is_moe: bool
    attn_ord: int
    gdn_ord: int
    in_norm_w: torch.Tensor    # zero-centered `(1 + w)`
    post_norm_w: torch.Tensor  # zero-centered `(1 + w)`
    # Full-attention (`is_full_attn == True`)
    q_proj_w: torch.Tensor | None = None
    k_proj_w: torch.Tensor | None = None
    v_proj_w: torch.Tensor | None = None
    o_proj_w: torch.Tensor | None = None
    q_norm_w: torch.Tensor | None = None  # zero-centered `(1 + w)`
    k_norm_w: torch.Tensor | None = None  # zero-centered `(1 + w)`
    # Linear-attention (`is_full_attn == False`)
    in_qkv_w: torch.Tensor | None = None
    in_z_w: torch.Tensor | None = None
    in_b_w: torch.Tensor | None = None
    in_a_w: torch.Tensor | None = None
    conv1d_w: torch.Tensor | None = None
    g_decay: torch.Tensor | None = None
    dt_bias: torch.Tensor | None = None
    gdn_norm_w: torch.Tensor | None = None  # 1-centered `w`!
    gdn_out_w: torch.Tensor | None = None
    # Dense FFN (`Haru-4B`)
    gate_proj_w: torch.Tensor | None = None
    up_proj_w: torch.Tensor | None = None
    down_proj_w: torch.Tensor | None = None
    # Biased-Router ModelOpt NVFP4 MoE + Gated Shared Expert (`Haru-122B-NVFP4`)
    router_w: torch.Tensor | None = None
    expert_bias: torch.Tensor | None = None
    w13_packed: torch.Tensor | None = None   # U8 [E, 2*I, H//2] (`even=gate, odd=up`)
    w13_scale: torch.Tensor | None = None    # F8 [E, 2*I, H//16]
    w13_global: torch.Tensor | None = None   # F32 [E, 2] (`[gate_s2, up_s2]`)
    w2_packed: torch.Tensor | None = None    # U8 [E, H, I//2]
    w2_scale: torch.Tensor | None = None     # F8 [E, H, I//16]
    w2_global: torch.Tensor | None = None    # F32 [E]
    sh_gate_w: torch.Tensor | None = None
    sh_up_w: torch.Tensor | None = None
    sh_down_w: torch.Tensor | None = None
    sh_gate_scalar_w: torch.Tensor | None = None


# ---------------------------------------------------------------------------
# Duplex Session State & Scheduler Tickets
# ---------------------------------------------------------------------------


@dataclass
class _HaruSession:
    session_id: str
    slot: int
    instructions: str
    ref_pcm_24k: np.ndarray | None
    guidance_scale: float
    speak_first: bool
    temperature: float
    top_k: int
    top_p: float
    eop_bias: float
    dry_enabled: bool
    seed: int

    codec_state: VibeVoiceCodecState
    pcm_buffer: FixedFramePcmAppendBuffer
    dry_state: DryRepetitionState
    detokenizer: HaruStreamDetokenizer
    rng: torch.Generator

    started: bool = False
    seq_pos: int = 0
    force_text: int = 0
    last_token: int = HARU_DEFAULT_PAD_ID
    last_model_latent: torch.Tensor | None = None  # CPU/device float32 [1, 64]
    closed: bool = False


@dataclass
class _HaruPrefillTicket:
    session: _HaruSession
    embeds_chunk: torch.Tensor  # [C, H]
    start_pos: int


@dataclass
class _HaruDecodeTicket:
    session: _HaruSession
    user_pcm_frame: np.ndarray | None  # None on Frame 0 (`seq == 1`), float32 [frame_samples] on `seq >= 2`
    frame0_hidden: torch.Tensor | None = None  # [1, H] precomputed by prompt prefill on `seq == 1`


@dataclass
class HaruFrameEmission:
    token_id: int
    pcm16_bytes: bytes
    transcript_delta: str


# ---------------------------------------------------------------------------
# `HaruDuplexRunner`
# ---------------------------------------------------------------------------


class HaruDuplexRunner:
    """Unified `h3-serve` runner for `Haru-4B` & `Haru-122B-A10B-Preview-NVFP4` (`WS /v1/realtime`)."""

    def __init__(
        self,
        *,
        model_id: str,
        model_dir: Path,
        device: torch.device,
        dtype: torch.dtype,
        is_moe: bool,
        codec: VibeVoiceCodec,
        head: HaruMeanFlowHead,
        latent_scale: torch.Tensor,
        latent_bias: torch.Tensor,
        model_audio_proj: _AudioProjectorWeights,
        user_audio_proj: _AudioProjectorWeights,
        embed_w: torch.Tensor,
        final_norm_w: torch.Tensor,
        lm_head_w: torch.Tensor,
        stream_weight: torch.Tensor,
        layers: list[_HaruBackboneLayerWeights],
        kv_pool: PagedKVPool,
        recurrent_pool: HybridRecurrentPool,
        encode_text_fn: Callable[[str], list[int]],
        decode_tokens_fn: Callable[[list[int]], str],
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
        sample_rate: int,
        frame_samples: int,
        latent_dim: int,
        pad_token_id: int,
        eop_token_id: int,
        eos_token_id: int,
        max_sessions: int,
        max_seq_len: int,
    ) -> None:
        self.model_id = model_id
        self.model_dir = model_dir
        self.device = device
        self.dtype = dtype
        self.is_moe = bool(is_moe)
        self.codec = codec
        self.head = head
        self.latent_scale = latent_scale
        self.latent_bias = latent_bias
        self.model_audio_proj = model_audio_proj
        self.user_audio_proj = user_audio_proj

        self.embed_w = embed_w
        self.final_norm_w = final_norm_w
        self.lm_head_w = lm_head_w
        self.stream_weight = stream_weight
        self.layers = layers
        self.kv_pool = kv_pool
        self.recurrent_pool = recurrent_pool
        self._encode_text = encode_text_fn
        self._decode_tokens = decode_tokens_fn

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

        self.sample_rate = int(sample_rate)
        self.frame_samples = int(frame_samples)
        self.latent_dim = int(latent_dim)
        self.pad_token_id = int(pad_token_id)
        self.eop_token_id = int(eop_token_id)
        self.eos_token_id = int(eos_token_id)
        self.max_sessions = max(2, int(max_sessions))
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
            (self.max_sessions, self.num_heads, max_splits, self.head_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self._splitk_lse = torch.empty(
            (self.max_sessions, self.num_heads, max_splits),
            dtype=torch.float32,
            device=self.device,
        )

        # Cached steady-state silence latent (`codec.encode(zeros(16 * frame_samples))[0, -1].float()`)
        with torch.inference_mode():
            sil_pcm = torch.zeros((1, 16 * self.frame_samples), dtype=self.dtype, device=self.device)
            self.silence_latent = self.codec.encode(sil_pcm)[0, -1:].float().contiguous()  # [1, 64]

        self._sessions: dict[str, _HaruSession] = {}
        self._free_slots: collections.deque[int] = collections.deque(range(self.max_sessions))
        self._sess_lock = threading.Lock()
        self._gpu_lock = threading.RLock()
        self._sleeping = False

        self.scheduler = DuplexFrameScheduler[Any, Any](
            name=f"haru-{self.model_id}",
            step_batch_fn=self._exec_decode_batch,
            prefill_chunk_fn=self._exec_prefill_chunk,
            coalesce_window_s=0.0025,
            max_batch_size=self.max_sessions,
        )

    # ------------------------------------------------------------------
    # `ManagedModelRunner` Protocol & `<0.5s` Pinned-RAM Sleep/Wake
    # ------------------------------------------------------------------

    @property
    def is_sleeping(self) -> bool:
        return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._sess_lock:
            return len(self._sessions) + self.scheduler.queued_count()

    def footprint_mib(self) -> float:
        return (76.5 if self.is_moe else 10.0) * 1024.0

    def stats(self) -> dict[str, Any]:
        with self._sess_lock:
            n_sess = len(self._sessions)
        return {
            "sleeping": self._sleeping,
            "is_moe": self.is_moe,
            "active_sessions": n_sess,
            "max_sessions": self.max_sessions,
            "queued_frames": self.scheduler.queued_count(),
            "kv_allocated_pages": self.kv_pool.num_pages - len(self.kv_pool.free_pages),
            "kv_total_pages": self.kv_pool.num_pages,
        }

    def stop(self) -> None:
        self.scheduler.stop()
        with self._sess_lock:
            for sid in list(self._sessions):
                sess = self._sessions.pop(sid)
                sess.closed = True
                if sess.slot >= 0:
                    self.kv_pool.free_slot(sess.slot)
                    self._free_slots.append(sess.slot)

    def _weight_refs(self) -> list[tuple[Any, Any]]:
        tied = self.lm_head_w.data_ptr() == self.embed_w.data_ptr()
        refs: list[tuple[Any, Any]] = [
            *self.codec.weight_refs(),
            *self.head.weight_refs(),
            (self, "latent_scale"),
            (self, "latent_bias"),
            (self, "embed_w"),
            (self, "final_norm_w"),
            (self, "stream_weight"),
            (self, "silence_latent"),
            (self, "rope_cos"),
            (self, "rope_sin"),
            (self, "_splitk_o"),
            (self, "_splitk_lse"),
            (self.model_audio_proj, "fc1_w"),
            (self.model_audio_proj, "fc1_b"),
            (self.model_audio_proj, "norm_w"),
            (self.model_audio_proj, "fc2_w"),
            (self.model_audio_proj, "fc2_b"),
            (self.user_audio_proj, "fc1_w"),
            (self.user_audio_proj, "fc1_b"),
            (self.user_audio_proj, "norm_w"),
            (self.user_audio_proj, "fc2_w"),
            (self.user_audio_proj, "fc2_b"),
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
                "expert_bias",
                "w13_packed",
                "w13_scale",
                "w13_global",
                "w2_packed",
                "w2_scale",
                "w2_global",
                "sh_gate_w",
                "sh_up_w",
                "sh_down_w",
                "sh_gate_scalar_w",
            ):
                if getattr(lw, attr) is not None:
                    refs.append((lw, attr))
        return refs

    def sleep(self) -> None:
        with self._gpu_lock:
            if self._sleeping:
                return
            if self.active_requests > 0:
                raise RuntimeError("Cannot sleep HaruDuplexRunner while duplex sessions are active.")
            self.kv_pool.drop_all()
            self.recurrent_pool.drop_all()
            offload_tensor_refs_to_cpu(self._weight_refs(), self.device, pin=True)
            self._sleeping = True

    def wake_up(self) -> None:
        with self._gpu_lock:
            if not self._sleeping:
                return
            restore_tensor_refs_to_device(self._weight_refs(), self.device)
            self.codec.device = self.device
            self.head.device = self.device
            self.head.rebuild_constants()
            self.kv_pool.restore_initial(self.device)
            self.recurrent_pool.restore_initial(self.device)
            self.rope_cos, self.rope_sin = build_rope_cache(
                self.max_seq_len + 64, self.rotary_dim, self.rope_theta, self.device, dtype=self.dtype
            )
            self._sleeping = False

    # ------------------------------------------------------------------
    # Checkpoint Loading (`Haru-4B` Dense & `Haru-122B-NVFP4` MoE)
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        model_id: str = "higurashi-ai/Haru-4B",
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        max_sessions: int = 8,
        max_seq_len: int = 8192,
        initial_kv_pages: int = 128,
        capture_graphs: bool = True,
        stamp: Callable[[str], None] = lambda _m: None,
        encode_text_fn: Callable[[str], list[int]] | None = None,
        decode_tokens_fn: Callable[[list[int]], str] | None = None,
    ) -> "HaruDuplexRunner":
        del capture_graphs
        folder = Path(model_dir).resolve()
        dev = torch.device(device)
        target_dtype = dtype or (torch.bfloat16 if dev.type == "cuda" else torch.float32)

        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        lm_cfg = cfg.get("lm") or {}
        c_cfg = cfg.get("codec") or {}
        h_cfg = cfg.get("head") or {}

        is_moe = ("moe" in str(lm_cfg.get("model_type") or "").lower()) or bool(lm_cfg.get("num_experts"))
        n_layers = int(lm_cfg.get("num_hidden_layers", 48 if is_moe else 32))
        hidden = int(lm_cfg.get("hidden_size", 3072 if is_moe else 2560))
        n_heads = int(lm_cfg.get("num_attention_heads", 32 if is_moe else 16))
        n_kv = int(lm_cfg.get("num_key_value_heads", 2 if is_moe else 4))
        head_dim = int(lm_cfg.get("head_dim", 256))
        eps = float(lm_cfg.get("rms_norm_eps", 1e-6))

        rope_p = lm_cfg.get("rope_parameters") or {}
        partial_f = float(rope_p.get("partial_rotary_factor", lm_cfg.get("partial_rotary_factor", 0.25)))
        rotary_dim = max(2, int(round(head_dim * partial_f)))
        rope_theta = float(rope_p.get("rope_theta", 10_000_000.0))

        lin_kh = int(lm_cfg.get("linear_num_key_heads", 16))
        lin_vh = int(lm_cfg.get("linear_num_value_heads", 64 if is_moe else 32))
        lin_hd = int(lm_cfg.get("linear_key_head_dim", 128))
        lin_conv_dim = 2 * lin_kh * lin_hd + lin_vh * lin_hd

        n_experts = int(lm_cfg.get("num_experts", 256))
        moe_topk = int(lm_cfg.get("num_experts_per_tok", 8))

        sample_rate = int(cfg.get("sample_rate", HARU_SAMPLE_RATE))
        latent_dim = int(cfg.get("latent_dim", 64))
        pad_id = int(cfg.get("pad_token_id", HARU_DEFAULT_PAD_ID))
        eop_id = int(cfg.get("eop_token_id", HARU_DEFAULT_EOP_ID))
        eos_id = int(lm_cfg.get("eos_token_id", HARU_DEFAULT_EOS_ID))
        layer_types = lm_cfg.get("layer_types") or []

        if encode_text_fn is None or decode_tokens_fn is None:
            from tokenizers import Tokenizer

            tk = Tokenizer.from_file(str(folder / "tokenizer.json"))
            encode_text_fn = lambda s: [int(i) for i in tk.encode(s, add_special_tokens=False).ids]
            decode_tokens_fn = lambda ids: tk.decode([int(i) for i in ids], skip_special_tokens=False)

        stamp(f"DMA-streaming Haru ({'122B-NVFP4 MoE' if is_moe else '4B Dense'}) + MeanFlowHead + VibeVoiceCodec")
        with PinnedBulkLoader(dev) as bulk:
            idx_p = folder / "model.safetensors.index.json"

            def _dt_for(name: str, src_dt: torch.dtype) -> torch.dtype:
                if name.endswith((".expert_bias", ".weight_scale_2", ".input_scale")) or name in {
                    "latent_scale",
                    "latent_bias",
                }:
                    return torch.float32
                if ".mlp.experts." in name and (name.endswith(".weight") or name.endswith(".weight_scale")):
                    return src_dt  # preserve U8 / F8_E4M3 packed NVFP4 tensors!
                return target_dtype if src_dt.is_floating_point else src_dt

            if idx_p.is_file():
                wm = json.loads(idx_p.read_text(encoding="utf-8")).get("weight_map") or {}
                keep_keys = [k for k in wm if not k.endswith(".input_scale")]
                raw, _ = bulk.load_sharded_dir_to_device(folder, keys=keep_keys, dtype_for=_dt_for)
            else:
                st_p = folder / "model.safetensors"
                _, hdr, _ = bulk.read_header(st_p)
                keep_keys = [k for k in hdr if k != "__metadata__" and not k.endswith(".input_scale")]
                raw, _ = bulk.load_tensors_to_device(st_p, keep_keys, dtype_for=_dt_for)

        codec = VibeVoiceCodec.from_weights(raw, c_cfg, device=dev, dtype=target_dtype, prefix="codec.")
        eff_frame_samples = int(cfg.get("frame_samples", codec.frame_samples))
        head = HaruMeanFlowHead.from_weights(raw, h_cfg, device=dev, dtype=target_dtype, prefix="head.")

        latent_scale = raw.pop("latent_scale").float()
        latent_bias = raw.pop("latent_bias").float()

        def _pop_proj(pfx: str) -> _AudioProjectorWeights:
            return _AudioProjectorWeights(
                fc1_w=raw.pop(f"{pfx}.fc1.weight"),
                fc1_b=raw.pop(f"{pfx}.fc1.bias"),
                norm_w=raw.pop(f"{pfx}.norm.weight"),
                fc2_w=raw.pop(f"{pfx}.fc2.weight"),
                fc2_b=raw.pop(f"{pfx}.fc2.bias"),
            )

        model_audio_proj = _pop_proj("model_audio_proj")
        user_audio_proj = _pop_proj("user_audio_proj")

        embed_w = raw.pop("lm.embed_tokens.weight")
        final_norm_w = raw.pop("lm.norm.weight")
        lm_head_w = raw.pop("lm_head.weight", None)
        if lm_head_w is None:
            lm_head_w = embed_w

        stream_weight = (
            lm_head_w.index_select(0, torch.tensor([pad_id, eop_id], dtype=torch.long, device=dev))
            .float()
            .contiguous()
        )

        layers: list[_HaruBackboneLayerWeights] = []
        attn_ord = 0
        gdn_ord = 0
        for i in range(n_layers):
            lp = f"lm.layers.{i}"
            is_full = (
                (str(layer_types[i]).lower() == "full_attention")
                if i < len(layer_types)
                else ((i + 1) % 4 == 0)
            )
            lw = _HaruBackboneLayerWeights(
                layer_idx=i,
                is_full_attn=is_full,
                is_moe=is_moe,
                attn_ord=(attn_ord if is_full else -1),
                gdn_ord=(-1 if is_full else gdn_ord),
                in_norm_w=raw.pop(f"{lp}.input_layernorm.weight"),
                post_norm_w=raw.pop(f"{lp}.post_attention_layernorm.weight"),
            )
            if is_full:
                lw.q_proj_w = raw.pop(f"{lp}.self_attn.q_proj.weight")
                lw.k_proj_w = raw.pop(f"{lp}.self_attn.k_proj.weight")
                lw.v_proj_w = raw.pop(f"{lp}.self_attn.v_proj.weight")
                lw.o_proj_w = raw.pop(f"{lp}.self_attn.o_proj.weight")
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

            if not is_moe:
                lw.gate_proj_w = raw.pop(f"{lp}.mlp.gate_proj.weight")
                lw.up_proj_w = raw.pop(f"{lp}.mlp.up_proj.weight")
                lw.down_proj_w = raw.pop(f"{lp}.mlp.down_proj.weight")
            else:
                lw.router_w = raw.pop(f"{lp}.mlp.gate.weight")
                lw.expert_bias = raw.pop(f"{lp}.mlp.expert_bias").float().contiguous()
                lw.sh_gate_w = raw.pop(f"{lp}.mlp.shared_expert.gate_proj.weight")
                lw.sh_up_w = raw.pop(f"{lp}.mlp.shared_expert.up_proj.weight")
                lw.sh_down_w = raw.pop(f"{lp}.mlp.shared_expert.down_proj.weight")
                lw.sh_gate_scalar_w = raw.pop(f"{lp}.mlp.shared_expert_gate.weight")

                # Stack per-expert ModelOpt NVFP4 `gate_proj` + `up_proj` row-interleaved `[gate, up]`
                g_p = [raw.pop(f"{lp}.mlp.experts.{e}.gate_proj.weight") for e in range(n_experts)]
                u_p = [raw.pop(f"{lp}.mlp.experts.{e}.up_proj.weight") for e in range(n_experts)]
                g_s = [raw.pop(f"{lp}.mlp.experts.{e}.weight_scale" if f"{lp}.mlp.experts.{e}.weight_scale" in raw else f"{lp}.mlp.experts.{e}.gate_proj.weight_scale") for e in range(n_experts)]
                u_s = [raw.pop(f"{lp}.mlp.experts.{e}.up_proj.weight_scale") for e in range(n_experts)]
                g_g = [raw.pop(f"{lp}.mlp.experts.{e}.gate_proj.weight_scale_2").reshape(()) for e in range(n_experts)]
                u_g = [raw.pop(f"{lp}.mlp.experts.{e}.up_proj.weight_scale_2").reshape(()) for e in range(n_experts)]
                d_p = [raw.pop(f"{lp}.mlp.experts.{e}.down_proj.weight") for e in range(n_experts)]
                d_s = [raw.pop(f"{lp}.mlp.experts.{e}.down_proj.weight_scale") for e in range(n_experts)]
                d_g = [raw.pop(f"{lp}.mlp.experts.{e}.down_proj.weight_scale_2").reshape(()) for e in range(n_experts)]

                gp_t = torch.stack(g_p, dim=0)  # [E, I, H//2]
                up_t = torch.stack(u_p, dim=0)
                inter_sz = int(gp_t.shape[1])
                lw.w13_packed = torch.stack((gp_t, up_t), dim=2).reshape(n_experts, 2 * inter_sz, gp_t.shape[2]).contiguous()
                gs_t = torch.stack(g_s, dim=0)
                us_t = torch.stack(u_s, dim=0)
                lw.w13_scale = torch.stack((gs_t, us_t), dim=2).reshape(n_experts, 2 * inter_sz, gs_t.shape[2]).contiguous()
                lw.w13_global = torch.stack((torch.stack(g_g), torch.stack(u_g)), dim=-1).float().contiguous()  # [E, 2]
                lw.w2_packed = torch.stack(d_p, dim=0).contiguous()
                lw.w2_scale = torch.stack(d_s, dim=0).contiguous()
                lw.w2_global = torch.stack(d_g).float().contiguous()  # [E]

            layers.append(lw)

        eff_sessions = max(2, int(max_sessions))
        kv_pool = PagedKVPool(
            num_layers=max(1, attn_ord),
            num_kv_heads=n_kv,
            head_dim=head_dim,
            max_streams=eff_sessions,
            max_context_tokens=int(max_seq_len),
            initial_pages=max(16, int(initial_kv_pages)),
            dtype=target_dtype,
            device=dev,
        )
        rec_pool = HybridRecurrentPool(
            num_layers=max(1, gdn_ord),
            max_slots=eff_sessions,
            conv_dim=lin_conv_dim,
            conv_kernel=4,
            num_value_heads=lin_vh,
            value_head_dim=lin_hd,
            key_head_dim=lin_hd,
            dtype=target_dtype,
            device=dev,
        )

        return cls(
            model_id=model_id,
            model_dir=folder,
            device=dev,
            dtype=target_dtype,
            is_moe=is_moe,
            codec=codec,
            head=head,
            latent_scale=latent_scale,
            latent_bias=latent_bias,
            model_audio_proj=model_audio_proj,
            user_audio_proj=user_audio_proj,
            embed_w=embed_w,
            final_norm_w=final_norm_w,
            lm_head_w=lm_head_w,
            stream_weight=stream_weight,
            layers=layers,
            kv_pool=kv_pool,
            recurrent_pool=rec_pool,
            encode_text_fn=encode_text_fn,
            decode_tokens_fn=decode_tokens_fn,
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
            sample_rate=sample_rate,
            frame_samples=eff_frame_samples,
            latent_dim=latent_dim,
            pad_token_id=pad_id,
            eop_token_id=eop_id,
            eos_token_id=eos_id,
            max_sessions=eff_sessions,
            max_seq_len=int(max_seq_len),
        )

    # ------------------------------------------------------------------
    # Exact 3-Stream Fusion, Backbone Forward, & Prompt Builder
    # ------------------------------------------------------------------

    def scale_latents(self, raw: torch.Tensor) -> torch.Tensor:
        return (raw.float() + self.latent_bias.float()) * self.latent_scale.float()

    def unscale_latents(self, normalized: torch.Tensor) -> torch.Tensor:
        return normalized.float() / self.latent_scale.float() - self.latent_bias.float()

    def embed_streams(
        self,
        tokens: torch.Tensor,
        model_latents: torch.Tensor,
        user_latents: torch.Tensor,
        *,
        model_mask: torch.Tensor | None = None,
        user_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse `embed_tokens[tokens] + model_audio_proj(scale(m_lat)) + user_audio_proj(scale(u_lat))`."""
        tok = tokens.to(device=self.device, dtype=torch.long)
        x = F.embedding(tok, self.embed_w)
        ym = self.model_audio_proj.forward(self.scale_latents(model_latents.to(self.device)).to(self.dtype))
        if model_mask is not None:
            ym = ym * model_mask.to(device=self.device, dtype=self.dtype).unsqueeze(-1)
        yu = self.user_audio_proj.forward(self.scale_latents(user_latents.to(self.device)).to(self.dtype))
        if user_mask is not None:
            yu = yu * user_mask.to(device=self.device, dtype=self.dtype).unsqueeze(-1)
        return (x.float() + ym.float() + yu.float()).to(self.dtype)

    def _ffn(self, lw: _HaruBackboneLayerWeights, m_in: torch.Tensor) -> torch.Tensor:
        if not lw.is_moe:
            assert lw.gate_proj_w is not None and lw.up_proj_w is not None and lw.down_proj_w is not None
            return F.linear(F.silu(F.linear(m_in, lw.gate_proj_w)) * F.linear(m_in, lw.up_proj_w), lw.down_proj_w)

        assert lw.router_w is not None and lw.expert_bias is not None
        assert lw.w13_packed is not None and lw.w13_scale is not None and lw.w13_global is not None
        assert lw.w2_packed is not None and lw.w2_scale is not None and lw.w2_global is not None
        assert lw.sh_gate_w is not None and lw.sh_up_w is not None and lw.sh_down_w is not None
        assert lw.sh_gate_scalar_w is not None

        # Haru ADDS `expert_bias` BEFORE top-k selection, then applies softmax to UNBIASED `router_logits`!
        router_logits = F.linear(m_in.float(), lw.router_w.float())
        k_eff = min(self.moe_topk, int(router_logits.shape[-1]))
        top_ids_i64 = torch.topk(router_logits + lw.expert_bias.float().unsqueeze(0), k=k_eff, dim=-1).indices
        top_weights = torch.softmax(router_logits.gather(-1, top_ids_i64), dim=-1).to(m_in.dtype)

        routed = nvfp4_moe_forward(
            m_in,
            top_ids_i64.to(torch.int32),
            top_weights,
            lw.w13_packed,
            lw.w13_scale,
            lw.w13_global,
            lw.w2_packed,
            lw.w2_scale,
            lw.w2_global,
            gate_first=True,
        )
        shared = F.linear(F.silu(F.linear(m_in, lw.sh_gate_w)) * F.linear(m_in, lw.sh_up_w), lw.sh_down_w)
        shared_gate = torch.sigmoid(F.linear(m_in, lw.sh_gate_scalar_w).float())
        return (routed.float() + shared_gate * shared.float()).to(m_in.dtype)

    def prefill_slot(self, slot: int, x_in: torch.Tensor, *, start_pos: int = 0) -> torch.Tensor:
        seq_len = int(x_in.shape[0])
        if seq_len == 0:
            return torch.empty((0, self.hidden_size), dtype=self.dtype, device=self.device)
        end_pos = start_pos + seq_len
        if end_pos > self.rope_cos.shape[0]:
            self.rope_cos, self.rope_sin = build_rope_cache(
                end_pos + 256, self.rotary_dim, self.rope_theta, self.device, dtype=self.dtype
            )
        if not self.kv_pool.ensure_slot_tokens(slot, end_pos):
            raise EngineOverloadedError("Haru PagedKVPool capacity exhausted during prefill")
        slot_pages = self.kv_pool.block_table[slot]
        pos = torch.arange(start_pos, end_pos, dtype=torch.int32, device=self.device)
        x = x_in.to(device=self.device, dtype=self.dtype)
        q_total = self.num_heads * self.head_dim
        assert self.kv_pool.k_pool is not None and self.kv_pool.v_pool is not None
        assert self.recurrent_pool.conv is not None and self.recurrent_pool.recurrent is not None

        for lw in self.layers:
            u = gemma_rms_norm(x, lw.in_norm_w, eps=self.rms_norm_eps)
            if lw.is_full_attn:
                assert lw.q_proj_w is not None and lw.k_proj_w is not None and lw.v_proj_w is not None
                assert lw.o_proj_w is not None and lw.q_norm_w is not None and lw.k_norm_w is not None
                qg = F.linear(u, lw.q_proj_w).view(seq_len, self.num_heads, 2 * self.head_dim)
                q_raw, gate = qg.chunk(2, dim=-1)
                k_raw = F.linear(u, lw.k_proj_w).view(seq_len, self.num_kv_heads, self.head_dim)
                v_raw = F.linear(u, lw.v_proj_w).view(seq_len, self.num_kv_heads, self.head_dim).contiguous()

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
                attn_delta = F.linear(gated, lw.o_proj_w)
            else:
                assert lw.in_qkv_w is not None and lw.in_z_w is not None and lw.in_b_w is not None and lw.in_a_w is not None
                assert lw.conv1d_w is not None and lw.g_decay is not None and lw.dt_bias is not None
                assert lw.gdn_norm_w is not None and lw.gdn_out_w is not None
                gdn_o = gdn_prefill_slot(
                    F.linear(u, lw.in_qkv_w),
                    F.linear(u, lw.in_z_w),
                    F.linear(u, lw.in_b_w),
                    F.linear(u, lw.in_a_w),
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
                    qk_eps=1e-6,
                )
                attn_delta = F.linear(gdn_o, lw.gdn_out_w)

            x = (x.float() + attn_delta.float()).to(self.dtype)
            m_in = gemma_rms_norm(x, lw.post_norm_w, eps=self.rms_norm_eps)
            ffn_delta = self._ffn(lw, m_in)
            x = (x.float() + ffn_delta.float()).to(self.dtype)

        return gemma_rms_norm(x, self.final_norm_w, eps=self.rms_norm_eps)

    def decode_step_batch(
        self,
        x_in: torch.Tensor,
        *,
        slot_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        bsz = int(x_in.shape[0])
        max_p = int(positions.max().item()) + 1
        if max_p > self.rope_cos.shape[0]:
            self.rope_cos, self.rope_sin = build_rope_cache(
                max_p + 256, self.rotary_dim, self.rope_theta, self.device, dtype=self.dtype
            )
        for s_val, p_val in zip(slot_ids.tolist(), positions.tolist()):
            if not self.kv_pool.ensure_slot_tokens(int(s_val), int(p_val) + 1):
                raise EngineOverloadedError("Haru PagedKVPool capacity exhausted during decode")

        seq_lens = (positions + 1).to(torch.int32)
        x = x_in.to(device=self.device, dtype=self.dtype)
        q_total = self.num_heads * self.head_dim
        assert self.kv_pool.k_pool is not None and self.kv_pool.v_pool is not None
        assert self.recurrent_pool.conv is not None and self.recurrent_pool.recurrent is not None

        for lw in self.layers:
            u = gemma_rms_norm(x, lw.in_norm_w, eps=self.rms_norm_eps)
            if lw.is_full_attn:
                assert lw.q_proj_w is not None and lw.k_proj_w is not None and lw.v_proj_w is not None
                assert lw.o_proj_w is not None and lw.q_norm_w is not None and lw.k_norm_w is not None
                qg = F.linear(u, lw.q_proj_w).view(bsz, self.num_heads, 2 * self.head_dim)
                q_raw, gate = qg.chunk(2, dim=-1)
                k_raw = F.linear(u, lw.k_proj_w).view(bsz, self.num_kv_heads, self.head_dim)
                v_raw = F.linear(u, lw.v_proj_w).view(bsz, self.num_kv_heads, self.head_dim).contiguous()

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
                attn_delta = F.linear(gated, lw.o_proj_w)
            else:
                assert lw.in_qkv_w is not None and lw.in_z_w is not None and lw.in_b_w is not None and lw.in_a_w is not None
                assert lw.conv1d_w is not None and lw.g_decay is not None and lw.dt_bias is not None
                assert lw.gdn_norm_w is not None and lw.gdn_out_w is not None
                gdn_o = gdn_decode_step(
                    F.linear(u, lw.in_qkv_w),
                    F.linear(u, lw.in_z_w),
                    F.linear(u, lw.in_b_w),
                    F.linear(u, lw.in_a_w),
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
                    qk_eps=1e-6,
                )
                attn_delta = F.linear(gdn_o, lw.gdn_out_w)

            x = (x.float() + attn_delta.float()).to(self.dtype)
            m_in = gemma_rms_norm(x, lw.post_norm_w, eps=self.rms_norm_eps)
            ffn_delta = self._ffn(lw, m_in)
            x = (x.float() + ffn_delta.float()).to(self.dtype)

        return gemma_rms_norm(x, self.final_norm_w, eps=self.rms_norm_eps)

    @staticmethod
    def _trim_reference_pcm(pcm_24k: np.ndarray, sr: int) -> np.ndarray:
        """Silence-trim reference at `-45 dBFS` over `20 ms` RMS windows with `0.2 s` margin, capped to `180 s`."""
        arr = np.asarray(pcm_24k, dtype=np.float32).reshape(-1)
        max_samples = 180 * sr
        if arr.size > max_samples:
            arr = arr[-max_samples:]
        win = max(1, int(round(0.02 * sr)))
        n_w = arr.size // win
        if n_w >= 4:
            thresh = 10.0 ** (-45.0 / 20.0)
            rms_w = np.sqrt(np.mean(arr[: n_w * win].reshape(n_w, win) ** 2, axis=1))
            voiced = np.flatnonzero(rms_w >= thresh)
            if voiced.size > 0:
                margin = int(round(0.2 * sr))
                s0 = max(0, int(voiced[0]) * win - margin)
                s1 = min(arr.size, (int(voiced[-1]) + 1) * win + margin)
                arr = arr[s0:s1]
        return arr

    def build_session_prompt_embeddings(self, sess: _HaruSession) -> torch.Tensor:
        """Build 3-stream `[Character Card | Voice Reference | Opening Grid]` embeddings (`haru_spec.md` §5.1)."""
        card_ids: list[int] = []
        if sess.instructions.strip():
            card_ids = self._encode_text(f"<|im_start|>system\n{sess.instructions.strip()}<|im_end|>\n")
        p_len = len(card_ids)

        ref_latents = torch.zeros((0, self.latent_dim), dtype=torch.float32, device=self.device)
        room_tone = self.silence_latent.clone()  # [1, 64]
        if sess.ref_pcm_24k is not None and sess.ref_pcm_24k.size > 0:
            ref_t = torch.from_numpy(sess.ref_pcm_24k).to(device=self.device, dtype=self.dtype)
            # Fresh zero codec state for reference encoding (session live `codec_state` stays clean!)
            ref_mean = self.codec.encode(ref_t)  # [1, R, 64]
            ref_latents = self.codec.sample(ref_mean, generator=sess.rng)[0]  # [R, 64] float32
            whole_frames = int(sess.ref_pcm_24k.size) // self.frame_samples
            if whole_frames >= 1 and int(ref_latents.shape[0]) >= whole_frames:
                energies = np.mean(
                    sess.ref_pcm_24k[: whole_frames * self.frame_samples].reshape(whole_frames, self.frame_samples) ** 2,
                    axis=1,
                )
                quiet_idx = int(np.argmin(energies))
                room_tone = ref_latents[quiet_idx : quiet_idx + 1].clone()
        r_len = int(ref_latents.shape[0])

        open_ids: list[int] = []
        if sess.speak_first:
            open_ids = [self.pad_token_id, self.eop_token_id]
        elif p_len == 0 and r_len == 0:
            open_ids = [self.pad_token_id]
        o_len = len(open_ids)

        total_n = p_len + r_len + o_len
        if total_n == 0:
            open_ids = [self.pad_token_id]
            o_len = 1
            total_n = 1

        ref_ids = ([self.pad_token_id] * (r_len - 1) + [self.eop_token_id]) if r_len > 0 else []
        all_tokens = torch.tensor([*card_ids, *ref_ids, *open_ids], dtype=torch.long, device=self.device)

        m_lat = torch.zeros((total_n, self.latent_dim), dtype=torch.float32, device=self.device)
        u_lat = torch.zeros((total_n, self.latent_dim), dtype=torch.float32, device=self.device)
        m_mask = torch.zeros((total_n,), dtype=torch.bool, device=self.device)
        u_mask = torch.zeros((total_n,), dtype=torch.bool, device=self.device)

        if r_len > 0:
            m_lat[p_len : p_len + r_len] = ref_latents
            m_mask[p_len : p_len + r_len] = True
        if o_len > 0:
            m_lat[p_len + r_len :] = room_tone.expand(o_len, -1)
            u_lat[p_len + r_len :] = self.silence_latent.expand(o_len, -1)
            m_mask[p_len + r_len :] = True
            u_mask[p_len + r_len :] = True

        return self.embed_streams(all_tokens, m_lat, u_lat, model_mask=m_mask, user_mask=u_mask)

    # ------------------------------------------------------------------
    # Emit Step, Batched 7.5 Hz Scheduler Callbacks, & Session Lifecycle
    # ------------------------------------------------------------------

    def _emit_from_hidden(self, sess: _HaruSession, hidden_1_h: torch.Tensor) -> HaruFrameEmission:
        """Execute DRY penalty, float32 `PAD`/`EOP` recompute + `eop_bias`, sampling, MeanFlowHead, & Codec decode."""
        logits = F.linear(hidden_1_h.float(), self.lm_head_w.float())[0]  # [V] float32

        if sess.dry_enabled:
            sess.dry_state.apply_inplace(logits)

        # Float32 `stream_weight` recomputation on `[PAD, EOP]`
        stream_vals = (hidden_1_h.float() @ self.stream_weight.T)[0]  # [2]
        logits[self.pad_token_id] = stream_vals[0]
        logits[self.eop_token_id] = stream_vals[1] + float(sess.eop_bias)

        if sess.force_text > 0:
            logits[self.eos_token_id] = float("-inf")
            logits[self.eop_token_id] = float("-inf")
            logits[self.pad_token_id] = float("-inf")
            sess.force_text -= 1

        if sess.temperature <= 0.0:
            tok_id = int(torch.argmax(logits).item())
        else:
            scaled = logits / max(float(sess.temperature), 1e-6)
            vocab_n = int(scaled.shape[0])
            if sess.top_k > 0 and sess.top_k < vocab_n:
                top_vals, top_idxs = torch.topk(scaled, k=sess.top_k, dim=-1)
            else:
                top_vals, top_idxs = torch.sort(scaled, descending=True)
            probs = torch.softmax(top_vals, dim=-1)
            if 0.0 < sess.top_p < 1.0:
                csum = torch.cumsum(probs, dim=-1)
                keep = (csum - probs) < sess.top_p
                keep[0] = True
                probs = torch.where(keep, probs, torch.zeros_like(probs))
                probs = probs / probs.sum().clamp_min(1e-12)
            u = float(torch.rand((1,), generator=sess.rng, dtype=torch.float32).item())
            cdf = torch.cumsum(probs, dim=-1)
            hit = (cdf >= u) & (probs > 0.0)
            pick = int(torch.argmax(hit.to(torch.int32)).item()) if bool(hit.any()) else 0
            tok_id = int(top_idxs[pick].item())

        if sess.dry_enabled:
            sess.dry_state.record(tok_id)

        # Single-pass 1-step `MeanFlowHead` + `VibeVoiceCodec` streaming decode
        mf_noise = torch.randn((1, self.latent_dim), generator=sess.rng, dtype=torch.float32).to(
            device=self.device, dtype=self.dtype
        )
        g_scale = torch.tensor([sess.guidance_scale], dtype=torch.float32, device=self.device)
        z_norm = self.head.sample(hidden_1_h, mf_noise, g_scale)  # [1, 64] float32
        raw_model_latent = self.unscale_latents(z_norm)  # [1, 64] float32

        audio_out = self.codec.decode(raw_model_latent.unsqueeze(1), state=sess.codec_state)  # [1, frame_samples]
        pcm16 = self.codec.to_pcm16(audio_out[0]).detach().cpu().numpy().astype("<i2").tobytes()
        tx_delta = sess.detokenizer.push(tok_id)

        sess.last_token = tok_id
        sess.last_model_latent = raw_model_latent.detach()
        return HaruFrameEmission(token_id=tok_id, pcm16_bytes=pcm16, transcript_delta=tx_delta)

    def _exec_prefill_chunk(self, ticket: _HaruPrefillTicket) -> torch.Tensor:
        with self._gpu_lock:
            if self._sleeping:
                self.wake_up()
            hid = self.prefill_slot(ticket.session.slot, ticket.embeds_chunk, start_pos=ticket.start_pos)
            return hid[-1:].clone()

    def _exec_decode_batch(self, tickets: list[_HaruDecodeTicket]) -> list[HaruFrameEmission]:
        with self._gpu_lock:
            if self._sleeping:
                self.wake_up()

            # Separate Frame-0 tickets (already prefilled) from Live `seq >= 2` tickets (batched `B`-stream step!)
            emissions: list[HaruFrameEmission | None] = [None] * len(tickets)
            live_indices: list[int] = []
            live_embeds: list[torch.Tensor] = []
            live_slots: list[int] = []
            live_positions: list[int] = []

            for idx, tk in enumerate(tickets):
                sess = tk.session
                if tk.frame0_hidden is not None:
                    emissions[idx] = self._emit_from_hidden(sess, tk.frame0_hidden)
                    continue

                assert tk.user_pcm_frame is not None and sess.last_model_latent is not None
                u_pcm = torch.from_numpy(tk.user_pcm_frame).to(device=self.device, dtype=self.dtype)
                u_mean = self.codec.encode(u_pcm.unsqueeze(0), state=sess.codec_state)  # [1, 1, 64]
                u_lat = self.codec.sample(u_mean, generator=sess.rng)[0]  # [1, 64] float32
                tok_t = torch.tensor([sess.last_token], dtype=torch.long, device=self.device)
                emb_1 = self.embed_streams(tok_t, sess.last_model_latent, u_lat)  # [1, H]

                live_indices.append(idx)
                live_embeds.append(emb_1)
                live_slots.append(sess.slot)
                live_positions.append(sess.seq_pos)
                sess.seq_pos += 1

            if live_indices:
                x_batch = torch.cat(live_embeds, dim=0)  # [B_live, H]
                slot_t = torch.tensor(live_slots, dtype=torch.int32, device=self.device)
                pos_t = torch.tensor(live_positions, dtype=torch.int32, device=self.device)
                hid_batch = self.decode_step_batch(x_batch, slot_ids=slot_t, positions=pos_t)
                for b_i, orig_idx in enumerate(live_indices):
                    emissions[orig_idx] = self._emit_from_hidden(
                        tickets[orig_idx].session, hid_batch[b_i : b_i + 1]
                    )

            return [em for em in emissions if em is not None]

    def open_session(self, session_cfg: dict[str, Any]) -> _HaruSession:
        extra = session_cfg.get("extra_body") if isinstance(session_cfg.get("extra_body"), dict) else {}
        instructions = str(session_cfg.get("instructions") or "").strip()
        guidance = float(extra.get("guidance_scale", session_cfg.get("guidance_scale", 1.5)))
        if not (1.0 <= guidance <= 2.0):
            raise ValueError(f"guidance_scale must be in [1.0, 2.0], got {guidance}")
        eop_bias = float(extra.get("eop_bias", session_cfg.get("eop_bias", 0.0)))
        if abs(eop_bias) > 100.0:
            raise ValueError(f"abs(eop_bias) must be <= 100.0, got {eop_bias}")
        speak_first = bool(extra.get("speak_first", session_cfg.get("speak_first", False)))
        dry_on = bool(extra.get("dry", session_cfg.get("dry", True)))
        temperature = float(session_cfg.get("temperature", extra.get("temperature", 0.7)))
        top_k = int(extra.get("top_k", session_cfg.get("top_k", 25)))
        top_p = float(extra.get("top_p", session_cfg.get("top_p", 1.0)))
        raw_seed = extra.get("seed", session_cfg.get("seed"))
        seed = int(raw_seed) if raw_seed is not None else int(uuid.uuid4().int & 0x7FFFFFFF)

        ref_pcm: np.ndarray | None = None
        raw_ref = str(session_cfg.get("ref_audio") or "").strip()
        if raw_ref:
            if raw_ref.startswith("data:") and "," in raw_ref:
                raw_ref = raw_ref.split(",", 1)[1]
            ref_bytes = base64.b64decode(raw_ref)
            decoded_24k = decode_audio_bytes_mono(ref_bytes, self.sample_rate)
            ref_pcm = self._trim_reference_pcm(decoded_24k, self.sample_rate)

        with self._sess_lock:
            if not self._free_slots:
                raise EngineOverloadedError(f"All {self.max_sessions} Haru duplex session slots are busy")
            slot = self._free_slots.popleft()
            sid = f"sess_{uuid.uuid4().hex[:12]}"

        rng = torch.Generator(device="cpu")
        rng.manual_seed(seed)
        with self._gpu_lock:
            if self._sleeping:
                self.wake_up()
            if self.kv_pool.available_pages() < 1:
                with self._sess_lock:
                    self._free_slots.appendleft(slot)
                raise EngineOverloadedError("Haru PagedKVPool capacity exhausted")
            self.kv_pool.free_slot(slot)
            self.recurrent_pool.reset_slot(slot)

        sess = _HaruSession(
            session_id=sid,
            slot=slot,
            instructions=instructions,
            ref_pcm_24k=ref_pcm,
            guidance_scale=guidance,
            speak_first=speak_first,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eop_bias=eop_bias,
            dry_enabled=dry_on,
            seed=seed,
            codec_state=self.codec.new_state(),
            pcm_buffer=FixedFramePcmAppendBuffer(self.frame_samples),
            dry_state=DryRepetitionState(exempt_ids={self.eos_token_id, self.eop_token_id, self.pad_token_id}),
            detokenizer=HaruStreamDetokenizer(
                self._decode_tokens,
                silent_ids={self.eop_token_id, self.pad_token_id},
                eos_id=self.eos_token_id,
            ),
            rng=rng,
            force_text=(1 if speak_first else 0),
        )
        with self._sess_lock:
            self._sessions[sid] = sess
        return sess

    def close_session(self, sess: _HaruSession | None) -> None:
        if sess is None:
            return
        with self._sess_lock:
            removed = self._sessions.pop(sess.session_id, None)
            if removed is None or sess.closed:
                return
            sess.closed = True
            slot = sess.slot
            sess.slot = -1
        if slot >= 0:
            with self._gpu_lock:
                if not self._sleeping:
                    self.kv_pool.free_slot(slot)
            with self._sess_lock:
                self._free_slots.append(slot)

    def step_session_append(self, sess: _HaruSession, raw_audio_b64: str, fmt: str = "pcm_f32le") -> list[HaruFrameEmission]:
        """Process one `input_audio_buffer.append` on `sess` (`seq == 1` starts & emits Frame 0; `seq >= 2` steps 7.5 Hz)."""
        if not sess.started:
            sess.started = True
            with self._gpu_lock:
                if self._sleeping:
                    self.wake_up()
                prompt_embeds = self.build_session_prompt_embeddings(sess)

            total_p = int(prompt_embeds.shape[0])
            last_h: torch.Tensor | None = None
            for c0 in range(0, total_p, PREFILL_CHUNK_TOKENS):
                chunk = prompt_embeds[c0 : min(total_p, c0 + PREFILL_CHUNK_TOKENS)]
                last_h = self.scheduler.submit_prefill_chunk(
                    sess.session_id,
                    _HaruPrefillTicket(session=sess, embeds_chunk=chunk, start_pos=c0),
                )
            assert last_h is not None
            sess.seq_pos = total_p
            em0 = self.scheduler.submit_decode(
                sess.session_id,
                _HaruDecodeTicket(session=sess, user_pcm_frame=None, frame0_hidden=last_h),
            )
            return [em0]

        raw_bytes = base64.b64decode(str(raw_audio_b64 or ""))
        if not raw_bytes:
            return []
        fmt_low = str(fmt or "pcm_f32le").lower()
        if "16" in fmt_low:
            n_even = (len(raw_bytes) // 2) * 2
            samples = np.frombuffer(raw_bytes[:n_even], dtype="<i2").astype(np.float32) / 32768.0
        else:
            n_mult4 = (len(raw_bytes) // 4) * 4
            samples = np.frombuffer(raw_bytes[:n_mult4], dtype="<f4").astype(np.float32)

        frames = sess.pcm_buffer.append(samples)
        outs: list[HaruFrameEmission] = []
        for frame in frames:
            if (sess.seq_pos + 1) >= self.max_seq_len:
                raise ValueError(f"Haru duplex session exceeded max_seq_len ({self.max_seq_len})")
            em = self.scheduler.submit_decode(
                sess.session_id,
                _HaruDecodeTicket(session=sess, user_pcm_frame=frame),
            )
            outs.append(em)
        return outs

    # ------------------------------------------------------------------
    # FastAPI `WS /v1/realtime` (`?duplex=1`) Handler
    # ------------------------------------------------------------------

    async def handle_realtime_websocket(self, ws: Any) -> None:
        from starlette.websockets import WebSocketDisconnect

        await ws.accept()
        sess: _HaruSession | None = None
        resp_id = f"resp_{uuid.uuid4().hex[:10]}"
        item_id = f"item_{uuid.uuid4().hex[:10]}"
        sent_resp_created = False

        try:
            while True:
                raw_msg = await ws.receive_text()
                if not raw_msg:
                    continue
                event = json.loads(raw_msg)
                etype = str(event.get("type") or "")

                if etype == "session.update":
                    if sess is not None and sess.started:
                        await ws.send_text(
                            json.dumps(
                                {
                                    "event_id": f"evt_{uuid.uuid4().hex[:10]}",
                                    "type": "error",
                                    "error": {
                                        "type": "invalid_request_error",
                                        "code": "session_locked",
                                        "message": "Cannot modify Haru duplex session after streaming has started",
                                    },
                                }
                            )
                        )
                        continue
                    if sess is not None:
                        await asyncio.to_thread(self.close_session, sess)
                        sess = None
                    try:
                        scfg = event.get("session") if isinstance(event.get("session"), dict) else {}
                        sess = await asyncio.to_thread(self.open_session, scfg)
                    except Exception as exc:
                        await ws.send_text(
                            json.dumps(
                                {
                                    "event_id": f"evt_{uuid.uuid4().hex[:10]}",
                                    "type": "error",
                                    "error": {
                                        "type": "invalid_request_error",
                                        "code": "invalid_session_config",
                                        "message": str(exc),
                                    },
                                }
                            )
                        )
                        continue

                    sess_obj = {
                        "id": sess.session_id,
                        "model": self.model_id,
                        "input_audio_format": "pcm_f32le",
                        "output_audio_format": "pcm16",
                        "sample_rate_hz": self.sample_rate,
                    }
                    await ws.send_text(
                        json.dumps(
                            {
                                "event_id": f"evt_{uuid.uuid4().hex[:10]}",
                                "type": "session.created",
                                "session": sess_obj,
                            }
                        )
                    )
                    await ws.send_text(
                        json.dumps(
                            {
                                "event_id": f"evt_{uuid.uuid4().hex[:10]}",
                                "type": "session.updated",
                                "session": sess_obj,
                            }
                        )
                    )

                elif etype == "input_audio_buffer.append":
                    if sess is None:
                        sess = await asyncio.to_thread(self.open_session, {})
                    try:
                        emissions = await asyncio.to_thread(
                            self.step_session_append,
                            sess,
                            str(event.get("audio") or ""),
                            str(event.get("format") or "pcm_f32le"),
                        )
                    except Exception as exc:
                        await ws.send_text(
                            json.dumps(
                                {
                                    "event_id": f"evt_{uuid.uuid4().hex[:10]}",
                                    "type": "error",
                                    "error": {"type": "server_error", "code": "step_failed", "message": str(exc)},
                                }
                            )
                        )
                        continue

                    if emissions and not sent_resp_created:
                        sent_resp_created = True
                        await ws.send_text(
                            json.dumps(
                                {
                                    "event_id": f"evt_{uuid.uuid4().hex[:10]}",
                                    "type": "response.created",
                                    "response": {"id": resp_id, "status": "in_progress"},
                                }
                            )
                        )
                    for em in emissions:
                        if em.transcript_delta:
                            await ws.send_text(
                                json.dumps(
                                    {
                                        "event_id": f"evt_{uuid.uuid4().hex[:10]}",
                                        "type": "response.output_audio_transcript.delta",
                                        "response_id": resp_id,
                                        "item_id": item_id,
                                        "output_index": 0,
                                        "content_index": 0,
                                        "delta": em.transcript_delta,
                                    }
                                )
                            )
                        await ws.send_text(
                            json.dumps(
                                {
                                    "event_id": f"evt_{uuid.uuid4().hex[:10]}",
                                    "type": "response.output_audio.delta",
                                    "response_id": resp_id,
                                    "item_id": item_id,
                                    "output_index": 0,
                                    "content_index": 0,
                                    "delta": base64.b64encode(em.pcm16_bytes).decode("ascii"),
                                    "format": "pcm16",
                                    "sample_rate_hz": self.sample_rate,
                                }
                            )
                        )

                elif etype == "session.close":
                    if sess is not None:
                        await asyncio.to_thread(self.close_session, sess)
                        sess = None
                    await ws.send_text(
                        json.dumps({"event_id": f"evt_{uuid.uuid4().hex[:10]}", "type": "session.closed"})
                    )
                    break
        except WebSocketDisconnect:
            pass
        finally:
            if sess is not None:
                await asyncio.to_thread(self.close_session, sess)


__all__ = [
    "HARU_DEFAULT_EOP_ID",
    "HARU_DEFAULT_EOS_ID",
    "HARU_DEFAULT_PAD_ID",
    "HaruDuplexRunner",
    "HaruFrameEmission",
    "HaruMeanFlowHead",
]
