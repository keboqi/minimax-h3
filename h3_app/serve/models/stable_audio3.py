"""Zero-`transformers` / zero-`stable_audio_tools` Stable Audio 3 Medium runner (`h3_app.serve.models.stable_audio3`).

Implements `stabilityai/stable-audio-3-medium` natively on PyTorch + Rust `tokenizers`:
- Pure-PyTorch 12-layer `T5GemmaEncoder` (`t5gemma-b-b-ul2`: loads only the 146 `model.encoder.*` BF16 tensors,
  skipping all 194 `model.decoder.*` tensors; `sqrt(768)` BF16 scaling, `(1.0 + w)` `T5GemmaRMSNorm`,
  NeoX 1D RoPE, `attn_logit_softcapping = 50.0` bidirectional attention, `gelu_pytorch_tanh` GeGLU,
  learned `padding_embedding` replacement) + 64-entry LRU prompt conditioner cache.
- `NumberConditioner` (`seconds_total / 384.0` + FP32 `ExpoFourierFeatures(256, 0.5, 10000.0)`).
- 24-layer `DiffusionTransformer` (`DiT`: 64 `memory_tokens`, partial 32-dim RoPE, AdaLN with `sigmoid(1 - gate)`,
  differential self- and cross-attention, `to_local_embed` preserving trained biases on `257`-ch zeros,
  `u_lin * SiLU(u_gate)` SwiGLU, residual `1x1` `preprocess_conv` & `postprocess_conv`).
- `LogSNRShift(rate=0, anchor_logsnr=-6.2, logsnr_end=2.0)` + `sample_flow_pingpong` (`steps = 8`, single-pass
  when `cfg_scale == 1.0`, `[2B]` guided with `float64` `apg_project` when `cfg_scale != 1.0`) scheduled via
  `DiffusionCohortScheduler` for concurrent multi-request adaptive batching.
- Exact FP32 `StableAudio3PretransformDecoder` (`taae_v2` `SAMEDecoder` -> `44.1 kHz` stereo PCM16 WAV).
- `<0.3s` pinned-RAM `sleep()` & `wake_up()`.
"""

from __future__ import annotations

import base64
import collections
from dataclasses import dataclass
import json
import math
from pathlib import Path
import secrets
import threading
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from h3_app.serve.codecs.modded_dac import encode_pcm16_wav
from h3_app.serve.codecs.taae_v2 import (
    STABLE_AUDIO3_DOWNSAMPLE_RATIO,
    STABLE_AUDIO3_SAMPLE_RATE,
    StableAudio3PretransformDecoder,
    apply_partial_32_rope,
)
from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.kernels import gemma_rms_norm, qwen3_rms_norm
from h3_app.serve.memory import offload_tensor_refs_to_cpu, restore_tensor_refs_to_device
from h3_app.serve.sched.cohort import DiffusionCohortScheduler

DEFAULT_STABLE_AUDIO3_MODEL_ID = "stabilityai/stable-audio-3-medium"
DEFAULT_DURATION_PADDING_SEC = 6.0


def expo_fourier_features(
    val_1d: torch.Tensor,
    *,
    feature_dim: int = 256,
    min_freq: float = 0.5,
    max_freq: float = 10000.0,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Exact `ExpoFourierFeatures` (`dim = 256, min_freq = 0.5, max_freq = 10000.0`) computed in FP32."""
    half = feature_dim // 2
    ramp = torch.linspace(0.0, 1.0, half, device=val_1d.device, dtype=torch.float32)
    freqs = torch.exp(ramp * (math.log(max_freq) - math.log(min_freq)) + math.log(min_freq))
    theta = val_1d.float().view(-1, 1) * freqs.unsqueeze(0) * (2.0 * math.pi)
    return torch.cat((torch.cos(theta), torch.sin(theta)), dim=-1).to(out_dtype)


def logsnr_shift_schedule(
    steps: int,
    *,
    sigma_max: float = 1.0,
    anchor_logsnr: float = -6.2,
    logsnr_end: float = 2.0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Exact `LogSNRShift(rate=0, anchor_logsnr=-6.2, logsnr_end=2.0)` schedule (`steps + 1` FP32 points)."""
    u = torch.linspace(1.0, 0.0, int(steps) + 1, device=device, dtype=torch.float32)
    logsnr = logsnr_end - u * (logsnr_end - anchor_logsnr)
    t = torch.sigmoid(-logsnr)
    t[0] = float(sigma_max)
    t[-1] = 0.0
    return t


def apg_project(diff: torch.Tensor, cond_denoised: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
    """Exact `float64` Adaptive Projected Guidance orthogonal projection (`apg_project`)."""
    v0 = diff.double()
    v1 = cond_denoised.double()
    mask = padding_mask.unsqueeze(1).double()  # [B, 1, T_lat]
    v1_masked = v1 * mask
    v1_norm = torch.linalg.vector_norm(v1_masked, dim=(-1, -2), keepdim=True).clamp(min=1e-8)
    v1_unit = v1_masked / v1_norm
    proj = (v0 * v1_unit).sum(dim=(-1, -2), keepdim=True) * v1_unit
    return ((v0 - proj) * mask).to(diff.dtype)


def _rms_norm_fp32(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * gamma.float()).to(x.dtype)


def _rms_norm_model_dtype(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    # DiT per-head Q/K RMSNorm (`force_fp32=False` in upstream `ContinuousTransformer`)
    normed = x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps).to(x.dtype)
    return normed * gamma.to(x.dtype)


# ---------------------------------------------------------------------------
# Pure-PyTorch `T5GemmaEncoder` (`t5gemma-b-b-ul2`)
# ---------------------------------------------------------------------------


@dataclass
class _T5GemmaEncoderLayer:
    pre_attn_norm_w: torch.Tensor
    qkv_w: torch.Tensor
    o_w: torch.Tensor
    post_attn_norm_w: torch.Tensor
    pre_ff_norm_w: torch.Tensor
    gate_w: torch.Tensor
    up_w: torch.Tensor
    down_w: torch.Tensor
    post_ff_norm_w: torch.Tensor


class T5GemmaTextEncoder:
    """Pure-PyTorch 12-layer bidirectional `T5GemmaEncoderModel` (`max_length = 256`)."""

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        encode_batch_fn: Callable[[list[str]], tuple[list[list[int]], list[list[int]]]],
        embed_tokens_w: torch.Tensor,
        layers: list[_T5GemmaEncoderLayer],
        final_norm_w: torch.Tensor,
        padding_embedding: torch.Tensor,
        hidden_size: int = 768,
        num_heads: int = 12,
        head_dim: int = 64,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        attn_logit_softcapping: float = 50.0,
        query_pre_attn_scalar: float = 64.0,
        max_length: int = 256,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.encode_batch_fn = encode_batch_fn
        self.embed_tokens_w = embed_tokens_w
        self.layers = layers
        self.final_norm_w = final_norm_w
        self.padding_embedding = padding_embedding
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.rms_norm_eps = float(rms_norm_eps)
        self.rope_theta = float(rope_theta)
        self.attn_logit_softcapping = float(attn_logit_softcapping)
        self.attn_scale = float(query_pre_attn_scalar) ** -0.5
        self.max_length = int(max_length)

        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None
        self.rebuild_rope()

    def rebuild_rope(self) -> None:
        half = self.head_dim // 2
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.head_dim, 2, device=self.device, dtype=torch.float32)[:half] / self.head_dim)
        )
        pos = torch.arange(self.max_length, device=self.device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)  # [max_len, head_dim]
        self._cos = emb.cos().to(self.dtype).view(1, 1, self.max_length, self.head_dim).contiguous()
        self._sin = emb.sin().to(self.dtype).view(1, 1, self.max_length, self.head_dim).contiguous()

    def weight_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            (self, "embed_tokens_w"),
            (self, "final_norm_w"),
            (self, "padding_embedding"),
            (self, "_cos"),
            (self, "_sin"),
        ]
        for lw in self.layers:
            refs.extend(
                (lw, a)
                for a in (
                    "pre_attn_norm_w",
                    "qkv_w",
                    "o_w",
                    "post_attn_norm_w",
                    "pre_ff_norm_w",
                    "gate_w",
                    "up_w",
                    "down_w",
                    "post_ff_norm_w",
                )
            )
        return refs

    @classmethod
    def load(
        cls,
        t5_dir: Path,
        *,
        padding_embedding: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
        max_length: int = 256,
        bulk: PinnedBulkLoader | None = None,
        encode_batch_fn: Callable[[list[str]], tuple[list[list[int]], list[list[int]]]] | None = None,
    ) -> "T5GemmaTextEncoder":
        folder = Path(t5_dir).resolve()
        raw_cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        ecfg = raw_cfg.get("encoder") or raw_cfg
        hidden = int(ecfg.get("hidden_size", 768))
        n_layers = int(ecfg.get("num_hidden_layers", 12))
        n_heads = int(ecfg.get("num_attention_heads", 12))
        head_dim = int(ecfg.get("head_dim", 64))
        eps = float(ecfg.get("rms_norm_eps", 1e-6))
        rope_theta = float(ecfg.get("rope_theta", 10000.0))
        softcap = float(ecfg.get("attn_logit_softcapping", 50.0) or 0.0)
        q_scalar = float(ecfg.get("query_pre_attn_scalar", head_dim))

        if encode_batch_fn is None:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
            tok.enable_truncation(max_length=max_length)
            tok.enable_padding(direction="right", pad_id=int(raw_cfg.get("pad_token_id", 0)), pad_token="<pad>", length=max_length)

            def _enc(prompts: list[str]) -> tuple[list[list[int]], list[list[int]]]:
                encs = tok.encode_batch(prompts)
                return [list(e.ids) for e in encs], [list(e.attention_mask) for e in encs]

            encode_batch_fn = _enc

        st_path = folder / "model.safetensors"
        own_bulk = bulk is None
        loader = bulk if bulk is not None else PinnedBulkLoader(device, slots=8, readers=4)
        try:
            _, hdr, _ = loader.read_header(st_path)
            pfx = "model.encoder." if any(k.startswith("model.encoder.") for k in hdr if k != "__metadata__") else "encoder."
            enc_keys = [k for k in hdr if k != "__metadata__" and k.startswith(pfx)]
            raw, _ = loader.load_tensors_to_device(
                st_path,
                enc_keys,
                dtype_for=lambda _n, src_dt: dtype if src_dt.is_floating_point else src_dt,
            )
        finally:
            if own_bulk:
                loader.close()

        embed_w = raw.pop(f"{pfx}embed_tokens.weight")
        final_norm_w = raw.pop(f"{pfx}norm.weight")
        layers: list[_T5GemmaEncoderLayer] = []
        for i in range(n_layers):
            lp = f"{pfx}layers.{i}"
            qw = raw.pop(f"{lp}.self_attn.q_proj.weight")
            kw = raw.pop(f"{lp}.self_attn.k_proj.weight")
            vw = raw.pop(f"{lp}.self_attn.v_proj.weight")
            layers.append(
                _T5GemmaEncoderLayer(
                    pre_attn_norm_w=raw.pop(f"{lp}.pre_self_attn_layernorm.weight"),
                    qkv_w=torch.cat((qw, kw, vw), dim=0).contiguous(),
                    o_w=raw.pop(f"{lp}.self_attn.o_proj.weight"),
                    post_attn_norm_w=raw.pop(f"{lp}.post_self_attn_layernorm.weight"),
                    pre_ff_norm_w=raw.pop(f"{lp}.pre_feedforward_layernorm.weight"),
                    gate_w=raw.pop(f"{lp}.mlp.gate_proj.weight"),
                    up_w=raw.pop(f"{lp}.mlp.up_proj.weight"),
                    down_w=raw.pop(f"{lp}.mlp.down_proj.weight"),
                    post_ff_norm_w=raw.pop(f"{lp}.post_feedforward_layernorm.weight"),
                )
            )
        raw.clear()

        return cls(
            device=device,
            dtype=dtype,
            encode_batch_fn=encode_batch_fn,
            embed_tokens_w=embed_w,
            layers=layers,
            final_norm_w=final_norm_w,
            padding_embedding=padding_embedding.to(device=device, dtype=dtype).contiguous(),
            hidden_size=hidden,
            num_heads=n_heads,
            head_dim=head_dim,
            rms_norm_eps=eps,
            rope_theta=rope_theta,
            attn_logit_softcapping=softcap,
            query_pre_attn_scalar=q_scalar,
            max_length=max_length,
        )

    @torch.inference_mode()
    def encode_prompts(self, prompts: list[str]) -> torch.Tensor:
        """Encode `prompts` -> `[B, max_length, 768]` with learned `padding_embedding` at pad slots."""
        if self._cos is None or self._sin is None:
            self.rebuild_rope()
        assert self._cos is not None and self._sin is not None

        ids_list, masks_list = self.encode_batch_fn(prompts)
        input_ids = torch.tensor(ids_list, dtype=torch.int64, device=self.device)
        attn_mask = torch.tensor(masks_list, dtype=torch.bool, device=self.device)  # [B, S]
        bsz, seq_len = input_ids.shape

        # T5Gemma zero-pads index 0 embeddings and scales by `tensor(sqrt(hidden_size), dtype=dtype)`
        h = F.embedding(input_ids, self.embed_tokens_w, padding_idx=0)
        normalizer = torch.tensor(self.hidden_size**0.5, dtype=self.dtype, device=self.device)
        h = h * normalizer

        cos = self._cos[:, :, :seq_len, :]
        sin = self._sin[:, :, :seq_len, :]
        half = self.head_dim // 2
        q_dim = self.num_heads * self.head_dim

        min_val = torch.finfo(self.dtype).min
        attn_bias = torch.where(
            attn_mask.view(bsz, 1, 1, seq_len),
            torch.zeros((1,), dtype=self.dtype, device=self.device),
            torch.full((1,), min_val, dtype=self.dtype, device=self.device),
        )

        for lw in self.layers:
            u = gemma_rms_norm(h.reshape(-1, self.hidden_size), lw.pre_attn_norm_w, self.rms_norm_eps).view(
                bsz, seq_len, self.hidden_size
            )
            q, k, v = F.linear(u, lw.qkv_w).split((q_dim, q_dim, q_dim), dim=-1)
            q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

            q = q * cos + torch.cat((-q[..., half:], q[..., :half]), dim=-1) * sin
            k = k * cos + torch.cat((-k[..., half:], k[..., :half]), dim=-1) * sin

            scores = torch.matmul(q, k.transpose(-1, -2)) * self.attn_scale
            if self.attn_logit_softcapping > 0.0:
                scores = torch.tanh(scores / self.attn_logit_softcapping) * self.attn_logit_softcapping
            scores = scores + attn_bias
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(self.dtype)
            a_out = F.linear(torch.matmul(probs, v).transpose(1, 2).reshape(bsz, seq_len, q_dim), lw.o_w)
            h = h + gemma_rms_norm(a_out.reshape(-1, self.hidden_size), lw.post_attn_norm_w, self.rms_norm_eps).view(
                bsz, seq_len, self.hidden_size
            )

            uf = gemma_rms_norm(h.reshape(-1, self.hidden_size), lw.pre_ff_norm_w, self.rms_norm_eps).view(
                bsz, seq_len, self.hidden_size
            )
            mlp_act = F.gelu(F.linear(uf, lw.gate_w), approximate="tanh") * F.linear(uf, lw.up_w)
            m_out = F.linear(mlp_act, lw.down_w)
            h = h + gemma_rms_norm(m_out.reshape(-1, self.hidden_size), lw.post_ff_norm_w, self.rms_norm_eps).view(
                bsz, seq_len, self.hidden_size
            )

        normed = gemma_rms_norm(h.reshape(-1, self.hidden_size), self.final_norm_w, self.rms_norm_eps).view(
            bsz, seq_len, self.hidden_size
        )
        return torch.where(attn_mask.unsqueeze(-1), normed, self.padding_embedding.view(1, 1, -1))


# ---------------------------------------------------------------------------
# 24-Layer Differential `DiffusionTransformer` (`DiT`)
# ---------------------------------------------------------------------------


@dataclass
class _DiTLayerWeights:
    to_scale_shift_gate: torch.Tensor
    pre_norm_gamma: torch.Tensor
    self_to_qkv_w: torch.Tensor
    self_q_norm_gamma: torch.Tensor
    self_k_norm_gamma: torch.Tensor
    self_to_out_w: torch.Tensor
    cross_norm_gamma: torch.Tensor
    cross_to_q_w: torch.Tensor
    cross_to_kv_w: torch.Tensor
    cross_q_norm_gamma: torch.Tensor
    cross_k_norm_gamma: torch.Tensor
    cross_to_out_w: torch.Tensor
    loc0_w: torch.Tensor
    loc0_b: torch.Tensor
    loc2_w: torch.Tensor
    loc2_b: torch.Tensor
    ff_norm_gamma: torch.Tensor
    ff0_w: torch.Tensor
    ff0_b: torch.Tensor
    ff2_w: torch.Tensor
    ff2_b: torch.Tensor


@dataclass(frozen=True)
class _SfxTicketItem:
    prompt: str
    negative_prompt: str
    duration: float
    steps: int
    cfg_scale: float
    seed: int


class StableAudio3Runner:
    """Unified `Stable Audio 3 Medium` runner on `h3-serve` with `DiffusionCohortScheduler`."""

    def __init__(
        self,
        *,
        model_id: str,
        device: torch.device,
        dtype: torch.dtype,
        t5_encoder: T5GemmaTextEncoder,
        sec_w: torch.Tensor,
        sec_b: torch.Tensor,
        preprocess_conv_w: torch.Tensor,
        postprocess_conv_w: torch.Tensor,
        cond0_w: torch.Tensor,
        cond2_w: torch.Tensor,
        glob0_w: torch.Tensor,
        glob2_w: torch.Tensor,
        ts0_w: torch.Tensor,
        ts0_b: torch.Tensor,
        ts2_w: torch.Tensor,
        ts2_b: torch.Tensor,
        project_in_w: torch.Tensor,
        project_out_w: torch.Tensor,
        memory_tokens: torch.Tensor,
        dit_inv_freq: torch.Tensor,
        gce0_w: torch.Tensor,
        gce0_b: torch.Tensor,
        gce2_w: torch.Tensor,
        gce2_b: torch.Tensor,
        dit_layers: list[_DiTLayerWeights],
        pretransform: StableAudio3PretransformDecoder,
        io_channels: int = 256,
        embed_dim: int = 1536,
        num_heads: int = 24,
        local_add_cond_dim: int = 257,
        sample_rate: int = STABLE_AUDIO3_SAMPLE_RATE,
        max_sample_size: int = 16777216,
        seconds_max_val: float = 384.0,
        max_batch_size: int = 4,
        prompt_cache_entries: int = 64,
    ) -> None:
        self.model_id = str(model_id)
        self.device = device
        self.dtype = dtype
        self.t5_encoder = t5_encoder
        self.sec_w = sec_w
        self.sec_b = sec_b
        self.preprocess_conv_w = preprocess_conv_w
        self.postprocess_conv_w = postprocess_conv_w
        self.cond0_w = cond0_w
        self.cond2_w = cond2_w
        self.glob0_w = glob0_w
        self.glob2_w = glob2_w
        self.ts0_w = ts0_w
        self.ts0_b = ts0_b
        self.ts2_w = ts2_w
        self.ts2_b = ts2_b
        self.project_in_w = project_in_w
        self.project_out_w = project_out_w
        self.memory_tokens = memory_tokens
        self.dit_inv_freq = dit_inv_freq
        self.gce0_w = gce0_w
        self.gce0_b = gce0_b
        self.gce2_w = gce2_w
        self.gce2_b = gce2_b
        self.dit_layers = dit_layers
        self.pretransform = pretransform

        self.io_channels = int(io_channels)
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.num_memory_tokens = int(memory_tokens.shape[0])
        self.local_add_cond_dim = int(local_add_cond_dim)
        self.sample_rate = int(sample_rate)
        self.max_sample_size = int(max_sample_size)
        self.seconds_max_val = float(seconds_max_val)
        self.max_batch_size = max(1, int(max_batch_size))
        self.prompt_cache_entries = max(0, int(prompt_cache_entries))

        self._prompt_cache: collections.OrderedDict[str, torch.Tensor] = collections.OrderedDict()
        self._prompt_lock = threading.Lock()
        self._gpu_lock = threading.RLock()
        self._sleeping = False

        self.scheduler = DiffusionCohortScheduler[_SfxTicketItem, bytes](
            name=f"stable-audio3-{self.model_id}",
            plan_fn=self._plan_cohort_item,
            infer_fn=self._infer_cohort_batch,
            coalesce_window_s=0.004,
            max_pending=128,
        )

    def _plan_cohort_item(self, item: _SfxTicketItem) -> tuple[Any, int, float]:
        # Group items sharing `(steps, cfg_scale, has_neg)` and cap batch size for long 30s+ beds
        limit = max(1, min(self.max_batch_size, 2 if item.duration > 24.0 else self.max_batch_size))
        group_key = (int(item.steps), round(float(item.cfg_scale), 4), bool(item.negative_prompt))
        return group_key, limit, float(item.duration)

    # ------------------------------------------------------------------
    # ManagedModelRunner Protocol
    # ------------------------------------------------------------------

    @property
    def is_sleeping(self) -> bool:
        return self._sleeping

    @property
    def active_requests(self) -> int:
        return self.scheduler.active_count

    def footprint_mib(self) -> float:
        return 8.0 * 1024.0

    def stats(self) -> dict[str, Any]:
        return {
            "sleeping": self._sleeping,
            "active_requests": self.active_requests,
            "queued_requests": self.scheduler.queued_count(),
            "prompt_cache_size": len(self._prompt_cache),
            "max_batch_size": self.max_batch_size,
        }

    def stop(self) -> None:
        self.scheduler.stop()
        with self._prompt_lock:
            self._prompt_cache.clear()

    def _weight_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            *self.t5_encoder.weight_refs(),
            *self.pretransform.weight_refs(),
            (self, "sec_w"),
            (self, "sec_b"),
            (self, "preprocess_conv_w"),
            (self, "postprocess_conv_w"),
            (self, "cond0_w"),
            (self, "cond2_w"),
            (self, "glob0_w"),
            (self, "glob2_w"),
            (self, "ts0_w"),
            (self, "ts0_b"),
            (self, "ts2_w"),
            (self, "ts2_b"),
            (self, "project_in_w"),
            (self, "project_out_w"),
            (self, "memory_tokens"),
            (self, "dit_inv_freq"),
            (self, "gce0_w"),
            (self, "gce0_b"),
            (self, "gce2_w"),
            (self, "gce2_b"),
        ]
        for lw in self.dit_layers:
            refs.extend(
                (lw, a)
                for a in (
                    "to_scale_shift_gate",
                    "pre_norm_gamma",
                    "self_to_qkv_w",
                    "self_q_norm_gamma",
                    "self_k_norm_gamma",
                    "self_to_out_w",
                    "cross_norm_gamma",
                    "cross_to_q_w",
                    "cross_to_kv_w",
                    "cross_q_norm_gamma",
                    "cross_k_norm_gamma",
                    "cross_to_out_w",
                    "loc0_w",
                    "loc0_b",
                    "loc2_w",
                    "loc2_b",
                    "ff_norm_gamma",
                    "ff0_w",
                    "ff0_b",
                    "ff2_w",
                    "ff2_b",
                )
            )
        return refs

    def sleep(self) -> None:
        with self._gpu_lock:
            if self._sleeping:
                return
            if self.active_requests > 0:
                raise RuntimeError("Cannot sleep StableAudio3Runner while requests are active.")
            with self._prompt_lock:
                self._prompt_cache.clear()
            offload_tensor_refs_to_cpu(self._weight_refs(), self.device, pin=True)
            self._sleeping = True

    def wake_up(self) -> None:
        with self._gpu_lock:
            if not self._sleeping:
                return
            restore_tensor_refs_to_device(self._weight_refs(), self.device)
            self.t5_encoder.device = self.device
            self.t5_encoder.rebuild_rope()
            self.pretransform.device = self.device
            self._sleeping = False

    # ------------------------------------------------------------------
    # Checkpoint Loading
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        t5_model_dir: Path | None = None,
        model_id: str = DEFAULT_STABLE_AUDIO3_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        max_batch_size: int = 4,
        encode_batch_fn: Callable[[list[str]], tuple[list[list[int]], list[list[int]]]] | None = None,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "StableAudio3Runner":
        folder = Path(model_dir).resolve()
        dev = torch.device(device)
        if dtype is None:
            if dev.type == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32

        cfg_file = folder / "model_config.json"
        if not cfg_file.is_file():
            cfg_file = folder / "config.json"
        mcfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        sample_rate = int(mcfg.get("sample_rate", STABLE_AUDIO3_SAMPLE_RATE))
        max_sample_size = int(mcfg.get("sample_size", 16777216))

        inner = mcfg.get("model") or {}
        diff_outer = inner.get("diffusion") or {}
        dcfg = diff_outer.get("config") or {}
        depth = int(dcfg.get("depth", 24))
        io_ch = int(dcfg.get("io_channels", inner.get("io_channels", 256)))
        embed_dim = int(dcfg.get("embed_dim", 1536))
        num_heads = int(dcfg.get("num_heads", 24))
        loc_dim = int(dcfg.get("local_add_cond_dim", 257))

        cond_cfgs = ((inner.get("conditioning") or {}).get("configs")) or []
        t5_max_len = 256
        sec_max_val = 384.0
        t5_sub = "t5gemma-b-b-ul2"
        for c_entry in cond_cfgs:
            cid = c_entry.get("id")
            cc = c_entry.get("config") or {}
            if cid == "prompt":
                t5_max_len = int(cc.get("max_length", 256))
                if cc.get("subfolder"):
                    t5_sub = str(cc["subfolder"])
            elif cid == "seconds_total":
                sec_max_val = float(cc.get("max_val", 384.0))

        resolved_t5_dir = Path(t5_model_dir).resolve() if t5_model_dir else (folder / t5_sub).resolve()

        stamp("DMA-streaming Stable Audio 3 DiT + FP32 SAMEDecoder + T5Gemma encoder")
        st_main = folder / "model.safetensors"
        with PinnedBulkLoader(dev) as bulk:
            _, hdr, _ = bulk.read_header(st_main)
            has_ema = any(k.startswith("diffusion_ema.ema_model.") for k in hdr if k != "__metadata__")
            dit_pfx = "diffusion_ema.ema_model." if has_ema else "model.model."

            keep_keys = [
                k
                for k in hdr
                if k != "__metadata__" and (
                    k.startswith("conditioner.")
                    or k.startswith(dit_pfx)
                    or k.startswith("pretransform.model.bottleneck.")
                    or k.startswith("pretransform.model.decoder.")
                )
            ]
            raw, _ = bulk.load_tensors_to_device(
                st_main,
                keep_keys,
                dtype_for=lambda name, src_dt: (
                    torch.float32
                    if (name.startswith("pretransform.") or name.endswith("rotary_pos_emb.inv_freq"))
                    else (dtype if src_dt.is_floating_point else src_dt)
                ),
            )
            pad_emb = raw.pop("conditioner.conditioners.prompt.padding_embedding")
            t5_enc = T5GemmaTextEncoder.load(
                resolved_t5_dir,
                padding_embedding=pad_emb,
                device=dev,
                dtype=dtype,
                max_length=t5_max_len,
                bulk=bulk,
                encode_batch_fn=encode_batch_fn,
            )

        sec_w = raw.pop("conditioner.conditioners.seconds_total.embedder.embedding.1.weight")
        sec_b = raw.pop("conditioner.conditioners.seconds_total.embedder.embedding.1.bias")

        preprocess_conv_w = raw.pop(f"{dit_pfx}preprocess_conv.weight")
        postprocess_conv_w = raw.pop(f"{dit_pfx}postprocess_conv.weight")
        cond0_w = raw.pop(f"{dit_pfx}to_cond_embed.0.weight")
        cond2_w = raw.pop(f"{dit_pfx}to_cond_embed.2.weight")
        glob0_w = raw.pop(f"{dit_pfx}to_global_embed.0.weight")
        glob2_w = raw.pop(f"{dit_pfx}to_global_embed.2.weight")
        ts0_w = raw.pop(f"{dit_pfx}to_timestep_embed.0.weight")
        ts0_b = raw.pop(f"{dit_pfx}to_timestep_embed.0.bias")
        ts2_w = raw.pop(f"{dit_pfx}to_timestep_embed.2.weight")
        ts2_b = raw.pop(f"{dit_pfx}to_timestep_embed.2.bias")
        project_in_w = raw.pop(f"{dit_pfx}transformer.project_in.weight")
        project_out_w = raw.pop(f"{dit_pfx}transformer.project_out.weight")
        memory_tokens = raw.pop(f"{dit_pfx}transformer.memory_tokens")
        dit_inv_freq = raw.pop(f"{dit_pfx}transformer.rotary_pos_emb.inv_freq").float().contiguous()
        gce0_w = raw.pop(f"{dit_pfx}transformer.global_cond_embedder.0.weight")
        gce0_b = raw.pop(f"{dit_pfx}transformer.global_cond_embedder.0.bias")
        gce2_w = raw.pop(f"{dit_pfx}transformer.global_cond_embedder.2.weight")
        gce2_b = raw.pop(f"{dit_pfx}transformer.global_cond_embedder.2.bias")

        dit_layers: list[_DiTLayerWeights] = []
        for i in range(depth):
            lp = f"{dit_pfx}transformer.layers.{i}"
            dit_layers.append(
                _DiTLayerWeights(
                    to_scale_shift_gate=raw.pop(f"{lp}.to_scale_shift_gate"),
                    pre_norm_gamma=raw.pop(f"{lp}.pre_norm.gamma"),
                    self_to_qkv_w=raw.pop(f"{lp}.self_attn.to_qkv.weight"),
                    self_q_norm_gamma=raw.pop(f"{lp}.self_attn.q_norm.gamma"),
                    self_k_norm_gamma=raw.pop(f"{lp}.self_attn.k_norm.gamma"),
                    self_to_out_w=raw.pop(f"{lp}.self_attn.to_out.weight"),
                    cross_norm_gamma=raw.pop(f"{lp}.cross_attend_norm.gamma"),
                    cross_to_q_w=raw.pop(f"{lp}.cross_attn.to_q.weight"),
                    cross_to_kv_w=raw.pop(f"{lp}.cross_attn.to_kv.weight"),
                    cross_q_norm_gamma=raw.pop(f"{lp}.cross_attn.q_norm.gamma"),
                    cross_k_norm_gamma=raw.pop(f"{lp}.cross_attn.k_norm.gamma"),
                    cross_to_out_w=raw.pop(f"{lp}.cross_attn.to_out.weight"),
                    loc0_w=raw.pop(f"{lp}.to_local_embed.0.weight"),
                    loc0_b=raw.pop(f"{lp}.to_local_embed.0.bias"),
                    loc2_w=raw.pop(f"{lp}.to_local_embed.2.weight"),
                    loc2_b=raw.pop(f"{lp}.to_local_embed.2.bias"),
                    ff_norm_gamma=raw.pop(f"{lp}.ff_norm.gamma"),
                    ff0_w=raw.pop(f"{lp}.ff.ff.0.proj.weight"),
                    ff0_b=raw.pop(f"{lp}.ff.ff.0.proj.bias"),
                    ff2_w=raw.pop(f"{lp}.ff.ff.2.weight"),
                    ff2_b=raw.pop(f"{lp}.ff.ff.2.bias"),
                )
            )

        pretransform = StableAudio3PretransformDecoder.from_raw_tensors(raw, mcfg, device=dev)
        raw.clear()

        return cls(
            model_id=model_id,
            device=dev,
            dtype=dtype,
            t5_encoder=t5_enc,
            sec_w=sec_w,
            sec_b=sec_b,
            preprocess_conv_w=preprocess_conv_w,
            postprocess_conv_w=postprocess_conv_w,
            cond0_w=cond0_w,
            cond2_w=cond2_w,
            glob0_w=glob0_w,
            glob2_w=glob2_w,
            ts0_w=ts0_w,
            ts0_b=ts0_b,
            ts2_w=ts2_w,
            ts2_b=ts2_b,
            project_in_w=project_in_w,
            project_out_w=project_out_w,
            memory_tokens=memory_tokens,
            dit_inv_freq=dit_inv_freq,
            gce0_w=gce0_w,
            gce0_b=gce0_b,
            gce2_w=gce2_w,
            gce2_b=gce2_b,
            dit_layers=dit_layers,
            pretransform=pretransform,
            io_channels=io_ch,
            embed_dim=embed_dim,
            num_heads=num_heads,
            local_add_cond_dim=loc_dim,
            sample_rate=sample_rate,
            max_sample_size=max_sample_size,
            seconds_max_val=sec_max_val,
            max_batch_size=max_batch_size,
        )

    # ------------------------------------------------------------------
    # Conditioning, DiT Forward & `sample_flow_pingpong`
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def _encode_prompts_cached(self, prompts: list[str]) -> torch.Tensor:
        if self.prompt_cache_entries <= 0:
            return self.t5_encoder.encode_prompts(prompts)
        results: list[torch.Tensor | None] = [None] * len(prompts)
        missing_idx: list[int] = []
        missing_str: list[str] = []
        with self._prompt_lock:
            for idx, p in enumerate(prompts):
                hit = self._prompt_cache.get(p)
                if hit is not None:
                    self._prompt_cache.move_to_end(p)
                    results[idx] = hit.to(device=self.device, dtype=self.dtype)
                else:
                    missing_idx.append(idx)
                    missing_str.append(p)
        if missing_str:
            encoded = self.t5_encoder.encode_prompts(missing_str)
            with self._prompt_lock:
                for idx, p, row_emb in zip(missing_idx, missing_str, encoded):
                    results[idx] = row_emb
                    self._prompt_cache[p] = row_emb.detach().clone()
                    while len(self._prompt_cache) > self.prompt_cache_entries:
                        self._prompt_cache.popitem(last=False)
        return torch.stack([r for r in results if r is not None], dim=0)

    @torch.inference_mode()
    def build_conditioning(self, prompts: list[str], seconds_totals: list[float]) -> tuple[torch.Tensor, torch.Tensor]:
        prompt_emb = self._encode_prompts_cached(prompts)  # [B, 256, 768]
        s_norm = (
            torch.tensor([float(s) for s in seconds_totals], device=self.device, dtype=torch.float32)
            .clamp(0.0, self.seconds_max_val)
            / self.seconds_max_val
        ).to(self.dtype)
        s_feat = expo_fourier_features(s_norm, feature_dim=256, out_dtype=self.dtype)  # [B, 256]
        sec_emb = F.linear(s_feat, self.sec_w, self.sec_b).unsqueeze(1)  # [B, 1, 768]
        cross_attn_cond = torch.cat((prompt_emb, sec_emb), dim=1)  # [B, 257, 768]
        global_cond = sec_emb.squeeze(1)  # [B, 768]
        return cross_attn_cond, global_cond

    @torch.inference_mode()
    def dit_forward(
        self,
        x: torch.Tensor,  # [B, 256, T_lat]
        t: torch.Tensor,  # [B]
        *,
        cross_attn_cond: torch.Tensor,  # [B, 257, 768]
        global_embed: torch.Tensor,  # [B, 768]
        local_add_cond: torch.Tensor,  # [B, 257, T_lat]
        padding_mask: torch.Tensor,  # [B, T_lat] bool
    ) -> torch.Tensor:
        bsz, _c, t_lat = x.shape
        mem_n = self.num_memory_tokens
        seq_n = mem_n + t_lat
        cond_n = int(cross_attn_cond.shape[1])

        context = F.linear(F.silu(F.linear(cross_attn_cond, self.cond0_w)), self.cond2_w)
        g_cond = F.linear(F.silu(F.linear(global_embed, self.glob0_w)), self.glob2_w)
        t_feat = expo_fourier_features(t.to(self.dtype), feature_dim=256, out_dtype=self.dtype)
        t_emb = F.linear(F.silu(F.linear(t_feat, self.ts0_w, self.ts0_b)), self.ts2_w, self.ts2_b)
        global_ada = F.linear(F.silu(F.linear(g_cond + t_emb, self.gce0_w, self.gce0_b)), self.gce2_w, self.gce2_b)

        h = F.conv1d(x, self.preprocess_conv_w) + x
        h = F.linear(h.transpose(1, 2), self.project_in_w)  # [B, T_lat, D]
        h = torch.cat((self.memory_tokens.unsqueeze(0).expand(bsz, mem_n, -1), h), dim=1)  # [B, 64 + T_lat, D]

        ext_mask = torch.cat(
            (torch.ones((bsz, mem_n), dtype=torch.bool, device=self.device), padding_mask),
            dim=-1,
        )  # [B, N]
        v_mask = ext_mask.view(bsz, 1, seq_n, 1).to(self.dtype)
        loc_in = local_add_cond.transpose(1, 2).contiguous()  # [B, T_lat, 257]

        for lw in self.dit_layers:
            scale_s, shift_s, gate_s, scale_ff, shift_ff, gate_ff = (
                (lw.to_scale_shift_gate.unsqueeze(0) + global_ada).unsqueeze(1).chunk(6, dim=-1)
            )

            # 1. Differential Self-Attention with AdaLN
            u = _rms_norm_fp32(h, lw.pre_norm_gamma, eps=1e-5)
            u = u * (1.0 + scale_s) + shift_s
            q, k, v, q_diff, k_diff = F.linear(u, lw.self_to_qkv_w).chunk(5, dim=-1)
            q = _rms_norm_model_dtype(q.view(bsz, seq_n, self.num_heads, self.head_dim).transpose(1, 2), lw.self_q_norm_gamma)
            q_diff = _rms_norm_model_dtype(
                q_diff.view(bsz, seq_n, self.num_heads, self.head_dim).transpose(1, 2), lw.self_q_norm_gamma
            )
            k = _rms_norm_model_dtype(k.view(bsz, seq_n, self.num_heads, self.head_dim).transpose(1, 2), lw.self_k_norm_gamma)
            k_diff = _rms_norm_model_dtype(
                k_diff.view(bsz, seq_n, self.num_heads, self.head_dim).transpose(1, 2), lw.self_k_norm_gamma
            )
            v = v.view(bsz, seq_n, self.num_heads, self.head_dim).transpose(1, 2) * v_mask

            q = apply_partial_32_rope(q, self.dit_inv_freq)
            q_diff = apply_partial_32_rope(q_diff, self.dit_inv_freq)
            k = apply_partial_32_rope(k, self.dit_inv_freq)
            k_diff = apply_partial_32_rope(k_diff, self.dit_inv_freq)

            a_self = F.scaled_dot_product_attention(q, k, v) - F.scaled_dot_product_attention(q_diff, k_diff, v)
            a_out = F.linear(a_self.transpose(1, 2).reshape(bsz, seq_n, self.embed_dim), lw.self_to_out_w)
            h = h + a_out * torch.sigmoid(1.0 - gate_s)

            # 2. Differential Cross-Attention
            uc = _rms_norm_fp32(h, lw.cross_norm_gamma, eps=1e-5)
            cq, cq_diff = F.linear(uc, lw.cross_to_q_w).chunk(2, dim=-1)
            ck, ck_diff, cv = F.linear(context, lw.cross_to_kv_w).chunk(3, dim=-1)
            cq = _rms_norm_model_dtype(cq.view(bsz, seq_n, self.num_heads, self.head_dim).transpose(1, 2), lw.cross_q_norm_gamma)
            cq_diff = _rms_norm_model_dtype(
                cq_diff.view(bsz, seq_n, self.num_heads, self.head_dim).transpose(1, 2), lw.cross_q_norm_gamma
            )
            ck = _rms_norm_model_dtype(
                ck.view(bsz, cond_n, self.num_heads, self.head_dim).transpose(1, 2), lw.cross_k_norm_gamma
            )
            ck_diff = _rms_norm_model_dtype(
                ck_diff.view(bsz, cond_n, self.num_heads, self.head_dim).transpose(1, 2), lw.cross_k_norm_gamma
            )
            cv = cv.view(bsz, cond_n, self.num_heads, self.head_dim).transpose(1, 2)
            a_cross = F.scaled_dot_product_attention(cq, ck, cv) - F.scaled_dot_product_attention(cq_diff, ck_diff, cv)
            h = h + F.linear(a_cross.transpose(1, 2).reshape(bsz, seq_n, self.embed_dim), lw.cross_to_out_w)

            # 3. Local Additive Conditioning (non-zero trained biases even when `loc_in == 0`!)
            loc_emb = F.linear(F.silu(F.linear(loc_in, lw.loc0_w, lw.loc0_b)), lw.loc2_w, lw.loc2_b)
            h = torch.cat((h[:, :mem_n, :], h[:, mem_n:, :] + loc_emb), dim=1)

            # 4. SwiGLU FeedForward (`u_lin, u_gate = proj(u).chunk(2)`) with AdaLN
            uf = _rms_norm_fp32(h, lw.ff_norm_gamma, eps=1e-5)
            uf = uf * (1.0 + scale_ff) + shift_ff
            u_lin, u_gate = F.linear(uf, lw.ff0_w, lw.ff0_b).chunk(2, dim=-1)
            f_out = F.linear(u_lin * F.silu(u_gate), lw.ff2_w, lw.ff2_b)
            h = h + f_out * torch.sigmoid(1.0 - gate_ff)

        h_lat = h[:, mem_n:, :]
        out = F.linear(h_lat, self.project_out_w).transpose(1, 2).contiguous()
        return F.conv1d(out, self.postprocess_conv_w) + out

    @torch.inference_mode()
    def _sample_pingpong_latents(
        self,
        *,
        durations: list[float],
        cross_attn_cond: torch.Tensor,
        neg_cross_attn_cond: torch.Tensor | None,
        global_cond: torch.Tensor,
        steps: int,
        cfg_scale: float,
        seeds: list[int],
        apg_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = len(durations)
        max_sec = max(float(d) for d in durations)
        ratio = self.pretransform.downsample_ratio
        target_samples = int((max_sec + DEFAULT_DURATION_PADDING_SEC) * self.sample_rate)
        audio_sample_size = min(((target_samples + ratio - 1) // ratio) * ratio, self.max_sample_size)
        t_lat = max(1, audio_sample_size // ratio)

        headroom_tokens = int(DEFAULT_DURATION_PADDING_SEC * self.sample_rate / ratio)
        raw_eff = torch.tensor(
            [float(math.ceil(int(float(d) * self.sample_rate) / float(ratio))) for d in durations],
            device=self.device,
            dtype=torch.float32,
        )
        valid_lens = (raw_eff + headroom_tokens).clamp(max=t_lat).to(torch.int64)
        padding_mask = torch.arange(t_lat, device=self.device).unsqueeze(0) < valid_lens.unsqueeze(1)
        local_add_cond = torch.zeros((bsz, self.local_add_cond_dim, t_lat), dtype=self.dtype, device=self.device)

        rngs: list[torch.Generator] = []
        noise_rows: list[torch.Tensor] = []
        for s in seeds:
            g = torch.Generator(device="cpu")
            g.manual_seed(int(s))
            rngs.append(g)
            noise_rows.append(torch.randn((self.io_channels, t_lat), generator=g, dtype=torch.float32))
        x = torch.stack(noise_rows, dim=0).to(device=self.device, dtype=self.dtype)

        schedule = logsnr_shift_schedule(steps, sigma_max=1.0, device=self.device)
        guided = abs(float(cfg_scale) - 1.0) > 1e-6
        if guided:
            uncond_ctx = neg_cross_attn_cond if neg_cross_attn_cond is not None else torch.zeros_like(cross_attn_cond)

        for i in range(int(steps)):
            t_curr_val = schedule[i].to(self.dtype)
            t_next_val = schedule[i + 1].to(self.dtype)
            t_vec = t_curr_val.expand(bsz)

            if not guided:
                v = self.dit_forward(
                    x,
                    t_vec,
                    cross_attn_cond=cross_attn_cond,
                    global_embed=global_cond,
                    local_add_cond=local_add_cond,
                    padding_mask=padding_mask,
                )
            else:
                x2 = torch.cat((x, x), dim=0)
                t2 = torch.cat((t_vec, t_vec), dim=0)
                c2 = torch.cat((cross_attn_cond, uncond_ctx), dim=0)
                g2 = torch.cat((global_cond, global_cond), dim=0)
                l2 = torch.cat((local_add_cond, local_add_cond), dim=0)
                m2 = torch.cat((padding_mask, padding_mask), dim=0)
                cond_out, uncond_out = self.dit_forward(
                    x2,
                    t2,
                    cross_attn_cond=c2,
                    global_embed=g2,
                    local_add_cond=l2,
                    padding_mask=m2,
                ).chunk(2, dim=0)
                sigma = t_vec.float().clamp(min=1e-6).view(bsz, 1, 1)
                cond_den = x.float() - cond_out.float() * sigma
                uncond_den = x.float() - uncond_out.float() * sigma
                diff = cond_den - uncond_den
                diff_orth = apg_project(diff, cond_den, padding_mask)
                cfg_diff = apg_scale * diff_orth + (1.0 - apg_scale) * diff
                cfg_den = cond_den + (float(cfg_scale) - 1.0) * cfg_diff
                v = ((x.float() - cfg_den) / sigma).to(self.dtype)

            x0_hat = x - t_curr_val * v
            step_eps = torch.stack(
                [torch.randn((self.io_channels, t_lat), generator=g, dtype=torch.float32) for g in rngs],
                dim=0,
            ).to(device=self.device, dtype=self.dtype)
            x = (1.0 - t_next_val) * x0_hat + t_next_val * step_eps

        return x, padding_mask

    @torch.inference_mode()
    def _infer_cohort_batch(self, batch: list[_SfxTicketItem]) -> list[bytes]:
        with self._gpu_lock:
            if self._sleeping:
                self.wake_up()
            prompts = [it.prompt for it in batch]
            durations = [max(1.0, min(47.0, float(it.duration))) for it in batch]
            steps = max(1, int(batch[0].steps))
            cfg_scale = float(batch[0].cfg_scale)
            seeds = [int(it.seed) if int(it.seed) >= 0 else secrets.randbelow(2**31 - 1) for it in batch]

            cross_cond, glob_cond = self.build_conditioning(prompts, durations)
            neg_cond: torch.Tensor | None = None
            if abs(cfg_scale - 1.0) > 1e-6 and any(it.negative_prompt for it in batch):
                neg_prompts = [it.negative_prompt for it in batch]
                neg_emb = self._encode_prompts_cached(neg_prompts)
                neg_cond = torch.cat((neg_emb, cross_cond[:, -1:, :]), dim=1)

            latents, padding_mask = self._sample_pingpong_latents(
                durations=durations,
                cross_attn_cond=cross_cond,
                neg_cross_attn_cond=neg_cond,
                global_cond=glob_cond,
                steps=steps,
                cfg_scale=cfg_scale,
                seeds=seeds,
            )

            dec_rng = torch.Generator(device="cpu")
            dec_rng.manual_seed(seeds[0])
            audio = self.pretransform.decode(latents, rng=dec_rng)  # [B, 2, T_lat * 4096]
            ratio = self.pretransform.downsample_ratio
            audio_mask = padding_mask.unsqueeze(1).repeat_interleave(ratio, dim=-1).to(audio.dtype)
            audio = (audio * audio_mask).detach().cpu().numpy()

            wav_list: list[bytes] = []
            for idx, dur in enumerate(durations):
                n_samples = max(1, int(round(dur * self.sample_rate)))
                clip = audio[idx, :, :n_samples]  # [2, N]
                peak = float(np.max(np.abs(clip))) if clip.size > 0 else 0.0
                if peak > 0.0:
                    clip = np.clip(clip / peak, -1.0, 1.0)
                stereo_frames = np.ascontiguousarray(clip.T, dtype=np.float32)  # [N, 2]
                wav_list.append(encode_pcm16_wav(stereo_frames, self.sample_rate))
            return wav_list

    # ------------------------------------------------------------------
    # Public & HTTP SFX APIs
    # ------------------------------------------------------------------

    def generate_sfx(
        self,
        *,
        prompt: str,
        duration: float = 5.0,
        negative_prompt: str = "",
        steps: int = 8,
        cfg_scale: float = 1.0,
        seed: int = -1,
        cancel_event: threading.Event | None = None,
    ) -> bytes:
        clean = str(prompt or "").strip()
        if not clean:
            raise ValueError("SFX prompt must not be empty.")
        ticket = _SfxTicketItem(
            prompt=clean,
            negative_prompt=str(negative_prompt or "").strip(),
            duration=float(duration),
            steps=max(1, int(steps or 8)),
            cfg_scale=float(cfg_scale if cfg_scale is not None else 1.0),
            seed=int(seed if seed is not None else -1),
        )
        outs, _errs = self.scheduler.submit_many([ticket], cancel_event=cancel_event, keep_going=False)
        return outs[0] or b""

    def generate_sfx_http(
        self,
        *,
        body: dict[str, Any],
        cancel_event: threading.Event | None = None,
    ) -> bytes | dict[str, Any]:
        raw_items = body.get("items")
        keep_going = bool(body.get("keep_going", False))
        if isinstance(raw_items, list):
            tickets: list[_SfxTicketItem] = []
            results: list[dict[str, Any]] = []
            valid_pos: list[int] = []
            for idx, it in enumerate(raw_items):
                if not isinstance(it, dict):
                    results.append({"audio_base64": "", "error": "Invalid item"})
                    continue
                p = str(it.get("prompt") or it.get("description") or "").strip()
                if not p:
                    if not keep_going:
                        raise ValueError(f"items[{idx}].prompt must not be empty")
                    results.append({"audio_base64": "", "error": "Empty prompt"})
                    continue
                valid_pos.append(idx)
                results.append({"audio_base64": "", "error": ""})
                tickets.append(
                    _SfxTicketItem(
                        prompt=p,
                        negative_prompt=str(it.get("negative_prompt") or "").strip(),
                        duration=float(it.get("duration") or it.get("seconds_total") or 5.0),
                        steps=max(1, int(it.get("steps") or 8)),
                        cfg_scale=float(it.get("cfg_scale") if it.get("cfg_scale") is not None else 1.0),
                        seed=int(it.get("seed") if it.get("seed") is not None else -1),
                    )
                )
            if tickets:
                outs, errs = self.scheduler.submit_many(tickets, cancel_event=cancel_event, keep_going=keep_going)
                for idx, wav_b, err in zip(valid_pos, outs, errs):
                    if wav_b and not err:
                        results[idx] = {
                            "audio_base64": base64.b64encode(wav_b).decode("ascii"),
                            "sample_rate": self.sample_rate,
                            "error": "",
                        }
                    else:
                        results[idx] = {"audio_base64": "", "error": err or "Stable Audio 3 returned no audio."}
            return {"items": results}

        prompt = str(body.get("prompt") or body.get("description") or body.get("input") or "")
        duration = float(body.get("duration") or body.get("seconds_total") or 5.0)
        neg = str(body.get("negative_prompt") or "")
        steps = int(body.get("steps") or 8)
        cfg_scale = float(body.get("cfg_scale") if body.get("cfg_scale") is not None else 1.0)
        seed = int(body.get("seed") if body.get("seed") is not None else -1)
        wav_bytes = self.generate_sfx(
            prompt=prompt,
            duration=duration,
            negative_prompt=neg,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            cancel_event=cancel_event,
        )
        if str(body.get("response_format") or "wav").strip().lower() == "json":
            return {
                "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                "sample_rate": self.sample_rate,
            }
        return wav_bytes


__all__ = [
    "DEFAULT_DURATION_PADDING_SEC",
    "DEFAULT_STABLE_AUDIO3_MODEL_ID",
    "StableAudio3Runner",
    "T5GemmaTextEncoder",
    "apg_project",
    "expo_fourier_features",
    "logsnr_shift_schedule",
]
