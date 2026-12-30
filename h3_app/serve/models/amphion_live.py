"""Native `h3-serve` runner for AmphionLive-1.0 (`h3_app.serve.models.amphion_live`).

Implements `AmphionLive/AmphionLive-1.0-{9B,4B,1.7B,0.6B}` natively on PyTorch + `h3-serve` kernels:
- **Hybrid Qwen3.5 Thinker (`Qwen3_5ForCausalLM`)**:
  - `linear_attention` layers (3 out of 4) powered by `h3-serve`'s fused GatedDeltaNet kernels
    (`gdn_prefill_slot` & `gdn_decode_step`) with per-slot rolling `conv_state` and FP32 `recurrent_state`.
  - `full_attention` layers (1 out of 4) with `attn_output_gate`, `q_norm`/`k_norm`, partial RoPE
    (`partial_rotary_factor=0.25`), and `PagedKVPool` + `paged_gqa_decode`.
- **Audio Projector & Duplex Control Heads** (`audio_proj.safetensors`, `heads.safetensors`):
  - Projects 1024-dim streaming audio encoder frames into Thinker hidden space + control token embeddings.
- **Built-in Anti-Repetition Sampler**:
  - Directly integrates `ThinkerSamplingConfig` + `sample_content_token` (repetition penalty, frequency
    penalty, exact n-gram blocking, top-k/top-p nucleus sampling) without runtime monkey-patching.
- **Full-Duplex WebSocket (`/ws/amphionlive` & `/v1/realtime?model=amphion-live`)**:
  - Speaks the `AmphionSessionStream` JSON/binary wire protocol (`session.update`, `reply.started`,
    `reply.text`, `reply.done`, `yield`, `stats`) plus `<0.5s` pinned-RAM `/sleep` & `/wake_up`.
"""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.kernels import (
    HAS_TRITON,
    PAGE_SIZE,
    apply_partial_rope,
    build_rope_cache,
    fused_silu_mul,
    gather_paged_kv,
    gdn_decode_step,
    gdn_prefill_slot,
    gemma_rms_norm,
    paged_gqa_decode,
    paged_kv_write_decode,
    paged_kv_write_prefill,
    qwen3_rms_norm,
)
from h3_app.serve.kernels.paged_attn import supports_paged_decode_graph
from h3_app.serve.memory import EngineOverloadedError, PagedKVPool
from h3_app.serve.models._common import (
    cuda_sync,
    cuda_sync_and_empty_cache,
    load_hf_tokenizer,
    offload_module_to_pinned_cpu,
    offload_tensor_refs_to_pinned_cpu,
    restore_module_to_device,
    restore_tensor_refs_to_device,
)
from h3_app.serve.models.amphion_encoder import (
    FRAME_SAMPLES as AMPHION_ENC_FRAME_SAMPLES,
    NemotronStreamingEncoder,
)
from h3_app.serve.models.amphion_talker import (
    AmphionTalkerBridge,
    DotsTalkerRunner,
    PATCH_SAMPLES_48K,
    TALKER_INPUT_SR,
    TALKER_OUTPUT_SR,
)

DEFAULT_AMPHION_LIVE_MODEL_ID = "AmphionLive/AmphionLive-1.0-9B"


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


class ThinkerSamplingConfig:
    """Sampling & anti-repetition parameters applied to AmphionLive Thinker content tokens."""

    def __init__(
        self,
        *,
        temperature: float = 0.72,
        top_k: int = 40,
        top_p: float = 0.90,
        repetition_penalty: float = 1.15,
        frequency_penalty: float = 0.18,
        no_repeat_ngram_size: int = 5,
        history_window: int = 512,
        penalty_window: int = 384,
    ) -> None:
        self.temperature = max(0.0, float(temperature))
        self.top_k = max(0, int(top_k))
        self.top_p = max(0.05, min(1.0, float(top_p)))
        self.repetition_penalty = max(1.0, float(repetition_penalty))
        self.frequency_penalty = max(0.0, float(frequency_penalty))
        self.no_repeat_ngram_size = max(0, int(no_repeat_ngram_size))
        self.history_window = max(32, int(history_window))
        self.penalty_window = max(32, min(self.history_window, int(penalty_window)))

    @classmethod
    def from_env(cls) -> "ThinkerSamplingConfig":
        return cls(
            temperature=_env_float("H3_AMPHION_TEMPERATURE", 0.72),
            top_k=_env_int("H3_AMPHION_TOP_K", 40),
            top_p=_env_float("H3_AMPHION_TOP_P", 0.90),
            repetition_penalty=_env_float("H3_AMPHION_REPETITION_PENALTY", 1.15),
            frequency_penalty=_env_float("H3_AMPHION_FREQUENCY_PENALTY", 0.18),
            no_repeat_ngram_size=_env_int("H3_AMPHION_NO_REPEAT_NGRAM", 5),
        )

    @property
    def enabled(self) -> bool:
        return (
            self.temperature > 0.0
            or self.repetition_penalty > 1.0
            or self.frequency_penalty > 0.0
            or self.no_repeat_ngram_size >= 2
        )


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AmphionLiveConfig:
    vocab_size: int = 248320
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 32
    layer_types: tuple[str, ...] = ("linear_attention", "full_attention")
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 256
    attn_output_gate: bool = True
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10000000.0
    rms_norm_eps: float = 1e-6
    max_position_embeddings: int = 32768
    eos_token_id: int = 248044
    # GatedDeltaNet linear attention
    linear_conv_kernel_dim: int = 4
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    # Duplex metadata
    speech_delay_frames: int = 1
    header_frames: int = 0
    zero_centered_rmsnorm: bool = True

    @property
    def rotary_dim(self) -> int:
        return max(2, int(round(self.head_dim * self.partial_rotary_factor)) // 2 * 2)

    @classmethod
    def from_dir(cls, model_dir: Path) -> "AmphionLiveConfig":
        raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        dup_path = model_dir / "duplex_config.json"
        dup = json.loads(dup_path.read_text(encoding="utf-8")) if dup_path.is_file() else {}
        rope_p = raw.get("rope_parameters") or {}
        n_layers = int(raw.get("num_hidden_layers", 32))
        ltypes = raw.get("layer_types")
        if not ltypes:
            interval = int(raw.get("full_attention_interval", 4))
            ltypes = [
                "full_attention" if ((i + 1) % interval == 0) else "linear_attention"
                for i in range(n_layers)
            ]
        mtype = str(raw.get("model_type") or "").lower()
        archs = [str(a) for a in (raw.get("architectures") or ())]
        zero_centered = ("qwen3_5" in mtype) or any("Qwen3_5" in a for a in archs)
        return cls(
            vocab_size=int(raw.get("vocab_size", 248320)),
            hidden_size=int(raw.get("hidden_size", 4096)),
            intermediate_size=int(raw.get("intermediate_size", 12288)),
            num_hidden_layers=n_layers,
            layer_types=tuple(str(x) for x in ltypes),
            num_attention_heads=int(raw.get("num_attention_heads", 16)),
            num_key_value_heads=int(raw.get("num_key_value_heads", 4)),
            head_dim=int(raw.get("head_dim", 256)),
            attn_output_gate=bool(raw.get("attn_output_gate", True)),
            partial_rotary_factor=float(rope_p.get("partial_rotary_factor", raw.get("partial_rotary_factor", 0.25))),
            rope_theta=float(rope_p.get("rope_theta", raw.get("rope_theta", 10000000.0))),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            max_position_embeddings=min(65536, int(raw.get("max_position_embeddings", 32768))),
            eos_token_id=int(raw.get("eos_token_id", 248044)),
            linear_conv_kernel_dim=int(raw.get("linear_conv_kernel_dim", 4)),
            linear_num_key_heads=int(raw.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(raw.get("linear_num_value_heads", 32)),
            linear_key_head_dim=int(raw.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(raw.get("linear_value_head_dim", 128)),
            speech_delay_frames=int(dup.get("speech_delay_frames", 1)),
            header_frames=int(dup.get("header_frames", 0)),
            zero_centered_rmsnorm=zero_centered,
        )


# ---------------------------------------------------------------------------
# Layer Weights
# ---------------------------------------------------------------------------


@dataclass
class _GDNLayerWeights:
    input_norm_w: torch.Tensor
    in_proj_all_w: torch.Tensor  # fused [qkv_dim + z_dim + b_dim + a_dim, H]
    qkv_dim: int
    z_dim: int
    b_dim: int
    a_dim: int
    conv1d_w: torch.Tensor  # [conv_dim, 1, K] -> squeezed to [conv_dim, K]
    A_log: torch.Tensor  # [HV] -> stored as g_decay = -exp(A_log)
    dt_bias: torch.Tensor  # [HV]
    norm_w: torch.Tensor  # [DV]
    out_proj_w: torch.Tensor
    post_norm_w: torch.Tensor
    gate_up_w: torch.Tensor  # fused [2 * inter, H]
    down_w: torch.Tensor
    gdn_idx: int


@dataclass
class _FullAttnLayerWeights:
    input_norm_w: torch.Tensor
    qkv_w: torch.Tensor  # fused [q_dim + k_dim + v_dim, H]
    q_dim: int
    k_dim: int
    v_dim: int
    o_proj_w: torch.Tensor
    q_norm_w: Optional[torch.Tensor]
    k_norm_w: Optional[torch.Tensor]
    post_norm_w: torch.Tensor
    gate_up_w: torch.Tensor  # fused [2 * inter, H]
    down_w: torch.Tensor
    attn_idx: int


@dataclass
class _AudioProjectorWeights:
    norm_w: torch.Tensor
    norm_b: torch.Tensor
    fc1_w: torch.Tensor
    fc1_b: torch.Tensor
    fc2_w: torch.Tensor
    fc2_b: torch.Tensor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.layer_norm(x, (self.norm_w.shape[0],), self.norm_w, self.norm_b)
        h = F.gelu(F.linear(h, self.fc1_w, self.fc1_b))
        return F.linear(h, self.fc2_w, self.fc2_b)


class _WindowLayer(nn.Module):
    """Banded causal pre-norm GELU block matching AmphionLive `heads.safetensors`."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, lookback: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.lookback = lookback
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, ffn_dim)
        self.linear2 = nn.Linear(ffn_dim, dim)
        self.relative_bias = nn.Parameter(torch.zeros(num_heads, lookback + 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        w = self.lookback
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.num_heads, d // self.num_heads).permute(2, 0, 3, 1, 4)
        idx = torch.arange(t, device=x.device)
        dist = idx[:, None] - idx[None, :]
        bias = self.relative_bias[:, dist.clamp(0, w)].masked_fill((dist < 0) | (dist > w), float("-inf"))
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype).unsqueeze(0))
        x = x + self.out_proj(attn.transpose(1, 2).reshape(b, t, d))
        x = x + self.linear2(F.gelu(self.linear1(self.norm2(x))))
        return x


class _CausalAudioYieldHead(nn.Module):
    """Exact AmphionLive V4.3 causal audio yield head (`audio_yield_head.*` in `heads.safetensors`)."""

    def __init__(self, hidden_size: int, audio_dim: int, dim: int, n_layers: int, n_heads: int, lookback: int, has_null: bool) -> None:
        super().__init__()
        self.window_frames = lookback * n_layers + 1
        self.audio_proj = nn.Sequential(nn.LayerNorm(audio_dim), nn.Linear(audio_dim, dim))
        self.thinker_proj = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, dim))
        self.layers = nn.ModuleList([_WindowLayer(dim, n_heads, 4 * dim, lookback) for _ in range(n_layers)])
        self.readout = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.null_hidden = nn.Parameter(torch.zeros(hidden_size)) if has_null else None

    @torch.inference_mode()
    def step(
        self,
        audio_frame: torch.Tensor,
        hidden_state: Optional[torch.Tensor] = None,
        history: Optional[torch.Tensor] = None,
    ) -> tuple[float, torch.Tensor]:
        # audio_frame: [1, 1, audio_dim]
        z = self.audio_proj(audio_frame.to(self.audio_proj[1].weight.dtype))
        z_all = torch.cat((history.to(z), z), dim=1) if (history is not None and history.shape[1] > 0) else z
        x = z_all
        for layer in self.layers:
            x = layer(x)
        audio_ctx = x[:, -1:]
        if hidden_state is None and self.null_hidden is not None:
            h_in = self.null_hidden.view(1, 1, -1)
        elif hidden_state is not None:
            h_in = hidden_state.view(1, 1, -1)
        else:
            h_in = torch.zeros(1, 1, self.thinker_proj[1].in_features, device=z.device, dtype=z.dtype)
        thinker_ctx = self.thinker_proj(h_in.to(self.thinker_proj[1].weight.dtype))
        logit = float(self.readout(torch.cat((thinker_ctx, audio_ctx), dim=-1)).squeeze().item())
        keep = max(1, self.window_frames - 1)
        return logit, z_all[:, -keep:].detach()


# ---------------------------------------------------------------------------
# AmphionLiveRunner (`ManagedModelRunner`)
# ---------------------------------------------------------------------------


class AmphionLiveRunner:
    """Native `h3-serve` runner for AmphionLive-1.0 full-duplex Thinker + WebSocket serving."""

    model_id: str = DEFAULT_AMPHION_LIVE_MODEL_ID

    def __init__(
        self,
        cfg: AmphionLiveConfig,
        *,
        embed_tokens_w: torch.Tensor,
        layers: list[Any],
        final_norm_w: torch.Tensor,
        lm_head_w: torch.Tensor,
        audio_proj: Optional[_AudioProjectorWeights],
        control_embed_w: Optional[torch.Tensor],
        control_head_w: Optional[torch.Tensor],
        control_head_b: Optional[torch.Tensor],
        audio_yield_head: Optional[_CausalAudioYieldHead] = None,
        encoder: Optional[NemotronStreamingEncoder] = None,
        talker: Optional[AmphionTalkerBridge] = None,
        encode_fn: Callable[[str], list[int]],
        decode_fn: Callable[[list[int]], str],
        device: torch.device,
        dtype: torch.dtype,
        max_sessions: int = 4,
        sampling_cfg: Optional[ThinkerSamplingConfig] = None,
        model_id: str = DEFAULT_AMPHION_LIVE_MODEL_ID,
        capture_graphs: bool = True,
    ) -> None:
        self.cfg = cfg
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.max_sessions = max(1, int(max_sessions))
        self.sampling_cfg = sampling_cfg if sampling_cfg is not None else ThinkerSamplingConfig.from_env()

        self.embed_tokens_w = embed_tokens_w
        self.layers = layers
        self.final_norm_w = final_norm_w
        self.lm_head_w = lm_head_w
        self.audio_proj = audio_proj
        self.control_embed_w = control_embed_w
        self.control_head_w = control_head_w
        self.control_head_b = control_head_b
        self.audio_yield_head = audio_yield_head
        self.encoder = encoder
        self.talker = talker or AmphionTalkerBridge(device=device)
        self.encode_fn = encode_fn
        self.decode_fn = decode_fn

        self.num_gdn_layers = sum(1 for l in layers if isinstance(l, _GDNLayerWeights))
        self.num_attn_layers = sum(1 for l in layers if isinstance(l, _FullAttnLayerWeights))
        self.capture_graphs = (
            bool(capture_graphs)
            and HAS_TRITON
            and device.type == "cuda"
            and (
                self.num_attn_layers == 0
                or supports_paged_decode_graph(
                    device, cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads,
                )
            )
        )

        self.kv_pool = PagedKVPool(
            num_layers=self.num_attn_layers,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            max_streams=self.max_sessions,
            max_context_tokens=cfg.max_position_embeddings,
            initial_pages=min(128, max(1, (cfg.max_position_embeddings + 63) // 64)),
            device=device,
            dtype=dtype,
            reserve_scratch_slot=True,
        )
        self._gdn_conv_dim = (
            2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
            + cfg.linear_num_value_heads * cfg.linear_value_head_dim
        )
        self._gdn_conv_states: list[torch.Tensor] = []
        self._gdn_rec_states: list[torch.Tensor] = []
        self._gdn_mixed_buf: Optional[torch.Tensor] = None
        self._gdn_raw_out_buf: Optional[torch.Tensor] = None
        self._alloc_gdn_states(device)
        self._rope_cos, self._rope_sin = build_rope_cache(
            cfg.max_position_embeddings, cfg.rotary_dim, cfg.rope_theta, device, dtype=dtype
        )

        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sleeping = False
        self._active_requests = 0
        self._total_turns = 0
        # Reusable 1-element device buffers + optional CUDA graph for `_decode_step`
        self._dec_tok = torch.zeros((1,), dtype=torch.long, device=device)
        self._dec_slot = torch.zeros((1,), dtype=torch.int32, device=device)
        self._dec_pos = torch.zeros((1,), dtype=torch.int32, device=device)
        self._dec_pos_long = torch.zeros((1,), dtype=torch.long, device=device)
        self._dec_seq = torch.zeros((1,), dtype=torch.int32, device=device)
        self._dec_logits_out: Optional[torch.Tensor] = None
        self._decode_graph: Optional[torch.cuda.CUDAGraph] = None
        self._decode_graph_gen: int = -1
        self._free_slots: deque[int] = deque(range(self.max_sessions))
        # Per-slot incremental KV+GDN prefix state for persistent WebSocket sessions:
        # `_slot_token_ids[slot]` tracks exact token IDs encoded in the live KV+GDN state;
        # `_slot_prompt_ckpt[slot]` keeps a CPU snapshot of GDN state at prompt end so even
        # when an assistant reply is sanitized/trimmed, all prior turns skip re-prefill.
        self._slot_token_ids: dict[int, list[int]] = {}
        self._slot_prompt_ckpt: dict[int, tuple[list[int], list[torch.Tensor], list[torch.Tensor]]] = {}

    def _alloc_gdn_states(self, device: torch.device) -> None:
        n_slots = self.kv_pool.total_slots
        self._gdn_conv_states = [
            torch.zeros(
                (n_slots, self._gdn_conv_dim, max(1, self.cfg.linear_conv_kernel_dim - 1)),
                dtype=self.dtype,
                device=device,
            )
            for _ in range(self.num_gdn_layers)
        ]
        self._gdn_rec_states = [
            torch.zeros(
                (
                    n_slots,
                    self.cfg.linear_num_value_heads,
                    self.cfg.linear_value_head_dim,
                    self.cfg.linear_key_head_dim,
                ),
                dtype=torch.float32,
                device=device,
            )
            for _ in range(self.num_gdn_layers)
        ]
        if self.num_gdn_layers > 0:
            self._gdn_mixed_buf = torch.empty((1, self._gdn_conv_dim), dtype=self.dtype, device=device)
            self._gdn_raw_out_buf = torch.empty(
                (1, self.cfg.linear_num_value_heads, self.cfg.linear_value_head_dim),
                dtype=torch.float32,
                device=device,
            )
        else:
            self._gdn_mixed_buf = None
            self._gdn_raw_out_buf = None

    @property
    def is_sleeping(self) -> bool:
        with self._state_lock:
            return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return self._active_requests

    def footprint_mib(self) -> float:
        # 9B BF16 ~19 GiB, 4B ~9 GiB, 1.7B ~4.5 GiB, 0.6B ~2.5 GiB
        if self.cfg.hidden_size >= 4000:
            return 22.0 * 1024.0
        if self.cfg.hidden_size >= 2500:
            return 11.0 * 1024.0
        return 5.0 * 1024.0

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "active_requests": int(self._active_requests),
                "total_turns": int(self._total_turns),
                "kv_pages_allocated": int(self.kv_pool.num_pages),
                "gdn_layers": int(self.num_gdn_layers),
                "attn_layers": int(self.num_attn_layers),
                "max_sessions": int(self.max_sessions),
            }

    def weight_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            (self, "embed_tokens_w"),
            (self, "final_norm_w"),
            (self, "lm_head_w"),
            (self, "_rope_cos"),
            (self, "_rope_sin"),
        ]
        if self.audio_proj is not None:
            for attr in ("norm_w", "norm_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b"):
                refs.append((self.audio_proj, attr))
        for attr in ("control_embed_w", "control_head_w", "control_head_b"):
            if getattr(self, attr) is not None:
                refs.append((self, attr))
        for layer in self.layers:
            if isinstance(layer, _GDNLayerWeights):
                for attr in (
                    "input_norm_w", "in_proj_all_w",
                    "conv1d_w", "A_log", "dt_bias", "norm_w", "out_proj_w",
                    "post_norm_w", "gate_up_w", "down_w",
                ):
                    refs.append((layer, attr))
            else:
                for attr in (
                    "input_norm_w", "qkv_w", "o_proj_w",
                    "post_norm_w", "gate_up_w", "down_w",
                ):
                    refs.append((layer, attr))
                if layer.q_norm_w is not None:
                    refs.append((layer, "q_norm_w"))
                if layer.k_norm_w is not None:
                    refs.append((layer, "k_norm_w"))
        return refs

    def _clear_decode_graph(self) -> None:
        self._decode_graph = None
        self._decode_graph_gen = -1
        self._dec_logits_out = None

    def sleep(self) -> None:
        with self._lock:
            if self._sleeping:
                return
            self._clear_decode_graph()
            offload_tensor_refs_to_pinned_cpu(self.weight_refs(), self.device)
            if self.audio_yield_head is not None:
                offload_module_to_pinned_cpu(self.audio_yield_head, self.device)
            if self.encoder is not None:
                self.encoder.sleep()
            if self.talker is not None:
                self.talker.sleep()
            self.kv_pool.drop_all()
            self._slot_token_ids.clear()
            self._slot_prompt_ckpt.clear()
            self._gdn_conv_states.clear()
            self._gdn_rec_states.clear()
            self._gdn_mixed_buf = None
            self._gdn_raw_out_buf = None
            cuda_sync_and_empty_cache(self.device)
            with self._state_lock:
                self._sleeping = True

    def wake_up(self) -> None:
        with self._lock:
            if not self._sleeping:
                return
            restore_tensor_refs_to_device(self.weight_refs(), self.device)
            if self.audio_yield_head is not None:
                restore_module_to_device(self.audio_yield_head, self.device)
            if self.encoder is not None:
                self.encoder.wake_up()
            if self.talker is not None:
                self.talker.wake_up()
            self.kv_pool.restore_initial(self.device)
            self._alloc_gdn_states(self.device)
            self._dec_tok = self._dec_tok.to(self.device)
            self._dec_slot = self._dec_slot.to(self.device)
            self._dec_pos = self._dec_pos.to(self.device)
            self._dec_pos_long = self._dec_pos_long.to(self.device)
            self._dec_seq = self._dec_seq.to(self.device)
            cuda_sync(self.device)
            with self._state_lock:
                self._sleeping = False

    def stop(self) -> None:
        with self._lock:
            self._clear_decode_graph()
            if self.talker is not None:
                self.talker.stop()
            self.kv_pool.drop_all()
            self._slot_token_ids.clear()
            self._slot_prompt_ckpt.clear()
            self._gdn_conv_states.clear()
            self._gdn_rec_states.clear()
            self._gdn_mixed_buf = None
            self._gdn_raw_out_buf = None
            cuda_sync_and_empty_cache(self.device)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        model_id: str = DEFAULT_AMPHION_LIVE_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        max_sessions: int = 4,
        encoder_dir: str | Path | None = None,
        talker_dir: str | Path | None = None,
        supervisor: Any = None,
        s2pro_model_id: str = "fishaudio/s2-pro",
        capture_graphs: bool = True,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "AmphionLiveRunner":
        dev = torch.device(device)
        dt = dtype if dtype is not None else (torch.bfloat16 if dev.type == "cuda" else torch.float32)
        root = Path(model_dir).resolve()
        cfg = AmphionLiveConfig.from_dir(root)
        encode_fn, decode_fn = load_hf_tokenizer(root)

        stamp(f"Loading AmphionLive Thinker ({root.name}) onto {dev}")
        with PinnedBulkLoader(dev) as bulk:
            tensors = bulk.load_all_from_dir(root)
            ap_sd: dict[str, torch.Tensor] = {}
            hd_sd: dict[str, torch.Tensor] = {}
            ap_file = root / "audio_proj.safetensors"
            if ap_file.is_file():
                _, hdr, _ = bulk.read_header(ap_file)
                ap_sd, _ = bulk.load_tensors_to_device(ap_file, list(hdr.keys()))
            hd_file = root / "heads.safetensors"
            if hd_file.is_file():
                _, hdr, _ = bulk.read_header(hd_file)
                hd_sd, _ = bulk.load_tensors_to_device(hd_file, list(hdr.keys()))

        # Detect key prefix (`model.language_model.` vs `model.`)
        pref = "model.language_model." if "model.language_model.embed_tokens.weight" in tensors else "model."

        def _take(name: str, cast_dt: torch.dtype | None = dt) -> torch.Tensor:
            t = tensors.pop(name)
            if cast_dt is not None and t.is_floating_point():
                return t.to(device=dev, dtype=cast_dt)
            return t.to(device=dev)

        embed_tokens_w = _take(f"{pref}embed_tokens.weight")
        final_norm_w = _take(f"{pref}norm.weight")
        lm_head_w = _take("lm_head.weight") if "lm_head.weight" in tensors else embed_tokens_w

        layers: list[Any] = []
        gdn_idx = 0
        attn_idx = 0
        for li, ltype in enumerate(cfg.layer_types):
            p = f"{pref}layers.{li}"
            in_norm = _take(f"{p}.input_layernorm.weight")
            post_norm = _take(f"{p}.post_attention_layernorm.weight")
            gate_w = _take(f"{p}.mlp.gate_proj.weight")
            up_w = _take(f"{p}.mlp.up_proj.weight")
            gate_up_w = torch.cat((gate_w, up_w), dim=0).contiguous()
            del gate_w, up_w
            down_w = _take(f"{p}.mlp.down_proj.weight")
            if ltype == "linear_attention":
                conv_w = _take(f"{p}.linear_attn.conv1d.weight")
                if conv_w.ndim == 3:
                    conv_w = conv_w.squeeze(1).contiguous()
                a_log = _take(f"{p}.linear_attn.A_log", torch.float32)
                g_decay = -torch.exp(a_log)
                w_qkv = _take(f"{p}.linear_attn.in_proj_qkv.weight")
                w_z = _take(f"{p}.linear_attn.in_proj_z.weight")
                w_b = _take(f"{p}.linear_attn.in_proj_b.weight")
                w_a = _take(f"{p}.linear_attn.in_proj_a.weight")
                in_proj_all_w = torch.cat((w_qkv, w_z, w_b, w_a), dim=0).contiguous()
                qkv_dim, z_dim, b_dim, a_dim = int(w_qkv.shape[0]), int(w_z.shape[0]), int(w_b.shape[0]), int(w_a.shape[0])
                del w_qkv, w_z, w_b, w_a
                layers.append(
                    _GDNLayerWeights(
                        input_norm_w=in_norm,
                        in_proj_all_w=in_proj_all_w,
                        qkv_dim=qkv_dim,
                        z_dim=z_dim,
                        b_dim=b_dim,
                        a_dim=a_dim,
                        conv1d_w=conv_w,
                        A_log=g_decay,
                        dt_bias=_take(f"{p}.linear_attn.dt_bias", torch.float32),
                        norm_w=_take(f"{p}.linear_attn.norm.weight"),
                        out_proj_w=_take(f"{p}.linear_attn.out_proj.weight"),
                        post_norm_w=post_norm,
                        gate_up_w=gate_up_w,
                        down_w=down_w,
                        gdn_idx=gdn_idx,
                    )
                )
                gdn_idx += 1
            else:
                q_norm = _take(f"{p}.self_attn.q_norm.weight") if f"{p}.self_attn.q_norm.weight" in tensors else None
                k_norm = _take(f"{p}.self_attn.k_norm.weight") if f"{p}.self_attn.k_norm.weight" in tensors else None
                wq = _take(f"{p}.self_attn.q_proj.weight")
                wk = _take(f"{p}.self_attn.k_proj.weight")
                wv = _take(f"{p}.self_attn.v_proj.weight")
                qkv_w = torch.cat((wq, wk, wv), dim=0).contiguous()
                q_dim, k_dim, v_dim = int(wq.shape[0]), int(wk.shape[0]), int(wv.shape[0])
                del wq, wk, wv
                layers.append(
                    _FullAttnLayerWeights(
                        input_norm_w=in_norm,
                        qkv_w=qkv_w,
                        q_dim=q_dim,
                        k_dim=k_dim,
                        v_dim=v_dim,
                        o_proj_w=_take(f"{p}.self_attn.o_proj.weight"),
                        q_norm_w=q_norm,
                        k_norm_w=k_norm,
                        post_norm_w=post_norm,
                        gate_up_w=gate_up_w,
                        down_w=down_w,
                        attn_idx=attn_idx,
                    )
                )
                attn_idx += 1
        tensors.clear()

        audio_proj: Optional[_AudioProjectorWeights] = None
        if ap_sd and "fc1.weight" in ap_sd:
            audio_proj = _AudioProjectorWeights(
                norm_w=ap_sd["norm.weight"].to(device=dev, dtype=dt),
                norm_b=ap_sd["norm.bias"].to(device=dev, dtype=dt),
                fc1_w=ap_sd["fc1.weight"].to(device=dev, dtype=dt),
                fc1_b=ap_sd["fc1.bias"].to(device=dev, dtype=dt),
                fc2_w=ap_sd["fc2.weight"].to(device=dev, dtype=dt),
                fc2_b=ap_sd["fc2.bias"].to(device=dev, dtype=dt),
            )
        ctrl_emb = hd_sd["control_embedding.weight"].to(device=dev, dtype=dt) if "control_embedding.weight" in hd_sd else None
        ctrl_hw = hd_sd["control_head.weight"].to(device=dev, dtype=dt) if "control_head.weight" in hd_sd else None
        ctrl_hb = hd_sd["control_head.bias"].to(device=dev, dtype=dt) if "control_head.bias" in hd_sd else None

        audio_yield_head: Optional[_CausalAudioYieldHead] = None
        if "audio_yield_head.audio_proj.1.weight" in hd_sd:
            ay_w = hd_sd["audio_yield_head.audio_proj.1.weight"]
            ay_dim, ay_audio_dim = int(ay_w.shape[0]), int(ay_w.shape[1])
            ay_layers = sum(1 for k in hd_sd if k.startswith("audio_yield_head.layers.") and k.endswith(".relative_bias"))
            rb0 = hd_sd.get("audio_yield_head.layers.0.relative_bias")
            ay_heads = int(rb0.shape[0]) if rb0 is not None else 8
            ay_lb = int(rb0.shape[1]) - 1 if rb0 is not None else 9
            ay_has_null = "audio_yield_head.null_hidden" in hd_sd
            audio_yield_head = _CausalAudioYieldHead(
                cfg.hidden_size, ay_audio_dim, ay_dim, max(1, ay_layers), ay_heads, ay_lb, ay_has_null
            )
            ay_sd = {
                k[len("audio_yield_head.") :]: v.to(device=dev, dtype=dt)
                for k, v in hd_sd.items()
                if k.startswith("audio_yield_head.")
            }
            audio_yield_head.to(device=dev, dtype=dt)
            audio_yield_head.load_state_dict(ay_sd, strict=False)
            audio_yield_head.eval()

        encoder: Optional[NemotronStreamingEncoder] = None
        enc_path = Path(encoder_dir).resolve() if encoder_dir else (root.parent / "nemotron-3.5-asr-streaming-0.6b")
        if enc_path.is_dir() and any(enc_path.glob("*.safetensors")):
            try:
                encoder = NemotronStreamingEncoder.load(enc_path, device=dev, dtype=dt, stamp=stamp)
            except Exception as exc:
                stamp(f"AmphionLive encoder load skipped ({exc}); continuing without streaming encoder")

        dots_runner: Optional[DotsTalkerRunner] = None
        tk_path = Path(talker_dir).resolve() if talker_dir else (root.parent / "amphionlive-1.0-talker")
        if tk_path.is_dir() and (tk_path / "model.safetensors").is_file():
            try:
                dots_runner = DotsTalkerRunner.load(tk_path, device=dev, dtype=dt, stamp=stamp)
            except Exception as exc:
                stamp(f"AmphionLive DotsTalker load skipped ({exc}); using co-resident h3-serve TTS")

        talker = AmphionTalkerBridge(
            supervisor=supervisor,
            s2pro_model_id=s2pro_model_id,
            dots_runner=dots_runner,
            device=dev,
        )

        return cls(
            cfg,
            embed_tokens_w=embed_tokens_w,
            layers=layers,
            final_norm_w=final_norm_w,
            lm_head_w=lm_head_w,
            audio_proj=audio_proj,
            control_embed_w=ctrl_emb,
            control_head_w=ctrl_hw,
            control_head_b=ctrl_hb,
            audio_yield_head=audio_yield_head,
            encoder=encoder,
            talker=talker,
            encode_fn=encode_fn,
            decode_fn=decode_fn,
            device=dev,
            dtype=dt,
            max_sessions=max_sessions,
            model_id=model_id,
            capture_graphs=capture_graphs,
        )

    # ------------------------------------------------------------------
    # Forward (Prefill + Decode)
    # ------------------------------------------------------------------

    def _rmsnorm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self.cfg.zero_centered_rmsnorm:
            return gemma_rms_norm(x, weight, self.cfg.rms_norm_eps)
        return qwen3_rms_norm(x, weight, self.cfg.rms_norm_eps)

    def _acquire_session_slot(self) -> Optional[int]:
        with self._state_lock:
            if self._free_slots:
                return self._free_slots.popleft()
            return None

    def _release_session_slot(self, slot: Optional[int]) -> None:
        if slot is None:
            return
        with self._lock:
            if not self._sleeping:
                self._reset_slot(slot)
            else:
                self._slot_token_ids.pop(slot, None)
                self._slot_prompt_ckpt.pop(slot, None)
        with self._state_lock:
            if slot not in self._free_slots:
                self._free_slots.append(slot)

    def _reset_slot(self, slot: int) -> None:
        self._slot_token_ids.pop(slot, None)
        self._slot_prompt_ckpt.pop(slot, None)
        if self.num_attn_layers > 0:
            self.kv_pool.free_slot(slot)
        for cs in self._gdn_conv_states:
            cs[slot].zero_()
        for rs in self._gdn_rec_states:
            rs[slot].zero_()

    @torch.inference_mode()
    def _prefill(self, embeds: torch.Tensor, slot: int = 0, start_pos: int = 0) -> torch.Tensor:
        new_len, _ = embeds.shape
        total_len = int(start_pos) + int(new_len)
        hq = self.cfg.num_attention_heads
        hk = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim
        if self.num_attn_layers > 0:
            self.kv_pool.require_slot_tokens(slot, total_len)
            slot_pages = self.kv_pool.block_table[slot]
        pos_ids = torch.arange(start_pos, total_len, device=self.device, dtype=torch.long)
        attn_mask: Optional[torch.Tensor] = None
        if start_pos > 0 and new_len > 1 and self.num_attn_layers > 0:
            attn_mask = torch.ones((new_len, total_len), dtype=torch.bool, device=self.device).tril(diagonal=start_pos)

        h = embeds
        for layer in self.layers:
            normed = self._rmsnorm(h, layer.input_norm_w)
            if isinstance(layer, _GDNLayerWeights):
                all_p = F.linear(normed, layer.in_proj_all_w)
                qkv, z, b_in, a_in = all_p.split((layer.qkv_dim, layer.z_dim, layer.b_dim, layer.a_dim), dim=-1)
                gdn_out = gdn_prefill_slot(
                    qkv,
                    z,
                    b_in,
                    a_in,
                    self._gdn_conv_states[layer.gdn_idx],
                    self._gdn_rec_states[layer.gdn_idx],
                    slot,
                    layer.conv1d_w,
                    layer.A_log,
                    layer.dt_bias,
                    layer.norm_w,
                    num_key_heads=self.cfg.linear_num_key_heads,
                    num_value_heads=self.cfg.linear_num_value_heads,
                    head_dim=self.cfg.linear_key_head_dim,
                    eps=self.cfg.rms_norm_eps,
                )
                h = h + F.linear(gdn_out, layer.out_proj_w)
            else:
                qkv_all = F.linear(normed, layer.qkv_w)
                q_raw, k_raw, v_raw = qkv_all.split((layer.q_dim, layer.k_dim, layer.v_dim), dim=-1)
                if self.cfg.attn_output_gate:
                    q_gate = q_raw.view(new_len, hq, hd * 2)
                    q, gate = q_gate[..., :hd].contiguous(), q_gate[..., hd:]
                else:
                    q, gate = q_raw.view(new_len, hq, hd).contiguous(), None
                k = k_raw.view(new_len, hk, hd).contiguous()
                v = v_raw.view(new_len, hk, hd).contiguous()
                if layer.q_norm_w is not None:
                    q = self._rmsnorm(q, layer.q_norm_w)
                if layer.k_norm_w is not None:
                    k = self._rmsnorm(k, layer.k_norm_w)
                q = apply_partial_rope(q, self._rope_cos, self._rope_sin, pos_ids, self.cfg.rotary_dim, interleaved=False)
                k = apply_partial_rope(k, self._rope_cos, self._rope_sin, pos_ids, self.cfg.rotary_dim, interleaved=False)
                paged_kv_write_prefill(
                    self.kv_pool.k_pool[layer.attn_idx],
                    self.kv_pool.v_pool[layer.attn_idx],
                    k,
                    v,
                    slot_pages,
                    start_pos,
                )
                if start_pos > 0:
                    k_ctx, v_ctx = gather_paged_kv(
                        self.kv_pool.k_pool[layer.attn_idx],
                        self.kv_pool.v_pool[layer.attn_idx],
                        slot_pages,
                        total_len,
                    )
                else:
                    k_ctx, v_ctx = k, v
                rep = hq // hk
                k_rep = k_ctx.repeat_interleave(rep, dim=1) if rep > 1 else k_ctx
                v_rep = v_ctx.repeat_interleave(rep, dim=1) if rep > 1 else v_ctx
                attn = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k_rep.transpose(0, 1).unsqueeze(0),
                    v_rep.transpose(0, 1).unsqueeze(0),
                    attn_mask=attn_mask,
                    is_causal=(start_pos == 0 and new_len > 1),
                ).squeeze(0).transpose(0, 1)  # [S_new, Hq, D]
                if gate is not None:
                    attn = attn * torch.sigmoid(gate)
                h = h + F.linear(attn.reshape(new_len, hq * hd), layer.o_proj_w)

            normed2 = self._rmsnorm(h, layer.post_norm_w)
            h = h + F.linear(fused_silu_mul(F.linear(normed2, layer.gate_up_w)), layer.down_w)

        last_h = self._rmsnorm(h[-1:], self.final_norm_w)
        return F.linear(last_h, self.lm_head_w).squeeze(0).float()

    @torch.inference_mode()
    def _decode_step_eager(self) -> torch.Tensor:
        hq = self.cfg.num_attention_heads
        hk = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim
        h = F.embedding(self._dec_tok, self.embed_tokens_w)  # [1, H]
        active_slots = self._dec_slot
        positions = self._dec_pos
        pos_long = self._dec_pos_long
        seq_lens = self._dec_seq

        for layer in self.layers:
            normed = self._rmsnorm(h, layer.input_norm_w)
            if isinstance(layer, _GDNLayerWeights):
                all_p = F.linear(normed, layer.in_proj_all_w)
                qkv, z, b_in, a_in = all_p.split((layer.qkv_dim, layer.z_dim, layer.b_dim, layer.a_dim), dim=-1)
                gdn_out = gdn_decode_step(
                    qkv,
                    z,
                    b_in,
                    a_in,
                    self._gdn_conv_states[layer.gdn_idx],
                    self._gdn_rec_states[layer.gdn_idx],
                    active_slots,
                    layer.conv1d_w,
                    layer.A_log,
                    layer.dt_bias,
                    layer.norm_w,
                    num_key_heads=self.cfg.linear_num_key_heads,
                    num_value_heads=self.cfg.linear_num_value_heads,
                    head_dim=self.cfg.linear_key_head_dim,
                    eps=self.cfg.rms_norm_eps,
                    mixed_buf=self._gdn_mixed_buf,
                    raw_out_buf=self._gdn_raw_out_buf,
                )
                h = h + F.linear(gdn_out, layer.out_proj_w)
            else:
                qkv_all = F.linear(normed, layer.qkv_w)
                q_raw, k_raw, v_raw = qkv_all.split((layer.q_dim, layer.k_dim, layer.v_dim), dim=-1)
                if self.cfg.attn_output_gate:
                    q_gate = q_raw.view(1, hq, hd * 2)
                    q, gate = q_gate[..., :hd].contiguous(), q_gate[..., hd:]
                else:
                    q, gate = q_raw.view(1, hq, hd).contiguous(), None
                k = k_raw.view(1, hk, hd).contiguous()
                v = v_raw.view(1, hk, hd).contiguous()
                if layer.q_norm_w is not None:
                    q = self._rmsnorm(q, layer.q_norm_w)
                if layer.k_norm_w is not None:
                    k = self._rmsnorm(k, layer.k_norm_w)
                q = apply_partial_rope(q, self._rope_cos, self._rope_sin, pos_long, self.cfg.rotary_dim, interleaved=False)
                k = apply_partial_rope(k, self._rope_cos, self._rope_sin, pos_long, self.cfg.rotary_dim, interleaved=False)
                paged_kv_write_decode(
                    self.kv_pool.k_pool[layer.attn_idx],
                    self.kv_pool.v_pool[layer.attn_idx],
                    k,
                    v,
                    self.kv_pool.block_table,
                    active_slots,
                    positions,
                )
                attn = paged_gqa_decode(
                    q,
                    self.kv_pool.k_pool[layer.attn_idx],
                    self.kv_pool.v_pool[layer.attn_idx],
                    self.kv_pool.block_table,
                    active_slots,
                    seq_lens,
                )
                if gate is not None:
                    attn = attn * torch.sigmoid(gate)
                h = h + F.linear(attn.reshape(1, hq * hd), layer.o_proj_w)

            normed2 = self._rmsnorm(h, layer.post_norm_w)
            h = h + F.linear(fused_silu_mul(F.linear(normed2, layer.gate_up_w)), layer.down_w)

        last_h = self._rmsnorm(h, self.final_norm_w)
        return F.linear(last_h, self.lm_head_w).squeeze(0).float()

    @torch.inference_mode()
    def _ensure_decode_graph(self) -> None:
        if not self.capture_graphs or self.device.type != "cuda" or not torch.cuda.is_available():
            return
        cur_gen = self.kv_pool.generation
        if self._decode_graph is not None and self._decode_graph_gen == cur_gen:
            return
        self._clear_decode_graph()
        scratch = self.kv_pool.scratch_slot
        if self.num_attn_layers > 0 and not self.kv_pool.ensure_slot_tokens(scratch, PAGE_SIZE):
            return
        try:
            self._reset_slot(scratch)
            if self.num_attn_layers > 0 and not self.kv_pool.ensure_slot_tokens(scratch, PAGE_SIZE):
                return
            self._dec_tok.zero_()
            self._dec_slot.fill_(int(scratch))
            self._dec_pos.zero_()
            self._dec_pos_long.zero_()
            self._dec_seq.fill_(1)
            with torch.cuda.device(self.device):
                side = torch.cuda.Stream(device=self.device)
                parent = torch.cuda.current_stream(self.device)
                side.wait_stream(parent)
                try:
                    with torch.cuda.stream(side):
                        for _ in range(2):
                            self._decode_step_eager()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=side):
                            out = self._decode_step_eager()
                finally:
                    parent.wait_stream(side)
            if self.kv_pool.generation == cur_gen:
                self._decode_graph = graph
                self._dec_logits_out = out
                self._decode_graph_gen = cur_gen
        except Exception:
            self._clear_decode_graph()
        finally:
            self._reset_slot(scratch)

    @torch.inference_mode()
    def _decode_step(self, token_id: int, pos: int, slot: int = 0) -> torch.Tensor:
        self._dec_tok.fill_(int(token_id))
        self._dec_slot.fill_(int(slot))
        self._dec_pos.fill_(int(pos))
        self._dec_pos_long.fill_(int(pos))
        self._dec_seq.fill_(int(pos) + 1)
        if (
            self._decode_graph is not None
            and self._dec_logits_out is not None
            and self._decode_graph_gen == self.kv_pool.generation
        ):
            self._decode_graph.replay()
            return self._dec_logits_out.clone()
        return self._decode_step_eager()

    # ------------------------------------------------------------------
    # Turn Generation & Full-Duplex WebSocket Handler
    # ------------------------------------------------------------------

    @staticmethod
    @torch.inference_mode()
    def _fast_sample_token(
        logits: torch.Tensor,
        history: list[int],
        eos_token_id: int,
        cfg: ThinkerSamplingConfig,
    ) -> int:
        """Single-sync GPU-native sampler avoiding full-vocab clones and multi-sync loops."""
        vocab_size = int(logits.shape[-1])
        # Apply repetition / frequency penalties in-place over the recent penalty_window.
        if history and (cfg.repetition_penalty > 1.0 or cfg.frequency_penalty > 0.0):
            pen_hist = history[-cfg.penalty_window :] if len(history) > cfg.penalty_window else history
            counts: dict[int, int] = {}
            for tid in pen_hist:
                if 0 <= tid < vocab_size and tid != eos_token_id:
                    counts[tid] = counts.get(tid, 0) + 1
            if counts:
                idx = torch.tensor(list(counts.keys()), dtype=torch.long, device=logits.device)
                vals = logits.index_select(0, idx)
                if cfg.repetition_penalty > 1.0:
                    rp = float(cfg.repetition_penalty)
                    vals = torch.where(vals > 0.0, vals / rp, vals * rp)
                if cfg.frequency_penalty > 0.0:
                    cnt_t = torch.tensor(list(counts.values()), dtype=vals.dtype, device=logits.device)
                    vals = vals - float(cfg.frequency_penalty) * cnt_t
                logits.index_copy_(0, idx, vals)

        # Exact n-gram blocking over history_window.
        n = int(cfg.no_repeat_ngram_size)
        if n >= 2 and len(history) >= n - 1:
            ngram_hist = history[-cfg.history_window :] if len(history) > cfg.history_window else history
            if len(ngram_hist) >= n - 1:
                prefix = tuple(ngram_hist[-(n - 1) :])
                banned: list[int] = []
                limit = len(ngram_hist) - n + 1
                for i in range(limit):
                    if tuple(ngram_hist[i : i + n - 1]) == prefix:
                        nxt = ngram_hist[i + n - 1]
                        if 0 <= nxt < vocab_size and nxt != eos_token_id:
                            banned.append(nxt)
                if banned:
                    logits.index_fill_(
                        0,
                        torch.tensor(banned, dtype=torch.long, device=logits.device),
                        float("-inf"),
                    )

        temp = float(cfg.temperature)
        if temp <= 0.0:
            return int(torch.argmax(logits).item())

        # Narrow to top-k on GPU before softmax/top-p so all ops run on <= ~50 elements with 1 .item() sync.
        top_k = int(cfg.top_k) if int(cfg.top_k) > 0 else min(64, vocab_size)
        k = max(1, min(top_k, vocab_size))
        top_vals, top_idxs = torch.topk(logits, k)
        scaled = top_vals / max(temp, 1e-5)
        probs = F.softmax(scaled, dim=-1)
        top_p = float(cfg.top_p)
        if 0.0 < top_p < 1.0 and k > 1:
            cdf = torch.cumsum(probs, dim=-1)
            mask = (cdf - probs) > top_p
            mask[0] = False
            probs = probs.masked_fill(mask, 0.0)
            probs = probs / probs.sum().clamp_min(1e-12)
        chosen = torch.multinomial(probs, num_samples=1)
        return int(top_idxs.gather(0, chosen).item())

    def generate_turn(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 128,
        sampling_cfg: Optional[ThinkerSamplingConfig] = None,
        cancel_event: Optional[threading.Event] = None,
        session_slot: Optional[int] = None,
    ) -> dict[str, Any]:
        eff_cfg = sampling_cfg if sampling_cfg is not None else self.sampling_cfg
        ephemeral_slot: Optional[int] = None
        if session_slot is not None:
            slot = int(session_slot)
            if not (0 <= slot < self.max_sessions):
                raise ValueError(f"Invalid AmphionLive session_slot={session_slot} (max_sessions={self.max_sessions})")
            persistent = True
        else:
            acq = self._acquire_session_slot()
            if acq is None:
                raise EngineOverloadedError(
                    f"AmphionLiveRunner has no free session slots (max_sessions={self.max_sessions})"
                )
            slot = acq
            ephemeral_slot = acq
            persistent = False
        with self._state_lock:
            self._active_requests += 1
        try:
            with self._lock:
                if self._sleeping:
                    raise RuntimeError("AmphionLiveRunner is sleeping; wake_up() before inference")
                ids = self.encode_fn(prompt) or [0]
                prompt_len = len(ids)
                max_gen = min(max(1, int(max_new_tokens)), max(1, self.cfg.max_position_embeddings - prompt_len))
                start_pos = 0
                if persistent:
                    live_ids = self._slot_token_ids.get(slot)
                    if live_ids and prompt_len > len(live_ids) and ids[: len(live_ids)] == live_ids:
                        start_pos = len(live_ids)
                    else:
                        ckpt = self._slot_prompt_ckpt.get(slot)
                        if ckpt is not None:
                            ckpt_ids, ckpt_conv, ckpt_rec = ckpt
                            if ckpt_ids and prompt_len > len(ckpt_ids) and ids[: len(ckpt_ids)] == ckpt_ids:
                                for cs, src in zip(self._gdn_conv_states, ckpt_conv):
                                    cs[slot].copy_(src, non_blocking=True)
                                for rs, src in zip(self._gdn_rec_states, ckpt_rec):
                                    rs[slot].copy_(src, non_blocking=True)
                                start_pos = len(ckpt_ids)
                            else:
                                self._reset_slot(slot)
                        else:
                            self._reset_slot(slot)
                else:
                    self._reset_slot(slot)

                new_ids = ids[start_pos:]
                embeds = F.embedding(torch.tensor(new_ids, dtype=torch.long, device=self.device), self.embed_tokens_w)
                out_ids: list[int] = []
                eos_id = int(self.cfg.eos_token_id)
                written_ids: list[int] = list(ids)
                completed = False
                try:
                    if self.num_attn_layers > 0:
                        self.kv_pool.require_slot_tokens(slot, prompt_len + max_gen)
                    self._ensure_decode_graph()
                    logits = self._prefill(embeds, slot=slot, start_pos=start_pos)
                    if persistent:
                        self._slot_prompt_ckpt[slot] = (
                            list(ids),
                            [cs[slot].detach().to(device="cpu").clone() for cs in self._gdn_conv_states],
                            [rs[slot].detach().to(device="cpu").clone() for rs in self._gdn_rec_states],
                        )
                    for step in range(max_gen):
                        if cancel_event is not None and cancel_event.is_set():
                            break
                        tok = self._fast_sample_token(logits, out_ids, eos_id, eff_cfg)
                        if tok == eos_id:
                            break
                        out_ids.append(tok)
                        if step + 1 < max_gen:
                            logits = self._decode_step(tok, prompt_len + step, slot=slot)
                            written_ids.append(tok)
                    completed = True
                finally:
                    if persistent and completed:
                        self._slot_token_ids[slot] = written_ids
                    else:
                        self._reset_slot(slot)
            with self._state_lock:
                self._total_turns += 1
            return {"text": self.decode_fn(out_ids).strip(), "tokens": len(out_ids)}
        finally:
            with self._state_lock:
                self._active_requests = max(0, self._active_requests - 1)
                if ephemeral_slot is not None and ephemeral_slot not in self._free_slots:
                    self._free_slots.append(ephemeral_slot)

    async def handle_realtime_websocket(self, ws: Any) -> None:
        """Serve the `AmphionSessionStream` full-duplex WebSocket protocol (`/ws/amphionlive`, `/v1/realtime`)."""
        import asyncio

        await ws.accept()
        system_prompt = ""
        speaker_name = ""
        partner_name = ""
        chat_turns: deque[tuple[str, str]] = deque(maxlen=12)
        pending_cues: list[str] = []
        sess_cfg = self.sampling_cfg
        t_start = time.monotonic()
        turns = 0
        voice_cond = None
        pcm_in_buf = np.zeros(0, dtype=np.float32)
        utterance_pcm_parts: list[np.ndarray] = []

        # Duplex turn-taking state from `session.start` `decode` overrides
        duplex_managed = False
        offline_mode = False
        acquire_slot = getattr(self, "_acquire_session_slot", None)
        has_slot_pool = callable(acquire_slot)
        ws_slot = acquire_slot() if has_slot_pool else None
        if has_slot_pool and ws_slot is None:
            err_msg = f"AmphionLive session slots exhausted (max_sessions={getattr(self, 'max_sessions', 0)})"
            try:
                await ws.send_text(json.dumps({"type": "error", "code": "overloaded", "message": err_msg}))
                close_fn = getattr(ws, "close", None)
                if callable(close_fn):
                    await close_fn(code=1013, reason="AmphionLive session slots exhausted")
            except Exception:
                pass
            return
        min_user_speech_frames = 4
        reply_gap_frames = 6  # 480 ms at the normal podcast handoff
        user_speech_frames = 0
        silence_after_speech = 0

        # Non-blocking reply task so ws.receive() never stalls while Thinker/Talker run
        reply_task: Optional[asyncio.Task[None]] = None
        pending_handoff: asyncio.Future[float] | None = None
        reply_cancel = threading.Event()
        ws_send_lock = asyncio.Lock()

        async def _send_json(payload: dict[str, Any]) -> None:
            async with ws_send_lock:
                await ws.send_text(json.dumps(payload))

        async def _send_bytes(data: bytes) -> None:
            async with ws_send_lock:
                await ws.send_bytes(data)

        _CJK_DETECT_RE = re.compile(r"[\u4e00-\u9fff]")

        def _dialogue_rule_for(sys_text: str) -> str:
            if _CJK_DETECT_RE.search(sys_text):
                return (
                    "实时对谈规则：你必须直接回应搭档刚刚说的具体内容（接话、追问、补充案例或幽默反驳），"
                    "每次发言保持 1–3 句自然口语，绝不自言自语、不重复前面说过的套话、不输出角色名前缀或 Markdown。"
                )
            return (
                "Live dialogue rule: Respond directly to the specific point, question, or remark the other speaker "
                "just made—keep each turn to 1–3 crisp, natural spoken sentences, never monologue by yourself, "
                "never repeat earlier points, and never output speaker name prefixes or markdown."
            )

        def _build_chat_prompt(user_msg: str) -> str:
            if len(self.encode_fn("<|im_start|>")) == 1 and len(self.encode_fn("<|im_end|>")) == 1:
                has_think = len(self.encode_fn("<think>")) == 1 and len(self.encode_fn("</think>")) == 1
                think_empty = "<think></think>" if has_think else ""
                parts: list[str] = []
                if system_prompt:
                    eff_sys = f"{system_prompt.rstrip()}\n\n{_dialogue_rule_for(system_prompt)}"
                    parts.append(f"<|im_start|>system\n{eff_sys}<|im_end|>")
                for prev_u, prev_a in chat_turns:
                    parts.append(f"<|im_start|>user\n{prev_u}<|im_end|>")
                    parts.append(f"<|im_start|>assistant\n{think_empty}{prev_a}<|im_end|>")
                fallback_user = (
                    "请直接回应搭档刚才的话，自然接梗并推进对话。"
                    if _CJK_DETECT_RE.search(system_prompt)
                    else "Respond directly and naturally to your co-host, building on what was just said."
                )
                parts.append(f"<|im_start|>user\n{user_msg or fallback_user}<|im_end|>")
                parts.append(f"<|im_start|>assistant\n{think_empty}")
                return "".join(parts)
            return f"{system_prompt}\n{user_msg}".strip() or "Hello"

        _THINK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)
        _TOOL_RE = re.compile(r"<tool_call>.*?(?:</tool_call>|$)\s*", flags=re.DOTALL)
        _SPECIAL_TOK_RE = re.compile(r"<\|[^|>]+?\|>")
        _MD_STRIP_RE = re.compile(r"[*_`#]+")
        _GENERIC_PREFIX_RE = re.compile(
            r"^\s*(?:\[?\s*(?:host\s*[ab]|speaker\s*[ab12]|co-?host|assistant)\s*\]?)\s*[:：\-—]\s*",
            flags=re.IGNORECASE,
        )

        def _sanitize_reply_text(raw_text: str) -> str:
            txt = _THINK_RE.sub("", str(raw_text or ""))
            if "<think>" in txt:
                txt = txt.split("<think>", 1)[0]
            txt = _TOOL_RE.sub("", txt)
            txt = txt.replace("</think>", "").replace("</tool_call>", "")
            txt = _SPECIAL_TOK_RE.sub("", txt)
            txt = _MD_STRIP_RE.sub("", txt).strip()
            txt = _GENERIC_PREFIX_RE.sub("", txt).strip()
            for candidate_name in (speaker_name, partner_name):
                clean_nm = candidate_name.strip()
                if clean_nm:
                    pat = re.compile(rf"^\s*\[?\s*{re.escape(clean_nm)}\s*\]?\s*[:：\-—]\s*", flags=re.IGNORECASE)
                    txt = pat.sub("", txt).strip()
            return " ".join(txt.split()).strip()

        async def _emit_reply(
            user_msg: str,
            max_tok: int,
            cancel_ev: threading.Event,
            handoff: asyncio.Future[float] | None,
            consumed_cues: int = 0,
        ) -> None:
            nonlocal turns
            try:
                full_prompt = _build_chat_prompt(user_msg)
                t_turn = time.monotonic()
                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_tok,
                    "sampling_cfg": sess_cfg,
                    "cancel_event": cancel_ev,
                }
                if ws_slot is not None:
                    gen_kwargs["session_slot"] = ws_slot
                res = await asyncio.to_thread(
                    self.generate_turn,
                    full_prompt,
                    **gen_kwargs,
                )
                if cancel_ev is not None and cancel_ev.is_set():
                    return
                t_think = time.monotonic()
                reply_text = _sanitize_reply_text(str(res.get("text") or ""))
                # Pipeline optimization: for active (non-prefetch) duplex_managed turns, emit
                # `reply.prepared` right after Thinker finishes so the partner host immediately
                # begins Thinker+Talker prefetch while this host's Talker synthesizes audio.
                if reply_text and duplex_managed and handoff is None:
                    await _send_json({"type": "reply.prepared", "text": reply_text})
                t_first_audio: float | None = None
                total_audio_samples = 0
                chunk_q: asyncio.Queue[bytes | None] | None = None
                prod_thread: threading.Thread | None = None
                if reply_text:
                    loop = asyncio.get_running_loop()
                    q_local: asyncio.Queue[bytes | None] = asyncio.Queue()
                    chunk_q = q_local
                    oneshot_fn = getattr(self.talker, "synthesize_pcm_48k_oneshot", None)
                    use_oneshot = bool(offline_mode and callable(oneshot_fn))

                    def _produce_audio() -> None:
                        try:
                            if use_oneshot:
                                wav_48k = oneshot_fn(reply_text, voice_cond, cancel_event=cancel_ev)
                                if cancel_ev is None or not cancel_ev.is_set():
                                    if wav_48k is not None and wav_48k.size > 0:
                                        pcm16 = np.rint(
                                            np.clip(wav_48k, -1.0, 32767.0 / 32768.0) * 32768.0
                                        ).astype("<i2")
                                        # Larger offline binary frames cut WS framing & resampling edge overhead.
                                        chunk_sz = PATCH_SAMPLES_48K * 16
                                        for off in range(0, pcm16.size, chunk_sz):
                                            if cancel_ev is not None and cancel_ev.is_set():
                                                break
                                            loop.call_soon_threadsafe(
                                                q_local.put_nowait,
                                                pcm16[off : off + chunk_sz].tobytes(),
                                            )
                            else:
                                # Live streaming: emit 160 ms patches as soon as S2-Pro produces them.
                                pcm_tail = np.zeros(0, dtype=np.int16)
                                for wav_48k in self.talker.synthesize_stream_48k(
                                    reply_text, voice_cond, cancel_event=cancel_ev
                                ):
                                    if cancel_ev is not None and cancel_ev.is_set():
                                        break
                                    if wav_48k is None or wav_48k.size == 0:
                                        continue
                                    pcm16 = np.rint(
                                        np.clip(wav_48k, -1.0, 32767.0 / 32768.0) * 32768.0
                                    ).astype("<i2")
                                    buf = np.concatenate((pcm_tail, pcm16)) if pcm_tail.size else pcm16
                                    off = 0
                                    while off + PATCH_SAMPLES_48K <= buf.size:
                                        loop.call_soon_threadsafe(
                                            q_local.put_nowait,
                                            buf[off : off + PATCH_SAMPLES_48K].tobytes(),
                                        )
                                        off += PATCH_SAMPLES_48K
                                    pcm_tail = buf[off:]
                                if pcm_tail.size > 0 and (cancel_ev is None or not cancel_ev.is_set()):
                                    loop.call_soon_threadsafe(q_local.put_nowait, pcm_tail.tobytes())
                        finally:
                            loop.call_soon_threadsafe(q_local.put_nowait, None)

                    prod_thread = threading.Thread(target=_produce_audio, daemon=True)
                    prod_thread.start()

                # Wait for handoff release (when prefetched during partner speech) AND wait for the
                # first synthesized audio chunk BEFORE emitting `reply.started` + `reply.text`, so
                # captions never pop onto screen 1-2s ahead of voice playout.
                t_release = t_turn
                if handoff is not None:
                    t_release = await handoff
                if cancel_ev is not None and cancel_ev.is_set():
                    return
                # For prefetched turns, emit `reply.prepared` right after handoff commits the turn
                # so the partner can already start preparing Turn N+2 before audio finishes streaming.
                if reply_text and duplex_managed and handoff is not None:
                    await _send_json({"type": "reply.prepared", "text": reply_text})

                first_pcm: bytes | None = None
                if chunk_q is not None:
                    first_pcm = await chunk_q.get()
                    if cancel_ev is not None and cancel_ev.is_set():
                        return

                if consumed_cues > 0:
                    del pending_cues[: min(consumed_cues, len(pending_cues))]
                turns += 1
                await _send_json({"type": "reply.started", "text": reply_text})
                if reply_text:
                    chat_turns.append((user_msg or "Continue naturally.", reply_text))
                    await _send_json({"type": "reply.text", "delta": reply_text})
                    if first_pcm is not None:
                        t_first_audio = time.monotonic()
                        total_audio_samples += len(first_pcm) // 2
                        await _send_bytes(first_pcm)
                        assert chunk_q is not None
                        while True:
                            pcm_bytes = await chunk_q.get()
                            if pcm_bytes is None:
                                break
                            if cancel_ev is not None and cancel_ev.is_set():
                                break
                            total_audio_samples += len(pcm_bytes) // 2
                            await _send_bytes(pcm_bytes)
                    if prod_thread is not None:
                        prod_thread.join(timeout=1.0)
                if cancel_ev is not None and cancel_ev.is_set():
                    return
                t_done = time.monotonic()
                think_ms = round((t_think - t_turn) * 1000.0, 1)
                ttfa_ms = round(((t_first_audio or t_done) - t_release) * 1000.0, 1)
                prefetch_ms = round(max(0.0, t_release - t_turn) * 1000.0, 1)
                audio_s = round(total_audio_samples / float(TALKER_OUTPUT_SR), 2)
                print(
                    f"[amphion-live] turn={turns} tokens={res['tokens']} think={think_ms}ms "
                    f"prefetch={prefetch_ms}ms ttfa={ttfa_ms}ms "
                    f"total={round((t_done - t_turn) * 1000.0, 1)}ms audio={audio_s}s",
                    flush=True,
                )
                elapsed_ms = round((t_done - t_turn) * 1000.0, 1)
                audio_frames = max(1.0, audio_s / 0.08)
                frame_ms_p50 = round(min(45.0, elapsed_ms / audio_frames), 1)
                await _send_json({"type": "reply.done", "tokens": res["tokens"]})
                await _send_json(
                    {
                        "type": "stats",
                        "turns": turns,
                        "prefetch_ms": prefetch_ms,
                        "ttfa_ms": ttfa_ms,
                        "backlog_frames": 0,
                        "frame_ms_p50": frame_ms_p50,
                        "uptime_s": round(time.monotonic() - t_start, 2),
                    }
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if handoff is not None and not handoff.done():
                    await handoff
                print(f"[amphion-live] reply error: {exc}", flush=True)
                try:
                    await _send_json({"type": "error", "code": "reply_error", "message": str(exc)})
                except Exception:
                    pass

        def _is_replying() -> bool:
            return reply_task is not None and not reply_task.done()

        def _cancel_prefetch() -> None:
            nonlocal reply_task, pending_handoff
            reply_cancel.set()
            if reply_task is not None:
                reply_task.cancel()
            reply_task = None
            pending_handoff = None

        def _start_reply(
            user_msg: str,
            max_tok: int = 84,
            *,
            prefetch: bool = False,
            consumed_cues: int = 0,
        ) -> None:
            nonlocal reply_task, reply_cancel, pending_handoff
            reply_cancel = threading.Event()
            pending_handoff = asyncio.get_running_loop().create_future() if prefetch else None
            reply_task = asyncio.create_task(
                _emit_reply(user_msg, max_tok, reply_cancel, pending_handoff, consumed_cues)
            )

        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    # Keep draining binary frames continuously while replying or when duplex_managed
                    # (where AmphionDuplexPair coordinates exact playout-aware turn handoffs).
                    if duplex_managed or (pending_handoff is None and _is_replying()):
                        user_speech_frames = 0
                        silence_after_speech = 0
                        if utterance_pcm_parts:
                            utterance_pcm_parts.clear()
                        if pcm_in_buf.size:
                            pcm_in_buf = np.zeros(0, dtype=np.float32)
                        continue
                    raw_b = bytes(msg["bytes"])
                    even = len(raw_b) - (len(raw_b) % 2)
                    if even <= 0:
                        continue
                    samples_16k = np.frombuffer(raw_b[:even], dtype="<i2").astype(np.float32) / 32768.0
                    pcm_in_buf = np.concatenate((pcm_in_buf, samples_16k)) if pcm_in_buf.size else samples_16k
                    enc_obj = getattr(self, "encoder", None)
                    use_live_asr = bool(
                        enc_obj is not None and getattr(enc_obj, "has_rnnt", False) and not pending_cues
                    )
                    while pcm_in_buf.size >= AMPHION_ENC_FRAME_SAMPLES:
                        frame_16k = pcm_in_buf[:AMPHION_ENC_FRAME_SAMPLES]
                        pcm_in_buf = pcm_in_buf[AMPHION_ENC_FRAME_SAMPLES:]
                        frame_rms = float(np.sqrt(np.mean(frame_16k * frame_16k) + 1e-12))
                        if frame_rms >= 0.015:
                            user_speech_frames += 1
                            silence_after_speech = 0
                            if use_live_asr:
                                utterance_pcm_parts.append(frame_16k.copy())
                        elif user_speech_frames > 0:
                            silence_after_speech += 1
                            if use_live_asr:
                                utterance_pcm_parts.append(frame_16k.copy())
                        if user_speech_frames >= min_user_speech_frames:
                            if not use_live_asr and pending_handoff is None:
                                ctx = "\n".join(pending_cues)
                                _start_reply(
                                    ctx or "Respond naturally to your co-host.",
                                    prefetch=True,
                                    consumed_cues=len(pending_cues),
                                )
                            if silence_after_speech >= reply_gap_frames:
                                if use_live_asr and utterance_pcm_parts:
                                    utt_pcm = np.concatenate(utterance_pcm_parts)
                                    utterance_pcm_parts.clear()
                                    user_speech_frames = 0
                                    silence_after_speech = 0
                                    pcm_in_buf = np.zeros(0, dtype=np.float32)
                                    assert enc_obj is not None
                                    transcript = await asyncio.to_thread(enc_obj.transcribe_pcm_16k, utt_pcm)
                                    if transcript:
                                        await _send_json(
                                            {"type": "user.text", "delta": transcript, "final": True, "text": transcript}
                                        )
                                        pending_cues.append(transcript)
                                    ctx = "\n".join(pending_cues)
                                    _start_reply(
                                        ctx or "Respond naturally to what the speaker just said.",
                                        prefetch=False,
                                        consumed_cues=len(pending_cues),
                                    )
                                    break
                                if pending_handoff is not None and not pending_handoff.done():
                                    pending_handoff.set_result(time.monotonic())
                                pending_handoff = None
                                user_speech_frames = 0
                                silence_after_speech = 0
                                utterance_pcm_parts.clear()
                                pcm_in_buf = np.zeros(0, dtype=np.float32)
                                break
                    continue
                raw_text = msg.get("text")
                if not raw_text:
                    continue
                try:
                    ev = json.loads(raw_text)
                except Exception:
                    await _send_json({"type": "error", "code": "invalid_json", "message": "Invalid JSON"})
                    continue
                etype = str(ev.get("type") or "")
                if pending_handoff is not None and etype in {
                    "session.start", "session.update", "input.text", "turn.trigger", "input_text", "response.create",
                }:
                    # A cue changes the prompt. Never play a stale prefetched turn,
                    # or await a gate that only this receive loop can release.
                    _cancel_prefetch()
                    if etype not in {"session.update", "input.text"} or ev.get("respond"):
                        user_speech_frames = silence_after_speech = 0
                        utterance_pcm_parts.clear()
                        pcm_in_buf = np.zeros(0, dtype=np.float32)
                if etype == "session.start":
                    if "instructions" in ev or "system_prompt" in ev:
                        system_prompt = str(ev.get("instructions") or ev.get("system_prompt") or "")
                    if "speaker_name" in ev:
                        speaker_name = str(ev.get("speaker_name") or "").strip()
                    if "partner_name" in ev:
                        partner_name = str(ev.get("partner_name") or "").strip()
                    if "duplex_managed" in ev:
                        duplex_managed = bool(ev.get("duplex_managed"))
                    if "offline" in ev:
                        offline_mode = bool(ev.get("offline"))
                    dec = ev.get("decode") if isinstance(ev.get("decode"), dict) else {}
                    if "min_user_speech_frames" in dec:
                        min_user_speech_frames = max(1, int(dec["min_user_speech_frames"]))
                    # Approximate the native start head with the beginning of
                    # the configured bias window. Forced reply is a deadline.
                    window = dec.get("bias_window") or [6, 36]
                    reply_gap_frames = max(1, int(window[0]))
                    force_s = float(dec.get("force_reply_after") or 0)
                    if force_s > 0:
                        reply_gap_frames = min(reply_gap_frames, max(1, int(np.ceil(force_s / 0.08))))
                    if "temperature" in ev:
                        sess_cfg = ThinkerSamplingConfig(
                            temperature=float(ev.get("temperature", sess_cfg.temperature)),
                            top_k=int(ev.get("top_k", sess_cfg.top_k)),
                            top_p=float(ev.get("top_p", sess_cfg.top_p)),
                            repetition_penalty=float(ev.get("repetition_penalty", sess_cfg.repetition_penalty)),
                            frequency_penalty=float(ev.get("frequency_penalty", sess_cfg.frequency_penalty)),
                            no_repeat_ngram_size=int(ev.get("no_repeat_ngram_size", sess_cfg.no_repeat_ngram_size)),
                        )
                    raw_vs = str(ev.get("voice_sample") or "").strip()
                    if raw_vs:
                        try:
                            vs_bytes = base64.b64decode(raw_vs)
                            vs_even = len(vs_bytes) - (len(vs_bytes) % 2)
                            if vs_even > 0:
                                vs_pcm = np.frombuffer(vs_bytes[:vs_even], dtype="<i2").astype(np.float32) / 32768.0
                                voice_cond = await asyncio.to_thread(self.talker.prepare_voice, vs_pcm)
                        except Exception:
                            voice_cond = None
                    await _send_json(
                        {
                            "type": "session.ready",
                            "input_sample_rate": TALKER_INPUT_SR,
                            "output_sample_rate": TALKER_OUTPUT_SR,
                            "engine": "h3_serve",
                        }
                    )
                elif etype == "session.update":
                    sess = ev.get("session") if isinstance(ev.get("session"), dict) else ev
                    if "instructions" in sess or "system_prompt" in sess:
                        system_prompt = str(sess.get("instructions") or sess.get("system_prompt") or "")
                    if "speaker_name" in sess:
                        speaker_name = str(sess.get("speaker_name") or "").strip()
                    if "partner_name" in sess:
                        partner_name = str(sess.get("partner_name") or "").strip()
                    if "duplex_managed" in sess:
                        duplex_managed = bool(sess.get("duplex_managed"))
                    if "offline" in sess:
                        offline_mode = bool(sess.get("offline"))
                    if "temperature" in sess:
                        sess_cfg = ThinkerSamplingConfig(
                            temperature=float(sess.get("temperature", sess_cfg.temperature)),
                            top_k=int(sess.get("top_k", sess_cfg.top_k)),
                            top_p=float(sess.get("top_p", sess_cfg.top_p)),
                            repetition_penalty=float(sess.get("repetition_penalty", sess_cfg.repetition_penalty)),
                            frequency_penalty=float(sess.get("frequency_penalty", sess_cfg.frequency_penalty)),
                            no_repeat_ngram_size=int(sess.get("no_repeat_ngram_size", sess_cfg.no_repeat_ngram_size)),
                        )
                    await _send_json({"type": "session.updated"})
                elif etype == "input.text":
                    user_text = str(ev.get("text") or "").strip()
                    if user_text:
                        pending_cues.append(user_text)
                    max_tok = int(ev.get("max_new_tokens", 84))
                    if bool(ev.get("respond", False)):
                        if _is_replying() and reply_task is not None:
                            await reply_task
                        context = "\n".join(pending_cues)
                        _start_reply(context, max_tok=max_tok, prefetch=False, consumed_cues=len(pending_cues))
                    elif bool(ev.get("prefetch", False)) and not _is_replying():
                        context = "\n".join(pending_cues)
                        _start_reply(context, max_tok=max_tok, prefetch=True, consumed_cues=len(pending_cues))
                elif etype == "turn.handoff":
                    if pending_handoff is not None and not pending_handoff.done():
                        pending_handoff.set_result(time.monotonic())
                        pending_handoff = None
                    elif not _is_replying():
                        context = "\n".join(pending_cues)
                        _start_reply(
                            context or "Respond naturally to your co-host.",
                            max_tok=int(ev.get("max_new_tokens", 84)),
                            prefetch=False,
                            consumed_cues=len(pending_cues),
                        )
                elif etype in {"turn.trigger", "input_text", "response.create"}:
                    if _is_replying() and reply_task is not None:
                        await reply_task
                    user_text = str(ev.get("text") or ev.get("prompt") or "")
                    if user_text:
                        pending_cues.append(user_text)
                    context = "\n".join(pending_cues) if pending_cues else user_text
                    _start_reply(
                        context,
                        max_tok=int(ev.get("max_new_tokens", 64)),
                        prefetch=False,
                        consumed_cues=len(pending_cues),
                    )
                elif etype == "session.end":
                    break
                elif etype == "ping":
                    await _send_json({"type": "pong"})
        except Exception:
            pass
        finally:
            reply_cancel.set()
            if reply_task is not None and not reply_task.done():
                reply_task.cancel()
                try:
                    await reply_task
                except BaseException:
                    pass
            release_slot = getattr(self, "_release_session_slot", None)
            if callable(release_slot):
                release_slot(ws_slot)


__all__ = [
    "AmphionLiveConfig",
    "AmphionLiveRunner",
    "DEFAULT_AMPHION_LIVE_MODEL_ID",
    "ThinkerSamplingConfig",
]
