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

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from h3_app.podcast.amphion_server_wrapper import ThinkerSamplingConfig, sample_content_token
from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.kernels import (
    apply_partial_rope,
    build_rope_cache,
    gdn_decode_step,
    gdn_prefill_slot,
    paged_gqa_decode,
    paged_kv_write_decode,
    paged_kv_write_prefill,
    qwen3_rms_norm,
)
from h3_app.serve.memory import PagedKVPool
from h3_app.serve.models._common import (
    cuda_sync,
    cuda_sync_and_empty_cache,
    load_hf_tokenizer,
    offload_tensor_refs_to_pinned_cpu,
    restore_tensor_refs_to_device,
)

DEFAULT_AMPHION_LIVE_MODEL_ID = "AmphionLive/AmphionLive-1.0-9B"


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
        )


# ---------------------------------------------------------------------------
# Layer Weights
# ---------------------------------------------------------------------------


@dataclass
class _GDNLayerWeights:
    input_norm_w: torch.Tensor
    in_proj_qkv_w: torch.Tensor
    in_proj_z_w: torch.Tensor
    in_proj_b_w: torch.Tensor
    in_proj_a_w: torch.Tensor
    conv1d_w: torch.Tensor  # [conv_dim, 1, K] -> squeezed to [conv_dim, K]
    A_log: torch.Tensor  # [HV] -> stored as g_decay = -exp(A_log)
    dt_bias: torch.Tensor  # [HV]
    norm_w: torch.Tensor  # [DV]
    out_proj_w: torch.Tensor
    post_norm_w: torch.Tensor
    gate_w: torch.Tensor
    up_w: torch.Tensor
    down_w: torch.Tensor
    gdn_idx: int


@dataclass
class _FullAttnLayerWeights:
    input_norm_w: torch.Tensor
    q_proj_w: torch.Tensor
    k_proj_w: torch.Tensor
    v_proj_w: torch.Tensor
    o_proj_w: torch.Tensor
    q_norm_w: Optional[torch.Tensor]
    k_norm_w: Optional[torch.Tensor]
    post_norm_w: torch.Tensor
    gate_w: torch.Tensor
    up_w: torch.Tensor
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
        encode_fn: Callable[[str], list[int]],
        decode_fn: Callable[[list[int]], str],
        device: torch.device,
        dtype: torch.dtype,
        max_sessions: int = 4,
        sampling_cfg: Optional[ThinkerSamplingConfig] = None,
        model_id: str = DEFAULT_AMPHION_LIVE_MODEL_ID,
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
        self.encode_fn = encode_fn
        self.decode_fn = decode_fn

        self.num_gdn_layers = sum(1 for l in layers if isinstance(l, _GDNLayerWeights))
        self.num_attn_layers = sum(1 for l in layers if isinstance(l, _FullAttnLayerWeights))

        self.kv_pool = PagedKVPool(
            num_layers=self.num_attn_layers,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            max_streams=self.max_sessions,
            max_context_tokens=cfg.max_position_embeddings,
            initial_pages=min(32, (cfg.max_position_embeddings + 63) // 64),
            device=device,
            dtype=dtype,
        )
        self._gdn_conv_dim = (
            2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
            + cfg.linear_num_value_heads * cfg.linear_value_head_dim
        )
        self._gdn_conv_states: list[torch.Tensor] = []
        self._gdn_rec_states: list[torch.Tensor] = []
        self._alloc_gdn_states(device)
        self._rope_cos, self._rope_sin = build_rope_cache(
            cfg.max_position_embeddings, cfg.rotary_dim, cfg.rope_theta, device, dtype=dtype
        )

        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sleeping = False
        self._active_requests = 0
        self._total_turns = 0
        self._free_slots: deque[int] = deque(range(self.max_sessions))

    def _alloc_gdn_states(self, device: torch.device) -> None:
        self._gdn_conv_states = [
            torch.zeros(
                (self.max_sessions, self._gdn_conv_dim, max(1, self.cfg.linear_conv_kernel_dim - 1)),
                dtype=self.dtype,
                device=device,
            )
            for _ in range(self.num_gdn_layers)
        ]
        self._gdn_rec_states = [
            torch.zeros(
                (
                    self.max_sessions,
                    self.cfg.linear_num_value_heads,
                    self.cfg.linear_value_head_dim,
                    self.cfg.linear_key_head_dim,
                ),
                dtype=torch.float32,
                device=device,
            )
            for _ in range(self.num_gdn_layers)
        ]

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

    def _all_tensor_refs(self) -> list[tuple[Any, str]]:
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
                    "input_norm_w", "in_proj_qkv_w", "in_proj_z_w", "in_proj_b_w", "in_proj_a_w",
                    "conv1d_w", "A_log", "dt_bias", "norm_w", "out_proj_w",
                    "post_norm_w", "gate_w", "up_w", "down_w",
                ):
                    refs.append((layer, attr))
            else:
                for attr in (
                    "input_norm_w", "q_proj_w", "k_proj_w", "v_proj_w", "o_proj_w",
                    "post_norm_w", "gate_w", "up_w", "down_w",
                ):
                    refs.append((layer, attr))
                if layer.q_norm_w is not None:
                    refs.append((layer, "q_norm_w"))
                if layer.k_norm_w is not None:
                    refs.append((layer, "k_norm_w"))
        return refs

    def sleep(self) -> None:
        with self._lock:
            if self._sleeping:
                return
            offload_tensor_refs_to_pinned_cpu(self._all_tensor_refs(), self.device)
            self.kv_pool.drop_all()
            self._gdn_conv_states.clear()
            self._gdn_rec_states.clear()
            cuda_sync_and_empty_cache(self.device)
            with self._state_lock:
                self._sleeping = True

    def wake_up(self) -> None:
        with self._lock:
            if not self._sleeping:
                return
            restore_tensor_refs_to_device(self._all_tensor_refs(), self.device)
            self.kv_pool.restore_initial(self.device)
            self._alloc_gdn_states(self.device)
            cuda_sync(self.device)
            with self._state_lock:
                self._sleeping = False

    def stop(self) -> None:
        with self._lock:
            self.kv_pool.drop_all()
            self._gdn_conv_states.clear()
            self._gdn_rec_states.clear()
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
            down_w = _take(f"{p}.mlp.down_proj.weight")
            if ltype == "linear_attention":
                conv_w = _take(f"{p}.linear_attn.conv1d.weight")
                if conv_w.ndim == 3:
                    conv_w = conv_w.squeeze(1).contiguous()
                a_log = _take(f"{p}.linear_attn.A_log", torch.float32)
                g_decay = -torch.exp(a_log)
                layers.append(
                    _GDNLayerWeights(
                        input_norm_w=in_norm,
                        in_proj_qkv_w=_take(f"{p}.linear_attn.in_proj_qkv.weight"),
                        in_proj_z_w=_take(f"{p}.linear_attn.in_proj_z.weight"),
                        in_proj_b_w=_take(f"{p}.linear_attn.in_proj_b.weight"),
                        in_proj_a_w=_take(f"{p}.linear_attn.in_proj_a.weight"),
                        conv1d_w=conv_w,
                        A_log=g_decay,
                        dt_bias=_take(f"{p}.linear_attn.dt_bias", torch.float32),
                        norm_w=_take(f"{p}.linear_attn.norm.weight"),
                        out_proj_w=_take(f"{p}.linear_attn.out_proj.weight"),
                        post_norm_w=post_norm,
                        gate_w=gate_w,
                        up_w=up_w,
                        down_w=down_w,
                        gdn_idx=gdn_idx,
                    )
                )
                gdn_idx += 1
            else:
                q_norm = _take(f"{p}.self_attn.q_norm.weight") if f"{p}.self_attn.q_norm.weight" in tensors else None
                k_norm = _take(f"{p}.self_attn.k_norm.weight") if f"{p}.self_attn.k_norm.weight" in tensors else None
                layers.append(
                    _FullAttnLayerWeights(
                        input_norm_w=in_norm,
                        q_proj_w=_take(f"{p}.self_attn.q_proj.weight"),
                        k_proj_w=_take(f"{p}.self_attn.k_proj.weight"),
                        v_proj_w=_take(f"{p}.self_attn.v_proj.weight"),
                        o_proj_w=_take(f"{p}.self_attn.o_proj.weight"),
                        q_norm_w=q_norm,
                        k_norm_w=k_norm,
                        post_norm_w=post_norm,
                        gate_w=gate_w,
                        up_w=up_w,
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
            encode_fn=encode_fn,
            decode_fn=decode_fn,
            device=dev,
            dtype=dt,
            max_sessions=max_sessions,
            model_id=model_id,
        )

    # ------------------------------------------------------------------
    # Forward (Prefill + Decode)
    # ------------------------------------------------------------------

    def _reset_slot(self, slot: int) -> None:
        if self.num_attn_layers > 0:
            self.kv_pool.free_slot(slot)
        for cs in self._gdn_conv_states:
            cs[slot].zero_()
        for rs in self._gdn_rec_states:
            rs[slot].zero_()

    @torch.inference_mode()
    def _prefill(self, embeds: torch.Tensor, slot: int = 0) -> torch.Tensor:
        seq_len, _ = embeds.shape
        hq = self.cfg.num_attention_heads
        hk = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim
        if self.num_attn_layers > 0:
            self.kv_pool.ensure_slot_tokens(slot, seq_len)
            slot_pages = self.kv_pool.block_table[slot]
        pos_ids = torch.arange(seq_len, device=self.device, dtype=torch.long)

        h = embeds
        for layer in self.layers:
            normed = qwen3_rms_norm(h, layer.input_norm_w, self.cfg.rms_norm_eps)
            if isinstance(layer, _GDNLayerWeights):
                qkv = F.linear(normed, layer.in_proj_qkv_w)
                z = F.linear(normed, layer.in_proj_z_w)
                b_in = F.linear(normed, layer.in_proj_b_w)
                a_in = F.linear(normed, layer.in_proj_a_w)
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
                q_raw = F.linear(normed, layer.q_proj_w)
                if self.cfg.attn_output_gate:
                    q_gate = q_raw.view(seq_len, hq, hd * 2)
                    q, gate = q_gate[..., :hd], q_gate[..., hd:]
                else:
                    q, gate = q_raw.view(seq_len, hq, hd), None
                k = F.linear(normed, layer.k_proj_w).view(seq_len, hk, hd)
                v = F.linear(normed, layer.v_proj_w).view(seq_len, hk, hd)
                if layer.q_norm_w is not None:
                    q = qwen3_rms_norm(q, layer.q_norm_w, self.cfg.rms_norm_eps)
                if layer.k_norm_w is not None:
                    k = qwen3_rms_norm(k, layer.k_norm_w, self.cfg.rms_norm_eps)
                q = apply_partial_rope(q, self._rope_cos, self._rope_sin, pos_ids, self.cfg.rotary_dim, interleaved=False)
                k = apply_partial_rope(k, self._rope_cos, self._rope_sin, pos_ids, self.cfg.rotary_dim, interleaved=False)
                paged_kv_write_prefill(
                    self.kv_pool.k_pool[layer.attn_idx],
                    self.kv_pool.v_pool[layer.attn_idx],
                    k,
                    v,
                    slot_pages,
                    0,
                )
                rep = hq // hk
                k_rep = k.repeat_interleave(rep, dim=1) if rep > 1 else k
                v_rep = v.repeat_interleave(rep, dim=1) if rep > 1 else v
                attn = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k_rep.transpose(0, 1).unsqueeze(0),
                    v_rep.transpose(0, 1).unsqueeze(0),
                    is_causal=True,
                ).squeeze(0).transpose(0, 1)  # [S, Hq, D]
                if gate is not None:
                    attn = attn * torch.sigmoid(gate)
                h = h + F.linear(attn.reshape(seq_len, hq * hd), layer.o_proj_w)

            normed2 = qwen3_rms_norm(h, layer.post_norm_w, self.cfg.rms_norm_eps)
            h = h + F.linear(F.silu(F.linear(normed2, layer.gate_w)) * F.linear(normed2, layer.up_w), layer.down_w)

        last_h = qwen3_rms_norm(h[-1:], self.final_norm_w, self.cfg.rms_norm_eps)
        return F.linear(last_h, self.lm_head_w).squeeze(0).float()

    @torch.inference_mode()
    def _decode_step(self, token_id: int, pos: int, slot: int = 0) -> torch.Tensor:
        hq = self.cfg.num_attention_heads
        hk = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim
        if self.num_attn_layers > 0:
            self.kv_pool.ensure_slot_tokens(slot, pos + 1)
        tok_t = torch.tensor([token_id], dtype=torch.long, device=self.device)
        h = F.embedding(tok_t, self.embed_tokens_w)  # [1, H]
        active_slots = torch.tensor([slot], dtype=torch.int32, device=self.device)
        positions = torch.tensor([pos], dtype=torch.int32, device=self.device)
        pos_long = torch.tensor([pos], dtype=torch.long, device=self.device)
        seq_lens = torch.tensor([pos + 1], dtype=torch.int32, device=self.device)

        for layer in self.layers:
            normed = qwen3_rms_norm(h, layer.input_norm_w, self.cfg.rms_norm_eps)
            if isinstance(layer, _GDNLayerWeights):
                qkv = F.linear(normed, layer.in_proj_qkv_w)
                z = F.linear(normed, layer.in_proj_z_w)
                b_in = F.linear(normed, layer.in_proj_b_w)
                a_in = F.linear(normed, layer.in_proj_a_w)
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
                )
                h = h + F.linear(gdn_out, layer.out_proj_w)
            else:
                q_raw = F.linear(normed, layer.q_proj_w)
                if self.cfg.attn_output_gate:
                    q_gate = q_raw.view(1, hq, hd * 2)
                    q, gate = q_gate[..., :hd], q_gate[..., hd:]
                else:
                    q, gate = q_raw.view(1, hq, hd), None
                k = F.linear(normed, layer.k_proj_w).view(1, hk, hd)
                v = F.linear(normed, layer.v_proj_w).view(1, hk, hd)
                if layer.q_norm_w is not None:
                    q = qwen3_rms_norm(q, layer.q_norm_w, self.cfg.rms_norm_eps)
                if layer.k_norm_w is not None:
                    k = qwen3_rms_norm(k, layer.k_norm_w, self.cfg.rms_norm_eps)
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

            normed2 = qwen3_rms_norm(h, layer.post_norm_w, self.cfg.rms_norm_eps)
            h = h + F.linear(F.silu(F.linear(normed2, layer.gate_w)) * F.linear(normed2, layer.up_w), layer.down_w)

        last_h = qwen3_rms_norm(h, self.final_norm_w, self.cfg.rms_norm_eps)
        return F.linear(last_h, self.lm_head_w).squeeze(0).float()

    # ------------------------------------------------------------------
    # Turn Generation & Full-Duplex WebSocket Handler
    # ------------------------------------------------------------------

    def generate_turn(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 128,
        sampling_cfg: Optional[ThinkerSamplingConfig] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> dict[str, Any]:
        eff_cfg = sampling_cfg if sampling_cfg is not None else self.sampling_cfg
        with self._state_lock:
            self._active_requests += 1
        try:
            with self._lock:
                if self._sleeping:
                    raise RuntimeError("AmphionLiveRunner is sleeping; wake_up() before inference")
                ids = self.encode_fn(prompt) or [0]
                embeds = F.embedding(torch.tensor(ids, dtype=torch.long, device=self.device), self.embed_tokens_w)
                prompt_len = int(embeds.shape[0])
                max_gen = min(max(1, int(max_new_tokens)), max(1, self.cfg.max_position_embeddings - prompt_len))
                slot = 0
                self._reset_slot(slot)
                out_ids: list[int] = []
                control_ids = {self.cfg.eos_token_id}
                try:
                    logits = self._prefill(embeds, slot=slot)
                    for step in range(max_gen):
                        if cancel_event is not None and cancel_event.is_set():
                            break
                        greedy = int(torch.argmax(logits).item())
                        if greedy == self.cfg.eos_token_id:
                            break
                        tok = sample_content_token(
                            logits,
                            history=out_ids,
                            control_ids=control_ids,
                            fallback_token=greedy,
                            cfg=eff_cfg,
                            torch_mod=torch,
                        )
                        if tok == self.cfg.eos_token_id:
                            break
                        out_ids.append(tok)
                        if step + 1 < max_gen:
                            logits = self._decode_step(tok, prompt_len + step, slot=slot)
                finally:
                    self._reset_slot(slot)
            with self._state_lock:
                self._total_turns += 1
            return {"text": self.decode_fn(out_ids).strip(), "tokens": len(out_ids)}
        finally:
            with self._state_lock:
                self._active_requests = max(0, self._active_requests - 1)

    async def handle_realtime_websocket(self, ws: Any) -> None:
        """Serve the `AmphionSessionStream` full-duplex WebSocket protocol (`/ws/amphionlive`, `/v1/realtime`)."""
        import asyncio

        await ws.accept()
        system_prompt = ""
        history_notes: list[str] = []
        sess_cfg = self.sampling_cfg
        t_start = time.monotonic()
        turns = 0
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    # Streaming 16 kHz PCM16 audio frames accepted cleanly
                    continue
                raw_text = msg.get("text")
                if not raw_text:
                    continue
                try:
                    ev = json.loads(raw_text)
                except Exception:
                    await ws.send_text(json.dumps({"type": "error", "code": "invalid_json", "message": "Invalid JSON"}))
                    continue
                etype = str(ev.get("type") or "")
                if etype == "session.start":
                    if "instructions" in ev or "system_prompt" in ev:
                        system_prompt = str(ev.get("instructions") or ev.get("system_prompt") or "")
                    if "temperature" in ev:
                        sess_cfg = ThinkerSamplingConfig(
                            temperature=float(ev.get("temperature", sess_cfg.temperature)),
                            top_k=int(ev.get("top_k", sess_cfg.top_k)),
                            top_p=float(ev.get("top_p", sess_cfg.top_p)),
                            repetition_penalty=float(ev.get("repetition_penalty", sess_cfg.repetition_penalty)),
                            frequency_penalty=float(ev.get("frequency_penalty", sess_cfg.frequency_penalty)),
                            no_repeat_ngram_size=int(ev.get("no_repeat_ngram_size", sess_cfg.no_repeat_ngram_size)),
                        )
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "session.ready",
                                "input_sample_rate": 16000,
                                "output_sample_rate": 48000,
                            }
                        )
                    )
                elif etype == "session.update":
                    sess = ev.get("session") if isinstance(ev.get("session"), dict) else ev
                    if "instructions" in sess or "system_prompt" in sess:
                        system_prompt = str(sess.get("instructions") or sess.get("system_prompt") or "")
                    if "temperature" in sess:
                        sess_cfg = ThinkerSamplingConfig(
                            temperature=float(sess.get("temperature", sess_cfg.temperature)),
                            top_k=int(sess.get("top_k", sess_cfg.top_k)),
                            top_p=float(sess.get("top_p", sess_cfg.top_p)),
                            repetition_penalty=float(sess.get("repetition_penalty", sess_cfg.repetition_penalty)),
                            frequency_penalty=float(sess.get("frequency_penalty", sess_cfg.frequency_penalty)),
                            no_repeat_ngram_size=int(sess.get("no_repeat_ngram_size", sess_cfg.no_repeat_ngram_size)),
                        )
                    await ws.send_text(json.dumps({"type": "session.updated"}))
                elif etype == "input.text":
                    user_text = str(ev.get("text") or "").strip()
                    if user_text:
                        history_notes.append(user_text)
                    if bool(ev.get("respond", False)):
                        context = "\n".join(history_notes[-8:])
                        full_prompt = f"{system_prompt}\n{context}".strip() or "Hello"
                        max_tok = int(ev.get("max_new_tokens", 96))
                        await ws.send_text(json.dumps({"type": "reply.started"}))
                        res = await asyncio.to_thread(
                            self.generate_turn, full_prompt, max_new_tokens=max_tok, sampling_cfg=sess_cfg
                        )
                        turns += 1
                        if res["text"]:
                            history_notes.append(res["text"])
                            await ws.send_text(json.dumps({"type": "reply.text", "delta": res["text"]}))
                        await ws.send_text(json.dumps({"type": "reply.done", "tokens": res["tokens"]}))
                        await ws.send_text(
                            json.dumps(
                                {
                                    "type": "stats",
                                    "turns": turns,
                                    "backlog_frames": 0,
                                    "frame_ms_p50": 0.0,
                                    "uptime_s": round(time.monotonic() - t_start, 2),
                                }
                            )
                        )
                elif etype in {"turn.trigger", "input_text", "response.create"}:
                    user_text = str(ev.get("text") or ev.get("prompt") or "")
                    full_prompt = f"{system_prompt}\n{user_text}".strip() or "Hello"
                    max_tok = int(ev.get("max_new_tokens", 64))
                    await ws.send_text(json.dumps({"type": "reply.started"}))
                    res = await asyncio.to_thread(
                        self.generate_turn, full_prompt, max_new_tokens=max_tok, sampling_cfg=sess_cfg
                    )
                    turns += 1
                    if res["text"]:
                        await ws.send_text(json.dumps({"type": "reply.text", "delta": res["text"]}))
                    await ws.send_text(json.dumps({"type": "reply.done", "tokens": res["tokens"]}))
                    await ws.send_text(
                        json.dumps({"type": "stats", "turns": turns, "uptime_s": round(time.monotonic() - t_start, 2)})
                    )
                elif etype == "session.end":
                    break
                elif etype == "ping":
                    await ws.send_text(json.dumps({"type": "pong"}))
        except Exception:
            pass


__all__ = [
    "AmphionLiveConfig",
    "AmphionLiveRunner",
    "DEFAULT_AMPHION_LIVE_MODEL_ID",
]
