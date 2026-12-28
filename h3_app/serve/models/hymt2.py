"""Zero-`transformers` Hy-MT2-1.8B (`HunYuanDenseV1ForCausalLM`) runner (`h3_app.serve.models.hymt2`).

Implements `tencent/Hy-MT2-1.8B` natively on PyTorch + Triton + Rust `tokenizers`:
- 32-layer dense Transformer (`hidden = 2048`, `16` Q / `4` KV × `128`, `intermediate = 6144`, SwiGLU).
- Exact HunYuanDenseV1 NTK-alpha RoPE (`base = rope_theta * alpha ** (head_dim / (head_dim - 2))`)
  and **post-RoPE** QK-RMSNorm (`query_layernorm` / `key_layernorm`, `eps = 1e-5`).
- Continuous-batching `PagedKVPool` (`PAGE_SIZE = 64`, `max_streams = 16`) with bucketed CUDA graphs
  (`{1, 2, 4, 8, 16}`) for high-throughput parallel subtitle/dialogue translation.
- `<0.25s` pinned-RAM `sleep()` & `wake_up()`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable
import uuid

import torch
import torch.nn.functional as F

from h3_app.dubbing.tools_worker import (
    clean_translation,
    context_window,
    invalid_translation,
    translation_prompt,
    window_translation,
)
from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.kernels import (
    HAS_TRITON,
    apply_audio_codebook_rep_penalty,
    apply_neox_rope,
    build_rope_cache,
    fused_silu_mul,
    paged_gqa_decode,
    paged_kv_write_decode,
    paged_kv_write_prefill,
    qwen3_rms_norm,
    sample_top_k_top_p_gpu,
)
from h3_app.serve.memory import (
    EngineOverloadedError,
    PagedKVPool,
    offload_tensor_refs_to_cpu,
    restore_tensor_refs_to_device,
)

DEFAULT_HYMT2_MODEL_ID = "tencent/Hy-MT2-1.8B"
DEFAULT_MAX_STREAMS = 16
DEFAULT_MAX_CONTEXT_TOKENS = 4096
DEFAULT_INITIAL_KV_PAGES = 256
DECODE_BUCKETS = (1, 2, 4, 8, 16)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HyMT2Config:
    vocab_size: int = 120818
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 32
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_alpha: float = 1000.0
    max_position_embeddings: int = 262144
    tie_word_embeddings: bool = True
    use_qk_norm: bool = True

    bos_token_id: int = 120000
    eos_token_ids: tuple[int, ...] = (120020, 120001)
    pad_token_id: int = 120002
    user_token_id: int = 120006
    assistant_token_id: int = 120007
    system_sep_token_id: int = 120021  # `<｜hy_place▁holder▁no▁3｜>`

    default_temperature: float = 0.7
    default_top_k: int = 20
    default_top_p: float = 0.8
    default_repetition_penalty: float = 1.05

    @property
    def effective_rope_theta(self) -> float:
        if self.rope_alpha and self.rope_alpha > 0.0 and self.head_dim > 2:
            return float(self.rope_theta) * (float(self.rope_alpha) ** (float(self.head_dim) / float(self.head_dim - 2)))
        return float(self.rope_theta)

    @classmethod
    def from_dir(cls, model_dir: Path) -> "HyMT2Config":
        folder = Path(model_dir)
        raw = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        gen_path = folder / "generation_config.json"
        gen = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.is_file() else {}
        return cls.from_dicts(raw, generation_cfg=gen)

    @classmethod
    def from_dicts(
        cls,
        raw: dict[str, Any],
        *,
        generation_cfg: dict[str, Any] | None = None,
    ) -> "HyMT2Config":
        gen = generation_cfg or {}
        hidden = int(raw.get("hidden_size", 2048))
        n_heads = int(raw.get("num_attention_heads", 16))
        head_dim = int(raw.get("head_dim") or raw.get("attention_head_dim") or (hidden // n_heads))
        rs = raw.get("rope_scaling") or {}
        r_type = str(rs.get("type") or rs.get("rope_type") or "").lower()
        alpha = float(rs.get("alpha") or 0.0) if r_type in {"dynamic", "ntk_alpha"} else 0.0

        eos_list: list[int] = []
        for cand in (gen.get("eos_token_id"), raw.get("eos_token_id"), 120020, 120001):
            if isinstance(cand, (list, tuple)):
                for x in cand:
                    if x is not None and int(x) not in eos_list:
                        eos_list.append(int(x))
            elif cand is not None and int(cand) not in eos_list:
                eos_list.append(int(cand))

        return cls(
            vocab_size=int(raw.get("vocab_size", 120818)),
            hidden_size=hidden,
            intermediate_size=int(raw.get("intermediate_size", 6144)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 32)),
            num_attention_heads=n_heads,
            num_key_value_heads=int(raw.get("num_key_value_heads", 4)),
            head_dim=head_dim,
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-5)),
            rope_theta=float(raw.get("rope_theta", 10000.0)),
            rope_alpha=alpha,
            max_position_embeddings=int(raw.get("max_position_embeddings", 262144)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", True)),
            use_qk_norm=bool(raw.get("use_qk_norm", True)),
            bos_token_id=int(raw.get("bos_token_id", 120000)),
            eos_token_ids=tuple(eos_list),
            pad_token_id=int(raw.get("pad_token_id", 120002)),
            default_temperature=float(gen.get("temperature", 0.7)),
            default_top_k=int(gen.get("top_k", 20)),
            default_top_p=float(gen.get("top_p", 0.8)),
            default_repetition_penalty=float(gen.get("repetition_penalty", 1.05)),
        )


# ---------------------------------------------------------------------------
# Weight Container & Continuous-Batching Request State
# ---------------------------------------------------------------------------


@dataclass
class _HyMT2LayerWeights:
    input_ln_w: torch.Tensor
    qkv_w: torch.Tensor
    q_norm_w: torch.Tensor | None
    k_norm_w: torch.Tensor | None
    o_w: torch.Tensor
    post_ln_w: torch.Tensor
    gate_up_w: torch.Tensor
    down_w: torch.Tensor


@dataclass
class _GenRequest:
    prompt_ids: list[int]
    max_new_tokens: int
    temperature: float
    top_k: int
    top_p: float
    repetition_penalty: float
    cancel_event: threading.Event | None = None
    done: threading.Event = field(default_factory=threading.Event)
    output_ids: list[int] = field(default_factory=list)
    error: BaseException | None = None


@dataclass
class _ActiveStream:
    slot: int
    req: _GenRequest
    seq_len: int
    last_token: int
    generated: list[int]
    seen_tokens: list[int]


# ---------------------------------------------------------------------------
# Native Runner (`ManagedModelRunner`)
# ---------------------------------------------------------------------------


class HyMT2ModelRunner:
    """Native PyTorch + Triton continuous-batching runner for `tencent/Hy-MT2-1.8B` inside `h3-serve`."""

    model_id: str = DEFAULT_HYMT2_MODEL_ID

    def __init__(
        self,
        cfg: HyMT2Config,
        *,
        device: torch.device,
        dtype: torch.dtype,
        encode_fn: Callable[[str], list[int]],
        decode_fn: Callable[[list[int]], str],
        embed_tokens_w: torch.Tensor,
        layers: list[_HyMT2LayerWeights],
        final_norm_w: torch.Tensor,
        lm_head_w: torch.Tensor,
        max_streams: int = DEFAULT_MAX_STREAMS,
        max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
        initial_kv_pages: int = DEFAULT_INITIAL_KV_PAGES,
        capture_graphs: bool = True,
        start_worker: bool = True,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.encode_fn = encode_fn
        self.decode_fn = decode_fn
        self.max_streams = max(1, int(max_streams))
        self.max_context_tokens = max(512, int(max_context_tokens))
        self.capture_graphs = bool(capture_graphs and device.type == "cuda" and HAS_TRITON)

        self.embed_tokens_w = embed_tokens_w
        self.layers = layers
        self.final_norm_w = final_norm_w
        self.lm_head_w = lm_head_w

        self.kv_pool = PagedKVPool(
            num_layers=cfg.num_hidden_layers,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            max_streams=self.max_streams,
            max_context_tokens=self.max_context_tokens,
            initial_pages=initial_kv_pages,
            device=device,
            dtype=dtype,
        )

        self._rope_cos: torch.Tensor | None = None
        self._rope_sin: torch.Tensor | None = None
        self._init_rope(device)

        self._graph_cache: dict[int, tuple[Any, dict[str, torch.Tensor]]] = {}
        self._graph_kv_gen = -1

        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sleeping = False
        self._active_requests = 0
        self._total_generations = 0
        self._req_queue: queue.Queue[_GenRequest | None] = queue.Queue()
        self._stop_worker = threading.Event()
        self._worker_thread: threading.Thread | None = None

        if self.capture_graphs:
            self._capture_decode_buckets()
        if start_worker:
            self.start()

    def _init_rope(self, device: torch.device) -> None:
        cos, sin = build_rope_cache(
            self.max_context_tokens,
            self.cfg.head_dim,
            self.cfg.effective_rope_theta,
            device,
            dtype=self.dtype,
        )
        self._rope_cos = cos
        self._rope_sin = sin

    def start(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_worker.clear()
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="h3-serve-hymt2",
            daemon=True,
        )
        self._worker_thread.start()

    # ------------------------------------------------------------------
    # ManagedModelRunner Protocol
    # ------------------------------------------------------------------

    @property
    def is_sleeping(self) -> bool:
        with self._state_lock:
            return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return self._active_requests

    def footprint_mib(self) -> float:
        # ~1.8B bf16 weights (~3.6 GiB) + ~0.5 GiB paged KV + ~0.4 GiB workspace
        return 4.5 * 1024.0

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "active_requests": int(self._active_requests),
                "queued_requests": int(self._req_queue.qsize()),
                "total_generations": int(self._total_generations),
                "kv_pages_allocated": int(self.kv_pool.num_pages),
                "max_streams": int(self.max_streams),
            }

    def _weight_tensor_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            (self, "embed_tokens_w"),
            (self, "final_norm_w"),
            (self, "lm_head_w"),
        ]
        for layer in self.layers:
            for attr in ("input_ln_w", "qkv_w", "q_norm_w", "k_norm_w", "o_w", "post_ln_w", "gate_up_w", "down_w"):
                if getattr(layer, attr, None) is not None:
                    refs.append((layer, attr))
        return refs

    def sleep(self) -> None:
        with self._lock:
            with self._state_lock:
                if self._sleeping:
                    return
                if self._active_requests > 0:
                    raise RuntimeError("Cannot sleep HyMT2ModelRunner while requests are active")
            self._graph_cache.clear()
            self._graph_kv_gen = -1
            self.kv_pool.drop_all()
            self._rope_cos = None
            self._rope_sin = None
            offload_tensor_refs_to_cpu(self._weight_tensor_refs(), self.device, pin=True)
            with self._state_lock:
                self._sleeping = True
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def wake_up(self) -> None:
        with self._lock:
            with self._state_lock:
                if not self._sleeping:
                    return
            restore_tensor_refs_to_device(self._weight_tensor_refs(), self.device)
            self._init_rope(self.device)
            self.kv_pool.restore_initial(self.device)
            if self.capture_graphs:
                self._capture_decode_buckets()
            with self._state_lock:
                self._sleeping = False

    def stop(self) -> None:
        self._stop_worker.set()
        self._req_queue.put(None)
        if self._worker_thread is not None and self._worker_thread.is_alive():
            if threading.current_thread() is not self._worker_thread:
                self._worker_thread.join(timeout=5.0)
        with self._lock:
            self._graph_cache.clear()
            self.kv_pool.drop_all()
            for obj, attr in self._weight_tensor_refs():
                if hasattr(obj, attr):
                    setattr(obj, attr, None)
            self.layers.clear()
            self._rope_cos = None
            self._rope_sin = None
            with self._state_lock:
                self._sleeping = True
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Loader
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        model_id: str = DEFAULT_HYMT2_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        max_streams: int = DEFAULT_MAX_STREAMS,
        max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
        initial_kv_pages: int = DEFAULT_INITIAL_KV_PAGES,
        capture_graphs: bool = True,
        start_worker: bool = True,
        encode_fn: Callable[[str], list[int]] | None = None,
        decode_fn: Callable[[list[int]], str] | None = None,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "HyMT2ModelRunner":
        folder = Path(model_dir).resolve()
        dev = torch.device(device)
        if dtype is None:
            if dev.type == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32

        cfg = HyMT2Config.from_dir(folder)
        if encode_fn is None or decode_fn is None:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
            encode_fn = lambda s: list(tok.encode(s, add_special_tokens=False).ids)
            decode_fn = lambda ids: tok.decode(ids, skip_special_tokens=True)

        stamp("DMA-streaming Hy-MT2-1.8B weights")
        with PinnedBulkLoader(dev) as bulk:
            raw_t = bulk.load_all_from_dir(
                folder,
                dtype_for=lambda _name, src_dt: dtype if src_dt.is_floating_point else src_dt,
            )

        layers: list[_HyMT2LayerWeights] = []
        for i in range(cfg.num_hidden_layers):
            p = f"model.layers.{i}"
            qw = raw_t.pop(f"{p}.self_attn.q_proj.weight")
            kw = raw_t.pop(f"{p}.self_attn.k_proj.weight")
            vw = raw_t.pop(f"{p}.self_attn.v_proj.weight")
            gw = raw_t.pop(f"{p}.mlp.gate_proj.weight")
            uw = raw_t.pop(f"{p}.mlp.up_proj.weight")
            layers.append(
                _HyMT2LayerWeights(
                    input_ln_w=raw_t.pop(f"{p}.input_layernorm.weight"),
                    qkv_w=torch.cat((qw, kw, vw), dim=0).contiguous(),
                    q_norm_w=raw_t.pop(f"{p}.self_attn.query_layernorm.weight", None),
                    k_norm_w=raw_t.pop(f"{p}.self_attn.key_layernorm.weight", None),
                    o_w=raw_t.pop(f"{p}.self_attn.o_proj.weight"),
                    post_ln_w=raw_t.pop(f"{p}.post_attention_layernorm.weight"),
                    gate_up_w=torch.cat((gw, uw), dim=0).contiguous(),
                    down_w=raw_t.pop(f"{p}.mlp.down_proj.weight"),
                )
            )
            del qw, kw, vw, gw, uw

        embed_w = raw_t.pop("model.embed_tokens.weight")
        lm_head_w = raw_t.pop("lm_head.weight", None)
        if lm_head_w is None:
            lm_head_w = embed_w
        final_norm_w = raw_t.pop("model.norm.weight")
        raw_t.clear()

        runner = cls(
            cfg,
            device=dev,
            dtype=dtype,
            encode_fn=encode_fn,
            decode_fn=decode_fn,
            embed_tokens_w=embed_w,
            layers=layers,
            final_norm_w=final_norm_w,
            lm_head_w=lm_head_w,
            max_streams=max_streams,
            max_context_tokens=max_context_tokens,
            initial_kv_pages=initial_kv_pages,
            capture_graphs=capture_graphs,
            start_worker=start_worker,
        )
        runner.model_id = model_id
        return runner

    # ------------------------------------------------------------------
    # Prefill & Paged Decode Forward (NTK-alpha RoPE + Post-RoPE QK-Norm)
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def _prefill_slot(self, slot: int, token_ids: list[int]) -> torch.Tensor:
        """Prefill one sequence `[L]` into `slot` of `kv_pool` and return last-token logits `[1, V]`."""
        assert self._rope_cos is not None and self._rope_sin is not None
        assert self.kv_pool.k_pool is not None and self.kv_pool.v_pool is not None
        cfg = self.cfg
        seq_len = len(token_ids)
        if not self.kv_pool.ensure_slot_tokens(slot, seq_len):
            raise EngineOverloadedError("Hy-MT2 KV pool exhausted")

        id_t = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        hidden = F.embedding(id_t, self.embed_tokens_w)  # `[L, H]`
        positions = torch.arange(seq_len, dtype=torch.long, device=self.device)
        slot_pages = self.kv_pool.block_table[slot]

        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        n_rep = cfg.num_attention_heads // cfg.num_key_value_heads

        for layer_idx, layer in enumerate(self.layers):
            residual = hidden
            x = qwen3_rms_norm(hidden, layer.input_ln_w, cfg.rms_norm_eps)
            qkv = F.linear(x, layer.qkv_w)
            q, k, v = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
            q = q.view(seq_len, cfg.num_attention_heads, cfg.head_dim)
            k = k.view(seq_len, cfg.num_key_value_heads, cfg.head_dim)
            v = v.view(seq_len, cfg.num_key_value_heads, cfg.head_dim)

            # HunYuanDenseV1 applies RoPE BEFORE QK-RMSNorm!
            q, k = apply_neox_rope(q, k, self._rope_cos, self._rope_sin, positions)
            if layer.q_norm_w is not None:
                q = qwen3_rms_norm(q, layer.q_norm_w, cfg.rms_norm_eps)
            if layer.k_norm_w is not None:
                k = qwen3_rms_norm(k, layer.k_norm_w, cfg.rms_norm_eps)

            paged_kv_write_prefill(
                self.kv_pool.k_pool[layer_idx],
                self.kv_pool.v_pool[layer_idx],
                k,
                v,
                slot_pages,
                start_pos=0,
            )

            q_t = q.transpose(0, 1).unsqueeze(0)  # `[1, Hq, L, D]`
            k_t = k.transpose(0, 1).unsqueeze(0)
            v_t = v.transpose(0, 1).unsqueeze(0)
            if n_rep > 1:
                k_t = k_t.repeat_interleave(n_rep, dim=1)
                v_t = v_t.repeat_interleave(n_rep, dim=1)
            attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
            attn_out = attn_out.squeeze(0).transpose(0, 1).contiguous().view(seq_len, q_dim)
            hidden = residual + F.linear(attn_out, layer.o_w)

            residual = hidden
            x = qwen3_rms_norm(hidden, layer.post_ln_w, cfg.rms_norm_eps)
            x = fused_silu_mul(F.linear(x, layer.gate_up_w))
            hidden = residual + F.linear(x, layer.down_w)

        last_h = qwen3_rms_norm(hidden[-1:], self.final_norm_w, cfg.rms_norm_eps)
        return F.linear(last_h, self.lm_head_w)

    @torch.inference_mode()
    def _decode_forward(
        self,
        token_ids: torch.Tensor,
        active_slots: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_out_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Single-token batched decode step `[B]` -> logits `[B, V]`."""
        assert self._rope_cos is not None and self._rope_sin is not None
        assert self.kv_pool.k_pool is not None and self.kv_pool.v_pool is not None
        cfg = self.cfg
        bsz = int(token_ids.shape[0])
        hidden = F.embedding(token_ids, self.embed_tokens_w)  # `[B, H]`

        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim

        for layer_idx, layer in enumerate(self.layers):
            residual = hidden
            x = qwen3_rms_norm(hidden, layer.input_ln_w, cfg.rms_norm_eps)
            qkv = F.linear(x, layer.qkv_w)
            q, k, v = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
            q = q.view(bsz, cfg.num_attention_heads, cfg.head_dim)
            k = k.view(bsz, cfg.num_key_value_heads, cfg.head_dim)
            v = v.view(bsz, cfg.num_key_value_heads, cfg.head_dim)

            q, k = apply_neox_rope(q, k, self._rope_cos, self._rope_sin, positions)
            if layer.q_norm_w is not None:
                q = qwen3_rms_norm(q, layer.q_norm_w, cfg.rms_norm_eps)
            if layer.k_norm_w is not None:
                k = qwen3_rms_norm(k, layer.k_norm_w, cfg.rms_norm_eps)

            paged_kv_write_decode(
                self.kv_pool.k_pool[layer_idx],
                self.kv_pool.v_pool[layer_idx],
                k,
                v,
                self.kv_pool.block_table,
                active_slots,
                positions,
            )

            attn_out = paged_gqa_decode(
                q,
                self.kv_pool.k_pool[layer_idx],
                self.kv_pool.v_pool[layer_idx],
                self.kv_pool.block_table,
                active_slots,
                seq_lens,
                workspace=workspace,
                out=attn_out_buf,
            )
            hidden = residual + F.linear(attn_out.reshape(bsz, q_dim), layer.o_w)

            residual = hidden
            x = qwen3_rms_norm(hidden, layer.post_ln_w, cfg.rms_norm_eps)
            x = fused_silu_mul(F.linear(x, layer.gate_up_w))
            hidden = residual + F.linear(x, layer.down_w)

        hidden = qwen3_rms_norm(hidden, self.final_norm_w, cfg.rms_norm_eps)
        return F.linear(hidden, self.lm_head_w)

    def _capture_decode_buckets(self) -> None:
        if self.device.type != "cuda":
            return
        self._graph_cache.clear()
        self._graph_kv_gen = self.kv_pool.generation
        buckets = [b for b in DECODE_BUCKETS if b <= self.max_streams]
        if self.max_streams not in buckets:
            buckets.append(self.max_streams)
        cfg = self.cfg
        for bsz in buckets:
            tok_buf = torch.zeros((bsz,), dtype=torch.long, device=self.device)
            slot_buf = torch.zeros((bsz,), dtype=torch.int32, device=self.device)
            pos_buf = torch.full((bsz,), -1, dtype=torch.long, device=self.device)
            seq_buf = torch.zeros((bsz,), dtype=torch.int32, device=self.device)
            mid_o = torch.empty((bsz, cfg.num_attention_heads, 32, cfg.head_dim), dtype=torch.float32, device=self.device)
            mid_lse = torch.empty((bsz, cfg.num_attention_heads, 32), dtype=torch.float32, device=self.device)
            attn_out = torch.empty((bsz, cfg.num_attention_heads, cfg.head_dim), dtype=self.dtype, device=self.device)

            # Warmup
            for _ in range(2):
                _ = self._decode_forward(tok_buf, slot_buf, pos_buf, seq_buf, workspace=(mid_o, mid_lse), attn_out_buf=attn_out)
            torch.cuda.synchronize(self.device)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                logits_out = self._decode_forward(
                    tok_buf, slot_buf, pos_buf, seq_buf, workspace=(mid_o, mid_lse), attn_out_buf=attn_out
                )
            self._graph_cache[bsz] = (
                graph,
                {
                    "tok": tok_buf,
                    "slot": slot_buf,
                    "pos": pos_buf,
                    "seq": seq_buf,
                    "logits": logits_out,
                },
            )

    def _run_decode_step(
        self,
        token_ids: list[int],
        slots: list[int],
        positions: list[int],
        seq_lens: list[int],
    ) -> torch.Tensor:
        bsz = len(token_ids)
        if self.capture_graphs and self._graph_kv_gen == self.kv_pool.generation:
            bucket = next((b for b in sorted(self._graph_cache) if b >= bsz), None)
            if bucket is not None:
                graph, bufs = self._graph_cache[bucket]
                pad = bucket - bsz
                bufs["tok"].copy_(torch.tensor(token_ids + [0] * pad, dtype=torch.long, device=self.device))
                bufs["slot"].copy_(torch.tensor(slots + [0] * pad, dtype=torch.int32, device=self.device))
                bufs["pos"].copy_(torch.tensor(positions + [-1] * pad, dtype=torch.long, device=self.device))
                bufs["seq"].copy_(torch.tensor(seq_lens + [0] * pad, dtype=torch.int32, device=self.device))
                graph.replay()
                return bufs["logits"][:bsz]

        return self._decode_forward(
            torch.tensor(token_ids, dtype=torch.long, device=self.device),
            torch.tensor(slots, dtype=torch.int32, device=self.device),
            torch.tensor(positions, dtype=torch.long, device=self.device),
            torch.tensor(seq_lens, dtype=torch.int32, device=self.device),
        )

    # ------------------------------------------------------------------
    # Sampling & Continuous-Batching Scheduler
    # ------------------------------------------------------------------

    def _sample_next_tokens(self, logits: torch.Tensor, streams: list[_ActiveStream]) -> list[int]:
        bsz = len(streams)
        has_rep = any(s.req.repetition_penalty > 1.0 and s.seen_tokens for s in streams)
        if has_rep:
            max_seen = max(len(s.seen_tokens) for s in streams)
            rec = torch.full((bsz, max_seen), -1, dtype=torch.long, device=self.device)
            pens = torch.tensor([float(s.req.repetition_penalty) for s in streams], dtype=torch.float32, device=self.device)
            for bi, st in enumerate(streams):
                if st.seen_tokens:
                    rec[bi, : len(st.seen_tokens)] = torch.tensor(st.seen_tokens, dtype=torch.long, device=self.device)
            logits = apply_audio_codebook_rep_penalty(logits, rec, pens)

        if all(s.req.temperature <= 0.0 for s in streams):
            return logits.argmax(dim=-1).to("cpu").tolist()

        temps = torch.tensor([max(0.0, float(s.req.temperature)) for s in streams], dtype=torch.float32, device=self.device)
        top_ks = torch.tensor([int(s.req.top_k) for s in streams], dtype=torch.long, device=self.device)
        top_ps = torch.tensor([float(s.req.top_p) for s in streams], dtype=torch.float32, device=self.device)
        sampled = sample_top_k_top_p_gpu(logits, temps, top_ks, top_ps)
        return sampled.to("cpu").tolist()

    def _worker_loop(self) -> None:
        active: list[_ActiveStream] = []
        free_slots: list[int] = list(range(self.max_streams))
        pending: list[_GenRequest] = []
        eos_set = set(self.cfg.eos_token_ids)

        while not self._stop_worker.is_set():
            if not active and not pending:
                item = self._req_queue.get()
                if item is None:
                    return
                pending.append(item)

            # Drain any additional queued requests
            while True:
                try:
                    item = self._req_queue.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    self._stop_worker.set()
                    break
                pending.append(item)

            with self._lock:
                if self._sleeping:
                    for req in pending:
                        req.error = RuntimeError("HyMT2ModelRunner is sleeping; wake_up() before inference")
                        req.done.set()
                    pending.clear()
                    continue

                # 1. Admit pending requests into free slots (prefill + first token)
                admitted_idx = 0
                while admitted_idx < len(pending) and free_slots:
                    req = pending[admitted_idx]
                    admitted_idx += 1
                    if req.cancel_event is not None and req.cancel_event.is_set():
                        req.done.set()
                        continue
                    slot = free_slots.pop(0)
                    try:
                        p_ids = req.prompt_ids[: self.max_context_tokens - 1]
                        logits = self._prefill_slot(slot, p_ids)
                        st = _ActiveStream(
                            slot=slot,
                            req=req,
                            seq_len=len(p_ids),
                            last_token=0,
                            generated=[],
                            seen_tokens=list(p_ids),
                        )
                        next_tok = self._sample_next_tokens(logits, [st])[0]
                        if next_tok in eos_set or req.max_new_tokens <= 1 or st.seq_len + 1 >= self.max_context_tokens:
                            if next_tok not in eos_set:
                                st.generated.append(next_tok)
                            req.output_ids = st.generated
                            req.done.set()
                            self.kv_pool.free_slot(slot)
                            free_slots.append(slot)
                            with self._state_lock:
                                self._total_generations += 1
                        else:
                            st.generated.append(next_tok)
                            st.seen_tokens.append(next_tok)
                            st.last_token = next_tok
                            active.append(st)
                    except BaseException as exc:
                        self.kv_pool.free_slot(slot)
                        free_slots.append(slot)
                        req.error = exc
                        req.done.set()
                if admitted_idx:
                    del pending[:admitted_idx]

                if not active:
                    continue

                # 2. Ensure KV capacity and run one batched decode step across all active streams
                still_active: list[_ActiveStream] = []
                for st in active:
                    if st.req.cancel_event is not None and st.req.cancel_event.is_set():
                        st.req.output_ids = st.generated
                        st.req.done.set()
                        self.kv_pool.free_slot(st.slot)
                        free_slots.append(st.slot)
                        continue
                    if not self.kv_pool.ensure_slot_tokens(st.slot, st.seq_len + 1):
                        st.req.error = EngineOverloadedError("Hy-MT2 KV pool exhausted")
                        st.req.done.set()
                        self.kv_pool.free_slot(st.slot)
                        free_slots.append(st.slot)
                        continue
                    still_active.append(st)
                active = still_active
                if not active:
                    continue

                if self.capture_graphs and self._graph_kv_gen != self.kv_pool.generation:
                    self._capture_decode_buckets()

                toks = [st.last_token for st in active]
                slots = [st.slot for st in active]
                positions = [st.seq_len for st in active]
                seq_lens = [st.seq_len + 1 for st in active]
                try:
                    logits = self._run_decode_step(toks, slots, positions, seq_lens)
                    next_tokens = self._sample_next_tokens(logits, active)
                except BaseException as exc:
                    for st in active:
                        self.kv_pool.free_slot(st.slot)
                        free_slots.append(st.slot)
                        st.req.error = exc
                        st.req.done.set()
                    active.clear()
                    continue

                next_active: list[_ActiveStream] = []
                for st, nt in zip(active, next_tokens):
                    st.seq_len += 1
                    if nt in eos_set or len(st.generated) + 1 >= st.req.max_new_tokens or st.seq_len + 1 >= self.max_context_tokens:
                        if nt not in eos_set:
                            st.generated.append(nt)
                        st.req.output_ids = st.generated
                        st.req.done.set()
                        self.kv_pool.free_slot(st.slot)
                        free_slots.append(st.slot)
                        with self._state_lock:
                            self._total_generations += 1
                    else:
                        st.generated.append(nt)
                        st.seen_tokens.append(nt)
                        st.last_token = nt
                        next_active.append(st)
                active = next_active

    # ------------------------------------------------------------------
    # Prompt Formatting & Public Generation APIs
    # ------------------------------------------------------------------

    def build_chat_prompt_ids(self, messages: list[dict[str, Any]]) -> list[int]:
        """Encode chat messages matching `tencent/Hy-MT2-1.8B`'s `chat_template.jinja`."""
        cfg = self.cfg
        ids: list[int] = [cfg.bos_token_id]
        loop_msgs = list(messages)
        if loop_msgs and str(loop_msgs[0].get("role") or "") == "system":
            sys_txt = str(loop_msgs[0].get("content") or "")
            ids.extend(self.encode_fn(sys_txt))
            ids.append(cfg.system_sep_token_id)
            loop_msgs = loop_msgs[1:]
        for msg in loop_msgs:
            role = str(msg.get("role") or "user")
            content = str(msg.get("content") or "")
            if role == "user":
                ids.append(cfg.user_token_id)
                ids.extend(self.encode_fn(content))
            elif role == "assistant":
                ids.append(cfg.assistant_token_id)
                ids.extend(self.encode_fn(content))
                ids.append(cfg.eos_token_ids[0])
        ids.append(cfg.assistant_token_id)
        return ids

    def generate_batch(
        self,
        prompts_ids: list[list[int]],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.8,
        repetition_penalty: float = 1.05,
        cancel_event: threading.Event | None = None,
    ) -> list[str]:
        """Submit all prompts concurrently into the continuous batcher and return decoded strings."""
        if not prompts_ids:
            return []
        with self._state_lock:
            if self._sleeping:
                raise RuntimeError("HyMT2ModelRunner is sleeping; wake_up() before inference")
            self._active_requests += 1
        try:
            reqs = [
                _GenRequest(
                    prompt_ids=pids,
                    max_new_tokens=max(1, int(max_new_tokens)),
                    temperature=float(temperature),
                    top_k=int(top_k),
                    top_p=float(top_p),
                    repetition_penalty=float(repetition_penalty),
                    cancel_event=cancel_event,
                )
                for pids in prompts_ids
            ]
            for req in reqs:
                self._req_queue.put(req)
            out: list[str] = []
            for req in reqs:
                req.done.wait()
                if req.error is not None:
                    raise req.error
                out.append(self.decode_fn(req.output_ids))
            return out
        finally:
            with self._state_lock:
                self._active_requests = max(0, self._active_requests - 1)

    def translate_lines_http(
        self,
        body: dict[str, Any],
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Batch-translate dialogue/subtitle lines with exact `tools_worker.py:translate` semantics."""
        texts = [str(t or "") for t in (body.get("texts") or [])]
        contexts = [str(c or "").strip() for c in (body.get("contexts") or [])]
        contexts += [""] * max(0, len(texts) - len(contexts))
        target = str(body.get("target_language") or "English")
        notes = str(body.get("notes") or "").strip()
        style = str(body.get("style") or "").strip()
        max_new_tokens = int(body.get("max_new_tokens") or 512)

        out = [""] * len(texts)
        pending = [(i, txt) for i, txt in enumerate(texts) if txt.strip()]
        if not pending:
            return {"texts": out}

        has_any_bg = any(bool(contexts[i]) or bool(notes) for i, _ in pending)
        prompts_bg = [
            self.build_chat_prompt_ids(
                [{"role": "user", "content": translation_prompt(txt, target, contexts[i], notes=notes, style=style)}]
            )
            for i, txt in pending
        ]
        replies_bg = self.generate_batch(
            prompts_bg,
            max_new_tokens=max_new_tokens,
            temperature=0.7 if has_any_bg else 0.0,
            top_k=20,
            top_p=0.6,
            repetition_penalty=1.05,
            cancel_event=cancel_event,
        )
        retry_items: list[tuple[int, str]] = []
        for (idx, txt), raw_reply in zip(pending, replies_bg):
            parsed = (
                window_translation(raw_reply, len(context_window(txt, contexts[idx])))
                if contexts[idx]
                else clean_translation(raw_reply)
            )
            out[idx] = parsed
            if invalid_translation(parsed, txt):
                retry_items.append((idx, txt))

        if retry_items and not (cancel_event is not None and cancel_event.is_set()):
            prompts_retry = [
                self.build_chat_prompt_ids(
                    [{"role": "user", "content": translation_prompt(txt, target, "", notes="", style=style)}]
                )
                for _i, txt in retry_items
            ]
            replies_retry = self.generate_batch(
                prompts_retry,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                top_k=20,
                top_p=0.8,
                repetition_penalty=1.05,
                cancel_event=cancel_event,
            )
            for (idx, _txt), raw_reply in zip(retry_items, replies_retry):
                cleaned = clean_translation(raw_reply)
                if cleaned:
                    out[idx] = cleaned

        return {"texts": out}

    def chat_completions_http(
        self,
        body: dict[str, Any],
        *,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Standard OpenAI `/v1/chat/completions` non-streaming handler for `hymt2`."""
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list")
        max_tokens = int(body.get("max_tokens") or body.get("max_new_tokens") or 512)
        temperature = float(body.get("temperature", 0.0))
        top_k = int(body.get("top_k", self.cfg.default_top_k))
        top_p = float(body.get("top_p", self.cfg.default_top_p))
        rep_pen = float(body.get("repetition_penalty", self.cfg.default_repetition_penalty))

        prompt_ids = self.build_chat_prompt_ids(messages)
        text = self.generate_batch(
            [prompt_ids],
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=rep_pen,
            cancel_event=cancel_event,
        )[0]
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
        }


__all__ = [
    "DEFAULT_HYMT2_MODEL_ID",
    "DEFAULT_INITIAL_KV_PAGES",
    "DEFAULT_MAX_CONTEXT_TOKENS",
    "DEFAULT_MAX_STREAMS",
    "HyMT2Config",
    "HyMT2ModelRunner",
]
