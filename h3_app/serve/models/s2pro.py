"""Unified Fish Audio S2-Pro (`fishaudio/s2-pro`) Dual-AR TTS runner on `h3-serve`.

Replaces multi-process `sgl-omni serve` with a single-process PyTorch + Triton runner:
- Direct-to-VRAM `PinnedBulkLoader` weight streaming with fused `[w1; w3]` SwiGLU projections.
- Copy-on-Write `PagedKVPool` (`PAGE_SIZE = 64`) + `VoicePrefixCache` reusing reference voice KV blocks zero-copy.
- Exact upstream `fish_qwen3` (36L Slow-AR with per-head QK-RMSNorm + interleaved RoPE) and
  `fish_qwen3_audio_decoder` (4L Fast-AR 10-step intra-frame residual codebook tower) equations.
- Bucketed CUDA graphs (`{1, 2, 4, 8, 16}`) covering Slow-AR decode + Semantic RAS sampler + 10-step Fast-AR loop
  across all SM80–SM120 GPUs (no FlashAttention-3 / FlashInfer architecture lock-in).
- Shared `ModdedDACCodec` (`44.1 kHz`) across co-resident Drama 3 & S2-Pro + streaming overlap-crossfade vocoding.
- `<0.3 s` pinned-host-RAM `sleep()` & `wake_up()`.
"""

from __future__ import annotations

import collections
from contextlib import nullcontext
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable, Iterator

import numpy as np
import torch
import torch.nn.functional as F

from h3_app.serve.codecs.modded_dac import (
    FRAME_LENGTH,
    ModdedDACCodec,
    ReferenceCodesCache,
    SAMPLE_RATE,
    decode_audio_bytes_mono,
    encode_float32_wav,
    encode_pcm16_wav,
    load_modded_dac_codec,
)
from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.kernels import (
    HAS_TRITON,
    PAGE_SIZE,
    apply_partial_rope,
    build_rope_cache,
    fused_silu_mul,
    gather_paged_kv,
    paged_gqa_decode,
    paged_kv_write_decode,
    paged_kv_write_prefill,
    qwen3_rms_norm,
)
from h3_app.serve.memory import (
    EngineOverloadedError,
    PagedKVPool,
    PrefixKVSnapshot,
    offload_tensor_refs_to_cpu,
    restore_tensor_refs_to_device,
)

DEFAULT_S2PRO_MODEL_ID = "fishaudio/s2-pro"
S2PRO_GRAPH_TOP_K = 30
S2PRO_REP_HISTORY_LEN = 16
IM_START_TOKEN = "<|im_start|>"
IM_END_TOKEN = "<|im_end|>"
MODALITY_VOICE_TOKEN = "<|voice|>"


@dataclass(frozen=True)
class S2ProEngineConfig:
    vocab_size: int = 155776
    dim: int = 2560
    intermediate_size: int = 9728
    n_layer: int = 36
    n_head: int = 32
    n_local_heads: int = 8
    head_dim: int = 128
    rope_base: float = 1_000_000.0
    max_seq_len: int = 32768
    norm_eps: float = 1e-6
    attention_qk_norm: bool = True
    tie_word_embeddings: bool = True

    fast_dim: int = 2560
    fast_text_dim: int = 2560
    fast_intermediate_size: int = 9728
    fast_n_layer: int = 4
    fast_n_head: int = 32
    fast_n_local_heads: int = 8
    fast_head_dim: int = 128
    fast_rope_base: float = 1_000_000.0
    fast_norm_eps: float = 1e-6
    fast_qk_norm: bool = False
    num_codebooks: int = 10
    codebook_size: int = 4096

    eos_token_id: int = 151645
    pad_token_id: int = 151669
    audio_pad_token_id: int = 151677
    semantic_start_token_id: int = 151678
    semantic_end_token_id: int = 155773

    @classmethod
    def from_dir(cls, model_dir: Path) -> "S2ProEngineConfig":
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        tc = raw.get("text_config") or {}
        ac = raw.get("audio_decoder_config") or {}
        return cls(
            vocab_size=int(tc.get("vocab_size", 155776)),
            dim=int(tc.get("dim", 2560)),
            intermediate_size=int(tc.get("intermediate_size", 9728)),
            n_layer=int(tc.get("n_layer", 36)),
            n_head=int(tc.get("n_head", 32)),
            n_local_heads=int(tc.get("n_local_heads", 8)),
            head_dim=int(tc.get("head_dim", 128)),
            rope_base=float(tc.get("rope_base", 1_000_000.0)),
            max_seq_len=int(tc.get("max_seq_len", 32768)),
            norm_eps=float(tc.get("norm_eps", 1e-6)),
            attention_qk_norm=bool(tc.get("attention_qk_norm", True)),
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", True)),
            fast_dim=int(ac.get("dim", 2560)),
            fast_text_dim=int(ac.get("text_dim", tc.get("dim", 2560))),
            fast_intermediate_size=int(ac.get("intermediate_size", 9728)),
            fast_n_layer=int(ac.get("n_layer", 4)),
            fast_n_head=int(ac.get("n_head", 32)),
            fast_n_local_heads=int(ac.get("n_local_heads", 8)),
            fast_head_dim=int(ac.get("head_dim", 128)),
            fast_rope_base=float(ac.get("rope_base", 1_000_000.0)),
            fast_norm_eps=float(ac.get("norm_eps", 1e-6)),
            fast_qk_norm=bool(ac.get("attention_qk_norm", False)),
            num_codebooks=int(ac.get("num_codebooks", 10)),
            codebook_size=int(ac.get("vocab_size", 4096)),
            eos_token_id=int(raw.get("eos_token_id", 151645)),
            pad_token_id=int(raw.get("pad_token_id", 151669)),
            audio_pad_token_id=int(raw.get("audio_pad_token_id", 151677)),
            semantic_start_token_id=int(raw.get("semantic_start_token_id", 151678)),
            semantic_end_token_id=int(raw.get("semantic_end_token_id", 155773)),
        )


@dataclass
class _SlowLayerWeights:
    attn_norm_w: torch.Tensor
    wqkv_w: torch.Tensor
    q_norm_w: torch.Tensor | None
    k_norm_w: torch.Tensor | None
    wo_w: torch.Tensor
    ffn_norm_w: torch.Tensor
    gate_up_w: torch.Tensor
    w2_w: torch.Tensor


@dataclass
class _FastLayerWeights:
    attn_norm_w: torch.Tensor
    wqkv_w: torch.Tensor
    q_norm_w: torch.Tensor | None
    k_norm_w: torch.Tensor | None
    wo_w: torch.Tensor
    ffn_norm_w: torch.Tensor
    gate_up_w: torch.Tensor
    w2_w: torch.Tensor


@dataclass
class _S2ProPrefixEntry:
    prefix_len: int
    kv_snap: PrefixKVSnapshot


class _S2ProWorkspace:
    def __init__(
        self,
        cfg: S2ProEngineConfig,
        max_batch: int,
        scratch_slot: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.max_batch = max_batch
        self.scratch_slot = scratch_slot
        self.slot_ids = torch.full((max_batch,), scratch_slot, dtype=torch.int32, device=device)
        self.positions = torch.full((max_batch,), -1, dtype=torch.int32, device=device)
        self.seq_lens = torch.zeros((max_batch,), dtype=torch.int32, device=device)
        self.input_ids = torch.zeros((max_batch,), dtype=torch.int64, device=device)
        self.vq_codes = torch.zeros((max_batch, cfg.num_codebooks), dtype=torch.int64, device=device)
        self.vq_mask = torch.zeros((max_batch,), dtype=torch.bool, device=device)
        self.output_codes = torch.zeros((max_batch, 1 + cfg.num_codebooks), dtype=torch.int64, device=device)

        self.temperature = torch.full((max_batch,), 0.8, dtype=torch.float32, device=device)
        self.top_p = torch.full((max_batch,), 0.8, dtype=torch.float32, device=device)
        self.top_k = torch.full((max_batch,), S2PRO_GRAPH_TOP_K, dtype=torch.int64, device=device)
        self.rep_penalty = torch.full((max_batch,), 1.1, dtype=torch.float32, device=device)
        self.ras_temperature = torch.full((max_batch,), 1.0, dtype=torch.float32, device=device)
        self.ras_top_p = torch.full((max_batch,), 0.9, dtype=torch.float32, device=device)
        self.prev_tokens = torch.zeros((max_batch, S2PRO_REP_HISTORY_LEN), dtype=torch.int64, device=device)
        self.prev_token_count = torch.zeros((max_batch,), dtype=torch.int64, device=device)
        self.uniform_u = torch.full((max_batch, 1), 0.5, dtype=torch.float32, device=device)

        self.attn_out = torch.empty((max_batch, cfg.n_head, cfg.head_dim), dtype=dtype, device=device)
        self.splitk_o = torch.empty((max_batch, cfg.n_head, 16, cfg.head_dim), dtype=torch.float32, device=device)
        self.splitk_lse = torch.empty((max_batch, cfg.n_head, 16), dtype=torch.float32, device=device)

        fast_max_len = cfg.num_codebooks + 1
        self.fast_k_cache = torch.zeros(
            (cfg.fast_n_layer, max_batch, fast_max_len, cfg.fast_n_local_heads, cfg.fast_head_dim),
            dtype=dtype,
            device=device,
        )
        self.fast_v_cache = torch.zeros_like(self.fast_k_cache)


@dataclass
class _S2ProRequest:
    prefix_key: str | None
    prefix_ids: list[int]
    prefix_vq_mask: torch.Tensor | None
    prefix_vq_codes: torch.Tensor | None  # [T_vq, num_codebooks] on CPU int64
    suffix_ids: list[int]
    max_new_tokens: int
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float
    seed: int | None
    stream_queue: queue.Queue[torch.Tensor | BaseException | None] | None = None
    stream_chunk_frames: int | None = None
    cancel_event: threading.Event | None = None
    done_event: threading.Event = field(default_factory=threading.Event)
    result_codes: torch.Tensor | None = None  # [num_codebooks, T_out] CPU int64
    error: BaseException | None = None


@dataclass
class _ActiveStream:
    req: _S2ProRequest
    slot: int
    pos: int
    rng: torch.Generator | None
    frames: list[torch.Tensor] = field(default_factory=list)
    streamed_count: int = 0


def build_s2pro_prompt_segments(
    encode_fn: Callable[[str], list[int]],
    *,
    text: str,
    references: list[tuple[torch.Tensor, str]],
    semantic_start_id: int = 151678,
    num_codebooks: int = 10,
    speaker: int | str = 0,
) -> tuple[str | None, list[int], torch.Tensor | None, torch.Tensor | None, list[int]]:
    """Build `(prefix_key, prefix_ids, prefix_vq_mask, prefix_vq_codes, suffix_ids)` matching `S2ProTokenizerAdapter`."""
    prefix_ids: list[int] = []
    prefix_mask_parts: list[torch.Tensor] = []
    prefix_vq_codes: torch.Tensor | None = None
    prefix_key: str | None = None

    if references:
        hasher = hashlib.blake2b(digest_size=16)

        def _push_text(chunk: str) -> None:
            if not chunk:
                return
            toks = encode_fn(chunk)
            if toks:
                prefix_ids.extend(toks)
                prefix_mask_parts.append(torch.zeros(len(toks), dtype=torch.bool))

        _push_text(f"{IM_START_TOKEN}system\n")
        _push_text("convert the provided text to speech reference to the following:\n\nText:\n")
        all_codes: list[torch.Tensor] = []
        for vq, ref_text in references:
            codes = vq.detach().to(device="cpu", dtype=torch.int64).contiguous()
            if codes.ndim != 2 or codes.shape[0] != num_codebooks:
                raise ValueError(f"Reference VQ codes must have shape ({num_codebooks}, T); got {tuple(codes.shape)}")
            clean_rt = str(ref_text or "")
            if clean_rt:
                tagged_rt = clean_rt if clean_rt.lstrip().startswith("<|speaker:") else f"<|speaker:{speaker}|>{clean_rt}"
                _push_text(tagged_rt)
                hasher.update(tagged_rt.encode("utf-8"))
            all_codes.append(codes)
            hasher.update(str(tuple(codes.shape)).encode("ascii"))
            hasher.update(codes.to(torch.int32).numpy().tobytes())

        _push_text("\n\nSpeech:\n")
        if all_codes:
            merged = torch.cat(all_codes, dim=1)  # [num_codebooks, T_total]
            sem_ids = (merged[0] + int(semantic_start_id)).tolist()
            prefix_ids.extend(int(x) for x in sem_ids)
            prefix_mask_parts.append(torch.ones(merged.shape[1], dtype=torch.bool))
            prefix_vq_codes = merged.T.contiguous()  # [T_total, num_codebooks]
        _push_text(f"{IM_END_TOKEN}\n")
        prefix_key = hasher.hexdigest()

    prefix_vq_mask = torch.cat(prefix_mask_parts, dim=0) if prefix_mask_parts else None

    clean_text = str(text or "")
    user_body = clean_text if clean_text.lstrip().startswith("<|speaker:") else f"<|speaker:{speaker}|>{clean_text}"
    suffix_ids: list[int] = []
    for chunk in (
        f"{IM_START_TOKEN}user\n",
        user_body,
        f"{IM_END_TOKEN}\n",
        f"{IM_START_TOKEN}assistant\n{MODALITY_VOICE_TOKEN}",
    ):
        suffix_ids.extend(encode_fn(chunk))

    return prefix_key, prefix_ids, prefix_vq_mask, prefix_vq_codes, suffix_ids


def validate_s2pro_top_k(top_k: int) -> int:
    val = int(top_k)
    if val in (-1, 0):
        return -1
    if not (1 <= val <= S2PRO_GRAPH_TOP_K):
        raise ValueError(f"S2-Pro top_k must be -1 or between 1 and {S2PRO_GRAPH_TOP_K}; got {top_k}")
    return val


class S2ProModelRunner:
    """Single-process continuous-batched Fish Audio S2-Pro runner on `h3-serve`."""

    def __init__(
        self,
        *,
        model_id: str,
        cfg: S2ProEngineConfig,
        device: torch.device,
        dtype: torch.dtype,
        encode_fn: Callable[[str], list[int]],
        embed_tokens_w: torch.Tensor,
        lm_head_w: torch.Tensor | None,
        slow_layers: list[_SlowLayerWeights],
        slow_norm_w: torch.Tensor,
        project_in_w: torch.Tensor | None,
        project_in_b: torch.Tensor | None,
        codebook_embeddings_w: torch.Tensor,
        fast_embeddings_w: torch.Tensor,
        fast_layers: list[_FastLayerWeights],
        fast_norm_w: torch.Tensor,
        fast_output_w: torch.Tensor,
        codec: ModdedDACCodec,
        owns_codec: bool,
        ref_cache: ReferenceCodesCache,
        max_streams: int = 16,
        max_seq_len: int = 8192,
        initial_kv_pages: int = 192,
        prefix_cache_entries: int = 16,
        max_pending_requests: int = 64,
        capture_graphs: bool = True,
    ) -> None:
        self.model_id = str(model_id)
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.encode_fn = encode_fn

        self.embed_tokens_w = embed_tokens_w
        self.lm_head_w = lm_head_w
        self.slow_layers = slow_layers
        self.slow_norm_w = slow_norm_w
        self.project_in_w = project_in_w
        self.project_in_b = project_in_b
        self.codebook_embeddings_w = codebook_embeddings_w
        self.fast_embeddings_w = fast_embeddings_w
        self.fast_layers = fast_layers
        self.fast_norm_w = fast_norm_w
        self.fast_output_w = fast_output_w

        self.codec = codec
        self._owns_codec = bool(owns_codec)
        self.ref_cache = ref_cache
        self.max_streams = max(1, int(max_streams))
        self.max_seq_len = max(512, min(int(max_seq_len), cfg.max_seq_len))
        self.initial_kv_pages = max(16, int(initial_kv_pages))
        self.prefix_cache_entries = max(0, int(prefix_cache_entries))
        self.max_pending_requests = max(self.max_streams, int(max_pending_requests))
        self._capture_graphs_enabled = bool(capture_graphs and device.type == "cuda" and HAS_TRITON)

        self.vq_scale = 1.0 / math.sqrt(cfg.num_codebooks + 1)
        self.slow_cos: torch.Tensor | None = None
        self.slow_sin: torch.Tensor | None = None
        self.fast_cos: torch.Tensor | None = None
        self.fast_sin: torch.Tensor | None = None
        self.fast_pos_table: torch.Tensor | None = None
        self.codebook_offsets: torch.Tensor | None = None
        self.semantic_bias: torch.Tensor | None = None
        self.rep_positions: torch.Tensor | None = None
        self.top_k_positions: torch.Tensor | None = None
        self.ras_range: torch.Tensor | None = None
        self._rebuild_runtime_constants()

        self.kv_pool = PagedKVPool(
            num_layers=cfg.n_layer,
            num_kv_heads=cfg.n_local_heads,
            head_dim=cfg.head_dim,
            max_streams=self.max_streams,
            max_context_tokens=self.max_seq_len,
            initial_pages=self.initial_kv_pages,
            device=device,
            dtype=dtype,
            reserve_scratch_slot=True,
        )
        self.ws: _S2ProWorkspace | None = _S2ProWorkspace(
            cfg, self.max_streams, self.kv_pool.scratch_slot, device, dtype
        )
        self._graphs: dict[int, Any] = {}
        self._graph_pool_gen = -1

        self._prefix_cache: collections.OrderedDict[str, _S2ProPrefixEntry] = collections.OrderedDict()
        self.kv_pool.set_evict_callback(self._evict_oldest_prefix_entry)
        self._req_queue: queue.Queue[_S2ProRequest | None] = queue.Queue()
        self._state_lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._codec_lock = threading.Lock()
        self._sleeping = False
        self._stopped = False
        self._active_count = 0
        self._worker_thread: threading.Thread | None = None

        if self._capture_graphs_enabled:
            self._capture_decode_graphs()

    def _rebuild_runtime_constants(self) -> None:
        cfg = self.cfg
        dev = self.device
        rope_dt = torch.bfloat16 if self.dtype == torch.bfloat16 else torch.float32
        self.slow_cos, self.slow_sin = build_rope_cache(
            self.max_seq_len + 64, cfg.head_dim, cfg.rope_base, dev, dtype=rope_dt
        )
        # Match `precompute_freqs_cis` / `truncate_rope_to_bf16` rounding from upstream S2-Pro
        self.fast_cos, self.fast_sin = build_rope_cache(
            cfg.num_codebooks + 2, cfg.fast_head_dim, cfg.fast_rope_base, dev, dtype=rope_dt
        )
        self.fast_pos_table = torch.arange(cfg.num_codebooks + 1, dtype=torch.int32, device=dev)
        self.codebook_offsets = (
            torch.arange(cfg.num_codebooks, dtype=torch.int64, device=dev) * cfg.codebook_size
        )
        bias = torch.full((cfg.vocab_size,), -float("inf"), dtype=torch.bfloat16, device=dev)
        bias[cfg.semantic_start_token_id : cfg.semantic_end_token_id + 1] = 0.0
        bias[cfg.eos_token_id] = 0.0
        self.semantic_bias = bias
        self.rep_positions = torch.arange(S2PRO_REP_HISTORY_LEN, dtype=torch.int64, device=dev)
        self.top_k_positions = torch.arange(S2PRO_GRAPH_TOP_K, dtype=torch.int64, device=dev)
        self.ras_range = torch.arange(4, 0, -1, dtype=torch.int64, device=dev)

    # ------------------------------------------------------------------
    # ManagedModelRunner Protocol
    # ------------------------------------------------------------------

    @property
    def is_sleeping(self) -> bool:
        return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return int(self._active_count)

    def footprint_mib(self) -> float:
        # ~9.12 GiB BF16 weights + (~1.0 GiB codec if owned) + ~1.8 GiB KV/workspace
        codec_gib = 1.05 if self._owns_codec else 0.0
        return (9.2 + codec_gib + 1.8) * 1024.0

    def stats(self) -> dict[str, Any]:
        return {
            "sleeping": self._sleeping,
            "active_requests": self.active_requests,
            "queued_requests": int(self._req_queue.qsize()),
            "prefix_cache_size": len(self._prefix_cache),
            "kv_pages_allocated": int(self.kv_pool.num_pages),
            "max_streams": self.max_streams,
        }

    def start_worker(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stopped = False
        self._worker_thread = threading.Thread(
            target=self._scheduler_loop,
            name=f"h3-serve-s2pro-{self.model_id}",
            daemon=True,
        )
        self._worker_thread.start()

    def stop(self) -> None:
        self._stopped = True
        self._req_queue.put(None)
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=5.0)
        self._worker_thread = None
        self._clear_prefix_cache()
        self._graphs.clear()
        self.ws = None
        self.kv_pool.drop_all()

    def _weight_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            (self, "embed_tokens_w"),
            (self, "lm_head_w"),
            (self, "slow_norm_w"),
            (self, "project_in_w"),
            (self, "project_in_b"),
            (self, "codebook_embeddings_w"),
            (self, "fast_embeddings_w"),
            (self, "fast_norm_w"),
            (self, "fast_output_w"),
        ]
        for sl in self.slow_layers:
            refs.extend(
                (sl, attr)
                for attr in ("attn_norm_w", "wqkv_w", "q_norm_w", "k_norm_w", "wo_w", "ffn_norm_w", "gate_up_w", "w2_w")
            )
        for fl in self.fast_layers:
            refs.extend(
                (fl, attr)
                for attr in ("attn_norm_w", "wqkv_w", "q_norm_w", "k_norm_w", "wo_w", "ffn_norm_w", "gate_up_w", "w2_w")
            )
        return refs

    def sleep(self) -> None:
        with self._lifecycle_lock:
            if self._sleeping:
                return
            if self.active_requests > 0:
                raise RuntimeError("Cannot sleep S2-Pro while requests are in flight.")
            self._clear_prefix_cache()
            self._graphs.clear()
            self.ws = None
            self.kv_pool.drop_all()
            for attr in (
                "slow_cos",
                "slow_sin",
                "fast_cos",
                "fast_sin",
                "fast_pos_table",
                "codebook_offsets",
                "semantic_bias",
                "rep_positions",
                "top_k_positions",
                "ras_range",
            ):
                setattr(self, attr, None)
            offload_tensor_refs_to_cpu(self._weight_refs(), self.device, pin=True)
            if self._owns_codec and self.device.type == "cuda":
                self.codec.to("cpu")
                torch.cuda.empty_cache()
            self._sleeping = True

    def wake_up(self) -> None:
        with self._lifecycle_lock:
            if not self._sleeping:
                return
            restore_tensor_refs_to_device(self._weight_refs(), self.device)
            if self._owns_codec:
                self.codec.to(self.device)
            self._rebuild_runtime_constants()
            self.kv_pool.restore_initial(self.device)
            self.ws = _S2ProWorkspace(
                self.cfg, self.max_streams, self.kv_pool.scratch_slot, self.device, self.dtype
            )
            if self._capture_graphs_enabled:
                self._capture_decode_graphs()
            self._sleeping = False

    def _evict_oldest_prefix_entry(self) -> bool:
        if not self._prefix_cache:
            return False
        _, entry = self._prefix_cache.popitem(last=False)
        self.kv_pool.release_prefix_snapshot(entry.kv_snap)
        return True

    def _clear_prefix_cache(self) -> None:
        while self._evict_oldest_prefix_entry():
            pass

    # ------------------------------------------------------------------
    # Checkpoint Loading
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        model_id: str = DEFAULT_S2PRO_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        max_streams: int = 16,
        max_seq_len: int = 8192,
        initial_kv_pages: int = 192,
        prefix_cache_entries: int = 16,
        cache_dir: Path | None = None,
        shared_codec: ModdedDACCodec | None = None,
        capture_graphs: bool = True,
        start_worker: bool = True,
        encode_fn: Callable[[str], list[int]] | None = None,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "S2ProModelRunner":
        folder = Path(model_dir).resolve()
        dev = torch.device(device)
        if dtype is None:
            if dev.type == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32

        cfg = S2ProEngineConfig.from_dir(folder)
        if encode_fn is None:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
            if not hasattr(tok, "encode") and hasattr(tok, "compile"):
                tok = tok.compile()
            encode_fn = lambda s: list(tok.encode(s, add_special_tokens=False).ids)

        stamp("DMA-streaming S2-Pro safetensors shards")
        with PinnedBulkLoader(dev) as bulk:
            raw = bulk.load_all_from_dir(
                folder,
                dtype_for=lambda _name, src_dt: dtype if src_dt.is_floating_point else src_dt,
            )
            if shared_codec is not None:
                codec = shared_codec
                owns_codec = False
            else:
                stamp("Loading folded Modded-DAC 44.1 kHz codec")
                codec = load_modded_dac_codec(folder / "codec.pth", dev, cache_dir=cache_dir, bulk=bulk)
                owns_codec = True

        embed_tokens_w = raw.pop("text_model.model.embeddings.weight")
        lm_head_w = None if cfg.tie_word_embeddings else raw.pop("text_model.lm_head.weight", None)
        slow_norm_w = raw.pop("text_model.model.norm.weight")

        slow_layers: list[_SlowLayerWeights] = []
        for idx in range(cfg.n_layer):
            p = f"text_model.model.layers.{idx}"
            if f"{p}.attention.wqkv.weight" in raw:
                wqkv = raw.pop(f"{p}.attention.wqkv.weight")
            else:
                wq = raw.pop(f"{p}.attention.wq.weight")
                wk = raw.pop(f"{p}.attention.wk.weight")
                wv = raw.pop(f"{p}.attention.wv.weight")
                wqkv = torch.cat((wq, wk, wv), dim=0).contiguous()
            w1 = raw.pop(f"{p}.feed_forward.w1.weight")
            w3 = raw.pop(f"{p}.feed_forward.w3.weight")
            gate_up = torch.cat((w1, w3), dim=0).contiguous()
            del w1, w3
            slow_layers.append(
                _SlowLayerWeights(
                    attn_norm_w=raw.pop(f"{p}.attention_norm.weight"),
                    wqkv_w=wqkv,
                    q_norm_w=raw.pop(f"{p}.attention.q_norm.weight", None) if cfg.attention_qk_norm else None,
                    k_norm_w=raw.pop(f"{p}.attention.k_norm.weight", None) if cfg.attention_qk_norm else None,
                    wo_w=raw.pop(f"{p}.attention.wo.weight"),
                    ffn_norm_w=raw.pop(f"{p}.ffn_norm.weight"),
                    gate_up_w=gate_up,
                    w2_w=raw.pop(f"{p}.feed_forward.w2.weight"),
                )
            )

        project_in_w = raw.pop("audio_decoder.project_in.weight", None)
        project_in_b = raw.pop("audio_decoder.project_in.bias", None)
        codebook_embeddings_w = raw.pop("audio_decoder.codebook_embeddings.weight")
        fast_embeddings_w = raw.pop("audio_decoder.embeddings.weight")
        fast_norm_w = raw.pop("audio_decoder.norm.weight")
        fast_output_w = raw.pop("audio_decoder.output.weight")

        fast_layers: list[_FastLayerWeights] = []
        for idx in range(cfg.fast_n_layer):
            p = f"audio_decoder.layers.{idx}"
            if f"{p}.attention.wqkv.weight" in raw:
                wqkv = raw.pop(f"{p}.attention.wqkv.weight")
            else:
                wq = raw.pop(f"{p}.attention.wq.weight")
                wk = raw.pop(f"{p}.attention.wk.weight")
                wv = raw.pop(f"{p}.attention.wv.weight")
                wqkv = torch.cat((wq, wk, wv), dim=0).contiguous()
            w1 = raw.pop(f"{p}.feed_forward.w1.weight")
            w3 = raw.pop(f"{p}.feed_forward.w3.weight")
            gate_up = torch.cat((w1, w3), dim=0).contiguous()
            del w1, w3
            fast_layers.append(
                _FastLayerWeights(
                    attn_norm_w=raw.pop(f"{p}.attention_norm.weight"),
                    wqkv_w=wqkv,
                    q_norm_w=raw.pop(f"{p}.attention.q_norm.weight", None) if cfg.fast_qk_norm else None,
                    k_norm_w=raw.pop(f"{p}.attention.k_norm.weight", None) if cfg.fast_qk_norm else None,
                    wo_w=raw.pop(f"{p}.attention.wo.weight"),
                    ffn_norm_w=raw.pop(f"{p}.ffn_norm.weight"),
                    gate_up_w=gate_up,
                    w2_w=raw.pop(f"{p}.feed_forward.w2.weight"),
                )
            )
        raw.clear()

        ref_cache_dir = (Path(cache_dir) / "ref_codes") if cache_dir is not None else None
        runner = cls(
            model_id=model_id,
            cfg=cfg,
            device=dev,
            dtype=dtype,
            encode_fn=encode_fn,
            embed_tokens_w=embed_tokens_w,
            lm_head_w=lm_head_w,
            slow_layers=slow_layers,
            slow_norm_w=slow_norm_w,
            project_in_w=project_in_w,
            project_in_b=project_in_b,
            codebook_embeddings_w=codebook_embeddings_w,
            fast_embeddings_w=fast_embeddings_w,
            fast_layers=fast_layers,
            fast_norm_w=fast_norm_w,
            fast_output_w=fast_output_w,
            codec=codec,
            owns_codec=owns_codec,
            ref_cache=ReferenceCodesCache(ref_cache_dir, max_entries=128),
            max_streams=max_streams,
            max_seq_len=max_seq_len,
            initial_kv_pages=initial_kv_pages,
            prefix_cache_entries=prefix_cache_entries,
            capture_graphs=capture_graphs,
        )
        if start_worker:
            runner.start_worker()
        return runner

    # ------------------------------------------------------------------
    # Prefill & Batched Decode Forward Passes
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def _build_prefill_embeds(
        self,
        token_ids: list[int],
        vq_mask: torch.Tensor | None,
        vq_codes: torch.Tensor | None,
    ) -> torch.Tensor:
        assert self.codebook_offsets is not None
        ids_t = torch.tensor(token_ids, dtype=torch.int64, device=self.device)
        embeds = F.embedding(ids_t, self.embed_tokens_w)
        if vq_mask is not None and vq_codes is not None and vq_codes.numel() > 0:
            mask_gpu = vq_mask.to(device=self.device, dtype=torch.bool)
            if bool(mask_gpu.any()):
                codes_gpu = vq_codes.to(device=self.device, dtype=torch.int64)
                offset_parts = codes_gpu + self.codebook_offsets.unsqueeze(0)
                vq_sum = F.embedding(offset_parts, self.codebook_embeddings_w).sum(dim=1).to(embeds.dtype)
                combined = (embeds[mask_gpu] + vq_sum) * self.vq_scale
                embeds = embeds.clone()
                embeds[mask_gpu] = combined.to(embeds.dtype)
        return embeds

    @torch.inference_mode()
    def _prefill_slot(
        self,
        slot: int,
        start_pos: int,
        embeds: torch.Tensor,
    ) -> torch.Tensor:
        """Run Slow-AR prefill over `embeds [L, dim]` starting at `start_pos`; return last hidden `[1, dim]`."""
        assert self.slow_cos is not None and self.slow_sin is not None
        assert self.kv_pool.k_pool is not None and self.kv_pool.v_pool is not None
        seq_len = int(embeds.shape[0])
        total_len = start_pos + seq_len
        if not self.kv_pool.ensure_slot_tokens(slot, total_len):
            raise EngineOverloadedError("S2-Pro PagedKVPool capacity exhausted during prefill.")

        cfg = self.cfg
        q_size = cfg.n_head * cfg.head_dim
        kv_size = cfg.n_local_heads * cfg.head_dim
        positions = torch.arange(start_pos, total_len, dtype=torch.int32, device=self.device)
        slot_row = self.kv_pool.block_table[slot]
        is_causal_only = start_pos == 0

        h = embeds
        for layer_idx, lw in enumerate(self.slow_layers):
            normed = qwen3_rms_norm(h, lw.attn_norm_w, cfg.norm_eps)
            qkv = F.linear(normed, lw.wqkv_w)
            q, k, v = qkv.split((q_size, kv_size, kv_size), dim=-1)
            q = q.view(seq_len, cfg.n_head, cfg.head_dim)
            k = k.view(seq_len, cfg.n_local_heads, cfg.head_dim)
            v = v.view(seq_len, cfg.n_local_heads, cfg.head_dim).contiguous()
            if lw.q_norm_w is not None and lw.k_norm_w is not None:
                q = qwen3_rms_norm(q, lw.q_norm_w, cfg.norm_eps)
                k = qwen3_rms_norm(k, lw.k_norm_w, cfg.norm_eps)
            q = apply_partial_rope(q, self.slow_cos, self.slow_sin, positions, cfg.head_dim, interleaved=True)
            k = apply_partial_rope(k, self.slow_cos, self.slow_sin, positions, cfg.head_dim, interleaved=True)
            paged_kv_write_prefill(self.kv_pool.k_pool[layer_idx], self.kv_pool.v_pool[layer_idx], k, v, slot_row, start_pos)

            if is_causal_only:
                attn = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k.transpose(0, 1).unsqueeze(0),
                    v.transpose(0, 1).unsqueeze(0),
                    is_causal=True,
                    enable_gqa=(cfg.n_head != cfg.n_local_heads),
                )
            else:
                full_k, full_v = gather_paged_kv(
                    self.kv_pool.k_pool[layer_idx], self.kv_pool.v_pool[layer_idx], slot_row, total_len
                )
                row_idx = torch.arange(start_pos, total_len, device=self.device).unsqueeze(1)
                col_idx = torch.arange(total_len, device=self.device).unsqueeze(0)
                attn_mask = col_idx <= row_idx
                attn = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    full_k.transpose(0, 1).unsqueeze(0),
                    full_v.transpose(0, 1).unsqueeze(0),
                    attn_mask=attn_mask,
                    enable_gqa=(cfg.n_head != cfg.n_local_heads),
                )
            attn_flat = attn.squeeze(0).transpose(0, 1).contiguous().view(seq_len, q_size)
            h = h + F.linear(attn_flat, lw.wo_w)
            ffn_in = qwen3_rms_norm(h, lw.ffn_norm_w, cfg.norm_eps)
            h = h + F.linear(fused_silu_mul(F.linear(ffn_in, lw.gate_up_w)), lw.w2_w)

        last_h = qwen3_rms_norm(h[-1:], self.slow_norm_w, cfg.norm_eps)
        return last_h

    def _sample_and_decode_codebooks(self, last_hidden: torch.Tensor, bsz: int) -> None:
        """Sample semantic token with RAS + rep-penalty and run 10-step Fast-AR codebook tower for `bsz` rows."""
        assert self.ws is not None
        assert self.semantic_bias is not None and self.fast_cos is not None and self.fast_sin is not None
        assert self.fast_pos_table is not None and self.rep_positions is not None
        assert self.top_k_positions is not None and self.ras_range is not None
        ws = self.ws
        cfg = self.cfg

        head_w = self.embed_tokens_w if self.lm_head_w is None else self.lm_head_w
        logits = F.linear(last_hidden, head_w)
        biased_logits = (logits + self.semantic_bias).to(torch.bfloat16).to(torch.float32)

        count = ws.prev_token_count[:bsz]
        idx_base = (count.unsqueeze(1) - self.ras_range.unsqueeze(0)).clamp(min=0)
        last4 = torch.gather(ws.prev_tokens[:bsz], 1, idx_base)
        sorted_last4 = torch.sort(last4, dim=-1).values
        has_dup = (sorted_last4[:, 1:] == sorted_last4[:, :-1]).any(dim=-1)
        use_ras = has_dup & (count >= 4)

        temperature = torch.where(use_ras, ws.ras_temperature[:bsz], ws.temperature[:bsz]).unsqueeze(1)
        top_p = torch.where(use_ras, ws.ras_top_p[:bsz], ws.top_p[:bsz]).unsqueeze(1)

        prev = ws.prev_tokens[:bsz]
        scores = torch.gather(biased_logits, dim=-1, index=prev)
        rep_pen = ws.rep_penalty[:bsz].unsqueeze(1)
        penalized = torch.where(scores < 0.0, scores * rep_pen, scores / rep_pen)
        valid_mask = self.rep_positions.unsqueeze(0) < count.unsqueeze(1)
        scores = torch.where(valid_mask, penalized, scores)
        biased_logits.scatter_(dim=-1, index=prev, src=scores)

        top_k_logits, top_k_indices = torch.topk(biased_logits, S2PRO_GRAPH_TOP_K, dim=-1)
        effective_k = torch.where(
            ws.top_k[:bsz] > 0,
            ws.top_k[:bsz].clamp(max=S2PRO_GRAPH_TOP_K),
            torch.full_like(ws.top_k[:bsz], S2PRO_GRAPH_TOP_K),
        )
        per_k_mask = self.top_k_positions.unsqueeze(0) >= effective_k.unsqueeze(1)
        top_k_logits = top_k_logits.masked_fill(per_k_mask, -float("inf"))

        cum_probs = torch.cumsum(F.softmax(top_k_logits, dim=-1), dim=-1)
        top_p_mask = cum_probs > top_p
        top_p_mask[:, 0] = False
        top_k_logits = top_k_logits.masked_fill(top_p_mask, -float("inf"))
        probs = F.softmax(top_k_logits / temperature.clamp(min=1e-5), dim=-1)
        cdf = torch.cumsum(probs, dim=-1)
        cdf[:, -1] = 1.0
        choice = torch.searchsorted(cdf, ws.uniform_u[:bsz].clamp(min=0.0, max=0.9999999), right=False).clamp(
            max=S2PRO_GRAPH_TOP_K - 1
        )
        semantic_token = top_k_indices.gather(-1, choice).squeeze(-1)

        # Fast-AR 10-step intra-frame tower (step 0 = slow_hidden, steps 1..9 = residual codebooks)
        if self.project_in_w is not None:
            fast_x = F.linear(last_hidden, self.project_in_w, self.project_in_b)
        else:
            fast_x = last_hidden
        self._fast_ar_step(fast_x, bsz, codebook_idx=0)

        is_eos = semantic_token == cfg.eos_token_id
        sem_id = (semantic_token - cfg.semantic_start_token_id).clamp(min=0, max=cfg.codebook_size - 1)
        sem_id = torch.where(is_eos, torch.zeros_like(sem_id), sem_id)
        cb_hidden = F.embedding(sem_id, self.fast_embeddings_w)

        ws.output_codes[:bsz, 0] = semantic_token
        ws.output_codes[:bsz, 1] = sem_id

        for cb_idx in range(1, cfg.num_codebooks):
            fast_out = self._fast_ar_step(cb_hidden, bsz, codebook_idx=cb_idx)
            cb_logits = F.linear(qwen3_rms_norm(fast_out, self.fast_norm_w, cfg.fast_norm_eps), self.fast_output_w)
            cb_tok = torch.argmax(cb_logits[:, : cfg.codebook_size], dim=-1)
            cb_hidden = F.embedding(cb_tok, self.fast_embeddings_w)
            ws.output_codes[:bsz, cb_idx + 1] = cb_tok

        # Advance per-row GPU state in-place for next Slow-AR decode step
        ws.input_ids[:bsz].copy_(semantic_token)
        ws.vq_codes[:bsz].copy_(ws.output_codes[:bsz, 1:])
        ws.vq_mask[:bsz].copy_(~is_eos)

        previous = ws.prev_tokens[:bsz]
        insert_at = count.clamp(max=S2PRO_REP_HISTORY_LEN - 1).unsqueeze(1)
        appended = previous.scatter(1, insert_at, semantic_token.unsqueeze(1))
        shifted = torch.cat((previous[:, 1:], semantic_token.unsqueeze(1)), dim=1)
        updated = torch.where((count >= S2PRO_REP_HISTORY_LEN).unsqueeze(1), shifted, appended)
        ws.prev_tokens[:bsz].copy_(torch.where(is_eos.unsqueeze(1), previous, updated))
        ws.prev_token_count[:bsz].copy_(
            torch.where(is_eos, count, (count + 1).clamp(max=S2PRO_REP_HISTORY_LEN))
        )

    def _fast_ar_step(self, x: torch.Tensor, bsz: int, *, codebook_idx: int) -> torch.Tensor:
        """Run 1 intra-frame step (`codebook_idx in 0..9`) across all 4 Fast-AR layers for `bsz` rows."""
        assert self.ws is not None and self.fast_cos is not None and self.fast_sin is not None
        assert self.fast_pos_table is not None
        ws = self.ws
        cfg = self.cfg
        q_size = cfg.fast_n_head * cfg.fast_head_dim
        kv_size = cfg.fast_n_local_heads * cfg.fast_head_dim
        pos_vec = self.fast_pos_table[codebook_idx].expand(bsz)
        cache_end = codebook_idx + 1

        h = x
        for l_idx, lw in enumerate(self.fast_layers):
            normed = qwen3_rms_norm(h, lw.attn_norm_w, cfg.fast_norm_eps)
            qkv = F.linear(normed, lw.wqkv_w)
            q, k, v = qkv.split((q_size, kv_size, kv_size), dim=-1)
            q = q.view(bsz, cfg.fast_n_head, cfg.fast_head_dim)
            k = k.view(bsz, cfg.fast_n_local_heads, cfg.fast_head_dim)
            v = v.view(bsz, cfg.fast_n_local_heads, cfg.fast_head_dim)
            if lw.q_norm_w is not None and lw.k_norm_w is not None:
                q = qwen3_rms_norm(q, lw.q_norm_w, cfg.fast_norm_eps)
                k = qwen3_rms_norm(k, lw.k_norm_w, cfg.fast_norm_eps)
            q = apply_partial_rope(q, self.fast_cos, self.fast_sin, pos_vec, cfg.fast_head_dim, interleaved=True)
            k = apply_partial_rope(k, self.fast_cos, self.fast_sin, pos_vec, cfg.fast_head_dim, interleaved=True)

            ws.fast_k_cache[l_idx, :bsz, codebook_idx].copy_(k)
            ws.fast_v_cache[l_idx, :bsz, codebook_idx].copy_(v)

            k_ctx = ws.fast_k_cache[l_idx, :bsz, :cache_end]  # [B, L_c, Hkv, D]
            v_ctx = ws.fast_v_cache[l_idx, :bsz, :cache_end]
            attn = F.scaled_dot_product_attention(
                q.unsqueeze(2),  # [B, Hq, 1, D]
                k_ctx.transpose(1, 2),  # [B, Hkv, L_c, D]
                v_ctx.transpose(1, 2),  # [B, Hkv, L_c, D]
                enable_gqa=(cfg.fast_n_head != cfg.fast_n_local_heads),
            )
            h = h + F.linear(attn.squeeze(2).reshape(bsz, q_size), lw.wo_w)
            ffn_in = qwen3_rms_norm(h, lw.ffn_norm_w, cfg.fast_norm_eps)
            h = h + F.linear(fused_silu_mul(F.linear(ffn_in, lw.gate_up_w)), lw.w2_w)
        return h

    def _decode_step_eager(self, bsz: int) -> None:
        """One Slow-AR decode step + Semantic RAS sample + 10-step Fast-AR tower for `bsz` rows."""
        assert self.ws is not None and self.codebook_offsets is not None
        assert self.slow_cos is not None and self.slow_sin is not None
        assert self.kv_pool.k_pool is not None and self.kv_pool.v_pool is not None
        ws = self.ws
        cfg = self.cfg
        q_size = cfg.n_head * cfg.head_dim
        kv_size = cfg.n_local_heads * cfg.head_dim

        slot_ids = ws.slot_ids[:bsz]
        positions = ws.positions[:bsz]
        seq_lens = ws.seq_lens[:bsz]

        text_emb = F.embedding(ws.input_ids[:bsz], self.embed_tokens_w)
        offset_parts = ws.vq_codes[:bsz] + self.codebook_offsets.unsqueeze(0)
        vq_sum = F.embedding(offset_parts, self.codebook_embeddings_w).sum(dim=1).to(text_emb.dtype)
        combined = ((text_emb + vq_sum) * self.vq_scale).to(text_emb.dtype)
        h = torch.where(ws.vq_mask[:bsz].unsqueeze(-1), combined, text_emb)

        for l_idx, lw in enumerate(self.slow_layers):
            normed = qwen3_rms_norm(h, lw.attn_norm_w, cfg.norm_eps)
            qkv = F.linear(normed, lw.wqkv_w)
            q, k, v = qkv.split((q_size, kv_size, kv_size), dim=-1)
            q = q.view(bsz, cfg.n_head, cfg.head_dim)
            k = k.view(bsz, cfg.n_local_heads, cfg.head_dim)
            v = v.view(bsz, cfg.n_local_heads, cfg.head_dim).contiguous()
            if lw.q_norm_w is not None and lw.k_norm_w is not None:
                q = qwen3_rms_norm(q, lw.q_norm_w, cfg.norm_eps)
                k = qwen3_rms_norm(k, lw.k_norm_w, cfg.norm_eps)
            q = apply_partial_rope(q, self.slow_cos, self.slow_sin, positions, cfg.head_dim, interleaved=True)
            k = apply_partial_rope(k, self.slow_cos, self.slow_sin, positions, cfg.head_dim, interleaved=True)

            paged_kv_write_decode(
                self.kv_pool.k_pool[l_idx],
                self.kv_pool.v_pool[l_idx],
                k,
                v,
                self.kv_pool.block_table,
                slot_ids,
                positions,
            )
            attn_out = paged_gqa_decode(
                q,
                self.kv_pool.k_pool[l_idx],
                self.kv_pool.v_pool[l_idx],
                self.kv_pool.block_table,
                slot_ids,
                seq_lens,
                workspace=(ws.splitk_o[:bsz], ws.splitk_lse[:bsz]),
                out=ws.attn_out[:bsz],
            )
            h = h + F.linear(attn_out.view(bsz, q_size), lw.wo_w)
            ffn_in = qwen3_rms_norm(h, lw.ffn_norm_w, cfg.norm_eps)
            h = h + F.linear(fused_silu_mul(F.linear(ffn_in, lw.gate_up_w)), lw.w2_w)

        last_h = qwen3_rms_norm(h, self.slow_norm_w, cfg.norm_eps)
        self._sample_and_decode_codebooks(last_h, bsz)

    @torch.inference_mode()
    def _capture_decode_graphs(self) -> None:
        if self.device.type != "cuda" or self.ws is None:
            return
        self._graphs.clear()
        ws = self.ws
        scratch = self.kv_pool.scratch_slot
        self.kv_pool.ensure_slot_tokens(scratch, PAGE_SIZE)
        buckets = sorted({b for b in (1, 2, 4, 8, 16, self.max_streams) if b <= self.max_streams})
        ws.slot_ids.fill_(scratch)
        ws.positions.fill_(-1)
        ws.seq_lens.zero_()
        ws.vq_mask.zero_()
        ws.prev_token_count.zero_()

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        graph_pool = None
        try:
            with torch.cuda.stream(s):
                for b in buckets:
                    for _ in range(2):
                        self._decode_step_eager(b)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=graph_pool, stream=s):
                        self._decode_step_eager(b)
                    if graph_pool is None:
                        graph_pool = g.pool()
                    self._graphs[b] = g
            torch.cuda.current_stream(self.device).wait_stream(s)
            self._graph_pool_gen = self.kv_pool.generation
        except Exception:
            self._graphs.clear()
        finally:
            self.kv_pool.free_slot(scratch)

    @torch.inference_mode()
    def _run_decode_bucket(self, active_bsz: int) -> None:
        assert self.ws is not None
        if self._graphs and self._graph_pool_gen != self.kv_pool.generation:
            self._capture_decode_graphs()
        if self._graphs:
            bucket = next((b for b in sorted(self._graphs) if b >= active_bsz), None)
            if bucket is not None:
                if bucket > active_bsz:
                    self.ws.slot_ids[active_bsz:bucket].fill_(self.kv_pool.scratch_slot)
                    self.ws.positions[active_bsz:bucket].fill_(-1)
                    self.ws.seq_lens[active_bsz:bucket].zero_()
                    self.ws.vq_mask[active_bsz:bucket].zero_()
                self._graphs[bucket].replay()
                return
        self._decode_step_eager(active_bsz)

    # ------------------------------------------------------------------
    # Continuous-Batching Scheduler Loop
    # ------------------------------------------------------------------

    def _draw_uniform(self, rng: torch.Generator | None) -> float:
        if rng is not None:
            return float(torch.rand((1,), generator=rng, dtype=torch.float32).item())
        return float(torch.rand((1,), dtype=torch.float32).item())

    @torch.inference_mode()
    def _admit_request(self, req: _S2ProRequest, slot: int, row: int) -> _ActiveStream | None:
        assert self.ws is not None
        ws = self.ws
        if req.cancel_event is not None and req.cancel_event.is_set():
            req.done_event.set()
            if req.stream_queue is not None:
                req.stream_queue.put(None)
            return None

        total_prompt = len(req.prefix_ids) + len(req.suffix_ids)
        total_needed = min(self.max_seq_len, total_prompt + req.max_new_tokens + 4)
        if total_prompt + 2 >= self.max_seq_len:
            req.error = ValueError(f"S2-Pro prompt length ({total_prompt}) exceeds max_seq_len ({self.max_seq_len}).")
            req.done_event.set()
            if req.stream_queue is not None:
                req.stream_queue.put(req.error)
            return None

        rng: torch.Generator | None = None
        if req.seed is not None and int(req.seed) >= 0:
            rng = torch.Generator(device="cpu")
            rng.manual_seed(int(req.seed))

        start_pos = 0
        cached = self._prefix_cache.get(req.prefix_key) if (req.prefix_key and self.prefix_cache_entries > 0) else None
        if cached is not None:
            self._prefix_cache.move_to_end(req.prefix_key)  # type: ignore[arg-type]
            if not self.kv_pool.restore_prefix(slot, cached.kv_snap, total_needed):
                return None
            start_pos = cached.prefix_len
        else:
            if not self.kv_pool.ensure_slot_tokens(slot, total_needed):
                return None
            if req.prefix_ids:
                pref_emb = self._build_prefill_embeds(req.prefix_ids, req.prefix_vq_mask, req.prefix_vq_codes)
                self._prefill_slot(slot, 0, pref_emb)
                start_pos = len(req.prefix_ids)
                if req.prefix_key and self.prefix_cache_entries > 0:
                    while len(self._prefix_cache) >= self.prefix_cache_entries:
                        _, evicted = self._prefix_cache.popitem(last=False)
                        self.kv_pool.release_prefix_snapshot(evicted.kv_snap)
                    snap = self.kv_pool.capture_prefix(slot, start_pos)
                    self._prefix_cache[req.prefix_key] = _S2ProPrefixEntry(prefix_len=start_pos, kv_snap=snap)

        suf_emb = self._build_prefill_embeds(req.suffix_ids, None, None)
        last_h = self._prefill_slot(slot, start_pos, suf_emb)
        cur_pos = start_pos + len(req.suffix_ids)

        # Configure workspace row `row` and sample the first frame immediately from prefill `last_h`!
        ws.temperature[row] = float(req.temperature)
        ws.top_p[row] = float(req.top_p)
        ws.top_k[row] = int(req.top_k)
        ws.rep_penalty[row] = float(req.repetition_penalty)
        ws.ras_temperature[row] = 1.0
        ws.ras_top_p[row] = 0.9
        ws.prev_tokens[row].zero_()
        ws.prev_token_count[row] = 0
        ws.uniform_u[row, 0] = self._draw_uniform(rng)

        # Sample step 0 on temporary slice `row:row+1` by running row 0 if row == 0 or swapping
        if row == 0:
            self._sample_and_decode_codebooks(last_h, 1)
            first_out = ws.output_codes[0].detach().cpu()
        else:
            # Save row 0 sampling state, run 1-row sample+fastAR on row 0, copy result into `row`
            saved = (
                ws.temperature[0].clone(),
                ws.top_p[0].clone(),
                ws.top_k[0].clone(),
                ws.rep_penalty[0].clone(),
                ws.prev_tokens[0].clone(),
                ws.prev_token_count[0].clone(),
                ws.input_ids[0].clone(),
                ws.vq_codes[0].clone(),
                ws.vq_mask[0].clone(),
                ws.output_codes[0].clone(),
            )
            ws.temperature[0] = ws.temperature[row]
            ws.top_p[0] = ws.top_p[row]
            ws.top_k[0] = ws.top_k[row]
            ws.rep_penalty[0] = ws.rep_penalty[row]
            ws.prev_tokens[0].zero_()
            ws.prev_token_count[0] = 0
            ws.uniform_u[0, 0] = ws.uniform_u[row, 0]
            self._sample_and_decode_codebooks(last_h, 1)
            first_out = ws.output_codes[0].detach().cpu()
            ws.input_ids[row].copy_(ws.input_ids[0])
            ws.vq_codes[row].copy_(ws.vq_codes[0])
            ws.vq_mask[row].copy_(ws.vq_mask[0])
            ws.prev_tokens[row].copy_(ws.prev_tokens[0])
            ws.prev_token_count[row].copy_(ws.prev_token_count[0])
            (
                ws.temperature[0],
                ws.top_p[0],
                ws.top_k[0],
                ws.rep_penalty[0],
                ws.prev_tokens[0],
                ws.prev_token_count[0],
                ws.input_ids[0],
                ws.vq_codes[0],
                ws.vq_mask[0],
                ws.output_codes[0],
            ) = saved

        stream = _ActiveStream(req=req, slot=slot, pos=cur_pos, rng=rng)
        if int(first_out[0].item()) == self.cfg.eos_token_id or req.max_new_tokens <= 1:
            if int(first_out[0].item()) != self.cfg.eos_token_id:
                stream.frames.append(first_out[1:].clone())
            self._finish_stream(stream)
            return None

        stream.frames.append(first_out[1:].clone())
        self._maybe_emit_stream_chunk(stream, final=False)
        return stream

    def _maybe_emit_stream_chunk(self, stream: _ActiveStream, *, final: bool) -> None:
        q = stream.req.stream_queue
        if q is None:
            return
        total = len(stream.frames)
        unstreamed = total - stream.streamed_count
        stride = stream.req.stream_chunk_frames or (40 if stream.streamed_count == 0 else 45)
        if (not final and unstreamed < stride) or unstreamed <= 0:
            if final:
                q.put(None)
            return
        chunk = torch.stack(stream.frames[stream.streamed_count : total], dim=1)  # [10, T_chunk]
        stream.streamed_count = total
        q.put(chunk)
        if final:
            q.put(None)

    def _finish_stream(self, stream: _ActiveStream) -> None:
        self.kv_pool.free_slot(stream.slot)
        if stream.frames:
            stream.req.result_codes = torch.stack(stream.frames, dim=1)  # [num_codebooks, T]
        else:
            stream.req.result_codes = torch.empty((self.cfg.num_codebooks, 0), dtype=torch.int64)
        self._maybe_emit_stream_chunk(stream, final=True)
        stream.req.done_event.set()

    def _pack_row(self, dst: int, src: int) -> None:
        if dst == src or self.ws is None:
            return
        ws = self.ws
        for buf in (
            ws.slot_ids,
            ws.positions,
            ws.seq_lens,
            ws.input_ids,
            ws.vq_codes,
            ws.vq_mask,
            ws.temperature,
            ws.top_p,
            ws.top_k,
            ws.rep_penalty,
            ws.prev_tokens,
            ws.prev_token_count,
        ):
            buf[dst].copy_(buf[src])

    def _scheduler_loop(self) -> None:
        active: list[_ActiveStream] = []
        free_slots: collections.deque[int] = collections.deque(range(self.max_streams))
        deferred: collections.deque[_S2ProRequest] = collections.deque()

        while not self._stopped:
            if not active and not deferred:
                try:
                    item = self._req_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    break
                deferred.append(item)

            while True:
                try:
                    nxt = self._req_queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    self._stopped = True
                    break
                deferred.append(nxt)
            if self._stopped:
                break

            with self._lifecycle_lock:
                if self._sleeping:
                    time.sleep(0.01)
                    continue

                while deferred and free_slots and len(active) < self.max_streams:
                    req = deferred.popleft()
                    slot = free_slots.popleft()
                    try:
                        admitted = self._admit_request(req, slot, len(active))
                    except BaseException as exc:
                        self.kv_pool.free_slot(slot)
                        free_slots.append(slot)
                        req.error = exc
                        if req.stream_queue is not None:
                            req.stream_queue.put(exc)
                        req.done_event.set()
                        continue
                    if admitted is None:
                        free_slots.append(slot)
                        if not req.done_event.is_set():
                            # KV capacity tight: wait until active stream finishes
                            deferred.appendleft(req)
                            break
                    else:
                        active.append(admitted)

                if not active or self.ws is None:
                    continue

                ws = self.ws
                bsz = len(active)
                can_step = True
                for row, st in enumerate(active):
                    if not self.kv_pool.ensure_slot_tokens(st.slot, st.pos + 1):
                        # Preempt newest stream if KV pool hits ceiling
                        victim = active.pop()
                        self.kv_pool.free_slot(victim.slot)
                        free_slots.append(victim.slot)
                        victim.req.error = EngineOverloadedError("S2-Pro KV cache capacity reached.")
                        if victim.req.stream_queue is not None:
                            victim.req.stream_queue.put(victim.req.error)
                        victim.req.done_event.set()
                        can_step = False
                        break
                    ws.slot_ids[row] = st.slot
                    ws.positions[row] = st.pos
                    ws.seq_lens[row] = st.pos + 1
                    ws.uniform_u[row, 0] = self._draw_uniform(st.rng)

                if not can_step or not active:
                    continue

                bsz = len(active)
                try:
                    self._run_decode_bucket(bsz)
                except BaseException as exc:
                    for st in active:
                        self.kv_pool.free_slot(st.slot)
                        free_slots.append(st.slot)
                        st.req.error = exc
                        if st.req.stream_queue is not None:
                            st.req.stream_queue.put(exc)
                        st.req.done_event.set()
                    active.clear()
                    continue
                step_out = ws.output_codes[:bsz].detach().cpu()

                survivors: list[tuple[int, _ActiveStream]] = []
                for row, st in enumerate(active):
                    st.pos += 1
                    sem_tok = int(step_out[row, 0].item())
                    cancelled = st.req.cancel_event is not None and st.req.cancel_event.is_set()
                    if cancelled:
                        self.kv_pool.free_slot(st.slot)
                        free_slots.append(st.slot)
                        if st.req.stream_queue is not None:
                            st.req.stream_queue.put(None)
                        st.req.done_event.set()
                        continue
                    if sem_tok == self.cfg.eos_token_id:
                        free_slots.append(st.slot)
                        self._finish_stream(st)
                        continue
                    st.frames.append(step_out[row, 1:].clone())
                    self._maybe_emit_stream_chunk(st, final=False)
                    if len(st.frames) >= st.req.max_new_tokens or (st.pos + 1) >= self.max_seq_len:
                        free_slots.append(st.slot)
                        self._finish_stream(st)
                        continue
                    survivors.append((row, st))

                new_active: list[_ActiveStream] = []
                for new_row, (old_row, st) in enumerate(survivors):
                    self._pack_row(new_row, old_row)
                    new_active.append(st)
                active = new_active

    # ------------------------------------------------------------------
    # Reference Encoding & Public Synthesis API
    # ------------------------------------------------------------------

    def _encode_references(
        self,
        references: list[tuple[Path | bytes, str]] | None,
    ) -> list[tuple[torch.Tensor, str]]:
        if not references:
            return []
        encoded: list[tuple[torch.Tensor, str]] = []
        for src, ref_text in references:
            if isinstance(src, Path):
                raw_bytes = src.read_bytes()
            elif isinstance(src, (bytes, bytearray)):
                raw_bytes = bytes(src)
            else:
                raw_bytes = Path(str(src)).read_bytes()
            digest = hashlib.sha256(raw_bytes).hexdigest()
            cached = self.ref_cache.get(digest)
            if cached is None:
                mono = decode_audio_bytes_mono(raw_bytes, target_sr=SAMPLE_RATE)
                wav_t = torch.from_numpy(mono).to(device=self.device, dtype=torch.float32).view(1, -1)
                with torch.inference_mode(), self._codec_lock:
                    prev_tf32 = torch.backends.cudnn.allow_tf32
                    torch.backends.cudnn.allow_tf32 = False
                    try:
                        indices = self.codec.encode(wav_t)
                    finally:
                        torch.backends.cudnn.allow_tf32 = prev_tf32
                cached = indices[0].detach().to(device="cpu", dtype=torch.int64).contiguous()
                if cached.shape[0] > self.cfg.num_codebooks:
                    cached = cached[: self.cfg.num_codebooks]
                self.ref_cache.put(digest, cached)
            encoded.append((cached, str(ref_text or "")))
        return encoded

    def _decode_codes_to_audio(self, codes_10_by_t: torch.Tensor) -> np.ndarray:
        if codes_10_by_t.ndim != 2 or codes_10_by_t.shape[1] == 0:
            return np.zeros((0,), dtype=np.float32)
        with torch.inference_mode(), self._codec_lock:
            codes_dev = codes_10_by_t.to(device=self.device, dtype=torch.int64).unsqueeze(0)
            audio = self.codec.decode(codes_dev)
            return audio[0].detach().to(dtype=torch.float32, device="cpu").numpy()

    def _submit_request(
        self,
        *,
        text: str,
        references: list[tuple[Path | bytes, str]] | None,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        repetition_penalty: float,
        seed: int | None,
        stream_queue: queue.Queue[torch.Tensor | BaseException | None] | None,
        cancel_event: threading.Event | None,
        stream_chunk_frames: int | None = None,
    ) -> _S2ProRequest:
        clean = str(text or "")
        if not clean.strip():
            raise ValueError("input text must not be empty")
        eff_top_k = validate_s2pro_top_k(top_k)
        if self._req_queue.qsize() >= self.max_pending_requests:
            raise EngineOverloadedError("S2-Pro request queue is full; retry shortly.")
        if self._sleeping:
            self.wake_up()
        self.start_worker()

        enc_refs = self._encode_references(references)
        prefix_key, prefix_ids, prefix_vq_mask, prefix_vq_codes, suffix_ids = build_s2pro_prompt_segments(
            self.encode_fn,
            text=clean,
            references=enc_refs,
            semantic_start_id=self.cfg.semantic_start_token_id,
            num_codebooks=self.cfg.num_codebooks,
        )
        capped_new = max(1, min(int(max_new_tokens or 1024), 4096))
        req = _S2ProRequest(
            prefix_key=prefix_key,
            prefix_ids=prefix_ids,
            prefix_vq_mask=prefix_vq_mask,
            prefix_vq_codes=prefix_vq_codes,
            suffix_ids=suffix_ids,
            max_new_tokens=capped_new,
            temperature=max(1e-5, float(temperature)),
            top_p=min(1.0, max(1e-3, float(top_p))),
            top_k=eff_top_k,
            repetition_penalty=max(1.0, float(repetition_penalty)),
            seed=int(seed) if (seed is not None and int(seed) >= 0) else None,
            stream_queue=stream_queue,
            stream_chunk_frames=stream_chunk_frames,
            cancel_event=cancel_event,
        )
        self._req_queue.put(req)
        return req

    def synthesize_wav(
        self,
        *,
        text: str,
        references: list[tuple[Path | bytes, str]] | None = None,
        max_new_tokens: int = 1024,
        temperature: float = 0.8,
        top_p: float = 0.8,
        top_k: int = 30,
        repetition_penalty: float = 1.1,
        seed: int | None = None,
        response_format: str = "wav",
        cancel_event: threading.Event | None = None,
    ) -> bytes:
        with self._state_lock:
            self._active_count += 1
        try:
            req = self._submit_request(
                text=text,
                references=references,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                seed=seed,
                stream_queue=None,
                cancel_event=cancel_event,
            )
            req.done_event.wait()
            if req.error is not None:
                raise req.error
            if req.result_codes is None or req.result_codes.shape[1] == 0:
                return b""
            samples = self._decode_codes_to_audio(req.result_codes)
            if samples.size == 0:
                return b""
            fmt = str(response_format or "wav").strip().lower()
            if fmt == "pcm":
                pcm16 = np.clip(samples * 32767.0, -32768.0, 32767.0).astype("<i2")
                return pcm16.tobytes()
            if fmt == "pcm16_wav":
                return encode_pcm16_wav(samples, SAMPLE_RATE)
            return encode_float32_wav(samples, SAMPLE_RATE)
        finally:
            with self._state_lock:
                self._active_count -= 1

    def synthesize_stream(
        self,
        *,
        text: str,
        references: list[tuple[Path | bytes, str]] | None = None,
        max_new_tokens: int = 1024,
        temperature: float = 0.8,
        top_p: float = 0.8,
        top_k: int = 30,
        repetition_penalty: float = 1.1,
        seed: int | None = None,
        overlap_tokens: int = 20,
        crossfade_samples: int = 512,
        stream_chunk_frames: int | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield float32 `44.1 kHz` waveform chunks as Fast-AR code chunks arrive (causal overlap-crossfade)."""
        stream_q: queue.Queue[torch.Tensor | BaseException | None] = queue.Queue()
        if stream_chunk_frames is not None and stream_chunk_frames < 1:
            raise ValueError("stream_chunk_frames must be positive")
        completed = False
        with self._state_lock:
            self._active_count += 1
        try:
            self._submit_request(
                text=text,
                references=references,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                seed=seed,
                stream_queue=stream_q,
                stream_chunk_frames=stream_chunk_frames,
                cancel_event=cancel_event,
            )
            retained: torch.Tensor | None = None
            prev_tail: np.ndarray | None = None
            while True:
                item = stream_q.get()
                if item is None:
                    completed = True
                    if prev_tail is not None and prev_tail.size > 0:
                        yield prev_tail
                    break
                if isinstance(item, BaseException):
                    raise item
                ctx_frames = 0
                if retained is not None and retained.shape[1] > 0:
                    window = torch.cat((retained, item), dim=1)
                    ctx_frames = int(retained.shape[1])
                else:
                    window = item
                wav = self._decode_codes_to_audio(window)
                drop_samples = ctx_frames * FRAME_LENGTH
                fresh = wav[drop_samples:] if drop_samples < wav.shape[0] else np.zeros((0,), dtype=np.float32)
                if overlap_tokens > 0:
                    retained = window[:, -overlap_tokens:].clone()
                if fresh.size == 0:
                    continue
                if prev_tail is not None and prev_tail.size > 0:
                    # Blend the same time interval re-decoded with new context.
                    # Consuming the start of fresh would lose samples at every boundary.
                    xf = min(crossfade_samples, prev_tail.size, drop_samples)
                    if xf > 0:
                        alpha = np.linspace(0.0, 1.0, xf, endpoint=False, dtype=np.float32)
                        blended = prev_tail[-xf:] * (1.0 - alpha) + wav[drop_samples - xf : drop_samples] * alpha
                        head = np.concatenate((prev_tail[:-xf], blended), axis=0) if prev_tail.size > xf else blended
                        if head.size > 0:
                            yield head
                    else:
                        yield prev_tail
                if crossfade_samples > 0 and fresh.size > crossfade_samples:
                    emit, prev_tail = fresh[:-crossfade_samples], fresh[-crossfade_samples:]
                    if emit.size > 0:
                        yield emit
                else:
                    prev_tail = fresh
        finally:
            if not completed and cancel_event is not None:
                cancel_event.set()
            with self._state_lock:
                self._active_count -= 1


__all__ = [
    "DEFAULT_S2PRO_MODEL_ID",
    "S2PRO_GRAPH_TOP_K",
    "S2ProEngineConfig",
    "S2ProModelRunner",
    "build_s2pro_prompt_segments",
    "validate_s2pro_top_k",
]
