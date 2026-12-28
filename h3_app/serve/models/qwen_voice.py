"""Zero-`transformers` / zero-`qwen_tts` Qwen3-TTS 12Hz 1.7B VoiceDesign runner (`h3_app.serve.models.qwen_voice`).

Implements `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` natively on PyTorch + Triton + Rust `tokenizers`:
- Pure-`tokenizers` BPE construction (`vocab.json` + `merges.txt` + `tokenizer_config.json`).
- 28-layer Qwen3 Talker (`hidden = 2048`, `16` Q / `8` KV × `128`, QK-RMSNorm, 1D/3D-collapsed RoPE `theta = 1e6`)
  on Copy-on-Write `PagedKVPool` (`PAGE_SIZE = 64`) with `VoiceInstructPrefixCache` sharing `(instruct, language)` prefixes.
- 5-layer 15-step `CodePredictor` (`hidden = 1024`, `16` Q / `8` KV × `128`, `small_to_mtp_projection` `2048 -> 1024`)
  with bucketed CUDA graphs across `{1, 2, 4, 8, 16}` concurrent streams.
- Exact `Qwen12HzSpeechDecoder` (`24 kHz` PCM16 WAV) skipping all 225 unused Mimi encoder tensors.
- `<0.2s` pinned-RAM `sleep()` & `wake_up()`.
"""

from __future__ import annotations

import base64
import collections
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import queue
import threading
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from h3_app.serve.codecs.modded_dac import encode_pcm16_wav
from h3_app.serve.codecs.qwen_12hz import QWEN_TTS_SAMPLE_RATE, Qwen12HzSpeechDecoder
from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.kernels import (
    HAS_TRITON,
    PAGE_SIZE,
    apply_neox_rope,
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

DEFAULT_QWEN_VOICE_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"

QWEN2_PRETOKENIZE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def build_qwen3_tts_tokenizer(model_dir: Path) -> Callable[[str], list[int]]:
    """Construct a bit-exact Qwen2/Qwen3 BPE tokenizer from `vocab.json` + `merges.txt` + `tokenizer_config.json`."""
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

    folder = Path(model_dir)
    tok_json = folder / "tokenizer.json"
    if tok_json.is_file():
        tok = Tokenizer.from_file(str(tok_json))
        return lambda s: list(tok.encode(s, add_special_tokens=False).ids)

    tok = Tokenizer(models.BPE.from_file(str(folder / "vocab.json"), str(folder / "merges.txt")))
    tok.normalizer = normalizers.NFC()  # type: ignore[assignment]
    tok.pre_tokenizer = pre_tokenizers.Sequence(  # type: ignore[assignment]
        [
            pre_tokenizers.Split(Regex(QWEN2_PRETOKENIZE_REGEX), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()  # type: ignore[assignment]
    tc_path = folder / "tokenizer_config.json"
    if tc_path.is_file():
        tc = json.loads(tc_path.read_text(encoding="utf-8"))
        specials: list[AddedToken] = []
        regulars: list[AddedToken] = []
        for _tid_str, info in sorted((tc.get("added_tokens_decoder") or {}).items(), key=lambda kv: int(kv[0])):
            at = AddedToken(
                info["content"],
                single_word=bool(info.get("single_word", False)),
                lstrip=bool(info.get("lstrip", False)),
                rstrip=bool(info.get("rstrip", False)),
                normalized=bool(info.get("normalized", False)),
                special=bool(info.get("special", False)),
            )
            (specials if info.get("special") else regulars).append(at)
        if specials:
            tok.add_special_tokens(specials)
        if regulars:
            tok.add_tokens(regulars)
    return lambda s: list(tok.encode(s, add_special_tokens=False).ids)


@dataclass(frozen=True)
class QwenVoiceConfig:
    im_start_token_id: int = 151644
    im_end_token_id: int = 151645
    assistant_token_id: int = 77091
    tts_pad_token_id: int = 151671
    tts_bos_token_id: int = 151672
    tts_eos_token_id: int = 151673

    text_vocab_size: int = 151936
    talker_vocab_size: int = 3072
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 32768
    num_code_groups: int = 16

    codec_pad_id: int = 2148
    codec_bos_id: int = 2149
    codec_eos_token_id: int = 2150
    codec_think_id: int = 2154
    codec_nothink_id: int = 2155
    codec_think_bos_id: int = 2156
    codec_think_eos_id: int = 2157
    codec_language_id: dict[str, int] = field(default_factory=dict)

    cp_vocab_size: int = 2048
    cp_hidden_size: int = 1024
    cp_intermediate_size: int = 3072
    cp_num_layers: int = 5
    cp_num_heads: int = 16
    cp_num_kv_heads: int = 8
    cp_head_dim: int = 128
    cp_rms_norm_eps: float = 1e-6
    cp_rope_theta: float = 1_000_000.0

    default_temperature: float = 0.9
    default_top_k: int = 50
    default_top_p: float = 1.0
    default_rep_penalty: float = 1.05
    subtalker_temperature: float = 0.9
    subtalker_top_k: int = 50
    subtalker_top_p: float = 1.0

    @classmethod
    def from_dir(cls, model_dir: Path) -> "QwenVoiceConfig":
        folder = Path(model_dir)
        raw = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        tc = raw.get("talker_config") or {}
        cpc = tc.get("code_predictor_config") or {}
        gen: dict[str, Any] = {}
        gen_path = folder / "generation_config.json"
        if gen_path.is_file():
            try:
                gen = json.loads(gen_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                gen = {}
        lang_map = {str(k).lower(): int(v) for k, v in (tc.get("codec_language_id") or {}).items()}
        return cls(
            im_start_token_id=int(raw.get("im_start_token_id", 151644)),
            im_end_token_id=int(raw.get("im_end_token_id", 151645)),
            assistant_token_id=int(raw.get("assistant_token_id", 77091)),
            tts_pad_token_id=int(raw.get("tts_pad_token_id", 151671)),
            tts_bos_token_id=int(raw.get("tts_bos_token_id", 151672)),
            tts_eos_token_id=int(raw.get("tts_eos_token_id", 151673)),
            text_vocab_size=int(tc.get("text_vocab_size", 151936)),
            talker_vocab_size=int(tc.get("vocab_size", 3072)),
            hidden_size=int(tc.get("hidden_size", 2048)),
            intermediate_size=int(tc.get("intermediate_size", 6144)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 28)),
            num_attention_heads=int(tc.get("num_attention_heads", 16)),
            num_key_value_heads=int(tc.get("num_key_value_heads", 8)),
            head_dim=int(tc.get("head_dim", 128)),
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            rope_theta=float(tc.get("rope_theta", 1_000_000.0)),
            max_position_embeddings=int(tc.get("max_position_embeddings", 32768)),
            num_code_groups=int(tc.get("num_code_groups", 16)),
            codec_pad_id=int(tc.get("codec_pad_id", 2148)),
            codec_bos_id=int(tc.get("codec_bos_id", 2149)),
            codec_eos_token_id=int(tc.get("codec_eos_token_id", 2150)),
            codec_think_id=int(tc.get("codec_think_id", 2154)),
            codec_nothink_id=int(tc.get("codec_nothink_id", 2155)),
            codec_think_bos_id=int(tc.get("codec_think_bos_id", 2156)),
            codec_think_eos_id=int(tc.get("codec_think_eos_id", 2157)),
            codec_language_id=lang_map,
            cp_vocab_size=int(cpc.get("vocab_size", 2048)),
            cp_hidden_size=int(cpc.get("hidden_size", 1024)),
            cp_intermediate_size=int(cpc.get("intermediate_size", 3072)),
            cp_num_layers=int(cpc.get("num_hidden_layers", 5)),
            cp_num_heads=int(cpc.get("num_attention_heads", 16)),
            cp_num_kv_heads=int(cpc.get("num_key_value_heads", 8)),
            cp_head_dim=int(cpc.get("head_dim", 128)),
            cp_rms_norm_eps=float(cpc.get("rms_norm_eps", 1e-6)),
            cp_rope_theta=float(cpc.get("rope_theta", 1_000_000.0)),
            default_temperature=float(gen.get("temperature", 0.9)),
            default_top_k=int(gen.get("top_k", 50)),
            default_top_p=float(gen.get("top_p", 1.0)),
            default_rep_penalty=float(gen.get("repetition_penalty", 1.05)),
            subtalker_temperature=float(gen.get("subtalker_temperature", 0.9)),
            subtalker_top_k=int(gen.get("subtalker_top_k", 50)),
            subtalker_top_p=float(gen.get("subtalker_top_p", 1.0)),
        )


@dataclass
class _QwenAttnLayerWeights:
    in_norm_w: torch.Tensor
    qkv_w: torch.Tensor
    q_norm_w: torch.Tensor
    k_norm_w: torch.Tensor
    o_w: torch.Tensor
    post_norm_w: torch.Tensor
    gate_up_w: torch.Tensor
    down_w: torch.Tensor


@dataclass
class _QwenPrefixEntry:
    prefix_len: int
    kv_snap: PrefixKVSnapshot


@dataclass
class _QwenVoiceRequest:
    prefix_key: str | None
    prefix_embeds_fn: Callable[[], torch.Tensor]
    suffix_embeds_fn: Callable[[], torch.Tensor]
    max_new_tokens: int
    temperature: float
    top_k: int
    top_p: float
    repetition_penalty: float
    seed: int | None
    cancel_event: threading.Event | None = None
    done_event: threading.Event = field(default_factory=threading.Event)
    result_codes: torch.Tensor | None = None  # [T, 16] int64 CPU
    error: BaseException | None = None


@dataclass
class _ActiveVoiceStream:
    req: _QwenVoiceRequest
    slot: int
    pos: int
    step_idx: int
    rng: torch.Generator | None
    next_embed: torch.Tensor  # [1, hidden_size] on device
    c0_history: list[int] = field(default_factory=list)
    frames: list[torch.Tensor] = field(default_factory=list)


class _QwenVoiceWorkspace:
    def __init__(self, cfg: QwenVoiceConfig, max_batch: int, scratch_slot: int, device: torch.device, dtype: torch.dtype):
        self.max_batch = max_batch
        self.scratch_slot = scratch_slot
        self.slot_ids = torch.full((max_batch,), scratch_slot, dtype=torch.int32, device=device)
        self.positions = torch.full((max_batch,), -1, dtype=torch.int32, device=device)
        self.seq_lens = torch.zeros((max_batch,), dtype=torch.int32, device=device)
        self.in_embeds = torch.zeros((max_batch, cfg.hidden_size), dtype=dtype, device=device)
        self.last_hidden = torch.zeros((max_batch, cfg.hidden_size), dtype=dtype, device=device)
        self.attn_out = torch.empty((max_batch, cfg.num_attention_heads, cfg.head_dim), dtype=dtype, device=device)
        self.splitk_o = torch.empty((max_batch, cfg.num_attention_heads, 16, cfg.head_dim), dtype=torch.float32, device=device)
        self.splitk_lse = torch.empty((max_batch, cfg.num_attention_heads, 16), dtype=torch.float32, device=device)

        cp_max_seq = cfg.num_code_groups + 2
        self.cp_k_cache = torch.zeros(
            (cfg.cp_num_layers, max_batch, cp_max_seq, cfg.cp_num_kv_heads, cfg.cp_head_dim),
            dtype=dtype,
            device=device,
        )
        self.cp_v_cache = torch.zeros_like(self.cp_k_cache)


def _sample_topk_topp_logits(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    uniform_u: float,
) -> int:
    """Sample 1 token ID from 1D `logits [V]` using exact `(temperature, top_k, top_p)` warpers."""
    if temperature <= 1e-5:
        return int(torch.argmax(logits).item())
    scores = logits.float() / float(temperature)
    vocab = int(scores.shape[-1])
    if 0 < top_k < vocab:
        kth = torch.topk(scores, int(top_k), dim=-1).values[-1]
        scores = scores.masked_fill(scores < kth, -float("inf"))
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scores, descending=True, dim=-1)
        probs_sorted = F.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs_sorted, dim=-1)
        mask = cum > float(top_p)
        mask[0] = False
        sorted_logits = sorted_logits.masked_fill(mask, -float("inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        cdf = torch.cumsum(probs, dim=-1)
        cdf[-1] = 1.0
        u = torch.tensor(min(max(uniform_u, 0.0), 0.9999999), dtype=torch.float32, device=scores.device)
        choice = int(torch.searchsorted(cdf, u, right=False).clamp(max=vocab - 1).item())
        return int(sorted_idx[choice].item())
    probs = F.softmax(scores, dim=-1)
    cdf = torch.cumsum(probs, dim=-1)
    cdf[-1] = 1.0
    u = torch.tensor(min(max(uniform_u, 0.0), 0.9999999), dtype=torch.float32, device=scores.device)
    return int(torch.searchsorted(cdf, u, right=False).clamp(max=vocab - 1).item())


class QwenVoiceDesignRunner:
    """Unified continuous-batched Qwen3-TTS 12Hz VoiceDesign runner on `h3-serve`."""

    def __init__(
        self,
        *,
        model_id: str,
        cfg: QwenVoiceConfig,
        device: torch.device,
        dtype: torch.dtype,
        encode_fn: Callable[[str], list[int]],
        text_embedding_w: torch.Tensor,
        codec_embedding_w: torch.Tensor,
        tp_fc1_w: torch.Tensor,
        tp_fc1_b: torch.Tensor,
        tp_fc2_w: torch.Tensor,
        tp_fc2_b: torch.Tensor,
        talker_layers: list[_QwenAttnLayerWeights],
        talker_norm_w: torch.Tensor,
        codec_head_w: torch.Tensor,
        cp_proj_w: torch.Tensor,
        cp_proj_b: torch.Tensor,
        cp_codec_embeds: list[torch.Tensor],
        cp_lm_heads: list[torch.Tensor],
        cp_layers: list[_QwenAttnLayerWeights],
        cp_norm_w: torch.Tensor,
        speech_decoder: Qwen12HzSpeechDecoder,
        max_streams: int = 16,
        max_seq_len: int = 8192,
        initial_kv_pages: int = 128,
        prefix_cache_entries: int = 16,
        capture_graphs: bool = True,
    ) -> None:
        self.model_id = str(model_id)
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.encode_fn = encode_fn

        self.text_embedding_w = text_embedding_w
        self.codec_embedding_w = codec_embedding_w
        self.tp_fc1_w = tp_fc1_w
        self.tp_fc1_b = tp_fc1_b
        self.tp_fc2_w = tp_fc2_w
        self.tp_fc2_b = tp_fc2_b
        self.talker_layers = talker_layers
        self.talker_norm_w = talker_norm_w
        self.codec_head_w = codec_head_w

        self.cp_proj_w = cp_proj_w
        self.cp_proj_b = cp_proj_b
        self.cp_codec_embeds = cp_codec_embeds
        self.cp_lm_heads = cp_lm_heads
        self.cp_layers = cp_layers
        self.cp_norm_w = cp_norm_w
        self.speech_decoder = speech_decoder

        self.max_streams = max(1, int(max_streams))
        self.max_seq_len = max(512, min(int(max_seq_len), cfg.max_position_embeddings))
        self.initial_kv_pages = max(16, int(initial_kv_pages))
        self.prefix_cache_entries = max(0, int(prefix_cache_entries))
        self.max_pending_requests = max(self.max_streams * 4, 64)
        self._capture_graphs_enabled = bool(capture_graphs and device.type == "cuda" and HAS_TRITON)

        self.talker_cos: torch.Tensor | None = None
        self.talker_sin: torch.Tensor | None = None
        self.cp_cos: torch.Tensor | None = None
        self.cp_sin: torch.Tensor | None = None
        self._tts_bos_emb: torch.Tensor | None = None
        self._tts_eos_emb: torch.Tensor | None = None
        self._tts_pad_emb: torch.Tensor | None = None
        self._rebuild_runtime_constants()

        self.kv_pool = PagedKVPool(
            num_layers=cfg.num_hidden_layers,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            max_streams=self.max_streams,
            max_context_tokens=self.max_seq_len,
            initial_pages=self.initial_kv_pages,
            device=device,
            dtype=dtype,
            reserve_scratch_slot=True,
        )
        self.ws: _QwenVoiceWorkspace | None = _QwenVoiceWorkspace(
            cfg, self.max_streams, self.kv_pool.scratch_slot, device, dtype
        )
        self._graphs: dict[int, Any] = {}
        self._graph_pool_gen = -1

        self._prefix_cache: collections.OrderedDict[str, _QwenPrefixEntry] = collections.OrderedDict()
        self.kv_pool.set_evict_callback(self._evict_oldest_prefix_entry)
        self._req_queue: queue.Queue[_QwenVoiceRequest | None] = queue.Queue()
        self._state_lock = threading.Lock()
        self._lifecycle_lock = threading.RLock()
        self._decoder_lock = threading.Lock()
        self._sleeping = False
        self._stopped = False
        self._active_count = 0
        self._worker_thread: threading.Thread | None = None

        if self._capture_graphs_enabled:
            self._capture_talker_graphs()

    def _project_text_ids(self, ids_1d: torch.Tensor) -> torch.Tensor:
        raw = F.embedding(ids_1d, self.text_embedding_w)
        h = F.silu(F.linear(raw, self.tp_fc1_w, self.tp_fc1_b))
        return F.linear(h, self.tp_fc2_w, self.tp_fc2_b)

    def _rebuild_runtime_constants(self) -> None:
        cfg = self.cfg
        self.talker_cos, self.talker_sin = build_rope_cache(
            self.max_seq_len + 64, cfg.head_dim, cfg.rope_theta, self.device, dtype=torch.float32
        )
        self.cp_cos, self.cp_sin = build_rope_cache(
            cfg.num_code_groups + 4, cfg.cp_head_dim, cfg.cp_rope_theta, self.device, dtype=torch.float32
        )
        with torch.inference_mode():
            special_ids = torch.tensor(
                [cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id],
                dtype=torch.int64,
                device=self.device,
            )
            proj = self._project_text_ids(special_ids)
            self._tts_bos_emb = proj[0:1].contiguous()
            self._tts_eos_emb = proj[1:2].contiguous()
            self._tts_pad_emb = proj[2:3].contiguous()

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
        # ~3.4 GiB BF16 Talker+CodePredictor + ~0.4 GiB 12Hz SpeechDecoder + ~1.0 GiB KV/workspace
        return 4.8 * 1024.0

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
            name=f"h3-serve-qwen-voice-{self.model_id}",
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

    def _evict_oldest_prefix_entry(self) -> bool:
        if not self._prefix_cache:
            return False
        _, entry = self._prefix_cache.popitem(last=False)
        self.kv_pool.release_prefix_snapshot(entry.kv_snap)
        return True

    def _clear_prefix_cache(self) -> None:
        while self._evict_oldest_prefix_entry():
            pass

    def _weight_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            (self, "text_embedding_w"),
            (self, "codec_embedding_w"),
            (self, "tp_fc1_w"),
            (self, "tp_fc1_b"),
            (self, "tp_fc2_w"),
            (self, "tp_fc2_b"),
            (self, "talker_norm_w"),
            (self, "codec_head_w"),
            (self, "cp_proj_w"),
            (self, "cp_proj_b"),
            (self, "cp_norm_w"),
            *self.speech_decoder.weight_refs(),
        ]
        for lw in [*self.talker_layers, *self.cp_layers]:
            refs.extend(
                (lw, a) for a in ("in_norm_w", "qkv_w", "q_norm_w", "k_norm_w", "o_w", "post_norm_w", "gate_up_w", "down_w")
            )
        return refs

    def sleep(self) -> None:
        with self._lifecycle_lock:
            if self._sleeping:
                return
            if self.active_requests > 0:
                raise RuntimeError("Cannot sleep QwenVoiceDesignRunner while requests are active.")
            self._clear_prefix_cache()
            self._graphs.clear()
            self.ws = None
            self.kv_pool.drop_all()
            for attr in ("talker_cos", "talker_sin", "cp_cos", "cp_sin", "_tts_bos_emb", "_tts_eos_emb", "_tts_pad_emb"):
                setattr(self, attr, None)
            cpu = torch.device("cpu")
            pin = self.device.type == "cuda"
            self.cp_codec_embeds = [
                t.detach().to(cpu, copy=True).pin_memory() if pin else t.detach().to(cpu, copy=True)
                for t in self.cp_codec_embeds
            ]
            self.cp_lm_heads = [
                t.detach().to(cpu, copy=True).pin_memory() if pin else t.detach().to(cpu, copy=True)
                for t in self.cp_lm_heads
            ]
            self.speech_decoder.offload_lists_to_cpu(pin=pin)
            offload_tensor_refs_to_cpu(self._weight_refs(), self.device, pin=True)
            self._sleeping = True

    def wake_up(self) -> None:
        with self._lifecycle_lock:
            if not self._sleeping:
                return
            nb = self.device.type == "cuda"
            restore_tensor_refs_to_device(self._weight_refs(), self.device)
            self.cp_codec_embeds = [t.to(self.device, non_blocking=nb) for t in self.cp_codec_embeds]
            self.cp_lm_heads = [t.to(self.device, non_blocking=nb) for t in self.cp_lm_heads]
            self.speech_decoder.restore_lists_to_device(self.device)
            self.speech_decoder._rebuild_rope(512)
            if nb:
                torch.cuda.synchronize(self.device)
            self._rebuild_runtime_constants()
            self.kv_pool.restore_initial(self.device)
            self.ws = _QwenVoiceWorkspace(
                self.cfg, self.max_streams, self.kv_pool.scratch_slot, self.device, self.dtype
            )
            if self._capture_graphs_enabled:
                self._capture_talker_graphs()
            self._sleeping = False

    # ------------------------------------------------------------------
    # Checkpoint Loading
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        model_id: str = DEFAULT_QWEN_VOICE_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        max_streams: int = 16,
        max_seq_len: int = 8192,
        initial_kv_pages: int = 128,
        prefix_cache_entries: int = 16,
        capture_graphs: bool = True,
        start_worker: bool = True,
        encode_fn: Callable[[str], list[int]] | None = None,
        speech_decoder: Qwen12HzSpeechDecoder | None = None,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "QwenVoiceDesignRunner":
        folder = Path(model_dir).resolve()
        dev = torch.device(device)
        if dtype is None:
            if dev.type == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32

        cfg = QwenVoiceConfig.from_dir(folder)
        if encode_fn is None:
            encode_fn = build_qwen3_tts_tokenizer(folder)

        stamp("DMA-streaming Qwen3-TTS Talker + CodePredictor + 12Hz SpeechDecoder")
        with PinnedBulkLoader(dev) as bulk:
            raw = bulk.load_all_from_dir(
                folder,
                dtype_for=lambda _n, src_dt: dtype if src_dt.is_floating_point else src_dt,
            )
            s_dec = (
                speech_decoder
                if speech_decoder is not None
                else Qwen12HzSpeechDecoder.load(folder / "speech_tokenizer", device=dev, dtype=dtype, bulk=bulk)
            )

        text_embedding_w = raw.pop("talker.model.text_embedding.weight")
        codec_embedding_w = raw.pop("talker.model.codec_embedding.weight")
        tp_fc1_w = raw.pop("talker.text_projection.linear_fc1.weight")
        tp_fc1_b = raw.pop("talker.text_projection.linear_fc1.bias")
        tp_fc2_w = raw.pop("talker.text_projection.linear_fc2.weight")
        tp_fc2_b = raw.pop("talker.text_projection.linear_fc2.bias")
        talker_norm_w = raw.pop("talker.model.norm.weight")
        codec_head_w = raw.pop("talker.codec_head.weight")

        def _pop_attn_layer(pfx: str) -> _QwenAttnLayerWeights:
            qw = raw.pop(f"{pfx}.self_attn.q_proj.weight")
            kw = raw.pop(f"{pfx}.self_attn.k_proj.weight")
            vw = raw.pop(f"{pfx}.self_attn.v_proj.weight")
            gw = raw.pop(f"{pfx}.mlp.gate_proj.weight")
            uw = raw.pop(f"{pfx}.mlp.up_proj.weight")
            return _QwenAttnLayerWeights(
                in_norm_w=raw.pop(f"{pfx}.input_layernorm.weight"),
                qkv_w=torch.cat((qw, kw, vw), dim=0).contiguous(),
                q_norm_w=raw.pop(f"{pfx}.self_attn.q_norm.weight"),
                k_norm_w=raw.pop(f"{pfx}.self_attn.k_norm.weight"),
                o_w=raw.pop(f"{pfx}.self_attn.o_proj.weight"),
                post_norm_w=raw.pop(f"{pfx}.post_attention_layernorm.weight"),
                gate_up_w=torch.cat((gw, uw), dim=0).contiguous(),
                down_w=raw.pop(f"{pfx}.mlp.down_proj.weight"),
            )

        talker_layers = [_pop_attn_layer(f"talker.model.layers.{i}") for i in range(cfg.num_hidden_layers)]

        cp_proj_w = raw.pop("talker.code_predictor.small_to_mtp_projection.weight")
        cp_proj_b = raw.pop("talker.code_predictor.small_to_mtp_projection.bias")
        n_sub = cfg.num_code_groups - 1
        cp_codec_embeds = [raw.pop(f"talker.code_predictor.model.codec_embedding.{j}.weight") for j in range(n_sub)]
        cp_lm_heads = [raw.pop(f"talker.code_predictor.lm_head.{j}.weight") for j in range(n_sub)]
        cp_layers = [_pop_attn_layer(f"talker.code_predictor.model.layers.{l}") for l in range(cfg.cp_num_layers)]
        cp_norm_w = raw.pop("talker.code_predictor.model.norm.weight")
        raw.clear()

        runner = cls(
            model_id=model_id,
            cfg=cfg,
            device=dev,
            dtype=dtype,
            encode_fn=encode_fn,
            text_embedding_w=text_embedding_w,
            codec_embedding_w=codec_embedding_w,
            tp_fc1_w=tp_fc1_w,
            tp_fc1_b=tp_fc1_b,
            tp_fc2_w=tp_fc2_w,
            tp_fc2_b=tp_fc2_b,
            talker_layers=talker_layers,
            talker_norm_w=talker_norm_w,
            codec_head_w=codec_head_w,
            cp_proj_w=cp_proj_w,
            cp_proj_b=cp_proj_b,
            cp_codec_embeds=cp_codec_embeds,
            cp_lm_heads=cp_lm_heads,
            cp_layers=cp_layers,
            cp_norm_w=cp_norm_w,
            speech_decoder=s_dec,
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
    # Exact VoiceDesign Prompt Embedding Builder & Forward Passes
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def build_voice_design_embeddings(
        self,
        *,
        text: str,
        instruct: str,
        language: str,
    ) -> tuple[str, torch.Tensor, torch.Tensor]:
        """Build `(prefix_key, prefix_embeds [L_pref, 2048], suffix_embeds [L_suf, 2048])` matching `qwen-tts==0.1.1`."""
        assert self._tts_bos_emb is not None and self._tts_eos_emb is not None and self._tts_pad_emb is not None
        cfg = self.cfg
        lang_clean = str(language or "auto").strip().lower()
        if lang_clean != "auto" and lang_clean not in cfg.codec_language_id:
            raise ValueError(f"Unsupported Qwen3-TTS VoiceDesign language: {language!r}")

        assistant_ids = self.encode_fn(f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n")
        if len(assistant_ids) >= 9:
            role_ids = assistant_ids[:3]
            body_ids = assistant_ids[3:-5]
        else:
            # Fallback for synthetic test tokenizers that emit compact sequences
            role_ids = assistant_ids[: min(3, len(assistant_ids))]
            body_ids = self.encode_fn(text)

        prefix_parts: list[torch.Tensor] = []
        inst_clean = str(instruct or "")
        if inst_clean:
            inst_ids = self.encode_fn(f"<|im_start|>user\n{inst_clean}<|im_end|>\n")
            prefix_parts.append(self._project_text_ids(torch.tensor(inst_ids, dtype=torch.int64, device=self.device)))

        prefix_parts.append(self._project_text_ids(torch.tensor(role_ids, dtype=torch.int64, device=self.device)))

        if lang_clean == "auto":
            codec_tags = [
                cfg.codec_nothink_id,
                cfg.codec_think_bos_id,
                cfg.codec_think_eos_id,
                cfg.codec_pad_id,
                cfg.codec_bos_id,
            ]
        else:
            codec_tags = [
                cfg.codec_think_id,
                cfg.codec_think_bos_id,
                cfg.codec_language_id[lang_clean],
                cfg.codec_think_eos_id,
                cfg.codec_pad_id,
                cfg.codec_bos_id,
            ]

        c_embs = F.embedding(torch.tensor(codec_tags, dtype=torch.int64, device=self.device), self.codec_embedding_w)
        n_tags_head = len(codec_tags) - 1  # K - 1
        text_tag_head = torch.cat(
            (self._tts_pad_emb.expand(n_tags_head - 1, -1), self._tts_bos_emb),
            dim=0,
        )
        prefix_parts.append((text_tag_head + c_embs[:-1]).to(self.dtype))
        prefix_embeds = torch.cat(prefix_parts, dim=0).contiguous()

        body_proj = self._project_text_ids(torch.tensor(body_ids, dtype=torch.int64, device=self.device))
        body_with_eos = torch.cat((body_proj, self._tts_eos_emb), dim=0)
        pad_codec_emb = F.embedding(
            torch.tensor([cfg.codec_pad_id], dtype=torch.int64, device=self.device),
            self.codec_embedding_w,
        ).expand(body_with_eos.shape[0], -1)
        h_body = (body_with_eos + pad_codec_emb).to(self.dtype)
        h_bos = (self._tts_pad_emb + c_embs[-1:]).to(self.dtype)
        suffix_embeds = torch.cat((h_body, h_bos), dim=0).contiguous()

        prefix_key = hashlib.sha256(f"{lang_clean}|{inst_clean}".encode("utf-8")).hexdigest()[:24]
        return prefix_key, prefix_embeds, suffix_embeds

    @torch.inference_mode()
    def _prefill_talker_slot(self, slot: int, start_pos: int, embeds: torch.Tensor) -> torch.Tensor:
        assert self.talker_cos is not None and self.talker_sin is not None
        assert self.kv_pool.k_pool is not None and self.kv_pool.v_pool is not None
        seq_len = int(embeds.shape[0])
        total_len = start_pos + seq_len
        if not self.kv_pool.ensure_slot_tokens(slot, total_len):
            raise EngineOverloadedError("QwenVoiceDesign PagedKVPool exhausted during prefill.")

        cfg = self.cfg
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        positions = torch.arange(start_pos, total_len, dtype=torch.int32, device=self.device)
        slot_row = self.kv_pool.block_table[slot]
        is_causal_only = start_pos == 0

        h = embeds
        for l_idx, lw in enumerate(self.talker_layers):
            normed = qwen3_rms_norm(h, lw.in_norm_w, cfg.rms_norm_eps)
            q, k, v = F.linear(normed, lw.qkv_w).split((q_dim, kv_dim, kv_dim), dim=-1)
            q = qwen3_rms_norm(q.view(seq_len, cfg.num_attention_heads, cfg.head_dim), lw.q_norm_w, cfg.rms_norm_eps)
            k = qwen3_rms_norm(k.view(seq_len, cfg.num_key_value_heads, cfg.head_dim), lw.k_norm_w, cfg.rms_norm_eps)
            v = v.view(seq_len, cfg.num_key_value_heads, cfg.head_dim).contiguous()
            q, k = apply_neox_rope(q, k, self.talker_cos, self.talker_sin, positions)
            paged_kv_write_prefill(self.kv_pool.k_pool[l_idx], self.kv_pool.v_pool[l_idx], k, v, slot_row, start_pos)

            if is_causal_only:
                attn = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k.transpose(0, 1).unsqueeze(0),
                    v.transpose(0, 1).unsqueeze(0),
                    is_causal=True,
                    enable_gqa=(cfg.num_attention_heads != cfg.num_key_value_heads),
                )
            else:
                full_k, full_v = gather_paged_kv(
                    self.kv_pool.k_pool[l_idx], self.kv_pool.v_pool[l_idx], slot_row, total_len
                )
                row_idx = torch.arange(start_pos, total_len, device=self.device).unsqueeze(1)
                col_idx = torch.arange(total_len, device=self.device).unsqueeze(0)
                attn = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    full_k.transpose(0, 1).unsqueeze(0),
                    full_v.transpose(0, 1).unsqueeze(0),
                    attn_mask=(col_idx <= row_idx),
                    enable_gqa=(cfg.num_attention_heads != cfg.num_key_value_heads),
                )
            h = h + F.linear(attn.squeeze(0).transpose(0, 1).reshape(seq_len, q_dim), lw.o_w)
            ffn_in = qwen3_rms_norm(h, lw.post_norm_w, cfg.rms_norm_eps)
            h = h + F.linear(fused_silu_mul(F.linear(ffn_in, lw.gate_up_w)), lw.down_w)

        return qwen3_rms_norm(h[-1:], self.talker_norm_w, cfg.rms_norm_eps)

    def _talker_decode_eager(self, bsz: int) -> None:
        assert self.ws is not None and self.talker_cos is not None and self.talker_sin is not None
        assert self.kv_pool.k_pool is not None and self.kv_pool.v_pool is not None
        ws = self.ws
        cfg = self.cfg
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        slot_ids = ws.slot_ids[:bsz]
        positions = ws.positions[:bsz]
        seq_lens = ws.seq_lens[:bsz]

        h = ws.in_embeds[:bsz]
        for l_idx, lw in enumerate(self.talker_layers):
            normed = qwen3_rms_norm(h, lw.in_norm_w, cfg.rms_norm_eps)
            q, k, v = F.linear(normed, lw.qkv_w).split((q_dim, kv_dim, kv_dim), dim=-1)
            q = qwen3_rms_norm(q.view(bsz, cfg.num_attention_heads, cfg.head_dim), lw.q_norm_w, cfg.rms_norm_eps)
            k = qwen3_rms_norm(k.view(bsz, cfg.num_key_value_heads, cfg.head_dim), lw.k_norm_w, cfg.rms_norm_eps)
            v = v.view(bsz, cfg.num_key_value_heads, cfg.head_dim).contiguous()
            q, k = apply_neox_rope(q, k, self.talker_cos, self.talker_sin, positions)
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
            h = h + F.linear(attn_out.view(bsz, q_dim), lw.o_w)
            ffn_in = qwen3_rms_norm(h, lw.post_norm_w, cfg.rms_norm_eps)
            h = h + F.linear(fused_silu_mul(F.linear(ffn_in, lw.gate_up_w)), lw.down_w)

        ws.last_hidden[:bsz].copy_(qwen3_rms_norm(h, self.talker_norm_w, cfg.rms_norm_eps))

    @torch.inference_mode()
    def _capture_talker_graphs(self) -> None:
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
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        pool = None
        try:
            with torch.cuda.stream(s):
                for b in buckets:
                    for _ in range(2):
                        self._talker_decode_eager(b)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool, stream=s):
                        self._talker_decode_eager(b)
                    if pool is None:
                        pool = g.pool()
                    self._graphs[b] = g
            torch.cuda.current_stream(self.device).wait_stream(s)
            self._graph_pool_gen = self.kv_pool.generation
        except Exception:
            self._graphs.clear()
        finally:
            self.kv_pool.free_slot(scratch)

    @torch.inference_mode()
    def _run_talker_decode_bucket(self, bsz: int) -> None:
        assert self.ws is not None
        if self._graphs and self._graph_pool_gen != self.kv_pool.generation:
            self._capture_talker_graphs()
        if self._graphs:
            bucket = next((b for b in sorted(self._graphs) if b >= bsz), None)
            if bucket is not None:
                if bucket > bsz:
                    self.ws.slot_ids[bsz:bucket].fill_(self.kv_pool.scratch_slot)
                    self.ws.positions[bsz:bucket].fill_(-1)
                    self.ws.seq_lens[bsz:bucket].zero_()
                self._graphs[bucket].replay()
                return
        self._talker_decode_eager(bsz)

    def _sample_talker_c0(
        self,
        past_hidden_1d: torch.Tensor,
        *,
        c0_history: list[int],
        step_idx: int,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        rng: torch.Generator | None,
    ) -> int:
        cfg = self.cfg
        logits = F.linear(past_hidden_1d.unsqueeze(0), self.codec_head_w).squeeze(0).float()
        if c0_history and repetition_penalty != 1.0:
            hist_idx = torch.tensor(c0_history, dtype=torch.int64, device=self.device)
            sc = logits.gather(0, hist_idx)
            sc = torch.where(sc < 0.0, sc * float(repetition_penalty), sc / float(repetition_penalty))
            logits.scatter_(0, hist_idx, sc)
        if step_idx < 2:
            logits[cfg.codec_eos_token_id] = -float("inf")
        # Suppress all control tokens [cp_vocab_size .. talker_vocab_size) except `codec_eos_token_id`
        eos_val = float(logits[cfg.codec_eos_token_id].item())
        logits[cfg.cp_vocab_size :] = -float("inf")
        if step_idx >= 2:
            logits[cfg.codec_eos_token_id] = eos_val

        u = float(torch.rand((1,), generator=rng, dtype=torch.float32).item()) if rng is not None else float(torch.rand((1,)).item())
        return _sample_topk_topp_logits(logits, temperature=temperature, top_k=top_k, top_p=top_p, uniform_u=u)

    @torch.inference_mode()
    def _predict_subtalker_15_batched(
        self,
        past_hiddens: torch.Tensor,  # [B, 2048]
        c0_tokens: torch.Tensor,  # [B] int64
        rngs: list[torch.Generator | None],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the 15-step `CodePredictor` across `B` active streams; return `(frames [B, 16] CPU, next_embeds [B, 2048] GPU)`."""
        assert self.ws is not None and self.cp_cos is not None and self.cp_sin is not None
        assert self._tts_pad_emb is not None
        ws = self.ws
        cfg = self.cfg
        bsz = int(past_hiddens.shape[0])
        q_dim = cfg.cp_num_heads * cfg.cp_head_dim
        kv_dim = cfg.cp_num_kv_heads * cfg.cp_head_dim
        n_sub = cfg.num_code_groups - 1  # 15

        c0_emb = F.embedding(c0_tokens, self.codec_embedding_w)  # [B, 2048]
        embed_sum = c0_emb.clone()

        # Sub-step 0: 2-token prefill `[past_hidden, c0_emb]` at positions `[0, 1]`
        prefill_2 = torch.stack((past_hiddens, c0_emb), dim=1)  # [B, 2, 2048]
        x = F.linear(prefill_2, self.cp_proj_w, self.cp_proj_b)  # [B, 2, 1024]
        pos_01 = torch.tensor([0, 1], dtype=torch.int32, device=self.device).unsqueeze(0).expand(bsz, 2).reshape(-1)

        for l_idx, lw in enumerate(self.cp_layers):
            normed = qwen3_rms_norm(x.reshape(bsz * 2, cfg.cp_hidden_size), lw.in_norm_w, cfg.cp_rms_norm_eps)
            q, k, v = F.linear(normed, lw.qkv_w).split((q_dim, kv_dim, kv_dim), dim=-1)
            q = qwen3_rms_norm(q.view(bsz * 2, cfg.cp_num_heads, cfg.cp_head_dim), lw.q_norm_w, cfg.cp_rms_norm_eps)
            k = qwen3_rms_norm(k.view(bsz * 2, cfg.cp_num_kv_heads, cfg.cp_head_dim), lw.k_norm_w, cfg.cp_rms_norm_eps)
            q, k = apply_neox_rope(q, k, self.cp_cos, self.cp_sin, pos_01)
            q4 = q.view(bsz, 2, cfg.cp_num_heads, cfg.cp_head_dim).transpose(1, 2)
            k4 = k.view(bsz, 2, cfg.cp_num_kv_heads, cfg.cp_head_dim)
            v4 = v.view(bsz, 2, cfg.cp_num_kv_heads, cfg.cp_head_dim)
            ws.cp_k_cache[l_idx, :bsz, :2].copy_(k4)
            ws.cp_v_cache[l_idx, :bsz, :2].copy_(v4)
            attn = F.scaled_dot_product_attention(
                q4,
                k4.transpose(1, 2),
                v4.transpose(1, 2),
                is_causal=True,
                enable_gqa=(cfg.cp_num_heads != cfg.cp_num_kv_heads),
            )
            x = x + F.linear(attn.transpose(1, 2).reshape(bsz, 2, q_dim), lw.o_w)
            fn = qwen3_rms_norm(x.reshape(bsz * 2, cfg.cp_hidden_size), lw.post_norm_w, cfg.cp_rms_norm_eps).view(
                bsz, 2, cfg.cp_hidden_size
            )
            x = x + F.linear(fused_silu_mul(F.linear(fn, lw.gate_up_w)), lw.down_w)

        h_last = qwen3_rms_norm(x[:, -1, :], self.cp_norm_w, cfg.cp_rms_norm_eps)
        all_codes = [c0_tokens.detach().cpu()]

        def _sample_cp_step(h_step: torch.Tensor, head_w: torch.Tensor) -> torch.Tensor:
            logits_b = F.linear(h_step, head_w)  # [B, 2048]
            picked: list[int] = []
            for b in range(bsz):
                g = rngs[b]
                u = float(torch.rand((1,), generator=g, dtype=torch.float32).item()) if g is not None else float(torch.rand((1,)).item())
                picked.append(
                    _sample_topk_topp_logits(
                        logits_b[b],
                        temperature=cfg.subtalker_temperature,
                        top_k=cfg.subtalker_top_k,
                        top_p=cfg.subtalker_top_p,
                        uniform_u=u,
                    )
                )
            return torch.tensor(picked, dtype=torch.int64, device=self.device)

        cur_tok = _sample_cp_step(h_last, self.cp_lm_heads[0])
        all_codes.append(cur_tok.detach().cpu())

        # Sub-steps `s = 1 .. n_sub - 1`: 1-token decode at position `pos_idx = s + 1`
        for s in range(1, n_sub):
            e_s = F.embedding(cur_tok, self.cp_codec_embeds[s - 1])  # [B, 2048]
            embed_sum = embed_sum + e_s
            xs = F.linear(e_s, self.cp_proj_w, self.cp_proj_b)  # [B, 1024]
            pos_idx = s + 1
            pos_vec = torch.full((bsz,), pos_idx, dtype=torch.int32, device=self.device)
            cache_end = pos_idx + 1
            for l_idx, lw in enumerate(self.cp_layers):
                normed = qwen3_rms_norm(xs, lw.in_norm_w, cfg.cp_rms_norm_eps)
                q, k, v = F.linear(normed, lw.qkv_w).split((q_dim, kv_dim, kv_dim), dim=-1)
                q = qwen3_rms_norm(q.view(bsz, cfg.cp_num_heads, cfg.cp_head_dim), lw.q_norm_w, cfg.cp_rms_norm_eps)
                k = qwen3_rms_norm(k.view(bsz, cfg.cp_num_kv_heads, cfg.cp_head_dim), lw.k_norm_w, cfg.cp_rms_norm_eps)
                v = v.view(bsz, cfg.cp_num_kv_heads, cfg.cp_head_dim)
                q, k = apply_neox_rope(q, k, self.cp_cos, self.cp_sin, pos_vec)
                ws.cp_k_cache[l_idx, :bsz, pos_idx].copy_(k)
                ws.cp_v_cache[l_idx, :bsz, pos_idx].copy_(v)
                k_ctx = ws.cp_k_cache[l_idx, :bsz, :cache_end]
                v_ctx = ws.cp_v_cache[l_idx, :bsz, :cache_end]
                attn = F.scaled_dot_product_attention(
                    q.unsqueeze(2),
                    k_ctx.transpose(1, 2),
                    v_ctx.transpose(1, 2),
                    enable_gqa=(cfg.cp_num_heads != cfg.cp_num_kv_heads),
                )
                xs = xs + F.linear(attn.squeeze(2).reshape(bsz, q_dim), lw.o_w)
                fn = qwen3_rms_norm(xs, lw.post_norm_w, cfg.cp_rms_norm_eps)
                xs = xs + F.linear(fused_silu_mul(F.linear(fn, lw.gate_up_w)), lw.down_w)
            hs = qwen3_rms_norm(xs, self.cp_norm_w, cfg.cp_rms_norm_eps)
            cur_tok = _sample_cp_step(hs, self.cp_lm_heads[s])
            all_codes.append(cur_tok.detach().cpu())

        if n_sub > 0:
            embed_sum = embed_sum + F.embedding(cur_tok, self.cp_codec_embeds[n_sub - 1])
        next_embeds = (embed_sum + self._tts_pad_emb).to(self.dtype).contiguous()
        frames_cpu = torch.stack(all_codes, dim=1).contiguous()  # [B, 16]
        return frames_cpu, next_embeds

    # ------------------------------------------------------------------
    # Continuous-Batching Scheduler Loop
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def _admit_request(self, req: _QwenVoiceRequest, slot: int) -> _ActiveVoiceStream | None:
        if req.cancel_event is not None and req.cancel_event.is_set():
            req.done_event.set()
            return None

        pref_emb = req.prefix_embeds_fn()
        suf_emb = req.suffix_embeds_fn()
        total_prompt = int(pref_emb.shape[0] + suf_emb.shape[0])
        total_needed = min(self.max_seq_len, total_prompt + req.max_new_tokens + 4)
        if total_prompt + 4 >= self.max_seq_len:
            req.error = ValueError(f"Qwen3-TTS prompt ({total_prompt}) exceeds max_seq_len ({self.max_seq_len}).")
            req.done_event.set()
            return None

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
            if pref_emb.shape[0] > 0:
                self._prefill_talker_slot(slot, 0, pref_emb)
                start_pos = int(pref_emb.shape[0])
                if req.prefix_key and self.prefix_cache_entries > 0:
                    while len(self._prefix_cache) >= self.prefix_cache_entries:
                        _, evicted = self._prefix_cache.popitem(last=False)
                        self.kv_pool.release_prefix_snapshot(evicted.kv_snap)
                    snap = self.kv_pool.capture_prefix(slot, start_pos)
                    self._prefix_cache[req.prefix_key] = _QwenPrefixEntry(prefix_len=start_pos, kv_snap=snap)

        last_h = self._prefill_talker_slot(slot, start_pos, suf_emb)  # [1, 2048]
        cur_pos = start_pos + int(suf_emb.shape[0])

        rng: torch.Generator | None = None
        if req.seed is not None and int(req.seed) >= 0:
            rng = torch.Generator(device="cpu")
            rng.manual_seed(int(req.seed))

        c0_history: list[int] = []
        c0 = self._sample_talker_c0(
            last_h[0],
            c0_history=c0_history,
            step_idx=0,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            repetition_penalty=req.repetition_penalty,
            rng=rng,
        )
        c0_history.append(c0)
        if c0 == self.cfg.codec_eos_token_id:
            self.kv_pool.free_slot(slot)
            req.result_codes = torch.empty((0, self.cfg.num_code_groups), dtype=torch.int64)
            req.done_event.set()
            return None

        frames_cpu, next_emb = self._predict_subtalker_15_batched(
            last_h, torch.tensor([c0], dtype=torch.int64, device=self.device), [rng]
        )
        if req.max_new_tokens <= 1:
            self.kv_pool.free_slot(slot)
            req.result_codes = frames_cpu
            req.done_event.set()
            return None

        return _ActiveVoiceStream(
            req=req,
            slot=slot,
            pos=cur_pos,
            step_idx=1,
            rng=rng,
            next_embed=next_emb,
            c0_history=c0_history,
            frames=[frames_cpu[0]],
        )

    def _scheduler_loop(self) -> None:
        active: list[_ActiveVoiceStream] = []
        free_slots: collections.deque[int] = collections.deque(range(self.max_streams))
        deferred: collections.deque[_QwenVoiceRequest] = collections.deque()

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
                        st = self._admit_request(req, slot)
                    except BaseException as exc:
                        self.kv_pool.free_slot(slot)
                        free_slots.append(slot)
                        req.error = exc
                        req.done_event.set()
                        continue
                    if st is None:
                        free_slots.append(slot)
                        if not req.done_event.is_set():
                            deferred.appendleft(req)
                            break
                    else:
                        active.append(st)

                if not active or self.ws is None:
                    continue

                ws = self.ws
                bsz = len(active)
                can_step = True
                for row, st in enumerate(active):
                    if not self.kv_pool.ensure_slot_tokens(st.slot, st.pos + 1):
                        victim = active.pop()
                        self.kv_pool.free_slot(victim.slot)
                        free_slots.append(victim.slot)
                        victim.req.error = EngineOverloadedError("QwenVoiceDesign KV pool exhausted.")
                        victim.req.done_event.set()
                        can_step = False
                        break
                    ws.slot_ids[row] = st.slot
                    ws.positions[row] = st.pos
                    ws.seq_lens[row] = st.pos + 1
                    ws.in_embeds[row].copy_(st.next_embed[0])

                if not can_step or not active:
                    continue

                bsz = len(active)
                try:
                    self._run_talker_decode_bucket(bsz)
                    h_batch = ws.last_hidden[:bsz].clone()
                    continuing: list[_ActiveVoiceStream] = []
                    cont_h: list[torch.Tensor] = []
                    cont_c0: list[int] = []
                    cont_rngs: list[torch.Generator | None] = []

                    for row, st in enumerate(active):
                        st.pos += 1
                        if st.req.cancel_event is not None and st.req.cancel_event.is_set():
                            self.kv_pool.free_slot(st.slot)
                            free_slots.append(st.slot)
                            st.req.done_event.set()
                            continue
                        c0 = self._sample_talker_c0(
                            h_batch[row],
                            c0_history=st.c0_history,
                            step_idx=st.step_idx,
                            temperature=st.req.temperature,
                            top_k=st.req.top_k,
                            top_p=st.req.top_p,
                            repetition_penalty=st.req.repetition_penalty,
                            rng=st.rng,
                        )
                        st.c0_history.append(c0)
                        st.step_idx += 1
                        if c0 == self.cfg.codec_eos_token_id:
                            self.kv_pool.free_slot(st.slot)
                            free_slots.append(st.slot)
                            st.req.result_codes = (
                                torch.stack(st.frames, dim=0)
                                if st.frames
                                else torch.empty((0, self.cfg.num_code_groups), dtype=torch.int64)
                            )
                            st.req.done_event.set()
                            continue
                        continuing.append(st)
                        cont_h.append(h_batch[row])
                        cont_c0.append(c0)
                        cont_rngs.append(st.rng)

                    if continuing:
                        frames_b, next_embs_b = self._predict_subtalker_15_batched(
                            torch.stack(cont_h, dim=0),
                            torch.tensor(cont_c0, dtype=torch.int64, device=self.device),
                            cont_rngs,
                        )
                        next_active: list[_ActiveVoiceStream] = []
                        for idx, st in enumerate(continuing):
                            st.frames.append(frames_b[idx])
                            st.next_embed = next_embs_b[idx : idx + 1]
                            if len(st.frames) >= st.req.max_new_tokens or (st.pos + 1) >= self.max_seq_len:
                                self.kv_pool.free_slot(st.slot)
                                free_slots.append(st.slot)
                                st.req.result_codes = torch.stack(st.frames, dim=0)
                                st.req.done_event.set()
                            else:
                                next_active.append(st)
                        active = next_active
                    else:
                        active = []
                except BaseException as exc:
                    for st in active:
                        self.kv_pool.free_slot(st.slot)
                        free_slots.append(st.slot)
                        st.req.error = exc
                        st.req.done_event.set()
                    active.clear()

    # ------------------------------------------------------------------
    # Public & HTTP Synthesis APIs
    # ------------------------------------------------------------------

    def design_voice(
        self,
        *,
        text: str,
        instruct: str,
        language: str = "Auto",
        max_new_tokens: int = 4096,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
        seed: int | None = None,
        cancel_event: threading.Event | None = None,
    ) -> bytes:
        """Synthesize a designed voice reference clip and return `24 kHz` PCM16 WAV bytes."""
        wavs = self.design_voice_batch(
            [{"text": text, "instruct": instruct, "language": language, "seed": seed}],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            cancel_event=cancel_event,
        )
        return wavs[0]

    def design_voice_batch(
        self,
        items: list[dict[str, Any]],
        *,
        max_new_tokens: int = 4096,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[bytes]:
        if not items:
            return []
        if self._req_queue.qsize() + len(items) > self.max_pending_requests:
            raise EngineOverloadedError("QwenVoiceDesign queue is full; retry shortly.")
        if self._sleeping:
            self.wake_up()
        self.start_worker()

        cfg = self.cfg
        eff_temp = float(cfg.default_temperature if temperature is None else temperature)
        eff_k = int(cfg.default_top_k if top_k is None else top_k)
        eff_p = float(cfg.default_top_p if top_p is None else top_p)
        eff_rep = float(cfg.default_rep_penalty if repetition_penalty is None else repetition_penalty)
        capped_toks = max(2, min(int(max_new_tokens or 4096), 8192))

        with self._state_lock:
            self._active_count += len(items)
        try:
            reqs: list[_QwenVoiceRequest] = []
            for item in items:
                txt = str(item.get("text") or item.get("input") or "").strip()
                inst = str(item.get("instruct") or item.get("description") or item.get("voice_description") or "").strip()
                lang = str(item.get("language") or "Auto").strip()
                if not txt:
                    raise ValueError("VoiceDesign preview text must not be empty.")
                raw_seed = item.get("seed")
                s_val = int(raw_seed) if (raw_seed is not None and int(raw_seed) >= 0) else None
                pkey, p_emb, s_emb = self.build_voice_design_embeddings(text=txt, instruct=inst, language=lang)
                r = _QwenVoiceRequest(
                    prefix_key=pkey,
                    prefix_embeds_fn=(lambda pe=p_emb: pe),
                    suffix_embeds_fn=(lambda se=s_emb: se),
                    max_new_tokens=capped_toks,
                    temperature=eff_temp,
                    top_k=eff_k,
                    top_p=eff_p,
                    repetition_penalty=eff_rep,
                    seed=s_val,
                    cancel_event=cancel_event,
                )
                reqs.append(r)
                self._req_queue.put(r)

            codes_list: list[torch.Tensor] = []
            for r in reqs:
                r.done_event.wait()
                if r.error is not None:
                    raise r.error
                codes_list.append(
                    r.result_codes
                    if r.result_codes is not None
                    else torch.empty((0, cfg.num_code_groups), dtype=torch.int64)
                )

            with self._decoder_lock:
                wav_tensors = self.speech_decoder.chunked_decode(codes_list)

            out_wavs: list[bytes] = []
            for wt in wav_tensors:
                if wt.numel() == 0:
                    out_wavs.append(b"")
                else:
                    out_wavs.append(encode_pcm16_wav(wt.numpy(), self.speech_decoder.sample_rate))
            return out_wavs
        finally:
            with self._state_lock:
                self._active_count -= len(items)

    def design_voice_http(self, *, body: dict[str, Any], cancel_event: threading.Event | None = None) -> bytes | dict[str, Any]:
        raw_items = body.get("items")
        max_new = int(body.get("max_new_tokens") or 4096)
        temp = float(body["temperature"]) if body.get("temperature") is not None else None
        top_k = int(body["top_k"]) if body.get("top_k") is not None else None
        top_p = float(body["top_p"]) if body.get("top_p") is not None else None
        rep = float(body["repetition_penalty"]) if body.get("repetition_penalty") is not None else None

        if isinstance(raw_items, list):
            # Batch mode (used by `h3_app/voice_design.py:generate_references`)
            results: list[dict[str, Any]] = []
            valid_indices: list[int] = []
            valid_items: list[dict[str, Any]] = []
            for idx, it in enumerate(raw_items):
                if not isinstance(it, dict):
                    results.append({"audio_base64": "", "error": "Invalid item"})
                    continue
                valid_indices.append(idx)
                valid_items.append(it)
                results.append({"audio_base64": "", "error": ""})
            if valid_items:
                try:
                    wavs = self.design_voice_batch(
                        valid_items,
                        max_new_tokens=max_new,
                        temperature=temp,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=rep,
                        cancel_event=cancel_event,
                    )
                    for idx, wav_b in zip(valid_indices, wavs):
                        if wav_b:
                            results[idx] = {
                                "audio_base64": base64.b64encode(wav_b).decode("ascii"),
                                "sample_rate": QWEN_TTS_SAMPLE_RATE,
                                "error": "",
                            }
                        else:
                            results[idx] = {"audio_base64": "", "error": "Qwen VoiceDesign returned no audio."}
                except Exception as exc:
                    # Fallback per-item isolation so one bad item never kills siblings
                    for idx, it in zip(valid_indices, valid_items):
                        try:
                            wb = self.design_voice_batch([it], max_new_tokens=max_new, cancel_event=cancel_event)[0]
                            results[idx] = {
                                "audio_base64": base64.b64encode(wb).decode("ascii") if wb else "",
                                "sample_rate": QWEN_TTS_SAMPLE_RATE,
                                "error": "" if wb else "Qwen VoiceDesign returned no audio.",
                            }
                        except Exception as sub_exc:
                            results[idx] = {"audio_base64": "", "error": str(sub_exc) or str(exc)}
            return {"items": results}

        txt = str(body.get("text") or body.get("input") or "")
        inst = str(body.get("instruct") or body.get("description") or body.get("voice_description") or "")
        lang = str(body.get("language") or "Auto")
        raw_seed = body.get("seed")
        seed = int(raw_seed) if (raw_seed is not None and int(raw_seed) >= 0) else None
        wav_bytes = self.design_voice(
            text=txt,
            instruct=inst,
            language=lang,
            max_new_tokens=max_new,
            temperature=temp,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=rep,
            seed=seed,
            cancel_event=cancel_event,
        )
        if str(body.get("response_format") or "wav").strip().lower() == "json":
            return {
                "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                "sample_rate": QWEN_TTS_SAMPLE_RATE,
            }
        return wav_bytes

    def synthesize_speech_http(
        self,
        *,
        body: dict[str, Any],
        references: list[tuple[Path | bytes, str]] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> bytes:
        del references
        res = self.design_voice_http(body={**body, "response_format": "wav"}, cancel_event=cancel_event)
        return res if isinstance(res, bytes) else b""


__all__ = [
    "DEFAULT_QWEN_VOICE_MODEL_ID",
    "QWEN2_PRETOKENIZE_REGEX",
    "QwenVoiceConfig",
    "QwenVoiceDesignRunner",
    "build_qwen3_tts_tokenizer",
]
