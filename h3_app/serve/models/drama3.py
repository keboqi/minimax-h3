"""Unified Drama 3 runner on `h3-serve` (`PagedKVPool` Copy-on-Write prefixes + `<0.6s` Pinned-RAM Sleep/Wake)."""

from __future__ import annotations

import collections
import concurrent.futures
from contextlib import nullcontext
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Callable

import torch
import torch.nn.functional as F

from h3_app.serve.codecs.modded_dac import (
    ModdedDACCodec,
    NUM_CODEBOOKS,
    ReferenceCodesCache,
    SAMPLE_RATE,
    decode_audio_bytes_mono,
    encode_float32_wav,
    load_modded_dac_codec,
)
from h3_app.serve.io import CudaStreamContext, PinnedBulkLoader
from h3_app.serve.kernels import (
    CODEBOOK_TOP_K,
    HAS_TRITON,
    MIN_TEMPERATURE,
    PAGE_SIZE,
    RAS_WINDOW,
    apply_partial_rope,
    build_rope_cache,
    fp8_moe_forward,
    gather_paged_kv,
    gdn_decode_step,
    gdn_prefill_slot,
    gemma_rms_norm,
    nvfp4_moe_forward,
    paged_gqa_decode,
    paged_kv_write_decode,
    paged_kv_write_prefill,
    route_topk_renorm,
    sample_semantic_ras_gpu,
    sample_top_k_top_p_gpu,
)
from h3_app.serve.memory import (
    EngineOverloadedError,
    HybridRecurrentPool,
    PagedKVPool,
    PrefixKVSnapshot,
    RecurrentPrefixSnapshot,
    offload_tensor_refs_to_cpu,
    restore_tensor_refs_to_device,
)

# ---------------------------------------------------------------------------
# Reference-Bracket-V1 Prompt Constants, Configuration & Layer Containers
# ---------------------------------------------------------------------------

TTS_INSTRUCTION = "convert the provided text to speech"
REFERENCE_INSTRUCTION = "convert the provided text to speech reference to the following:"
MESSAGE_END = "<|im_end|>\n"
USER_START = "<|im_start|>user\n"
GENERATION_START = "<|im_start|>assistant\n<|voice|>"
STRUCTURAL_TOKENS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|voice|>",
    "<|text|>",
    "<|interleave|>",
    "<|semantic:",
)
MAX_SPEAKER_ID = 15
SPEAKER_IDS = frozenset(str(i) for i in range(MAX_SPEAKER_ID + 1))
SPEAKER_TAG_RE = re.compile(r"<\|speaker:([0-9]+)\|>")
UNICODE_WHITE_SPACE = "".join(
    map(
        chr,
        (*range(0x9, 0xE), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000),
    )
)

STALL_WINDOW = 96
STALL_DISTINCT = 24
STALL_TAIL = 10
OPENING_FRAMES = 54
OPENING_ATTEMPTS = 2


def validate_drama3_caller_text(text: str, location: str = "input") -> None:
    if not str(text or "").strip(UNICODE_WHITE_SPACE):
        raise ValueError(f"{location}: text must not be empty")
    for token in STRUCTURAL_TOKENS:
        if token in text:
            raise ValueError(f"{location}: {token} is reserved for the Drama 3 prompt builder")
    for marker in re.finditer(r"<\|speaker", text):
        tag = SPEAKER_TAG_RE.match(text, marker.start())
        if tag is None or tag.group(1) not in SPEAKER_IDS:
            raise ValueError(
                f"{location}: speaker tags must be <|speaker:0|>..<|speaker:{MAX_SPEAKER_ID}|> without leading zeros"
            )


def with_speaker_tag(text: str, default_speaker_id: int = 0) -> str:
    if SPEAKER_TAG_RE.match(text.lstrip(UNICODE_WHITE_SPACE)) is None:
        return f"<|speaker:{default_speaker_id}|> {text}"
    return text


def build_prompt_prefix_and_suffix(
    text: str,
    references: list[tuple[str, torch.Tensor]],
    encode_ids: Callable[[str], list[int]],
    *,
    semantic_start_id: int,
    num_codebooks: int = NUM_CODEBOOKS,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Build `(prefix_rows [P, 1+N], suffix_rows [S, 1+N], prefix_cache_key)` in CPU int64."""
    validate_drama3_caller_text(text, "input")

    prefix_segments: list[str | torch.Tensor] = [
        "<|im_start|>system\n",
        REFERENCE_INSTRUCTION if references else TTS_INSTRUCTION,
    ]
    hasher = hashlib.sha256()
    for idx, (transcript, codes) in enumerate(references, 1):
        loc = f"references.{idx - 1}"
        validate_drama3_caller_text(transcript, loc)
        codes_cpu = codes.to(device="cpu", dtype=torch.int64).contiguous()
        if codes_cpu.ndim != 2 or codes_cpu.shape[0] != num_codebooks or codes_cpu.shape[1] == 0:
            raise ValueError(f"{loc}: expected [{num_codebooks}, frames] codes, got {tuple(codes_cpu.shape)}")
        tagged = with_speaker_tag(transcript, 0)
        body = tagged.lstrip(UNICODE_WHITE_SPACE)
        lead_tag = SPEAKER_TAG_RE.match(body)
        assert lead_tag is not None
        lead_ws = tagged[: len(tagged) - len(body)]
        norm_transcript = lead_tag.group(0) + lead_ws + body[lead_tag.end() :]
        header = f"\n\n[Reference {idx}]\nText: {norm_transcript}\nSpeech: "
        prefix_segments.extend([header, codes_cpu])
        hasher.update(header.encode("utf-8"))
        hasher.update(codes_cpu.numpy().tobytes())

    prefix_segments.extend([MESSAGE_END, USER_START])
    suffix_segments: list[str | torch.Tensor] = [
        with_speaker_tag(text, 0),
        MESSAGE_END,
        GENERATION_START,
    ]

    def _to_rows(segs: list[str | torch.Tensor]) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for seg in segs:
            if isinstance(seg, str):
                ids = torch.tensor(encode_ids(seg), dtype=torch.int64)
                rows = torch.zeros((ids.numel(), 1 + num_codebooks), dtype=torch.int64)
                rows[:, 0] = ids
                parts.append(rows)
            else:
                parts.append(torch.cat((seg[:1] + semantic_start_id, seg), dim=0).T.contiguous())
        return torch.cat(parts, dim=0)

    prefix_rows = _to_rows(prefix_segments)
    suffix_rows = _to_rows(suffix_segments)
    prefix_key = hasher.hexdigest()[:24] if references else ""
    return prefix_rows, suffix_rows, prefix_key


@dataclass(frozen=True)
class Drama3EngineConfig:
    vocab_size: int
    hidden_size: int
    num_layers: int
    layer_types: tuple[str, ...]
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    rms_norm_eps: float
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    eos_token_id: int
    semantic_start_id: int
    semantic_end_id: int
    tower_dim: int
    tower_heads: int
    tower_kv_heads: int
    tower_head_dim: int
    tower_rotary_dim: int
    tower_rope_base: float
    tower_intermediate_size: int
    tower_norm_eps: float
    tower_shared_layers: int
    num_codebooks: int
    codebook_size: int
    backbone_codebooks: int
    quant_kind: str  # "nvfp4" | "fp8" | "bf16"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Drama3EngineConfig":
        tc = raw["text_config"]
        adc = raw["audio_decoder_config"]
        qcfg = raw.get("quantization_config") or {}
        qmethod = str(qcfg.get("quant_method") or "").lower()
        qalgo = str(qcfg.get("quant_algo") or "").upper()
        if qmethod == "modelopt" or "NVFP4" in qalgo:
            qkind = "nvfp4"
        elif qmethod in {"bsgemm-moe", "fp8"}:
            qkind = "fp8"
        else:
            qkind = "bf16"
        rope_params = tc.get("rope_parameters") or {}
        partial = float(rope_params.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25)))
        theta = float(rope_params.get("rope_theta", tc.get("rope_theta", 10_000_000.0)))
        head_dim = int(tc["head_dim"])
        t_head_dim = int(adc["head_dim"])
        return cls(
            vocab_size=int(tc["vocab_size"]),
            hidden_size=int(tc["hidden_size"]),
            num_layers=int(tc["num_hidden_layers"]),
            layer_types=tuple(tc["layer_types"]),
            num_attention_heads=int(tc["num_attention_heads"]),
            num_kv_heads=int(tc["num_key_value_heads"]),
            head_dim=head_dim,
            rotary_dim=int(round(head_dim * partial)),
            rope_theta=theta,
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            linear_num_key_heads=int(tc["linear_num_key_heads"]),
            linear_num_value_heads=int(tc["linear_num_value_heads"]),
            linear_key_head_dim=int(tc["linear_key_head_dim"]),
            linear_value_head_dim=int(tc["linear_value_head_dim"]),
            linear_conv_kernel=int(tc.get("linear_conv_kernel_dim", 4)),
            num_experts=int(tc["num_experts"]),
            num_experts_per_tok=int(tc["num_experts_per_tok"]),
            moe_intermediate_size=int(tc["moe_intermediate_size"]),
            shared_expert_intermediate_size=int(tc["shared_expert_intermediate_size"]),
            eos_token_id=int(raw["eos_token_id"]),
            semantic_start_id=int(raw["semantic_start_token_id"]),
            semantic_end_id=int(raw["semantic_end_token_id"]),
            tower_dim=int(adc["dim"]),
            tower_heads=int(adc["n_head"]),
            tower_kv_heads=int(adc["n_local_heads"]),
            tower_head_dim=t_head_dim,
            tower_rotary_dim=int(round(t_head_dim * float(adc.get("rotary_percent", 0.25)))),
            tower_rope_base=float(adc.get("rope_base", 10_000_000.0)),
            tower_intermediate_size=int(adc["intermediate_size"]),
            tower_norm_eps=float(adc.get("norm_eps", 1e-6)),
            tower_shared_layers=int(adc["shared_enrichment_layers"]),
            num_codebooks=int(adc["num_codebooks"]),
            codebook_size=int(adc["vocab_size"]),
            backbone_codebooks=int(adc.get("vq_backbone_codebooks", 1)),
            quant_kind=qkind,
        )


@dataclass
class BackboneLayerWeights:
    layer_type: str  # "linear_attention" | "full_attention"
    attn_layer_idx: int
    input_norm: torch.Tensor
    post_attn_norm: torch.Tensor
    in_proj_all: torch.Tensor | None = None
    conv_weight: torch.Tensor | None = None
    g_decay: torch.Tensor | None = None
    dt_bias: torch.Tensor | None = None
    gdn_norm: torch.Tensor | None = None
    out_proj: torch.Tensor | None = None
    qkv_proj: torch.Tensor | None = None
    q_norm: torch.Tensor | None = None
    k_norm: torch.Tensor | None = None
    o_proj: torch.Tensor | None = None
    router_and_shared_up: torch.Tensor | None = None
    shared_down_proj: torch.Tensor | None = None
    w13_packed: torch.Tensor | None = None
    w13_scale: torch.Tensor | None = None
    w13_global: torch.Tensor | None = None
    w2_packed: torch.Tensor | None = None
    w2_scale: torch.Tensor | None = None
    w2_global: torch.Tensor | None = None


@dataclass
class TowerLayerWeights:
    embedding: torch.Tensor
    enorm: torch.Tensor
    hnorm: torch.Tensor
    eh_proj: torch.Tensor
    attn_norm: torch.Tensor
    wqkv: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    wo: torch.Tensor
    ffn_norm: torch.Tensor
    w13: torch.Tensor
    w2: torch.Tensor
    final_norm: torch.Tensor


@dataclass
class _Drama3PrefixSnapshot:
    prefix_len: int
    gdn_snap: RecurrentPrefixSnapshot | None
    bb_kv_snap: PrefixKVSnapshot
    tw_kv_snap: PrefixKVSnapshot
    last_hidden: torch.Tensor
    last_frame: torch.Tensor
    ras_tail: torch.Tensor


class _Drama3Workspace:
    def __init__(self, cfg: Drama3EngineConfig, max_batch: int, scratch_slot: int, device: torch.device, dtype: torch.dtype):
        self.max_batch = max_batch
        self.scratch_slot = scratch_slot
        self.slot_ids = torch.full((max_batch,), scratch_slot, dtype=torch.int32, device=device)
        self.positions = torch.full((max_batch,), -1, dtype=torch.int32, device=device)
        self.seq_lens = torch.zeros((max_batch,), dtype=torch.int32, device=device)
        self.hidden = torch.zeros((max_batch, cfg.hidden_size), dtype=dtype, device=device)
        self.in_frames = torch.zeros((max_batch, 1 + cfg.num_codebooks), dtype=torch.int64, device=device)
        self.out_frames = torch.zeros((max_batch, 1 + cfg.num_codebooks), dtype=torch.int64, device=device)
        self.ras_window = torch.full((max_batch, RAS_WINDOW), -1, dtype=torch.int64, device=device)
        self.temperature = torch.ones((max_batch,), dtype=torch.float32, device=device)
        self.top_k = torch.zeros((max_batch,), dtype=torch.int64, device=device)
        self.top_p = torch.full((max_batch,), 0.9, dtype=torch.float32, device=device)

        conv_dim = (
            2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
            + cfg.linear_num_value_heads * cfg.linear_value_head_dim
        )
        self.gdn_mixed = torch.empty((max_batch, conv_dim), dtype=dtype, device=device)
        self.gdn_raw_out = torch.empty(
            (max_batch, cfg.linear_num_value_heads, cfg.linear_value_head_dim), dtype=torch.float32, device=device
        )
        max_pairs = max_batch * cfg.num_experts_per_tok
        self.moe_act = torch.empty((max_pairs, cfg.moe_intermediate_size), dtype=torch.float32, device=device)
        self.moe_yr = torch.empty((max_pairs, cfg.hidden_size), dtype=torch.float32, device=device)
        self.attn_out = torch.empty((max_batch, cfg.num_attention_heads, cfg.head_dim), dtype=dtype, device=device)
        self.tower_attn_out = torch.empty((max_batch, cfg.tower_heads, cfg.tower_head_dim), dtype=dtype, device=device)
        self.bb_splitk_o = torch.empty((max_batch, cfg.num_attention_heads, 16, cfg.head_dim), dtype=torch.float32, device=device)
        self.bb_splitk_lse = torch.empty((max_batch, cfg.num_attention_heads, 16), dtype=torch.float32, device=device)
        self.tw_splitk_o = torch.empty((max_batch, cfg.tower_heads, 16, cfg.tower_head_dim), dtype=torch.float32, device=device)
        self.tw_splitk_lse = torch.empty((max_batch, cfg.tower_heads, 16), dtype=torch.float32, device=device)

        self.sem_noise = torch.ones((max_batch, 2, 1 + cfg.codebook_size), dtype=torch.float32, device=device)
        self.cb_noise = torch.ones(
            (max_batch, max(0, cfg.num_codebooks - 1), cfg.codebook_size), dtype=torch.float32, device=device
        )
        pin = device.type == "cuda"
        self.host_slot_ids = torch.full((max_batch,), scratch_slot, dtype=torch.int32, pin_memory=pin)
        self.host_positions = torch.full((max_batch,), -1, dtype=torch.int32, pin_memory=pin)
        self.host_seq_lens = torch.zeros((max_batch,), dtype=torch.int32, pin_memory=pin)
        self.host_temperature = torch.ones((max_batch,), dtype=torch.float32, pin_memory=pin)
        self.host_top_k = torch.zeros((max_batch,), dtype=torch.int64, pin_memory=pin)
        self.host_top_p = torch.full((max_batch,), 0.9, dtype=torch.float32, pin_memory=pin)
        self.host_out_frames = torch.zeros((max_batch, 1 + cfg.num_codebooks), dtype=torch.int64, pin_memory=pin)


class _KVCapacityDeferredError(Exception):
    """Internal signal asking `_scheduler_loop` to defer admission until active streams free KV pages."""


@dataclass
class _SpeechJob:
    text: str
    references: list[tuple[str, torch.Tensor]]
    max_new_tokens: int
    temperature: float
    top_p: float
    top_k: int
    seed: int | None
    future: concurrent.futures.Future
    attempt: int = 0
    cancel_event: threading.Event = field(default_factory=threading.Event)


@dataclass
class _ActiveSlot:
    slot: int
    job: _SpeechJob
    pos: int
    hidden: torch.Tensor
    last_frame: torch.Tensor
    ras_window: torch.Tensor
    generator: torch.Generator | None = None
    frames: list[torch.Tensor] = field(default_factory=list)
    code0_history: list[int] = field(default_factory=list)


class Drama3ModelRunner:
    """Unified `h3-serve` Drama 3 runner with Copy-on-Write `PagedKVPool` and `<0.6s` Pinned-RAM Sleep/Wake."""

    def __init__(
        self,
        cfg: Drama3EngineConfig,
        *,
        model_id: str = "dangvansam/drama-3-nvfp4",
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        max_streams: int = 16,
        max_seq_len: int = 4096,
        initial_kv_pages: int = 256,
        prefix_cache_entries: int = 8,
        max_pending_requests: int = 128,
        capture_graphs: bool = True,
    ) -> None:
        self.model_id = model_id
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_streams = max(1, int(max_streams))
        self.max_seq_len = max(256, int(max_seq_len))
        self.initial_kv_pages = max(16, int(initial_kv_pages))
        self.prefix_cache_entries = max(0, int(prefix_cache_entries))
        self.max_pending_requests = max(self.max_streams, int(max_pending_requests))
        self.capture_graphs = bool(capture_graphs and self.device.type == "cuda" and HAS_TRITON)

        self.embed_tokens: torch.Tensor | None = None
        self.final_norm: torch.Tensor | None = None
        self.audio_head: torch.Tensor | None = None
        self.codebook_embeddings: torch.Tensor | None = None
        self.backbone_layers: list[BackboneLayerWeights] = []
        self.tower_shared_layers: list[TowerLayerWeights] = []
        self.tower_residual_layers: list[TowerLayerWeights] = []
        self.codebook_heads: list[torch.Tensor] = []

        self.candidate_ids = torch.tensor(
            [cfg.eos_token_id, *range(cfg.semantic_start_id, cfg.semantic_end_id + 1)],
            dtype=torch.int64,
            device=self.device,
        )
        self._bb_cb_offsets = (
            torch.arange(1, 1 + cfg.backbone_codebooks, device=self.device, dtype=torch.int64) * cfg.codebook_size
        )
        tw_first = 1 + cfg.backbone_codebooks
        self._tw_cb_offsets = (
            torch.arange(tw_first, cfg.num_codebooks, device=self.device, dtype=torch.int64) * cfg.codebook_size
            if tw_first < cfg.num_codebooks
            else torch.empty(0, device=self.device, dtype=torch.int64)
        )

        self.bb_rope_cos, self.bb_rope_sin = build_rope_cache(
            self.max_seq_len, cfg.rotary_dim, cfg.rope_theta, self.device
        )
        self.tw_rope_cos, self.tw_rope_sin = build_rope_cache(
            self.max_seq_len, cfg.tower_rotary_dim, cfg.tower_rope_base, self.device
        )

        self._num_gdn = sum(1 for t in cfg.layer_types if t == "linear_attention")
        self._num_full = sum(1 for t in cfg.layer_types if t == "full_attention")
        self._num_tower = cfg.tower_shared_layers + cfg.num_codebooks - 1
        conv_dim = (
            2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
            + cfg.linear_num_value_heads * cfg.linear_value_head_dim
        )
        self.gdn_pool = HybridRecurrentPool(
            num_layers=self._num_gdn,
            max_slots=self.max_streams,
            conv_dim=conv_dim,
            conv_kernel=cfg.linear_conv_kernel,
            num_value_heads=cfg.linear_num_value_heads,
            value_head_dim=cfg.linear_value_head_dim,
            key_head_dim=cfg.linear_key_head_dim,
            device=self.device,
            dtype=dtype,
        )
        self.bb_kv_pool = PagedKVPool(
            num_layers=self._num_full,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            max_streams=self.max_streams,
            max_context_tokens=self.max_seq_len,
            initial_pages=self.initial_kv_pages,
            device=self.device,
            dtype=dtype,
            reserve_scratch_slot=True,
        )
        self.tw_kv_pool = PagedKVPool(
            num_layers=self._num_tower,
            num_kv_heads=cfg.tower_kv_heads,
            head_dim=cfg.tower_head_dim,
            max_streams=self.max_streams,
            max_context_tokens=self.max_seq_len,
            initial_pages=self.initial_kv_pages,
            device=self.device,
            dtype=dtype,
            reserve_scratch_slot=True,
        )
        self.ws: _Drama3Workspace | None = _Drama3Workspace(
            cfg, self.max_streams, self.gdn_pool.scratch_slot, self.device, dtype
        )

        self.codec: ModdedDACCodec | None = None
        self._owns_codec = True
        self.tokenizer: Any = None
        self.ref_cache: ReferenceCodesCache | None = None

        self._prefix_cache: collections.OrderedDict[str, _Drama3PrefixSnapshot] = collections.OrderedDict()
        self.bb_kv_pool.set_evict_callback(self._evict_oldest_prefix_snapshot)
        self.tw_kv_pool.set_evict_callback(self._evict_oldest_prefix_snapshot)
        self._tower_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._backbone_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._captured_bb_gen = -1
        self._captured_tw_gen = -1
        self._graph_buckets: tuple[int, ...] = ()
        self._cohort_tokens: tuple[int, ...] = ()

        self._sched_stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        self._codec_stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None

        self._state_lock = threading.RLock()
        self._sleeping = False
        self._inflight_calls = 0
        self._active_streams = 0
        self._job_queue: queue.Queue[_SpeechJob | None] = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._codec_lock = threading.Lock()
        self._stop_event = threading.Event()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        model_id: str = "dangvansam/drama-3-nvfp4",
        device: str | torch.device = "cuda:0",
        max_streams: int = 16,
        max_seq_len: int = 4096,
        initial_kv_pages: int = 256,
        prefix_cache_entries: int = 8,
        cache_dir: Path | None = None,
        shared_codec: ModdedDACCodec | None = None,
        load_codec: bool = True,
        capture_graphs: bool = True,
        start_worker: bool = True,
        tokenizer: Any | None = None,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "Drama3ModelRunner":
        from tokenizers import Tokenizer

        mpath = Path(model_dir).resolve()
        cpath = Path(cache_dir).resolve() if cache_dir is not None else None
        raw_cfg = json.loads((mpath / "config.json").read_text(encoding="utf-8"))
        cfg = Drama3EngineConfig.from_dict(raw_cfg)
        dev = torch.device(device)
        runner = cls(
            cfg,
            model_id=model_id,
            device=dev,
            dtype=torch.bfloat16,
            max_streams=max_streams,
            max_seq_len=max_seq_len,
            initial_kv_pages=initial_kv_pages,
            prefix_cache_entries=prefix_cache_entries,
            capture_graphs=capture_graphs,
        )
        runner.ref_cache = ReferenceCodesCache((cpath / "ref_codes") if cpath is not None else None)

        def _load_tok(p: str):
            tok = Tokenizer.from_file(p)
            if not hasattr(tok, "encode") and hasattr(tok, "compile"):
                tok = tok.compile()
            return tok

        tok_path = mpath / "tokenizer.json"
        cpu_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="drama3-init")
        tok_fut = cpu_pool.submit(_load_tok, str(tok_path)) if (tokenizer is None and tok_path.is_file()) else None
        if tokenizer is not None:
            runner.tokenizer = tokenizer

        with PinnedBulkLoader(dev) as bulk:
            t0 = time.monotonic()
            runner._load_weights(mpath, bulk)
            stamp(f"drama3_weights_ready ({time.monotonic() - t0:.2f}s)")

            if shared_codec is not None:
                runner.codec = shared_codec
                runner._owns_codec = False
            elif load_codec and (mpath / "codec.pth").is_file():
                tc = time.monotonic()
                runner.codec = load_modded_dac_codec(mpath / "codec.pth", dev, cache_dir=cpath, bulk=bulk)
                runner._owns_codec = True
                stamp(f"drama3_codec_ready ({time.monotonic() - tc:.2f}s)")

            if tok_fut is not None:
                runner.tokenizer = tok_fut.result()
        cpu_pool.shutdown(wait=False)

        if runner.capture_graphs:
            runner.warmup_and_capture()
        if start_worker:
            runner.start()
        return runner

    def _load_weights(self, mpath: Path, bulk: PinnedBulkLoader) -> None:
        weight_map = bulk.discover_weight_map(mpath)
        all_shards = sorted({mpath / s for s in weight_map.values()})
        bulk.preload_headers(all_shards)

        non_expert_by_shard: dict[str, list[str]] = collections.defaultdict(list)
        g2_by_shard: dict[str, list[str]] = collections.defaultdict(list)
        lm_head_shard: str | None = None
        for key, shard in weight_map.items():
            if key == "lm_head.weight":
                lm_head_shard = shard
            elif key.endswith(".weight_scale_2") and ".mlp.experts." in key:
                g2_by_shard[shard].append(key)
            elif ".mlp.experts." not in key:
                non_expert_by_shard[shard].append(key)

        cfg = self.cfg

        def _load_shard(shard: str) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
            loc_g2 = bulk.load_f32_scalars_cpu(mpath / shard, g2_by_shard[shard]) if shard in g2_by_shard else {}
            loc_d, _ = (
                bulk.load_tensors_to_device(mpath / shard, non_expert_by_shard[shard])
                if shard in non_expert_by_shard
                else ({}, {})
            )
            return loc_g2, loc_d

        g2_scalars: dict[str, float] = {}
        dense: dict[str, torch.Tensor] = {}
        init_shards = sorted(set(non_expert_by_shard) | set(g2_by_shard))
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, len(init_shards) + 1), thread_name_prefix="drama3-dense"
        ) as dpool:
            lm_fut = (
                dpool.submit(
                    bulk.load_row_slices_2d,
                    mpath / lm_head_shard,
                    "lm_head.weight",
                    [
                        (cfg.eos_token_id, cfg.eos_token_id + 1),
                        (cfg.semantic_start_id, cfg.semantic_start_id + cfg.codebook_size),
                    ],
                    out_dtype=self.dtype,
                )
                if lm_head_shard is not None
                else None
            )
            futs = [dpool.submit(_load_shard, s) for s in init_shards]
            for f in futs:
                sg2, sd = f.result()
                g2_scalars.update(sg2)
                dense.update(sd)
            if lm_fut is not None:
                self.audio_head = lm_fut.result()

        self.embed_tokens = dense.pop("model.language_model.embed_tokens.weight").to(self.dtype).contiguous()
        self.final_norm = dense.pop("model.language_model.norm.weight").to(self.dtype).contiguous()
        if self.audio_head is None:
            raise ValueError("Missing lm_head.weight in Drama 3 checkpoint")

        self.codebook_embeddings = dense.pop("audio_decoder.codebook_embeddings.weight").to(self.dtype).contiguous()
        self.tower_shared_layers = [
            self._pop_tower_layer(dense, f"audio_decoder_mtp_shared.layers.{i}", "semantic_embedding")
            for i in range(cfg.tower_shared_layers)
        ]
        self.tower_residual_layers = [
            self._pop_tower_layer(dense, f"audio_decoder_mtp.layers.{i}", "codebook_embedding")
            for i in range(cfg.num_codebooks - 1)
        ]
        self.codebook_heads = [
            dense.pop(f"audio_decoder_mtp.heads.{i}.weight").to(self.dtype).contiguous()
            for i in range(cfg.num_codebooks - 1)
        ]

        gdn_idx = 0
        full_idx = 0
        for l_idx in range(cfg.num_layers):
            ltype = cfg.layer_types[l_idx]
            pfx = f"model.language_model.layers.{l_idx}"
            in_norm = dense.pop(f"{pfx}.input_layernorm.weight").to(self.dtype).contiguous()
            post_norm = dense.pop(f"{pfx}.post_attention_layernorm.weight").to(self.dtype).contiguous()

            gate_w = dense.pop(f"{pfx}.mlp.gate.weight").to(self.dtype)
            sh_gate_w = dense.pop(f"{pfx}.mlp.shared_expert_gate.weight").to(self.dtype)
            sh_g = dense.pop(f"{pfx}.mlp.shared_expert.gate_proj.weight").to(self.dtype)
            sh_u = dense.pop(f"{pfx}.mlp.shared_expert.up_proj.weight").to(self.dtype)
            router_and_shared_up = torch.cat((gate_w, sh_gate_w, sh_g, sh_u), dim=0).contiguous()
            shared_down = dense.pop(f"{pfx}.mlp.shared_expert.down_proj.weight").to(self.dtype).contiguous()
            del gate_w, sh_gate_w, sh_g, sh_u

            if ltype == "linear_attention":
                pool_idx = gdn_idx
                gdn_idx += 1
                qkv_w = dense.pop(f"{pfx}.linear_attn.in_proj_qkv.weight").to(self.dtype)
                z_w = dense.pop(f"{pfx}.linear_attn.in_proj_z.weight").to(self.dtype)
                b_w = dense.pop(f"{pfx}.linear_attn.in_proj_b.weight").to(self.dtype)
                a_w = dense.pop(f"{pfx}.linear_attn.in_proj_a.weight").to(self.dtype)
                in_proj_all = torch.cat((qkv_w, z_w, b_w, a_w), dim=0).contiguous()
                del qkv_w, z_w, b_w, a_w
                conv_w = dense.pop(f"{pfx}.linear_attn.conv1d.weight").squeeze(1).to(self.dtype).contiguous()
                g_decay = (-dense.pop(f"{pfx}.linear_attn.A_log").float().exp()).contiguous()
                dt_bias = dense.pop(f"{pfx}.linear_attn.dt_bias").float().contiguous()
                gdn_norm = dense.pop(f"{pfx}.linear_attn.norm.weight").to(self.dtype).contiguous()
                out_proj = dense.pop(f"{pfx}.linear_attn.out_proj.weight").to(self.dtype).contiguous()
                lw = BackboneLayerWeights(
                    layer_type=ltype,
                    attn_layer_idx=pool_idx,
                    input_norm=in_norm,
                    post_attn_norm=post_norm,
                    in_proj_all=in_proj_all,
                    conv_weight=conv_w,
                    g_decay=g_decay,
                    dt_bias=dt_bias,
                    gdn_norm=gdn_norm,
                    out_proj=out_proj,
                    router_and_shared_up=router_and_shared_up,
                    shared_down_proj=shared_down,
                )
            else:
                pool_idx = full_idx
                full_idx += 1
                q_w = dense.pop(f"{pfx}.self_attn.q_proj.weight").to(self.dtype)
                k_w = dense.pop(f"{pfx}.self_attn.k_proj.weight").to(self.dtype)
                v_w = dense.pop(f"{pfx}.self_attn.v_proj.weight").to(self.dtype)
                qkv_proj = torch.cat((q_w, k_w, v_w), dim=0).contiguous()
                del q_w, k_w, v_w
                lw = BackboneLayerWeights(
                    layer_type=ltype,
                    attn_layer_idx=pool_idx,
                    input_norm=in_norm,
                    post_attn_norm=post_norm,
                    qkv_proj=qkv_proj,
                    q_norm=dense.pop(f"{pfx}.self_attn.q_norm.weight").to(self.dtype).contiguous(),
                    k_norm=dense.pop(f"{pfx}.self_attn.k_norm.weight").to(self.dtype).contiguous(),
                    o_proj=dense.pop(f"{pfx}.self_attn.o_proj.weight").to(self.dtype).contiguous(),
                    router_and_shared_up=router_and_shared_up,
                    shared_down_proj=shared_down,
                )
            self.backbone_layers.append(lw)
        dense.clear()
        self._load_experts_monotonic(mpath, bulk, weight_map, g2_scalars)
        g2_scalars.clear()

    def _pop_tower_layer(self, dense: dict[str, torch.Tensor], pfx: str, emb_name: str) -> TowerLayerWeights:
        w1 = dense.pop(f"{pfx}.transformer_layer.feed_forward.w1.weight").to(self.dtype)
        w3 = dense.pop(f"{pfx}.transformer_layer.feed_forward.w3.weight").to(self.dtype)
        w13 = torch.cat((w1, w3), dim=0).contiguous()
        del w1, w3
        return TowerLayerWeights(
            embedding=dense.pop(f"{pfx}.{emb_name}.weight").to(self.dtype).contiguous(),
            enorm=dense.pop(f"{pfx}.enorm.weight").to(self.dtype).contiguous(),
            hnorm=dense.pop(f"{pfx}.hnorm.weight").to(self.dtype).contiguous(),
            eh_proj=dense.pop(f"{pfx}.eh_proj.weight").to(self.dtype).contiguous(),
            attn_norm=dense.pop(f"{pfx}.transformer_layer.attention_norm.weight").to(self.dtype).contiguous(),
            wqkv=dense.pop(f"{pfx}.transformer_layer.attention.wqkv.weight").to(self.dtype).contiguous(),
            q_norm=dense.pop(f"{pfx}.transformer_layer.attention.q_norm.weight").to(self.dtype).contiguous(),
            k_norm=dense.pop(f"{pfx}.transformer_layer.attention.k_norm.weight").to(self.dtype).contiguous(),
            wo=dense.pop(f"{pfx}.transformer_layer.attention.wo.weight").to(self.dtype).contiguous(),
            ffn_norm=dense.pop(f"{pfx}.transformer_layer.ffn_norm.weight").to(self.dtype).contiguous(),
            w13=w13,
            w2=dense.pop(f"{pfx}.transformer_layer.feed_forward.w2.weight").to(self.dtype).contiguous(),
            final_norm=dense.pop(f"{pfx}.final_layernorm.weight").to(self.dtype).contiguous(),
        )

    def _load_experts_monotonic(
        self,
        mpath: Path,
        bulk: PinnedBulkLoader,
        weight_map: dict[str, str],
        g2_scalars: dict[str, float],
    ) -> None:
        cfg = self.cfg
        n_exp = cfg.num_experts
        if cfg.quant_kind == "nvfp4":
            tasks_by_shard: dict[str, list[tuple[int, str, Any, torch.dtype]]] = collections.defaultdict(list)
            fallback_layers: list[int] = []
            for l_idx, lw in enumerate(self.backbone_layers):
                epfx = f"model.language_model.layers.{l_idx}.mlp.experts"
                w_keys = {proj: [f"{epfx}.{e}.{proj}.weight" for e in range(n_exp)] for proj in ("gate_proj", "up_proj", "down_proj")}
                s_keys = {proj: [f"{epfx}.{e}.{proj}.weight_scale" for e in range(n_exp)] for proj in ("gate_proj", "up_proj", "down_proj")}
                w_info = bulk.probe_contiguous_expert_slab(mpath, weight_map, w_keys, torch.uint8)
                s_info = bulk.probe_contiguous_expert_slab(mpath, weight_map, s_keys, torch.float8_e4m3fn)
                if w_info is None or s_info is None:
                    fallback_layers.append(l_idx)
                    continue
                tasks_by_shard[str(s_info[0])].append((s_info[1], "scale", (l_idx, s_info), torch.float8_e4m3fn))
                tasks_by_shard[str(w_info[0])].append((w_info[1], "weight", (l_idx, w_info), torch.uint8))
                w13_g = [[g2_scalars[f"{epfx}.{e}.gate_proj.weight_scale_2"], g2_scalars[f"{epfx}.{e}.up_proj.weight_scale_2"]] for e in range(n_exp)]
                w2_g = [g2_scalars[f"{epfx}.{e}.down_proj.weight_scale_2"] for e in range(n_exp)]
                lw.w13_global = torch.tensor(w13_g, dtype=torch.float32, device=self.device)
                lw.w2_global = torch.tensor(w2_g, dtype=torch.float32, device=self.device)

            def _run_shard(stasks: list[tuple[int, str, Any, torch.dtype]]) -> None:
                stasks.sort(key=lambda item: item[0])
                w_stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
                for _off, kind, (l_idx, info), dt in stasks:
                    w13_t, w2_t = bulk.materialize_interleaved_slab(info, dt, gate_first=True, work_stream=w_stream)
                    lw = self.backbone_layers[l_idx]
                    if kind == "scale":
                        lw.w13_scale, lw.w2_scale = w13_t, w2_t
                    else:
                        lw.w13_packed, lw.w2_packed = w13_t, w2_t

            if len(tasks_by_shard) > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(5, len(tasks_by_shard))) as spool:
                    for sf in [spool.submit(_run_shard, st) for _s, st in sorted(tasks_by_shard.items())]:
                        sf.result()
            else:
                for st in tasks_by_shard.values():
                    _run_shard(st)

            for l_idx in fallback_layers:
                self._load_layer_experts_fallback(mpath, bulk, weight_map, l_idx, self.backbone_layers[l_idx], g2_scalars)
            return

        for l_idx, lw in enumerate(self.backbone_layers):
            self._load_layer_experts_fallback(mpath, bulk, weight_map, l_idx, lw, g2_scalars)

    def _load_keys_across_shards(
        self, mpath: Path, bulk: PinnedBulkLoader, weight_map: dict[str, str], keys: list[str]
    ) -> dict[str, torch.Tensor]:
        by_shard: dict[str, list[str]] = collections.defaultdict(list)
        for k in keys:
            by_shard[weight_map[k]].append(k)
        out: dict[str, torch.Tensor] = {}
        for shard, skeys in by_shard.items():
            part, _ = bulk.load_tensors_to_device(mpath / shard, skeys)
            out.update(part)
        return out

    def _load_layer_experts_fallback(
        self,
        mpath: Path,
        bulk: PinnedBulkLoader,
        weight_map: dict[str, str],
        layer_idx: int,
        lw: BackboneLayerWeights,
        g2_scalars: dict[str, float],
    ) -> None:
        cfg = self.cfg
        n_exp, inter, hidden = cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size
        epfx = f"model.language_model.layers.{layer_idx}.mlp.experts"

        if cfg.quant_kind == "nvfp4":
            w_keys = {proj: [f"{epfx}.{e}.{proj}.weight" for e in range(n_exp)] for proj in ("gate_proj", "up_proj", "down_proj")}
            s_keys = {proj: [f"{epfx}.{e}.{proj}.weight_scale" for e in range(n_exp)] for proj in ("gate_proj", "up_proj", "down_proj")}
            fb = self._load_keys_across_shards(
                mpath, bulk, weight_map, [*(k for kl in w_keys.values() for k in kl), *(k for kl in s_keys.values() for k in kl)]
            )
            w_slabs = {p: torch.stack([fb.pop(k) for k in w_keys[p]], dim=0) for p in ("gate_proj", "up_proj", "down_proj")}
            s_slabs = {p: torch.stack([fb.pop(k) for k in s_keys[p]], dim=0) for p in ("gate_proj", "up_proj", "down_proj")}
            w13_g = [[g2_scalars[f"{epfx}.{e}.gate_proj.weight_scale_2"], g2_scalars[f"{epfx}.{e}.up_proj.weight_scale_2"]] for e in range(n_exp)]
            w2_g = [g2_scalars[f"{epfx}.{e}.down_proj.weight_scale_2"] for e in range(n_exp)]
            lw.w13_packed = torch.stack((w_slabs["gate_proj"], w_slabs["up_proj"]), dim=2).reshape(n_exp, 2 * inter, hidden // 2).contiguous()
            lw.w13_scale = torch.stack((s_slabs["gate_proj"], s_slabs["up_proj"]), dim=2).reshape(n_exp, 2 * inter, hidden // 16).contiguous()
            lw.w13_global = torch.tensor(w13_g, dtype=torch.float32, device=self.device)
            lw.w2_packed = w_slabs["down_proj"].contiguous()
            lw.w2_scale = s_slabs["down_proj"].contiguous()
            lw.w2_global = torch.tensor(w2_g, dtype=torch.float32, device=self.device)
            return

        if cfg.quant_kind == "fp8":
            w_keys = {proj: [f"{epfx}.{e}.{proj}.weight" for e in range(n_exp)] for proj in ("gate_proj", "up_proj", "down_proj")}
            s_keys = [f"{epfx}.{e}.{proj}.weight_scale_inv" for e in range(n_exp) for proj in ("gate_proj", "up_proj", "down_proj")]
            w_info = bulk.probe_contiguous_expert_slab(mpath, weight_map, w_keys, torch.float8_e4m3fn)
            if w_info is not None:
                lw.w13_packed, lw.w2_packed = bulk.materialize_interleaved_slab(w_info, torch.float8_e4m3fn, gate_first=True)
            else:
                fb = self._load_keys_across_shards(mpath, bulk, weight_map, [k for kl in w_keys.values() for k in kl])
                w_slabs = {p: torch.stack([fb.pop(k) for k in w_keys[p]], dim=0) for p in ("gate_proj", "up_proj", "down_proj")}
                lw.w13_packed = torch.stack((w_slabs["gate_proj"], w_slabs["up_proj"]), dim=2).reshape(n_exp, 2 * inter, hidden).contiguous()
                lw.w2_packed = w_slabs["down_proj"].contiguous()
            s_map = self._load_keys_across_shards(mpath, bulk, weight_map, s_keys)
            lw.w13_scale = torch.stack(
                [
                    torch.cat(
                        (s_map[f"{epfx}.{e}.gate_proj.weight_scale_inv"].float(), s_map[f"{epfx}.{e}.up_proj.weight_scale_inv"].float()),
                        dim=0,
                    )
                    for e in range(n_exp)
                ],
                dim=0,
            ).contiguous()
            lw.w2_scale = torch.stack([s_map[f"{epfx}.{e}.down_proj.weight_scale_inv"].float() for e in range(n_exp)], dim=0).contiguous()
            return

        # BF16 fallback
        w_keys = {proj: [f"{epfx}.{e}.{proj}.weight" for e in range(n_exp)] for proj in ("gate_proj", "up_proj", "down_proj")}
        fb = self._load_keys_across_shards(mpath, bulk, weight_map, [k for kl in w_keys.values() for k in kl])
        w_slabs = {p: torch.stack([fb.pop(k).to(self.dtype) for k in w_keys[p]], dim=0) for p in ("gate_proj", "up_proj", "down_proj")}
        lw.w13_packed = torch.stack((w_slabs["gate_proj"], w_slabs["up_proj"]), dim=2).reshape(n_exp, 2 * inter, hidden).contiguous()
        lw.w2_packed = w_slabs["down_proj"].contiguous()

    # ------------------------------------------------------------------
    # Sleep / Wake Lifecycle (`ManagedModelRunner` Protocol)
    # ------------------------------------------------------------------

    @property
    def is_sleeping(self) -> bool:
        with self._state_lock:
            return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return int(self._inflight_calls)

    def footprint_mib(self) -> float:
        weights_gib = 23.8 if self.cfg.quant_kind == "nvfp4" else (41.5 if self.cfg.quant_kind == "fp8" else 72.0)
        return (weights_gib + 3.5) * 1024.0

    def _iter_weight_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            (self, "embed_tokens"),
            (self, "final_norm"),
            (self, "audio_head"),
            (self, "codebook_embeddings"),
            (self, "candidate_ids"),
            (self, "_bb_cb_offsets"),
            (self, "_tw_cb_offsets"),
            (self, "bb_rope_cos"),
            (self, "bb_rope_sin"),
            (self, "tw_rope_cos"),
            (self, "tw_rope_sin"),
        ]
        for idx in range(len(self.codebook_heads)):
            refs.append((self.codebook_heads, idx))
        for tlw in [*self.tower_shared_layers, *self.tower_residual_layers]:
            for attr in ("embedding", "enorm", "hnorm", "eh_proj", "attn_norm", "wqkv", "q_norm", "k_norm", "wo", "ffn_norm", "w13", "w2", "final_norm"):
                refs.append((tlw, attr))
        for lw in self.backbone_layers:
            for attr in (
                "input_norm",
                "post_attn_norm",
                "in_proj_all",
                "conv_weight",
                "g_decay",
                "dt_bias",
                "gdn_norm",
                "out_proj",
                "qkv_proj",
                "q_norm",
                "k_norm",
                "o_proj",
                "router_and_shared_up",
                "shared_down_proj",
                "w13_packed",
                "w13_scale",
                "w13_global",
                "w2_packed",
                "w2_scale",
                "w2_global",
            ):
                if getattr(lw, attr, None) is not None:
                    refs.append((lw, attr))
        return refs

    def _evict_oldest_prefix_snapshot(self) -> bool:
        if not self._prefix_cache:
            return False
        _, snap = self._prefix_cache.popitem(last=False)
        self.bb_kv_pool.release_prefix_snapshot(snap.bb_kv_snap)
        self.tw_kv_pool.release_prefix_snapshot(snap.tw_kv_snap)
        return True

    def _clear_prefix_cache(self) -> None:
        while self._evict_oldest_prefix_snapshot():
            pass

    def sleep(self) -> None:
        with self._state_lock:
            if self._sleeping:
                return
            if self._inflight_calls > 0 or self._active_streams > 0:
                raise RuntimeError("Drama 3 runner is busy with active speech requests; sleep refused.")
            self._clear_prefix_cache()
            self._tower_graphs.clear()
            self._backbone_graphs.clear()
            self._cohort_tokens = ()
            if self.device.type == "cuda":
                self.bb_kv_pool.drop_all()
                self.tw_kv_pool.drop_all()
                self.gdn_pool.drop_all()
                self.ws = None
                # Handle list index refs (`codebook_heads`) alongside attr refs
                attr_refs = [(o, a) for o, a in self._iter_weight_refs() if isinstance(a, str)]
                offload_tensor_refs_to_cpu(attr_refs, self.device, pin=True)
                self.codebook_heads = [h.detach().to("cpu", copy=True).pin_memory() for h in self.codebook_heads]
                if self._owns_codec and self.codec is not None:
                    self.codec.to("cpu")
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            self._sleeping = True

    def wake_up(self) -> None:
        with self._state_lock:
            if not self._sleeping:
                return
            if self.device.type == "cuda":
                attr_refs = [(o, a) for o, a in self._iter_weight_refs() if isinstance(a, str)]
                restore_tensor_refs_to_device(attr_refs, self.device)
                self.codebook_heads = [h.to(self.device, non_blocking=True) for h in self.codebook_heads]
                if self._owns_codec and self.codec is not None:
                    self.codec.to(self.device)
                self.gdn_pool.restore_initial(self.device)
                self.bb_kv_pool.restore_initial(self.device)
                self.tw_kv_pool.restore_initial(self.device)
                self.ws = _Drama3Workspace(self.cfg, self.max_streams, self.gdn_pool.scratch_slot, self.device, self.dtype)
                torch.cuda.synchronize(self.device)
                if self.capture_graphs:
                    self.warmup_and_capture()
            self._sleeping = False

    # ------------------------------------------------------------------
    # Forward Math (Embedding, Backbone, Codebook Tower)
    # ------------------------------------------------------------------

    def embed_backbone_rows(self, frame_rows: torch.Tensor) -> torch.Tensor:
        assert self.embed_tokens is not None and self.codebook_embeddings is not None
        cfg = self.cfg
        main_ids = frame_rows[:, 0]
        x = F.embedding(main_ids.clamp(0, cfg.vocab_size - 1), self.embed_tokens)
        count = cfg.backbone_codebooks
        if count <= 0:
            return x
        is_sem = (main_ids >= cfg.semantic_start_id) & (main_ids <= cfg.semantic_end_id)
        cb_cols = frame_rows[:, 2 : 2 + count].clamp(0, cfg.codebook_size - 1)
        cb_emb = F.embedding(cb_cols + self._bb_cb_offsets, self.codebook_embeddings).sum(dim=1)
        mixed = ((x + cb_emb) * (1.0 / math.sqrt(1.0 + count))).to(x.dtype)
        return torch.where(is_sem.unsqueeze(-1), mixed, x)

    def tower_shared_input(self, frame_rows: torch.Tensor) -> torch.Tensor:
        assert self.codebook_embeddings is not None
        cfg = self.cfg
        first = 1 + cfg.backbone_codebooks
        end = cfg.num_codebooks
        if first >= end:
            return torch.zeros((frame_rows.shape[0], cfg.tower_dim), dtype=self.dtype, device=self.device)
        main_ids = frame_rows[:, 0]
        is_sem = (main_ids >= cfg.semantic_start_id) & (main_ids <= cfg.semantic_end_id)
        cb_cols = frame_rows[:, 1 + first : 1 + end].clamp(0, cfg.codebook_size - 1)
        cb_emb = F.embedding(cb_cols + self._tw_cb_offsets, self.codebook_embeddings).sum(dim=1)
        return torch.where(is_sem.unsqueeze(-1), cb_emb, torch.zeros_like(cb_emb))

    def _moe_layer_forward(self, x: torch.Tensor, lw: BackboneLayerWeights, *, use_ws: bool) -> torch.Tensor:
        assert lw.router_and_shared_up is not None and lw.shared_down_proj is not None
        cfg = self.cfg
        e = cfg.num_experts
        si = cfg.shared_expert_intermediate_size
        router_logits, sh_gate_logit, sh_g, sh_u = F.linear(x, lw.router_and_shared_up).split((e, 1, si, si), dim=-1)
        shared_out = F.linear(F.silu(sh_g) * sh_u, lw.shared_down_proj) * torch.sigmoid(sh_gate_logit)
        topk_ids, topk_weights = route_topk_renorm(router_logits, cfg.num_experts_per_tok)

        ws = self.ws if use_ws else None
        act_b = ws.moe_act if ws is not None else None
        yr_b = ws.moe_yr if ws is not None else None
        if cfg.quant_kind == "nvfp4":
            assert lw.w13_packed is not None and lw.w13_scale is not None and lw.w13_global is not None
            assert lw.w2_packed is not None and lw.w2_scale is not None and lw.w2_global is not None
            routed = nvfp4_moe_forward(
                x,
                topk_ids,
                topk_weights,
                lw.w13_packed,
                lw.w13_scale,
                lw.w13_global,
                lw.w2_packed,
                lw.w2_scale,
                lw.w2_global,
                gate_first=True,
                act_buf=act_b,
                yr_buf=yr_b,
            )
        elif cfg.quant_kind == "fp8":
            assert lw.w13_packed is not None and lw.w13_scale is not None
            assert lw.w2_packed is not None and lw.w2_scale is not None
            routed = fp8_moe_forward(
                x, topk_ids, topk_weights, lw.w13_packed, lw.w13_scale, lw.w2_packed, lw.w2_scale, gate_first=True, act_buf=act_b, yr_buf=yr_b
            )
        else:
            assert lw.w13_packed is not None and lw.w2_packed is not None
            out = torch.zeros_like(x, dtype=torch.float32)
            xf = x.float()
            for exp_id in torch.unique(topk_ids).tolist():
                mask = topk_ids == int(exp_id)
                t_idx, k_idx = mask.nonzero(as_tuple=True)
                proj = xf[t_idx] @ lw.w13_packed[exp_id].float().T
                y = (F.silu(proj[:, 0::2]) * proj[:, 1::2]) @ lw.w2_packed[exp_id].float().T
                out.index_add_(0, t_idx, y * topk_weights[t_idx, k_idx].float().unsqueeze(-1))
            routed = out.to(x.dtype)
        return shared_out + routed

    def prefill_backbone_slot(self, slot: int, frame_rows: torch.Tensor, start_pos: int) -> torch.Tensor:
        assert self.final_norm is not None and self.gdn_pool.conv is not None and self.gdn_pool.recurrent is not None
        assert self.bb_kv_pool.k_pool is not None and self.bb_kv_pool.v_pool is not None
        seq_len = int(frame_rows.shape[0])
        if seq_len == 0:
            return torch.empty((0, self.cfg.hidden_size), dtype=self.dtype, device=self.device)
        cfg = self.cfg
        total_len = start_pos + seq_len
        if not self.bb_kv_pool.ensure_slot_tokens(slot, total_len):
            raise EngineOverloadedError("Drama 3 backbone PagedKVPool capacity exhausted")
        slot_pages = self.bb_kv_pool.block_table[slot]
        x = self.embed_backbone_rows(frame_rows)
        positions = torch.arange(start_pos, total_len, device=self.device, dtype=torch.int64)

        key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        conv_dim = 2 * key_dim + val_dim
        hv = cfg.linear_num_value_heads
        hq, hkv, d = cfg.num_attention_heads, cfg.num_kv_heads, cfg.head_dim

        q_idx = torch.arange(start_pos, total_len, device=self.device).unsqueeze(1)
        k_idx = torch.arange(0, total_len, device=self.device).unsqueeze(0)
        causal_mask = k_idx <= q_idx

        for lw in self.backbone_layers:
            normed = gemma_rms_norm(x, lw.input_norm, cfg.rms_norm_eps)
            if lw.layer_type == "linear_attention":
                assert lw.in_proj_all is not None and lw.conv_weight is not None
                assert lw.g_decay is not None and lw.dt_bias is not None and lw.gdn_norm is not None and lw.out_proj is not None
                qkv, z, b_in, a_in = F.linear(normed, lw.in_proj_all).split((conv_dim, val_dim, hv, hv), dim=-1)
                gdn_out = gdn_prefill_slot(
                    qkv,
                    z,
                    b_in,
                    a_in,
                    self.gdn_pool.conv[lw.attn_layer_idx],
                    self.gdn_pool.recurrent[lw.attn_layer_idx],
                    slot,
                    lw.conv_weight,
                    lw.g_decay,
                    lw.dt_bias,
                    lw.gdn_norm,
                    num_key_heads=cfg.linear_num_key_heads,
                    num_value_heads=hv,
                    head_dim=cfg.linear_value_head_dim,
                    eps=cfg.rms_norm_eps,
                )
                x = x + F.linear(gdn_out, lw.out_proj)
            else:
                assert lw.qkv_proj is not None and lw.q_norm is not None and lw.k_norm is not None and lw.o_proj is not None
                qg, k_raw, v_raw = F.linear(normed, lw.qkv_proj).split((2 * hq * d, hkv * d, hkv * d), dim=-1)
                qg_heads = qg.view(seq_len, hq, 2 * d)
                q_raw, gate = qg_heads[..., :d], qg_heads[..., d:].reshape(seq_len, hq * d)
                q = apply_partial_rope(
                    gemma_rms_norm(q_raw, lw.q_norm, cfg.rms_norm_eps),
                    self.bb_rope_cos,
                    self.bb_rope_sin,
                    positions,
                    cfg.rotary_dim,
                    interleaved=False,
                )
                k = apply_partial_rope(
                    gemma_rms_norm(k_raw.view(seq_len, hkv, d), lw.k_norm, cfg.rms_norm_eps),
                    self.bb_rope_cos,
                    self.bb_rope_sin,
                    positions,
                    cfg.rotary_dim,
                    interleaved=False,
                )
                v = v_raw.view(seq_len, hkv, d)
                k_layer = self.bb_kv_pool.k_pool[lw.attn_layer_idx]
                v_layer = self.bb_kv_pool.v_pool[lw.attn_layer_idx]
                paged_kv_write_prefill(k_layer, v_layer, k, v, slot_pages, start_pos)
                if start_pos == 0:
                    k_all, v_all = k, v
                else:
                    k_all, v_all = gather_paged_kv(k_layer, v_layer, slot_pages, total_len)
                attn = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k_all.transpose(0, 1).unsqueeze(0),
                    v_all.transpose(0, 1).unsqueeze(0),
                    attn_mask=causal_mask,
                    enable_gqa=(hq != hkv),
                )[0].transpose(0, 1).reshape(seq_len, hq * d)
                x = x + F.linear(attn * torch.sigmoid(gate), lw.o_proj)

            post = gemma_rms_norm(x, lw.post_attn_norm, cfg.rms_norm_eps)
            x = x + self._moe_layer_forward(post, lw, use_ws=False)

        return gemma_rms_norm(x, self.final_norm, cfg.rms_norm_eps)

    def prefill_tower_slot(
        self,
        slot: int,
        hidden_states: torch.Tensor,
        input_frames: torch.Tensor,
        next_frames: torch.Tensor,
        start_pos: int,
    ) -> None:
        seq_len = int(hidden_states.shape[0])
        if seq_len == 0:
            return
        cfg = self.cfg
        total_len = start_pos + seq_len
        if not self.tw_kv_pool.ensure_slot_tokens(slot, total_len):
            raise EngineOverloadedError("Drama 3 tower PagedKVPool capacity exhausted")
        positions = torch.arange(start_pos, total_len, device=self.device, dtype=torch.int64)
        q_idx = torch.arange(start_pos, total_len, device=self.device).unsqueeze(1)
        k_idx = torch.arange(0, total_len, device=self.device).unsqueeze(0)
        causal_mask = k_idx <= q_idx

        is_sem = (next_frames[:, 0] >= cfg.semantic_start_id) & (next_frames[:, 0] <= cfg.semantic_end_id)
        sh_in = self.tower_shared_input(input_frames)
        h = hidden_states
        for idx, tlw in enumerate(self.tower_shared_layers):
            h = self._prefill_one_tower_layer(
                slot, idx, tlw, h, next_frames[:, 1], is_sem, sh_in if idx == 0 else None, positions, start_pos, total_len, causal_mask
            )
        for r_idx, tlw in enumerate(self.tower_residual_layers):
            h = self._prefill_one_tower_layer(
                slot, cfg.tower_shared_layers + r_idx, tlw, h, next_frames[:, 1 + r_idx], is_sem, None, positions, start_pos, total_len, causal_mask
            )

    def _prefill_one_tower_layer(
        self,
        slot: int,
        layer_idx: int,
        tlw: TowerLayerWeights,
        hidden: torch.Tensor,
        codes: torch.Tensor,
        is_sem: torch.Tensor,
        shared_in: torch.Tensor | None,
        positions: torch.Tensor,
        start_pos: int,
        total_len: int,
        causal_mask: torch.Tensor,
    ) -> torch.Tensor:
        assert self.tw_kv_pool.k_pool is not None and self.tw_kv_pool.v_pool is not None
        cfg = self.cfg
        seq_len = int(hidden.shape[0])
        hq, hkv, d = cfg.tower_heads, cfg.tower_kv_heads, cfg.tower_head_dim
        emb = F.embedding(codes.clamp(0, cfg.codebook_size - 1), tlw.embedding)
        emb = torch.where(is_sem.unsqueeze(-1), emb, torch.zeros_like(emb))
        if shared_in is not None:
            emb = emb + shared_in
        mixed = F.linear(
            torch.cat((gemma_rms_norm(emb, tlw.enorm, cfg.tower_norm_eps), gemma_rms_norm(hidden, tlw.hnorm, cfg.tower_norm_eps)), dim=-1),
            tlw.eh_proj,
        )
        q, gate, k_raw, v_raw = F.linear(gemma_rms_norm(mixed, tlw.attn_norm, cfg.tower_norm_eps), tlw.wqkv).split(
            (hq * d, hq * d, hkv * d, hkv * d), dim=-1
        )
        q = apply_partial_rope(
            gemma_rms_norm(q.view(seq_len, hq, d), tlw.q_norm, cfg.tower_norm_eps),
            self.tw_rope_cos,
            self.tw_rope_sin,
            positions,
            cfg.tower_rotary_dim,
            interleaved=True,
        )
        k = apply_partial_rope(
            gemma_rms_norm(k_raw.view(seq_len, hkv, d), tlw.k_norm, cfg.tower_norm_eps),
            self.tw_rope_cos,
            self.tw_rope_sin,
            positions,
            cfg.tower_rotary_dim,
            interleaved=True,
        )
        v = v_raw.view(seq_len, hkv, d)
        slot_pages = self.tw_kv_pool.block_table[slot]
        k_layer = self.tw_kv_pool.k_pool[layer_idx]
        v_layer = self.tw_kv_pool.v_pool[layer_idx]
        paged_kv_write_prefill(k_layer, v_layer, k, v, slot_pages, start_pos)
        if start_pos == 0:
            k_all, v_all = k, v
        else:
            k_all, v_all = gather_paged_kv(k_layer, v_layer, slot_pages, total_len)

        attn = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k_all.transpose(0, 1).unsqueeze(0),
            v_all.transpose(0, 1).unsqueeze(0),
            attn_mask=causal_mask,
            enable_gqa=(hq != hkv),
        )[0].transpose(0, 1).reshape(seq_len, hq * d)
        x = mixed + F.linear(attn * torch.sigmoid(gate), tlw.wo)
        w1, w3 = F.linear(gemma_rms_norm(x, tlw.ffn_norm, cfg.tower_norm_eps), tlw.w13).chunk(2, dim=-1)
        x = x + F.linear(F.silu(w1) * w3, tlw.w2)
        return gemma_rms_norm(x, tlw.final_norm, cfg.tower_norm_eps)

    def _decode_tower_body(self, bsz: int) -> None:
        assert self.audio_head is not None and self.ws is not None
        cfg = self.cfg
        ws = self.ws
        slots = ws.slot_ids[:bsz]
        pos = ws.positions[:bsz]
        slens = ws.seq_lens[:bsz]
        safe_pos = pos.clamp(min=0, max=self.max_seq_len - 1)
        hidden = ws.hidden[:bsz]
        in_frames = ws.in_frames[:bsz]

        logits = F.linear(hidden, self.audio_head)
        main_tokens, code0, is_sem = sample_semantic_ras_gpu(
            logits,
            self.candidate_ids,
            ws.ras_window[:bsz],
            ws.temperature[:bsz],
            ws.top_k[:bsz],
            ws.top_p[:bsz],
            semantic_start_id=cfg.semantic_start_id,
            codebook_size=cfg.codebook_size,
            first_noise=ws.sem_noise[:bsz, 0],
            ras_noise=ws.sem_noise[:bsz, 1],
        )

        sh_in = self.tower_shared_input(in_frames)
        h = hidden
        for idx, tlw in enumerate(self.tower_shared_layers):
            h = self._decode_one_tower_layer(
                bsz, idx, tlw, h, code0, is_sem, sh_in if idx == 0 else None, slots, pos, slens, safe_pos
            )

        raw_k = ws.top_k[:bsz]
        cb_top_k = torch.where((raw_k > 0) & (raw_k < CODEBOOK_TOP_K), raw_k, torch.full_like(raw_k, CODEBOOK_TOP_K))
        codes = [code0]
        for r_idx, (tlw, head_w) in enumerate(zip(self.tower_residual_layers, self.codebook_heads)):
            h = self._decode_one_tower_layer(
                bsz, cfg.tower_shared_layers + r_idx, tlw, h, codes[-1], is_sem, None, slots, pos, slens, safe_pos
            )
            c_next = sample_top_k_top_p_gpu(
                F.linear(h, head_w),
                ws.temperature[:bsz],
                cb_top_k,
                ws.top_p[:bsz],
                keep_top_p_crossing_token=False,
                exp_noise=ws.cb_noise[:bsz, r_idx],
            )
            codes.append(c_next)

        stacked = torch.stack((main_tokens, *codes), dim=-1)
        stacked[:, 1:] = torch.where(is_sem.unsqueeze(-1), stacked[:, 1:], torch.zeros_like(stacked[:, 1:]))
        ws.out_frames[:bsz].copy_(stacked)

    def _decode_one_tower_layer(
        self,
        bsz: int,
        layer_idx: int,
        tlw: TowerLayerWeights,
        hidden: torch.Tensor,
        codes: torch.Tensor,
        is_sem: torch.Tensor,
        shared_in: torch.Tensor | None,
        slots: torch.Tensor,
        pos: torch.Tensor,
        slens: torch.Tensor,
        safe_pos: torch.Tensor,
    ) -> torch.Tensor:
        assert self.tw_kv_pool.k_pool is not None and self.tw_kv_pool.v_pool is not None and self.ws is not None
        cfg = self.cfg
        hq, hkv, d = cfg.tower_heads, cfg.tower_kv_heads, cfg.tower_head_dim
        emb = F.embedding(codes.clamp(0, cfg.codebook_size - 1), tlw.embedding)
        emb = torch.where(is_sem.unsqueeze(-1), emb, torch.zeros_like(emb))
        if shared_in is not None:
            emb = emb + shared_in
        mixed = F.linear(
            torch.cat((gemma_rms_norm(emb, tlw.enorm, cfg.tower_norm_eps), gemma_rms_norm(hidden, tlw.hnorm, cfg.tower_norm_eps)), dim=-1),
            tlw.eh_proj,
        )
        q, gate, k_raw, v_raw = F.linear(gemma_rms_norm(mixed, tlw.attn_norm, cfg.tower_norm_eps), tlw.wqkv).split(
            (hq * d, hq * d, hkv * d, hkv * d), dim=-1
        )
        q = apply_partial_rope(
            gemma_rms_norm(q.view(bsz, hq, d), tlw.q_norm, cfg.tower_norm_eps),
            self.tw_rope_cos,
            self.tw_rope_sin,
            safe_pos,
            cfg.tower_rotary_dim,
            interleaved=True,
        )
        k = apply_partial_rope(
            gemma_rms_norm(k_raw.view(bsz, hkv, d), tlw.k_norm, cfg.tower_norm_eps),
            self.tw_rope_cos,
            self.tw_rope_sin,
            safe_pos,
            cfg.tower_rotary_dim,
            interleaved=True,
        )
        v = v_raw.view(bsz, hkv, d)
        k_layer = self.tw_kv_pool.k_pool[layer_idx]
        v_layer = self.tw_kv_pool.v_pool[layer_idx]
        paged_kv_write_decode(k_layer, v_layer, k, v, self.tw_kv_pool.block_table, slots, pos)
        attn = paged_gqa_decode(
            q,
            k_layer,
            v_layer,
            self.tw_kv_pool.block_table,
            slots,
            slens,
            max_kv_splits=16,
            workspace=(self.ws.tw_splitk_o[:bsz], self.ws.tw_splitk_lse[:bsz]),
            out=self.ws.tower_attn_out,
        ).reshape(bsz, hq * d)
        x = mixed + F.linear(attn * torch.sigmoid(gate), tlw.wo)
        w1, w3 = F.linear(gemma_rms_norm(x, tlw.ffn_norm, cfg.tower_norm_eps), tlw.w13).chunk(2, dim=-1)
        x = x + F.linear(F.silu(w1) * w3, tlw.w2)
        return gemma_rms_norm(x, tlw.final_norm, cfg.tower_norm_eps)

    def _decode_backbone_body(self, bsz: int) -> None:
        assert self.final_norm is not None and self.ws is not None
        assert self.gdn_pool.conv is not None and self.gdn_pool.recurrent is not None
        assert self.bb_kv_pool.k_pool is not None and self.bb_kv_pool.v_pool is not None
        cfg = self.cfg
        ws = self.ws
        slots = ws.slot_ids[:bsz]
        pos = ws.positions[:bsz]
        slens = ws.seq_lens[:bsz]
        safe_pos = pos.clamp(min=0, max=self.max_seq_len - 1)
        x = self.embed_backbone_rows(ws.in_frames[:bsz])

        key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        conv_dim = 2 * key_dim + val_dim
        hv = cfg.linear_num_value_heads
        hq, hkv, d = cfg.num_attention_heads, cfg.num_kv_heads, cfg.head_dim

        for lw in self.backbone_layers:
            normed = gemma_rms_norm(x, lw.input_norm, cfg.rms_norm_eps)
            if lw.layer_type == "linear_attention":
                assert lw.in_proj_all is not None and lw.conv_weight is not None
                assert lw.g_decay is not None and lw.dt_bias is not None and lw.gdn_norm is not None and lw.out_proj is not None
                qkv, z, b_in, a_in = F.linear(normed, lw.in_proj_all).split((conv_dim, val_dim, hv, hv), dim=-1)
                gdn_out = gdn_decode_step(
                    qkv,
                    z,
                    b_in,
                    a_in,
                    self.gdn_pool.conv[lw.attn_layer_idx],
                    self.gdn_pool.recurrent[lw.attn_layer_idx],
                    slots,
                    lw.conv_weight,
                    lw.g_decay,
                    lw.dt_bias,
                    lw.gdn_norm,
                    num_key_heads=cfg.linear_num_key_heads,
                    num_value_heads=hv,
                    head_dim=cfg.linear_value_head_dim,
                    eps=cfg.rms_norm_eps,
                    mixed_buf=ws.gdn_mixed,
                    raw_out_buf=ws.gdn_raw_out,
                )
                x = x + F.linear(gdn_out, lw.out_proj)
            else:
                assert lw.qkv_proj is not None and lw.q_norm is not None and lw.k_norm is not None and lw.o_proj is not None
                qg, k_raw, v_raw = F.linear(normed, lw.qkv_proj).split((2 * hq * d, hkv * d, hkv * d), dim=-1)
                qg_heads = qg.view(bsz, hq, 2 * d)
                q_raw, gate = qg_heads[..., :d], qg_heads[..., d:].reshape(bsz, hq * d)
                q = apply_partial_rope(
                    gemma_rms_norm(q_raw, lw.q_norm, cfg.rms_norm_eps),
                    self.bb_rope_cos,
                    self.bb_rope_sin,
                    safe_pos,
                    cfg.rotary_dim,
                    interleaved=False,
                )
                k = apply_partial_rope(
                    gemma_rms_norm(k_raw.view(bsz, hkv, d), lw.k_norm, cfg.rms_norm_eps),
                    self.bb_rope_cos,
                    self.bb_rope_sin,
                    safe_pos,
                    cfg.rotary_dim,
                    interleaved=False,
                )
                v = v_raw.view(bsz, hkv, d)
                k_layer = self.bb_kv_pool.k_pool[lw.attn_layer_idx]
                v_layer = self.bb_kv_pool.v_pool[lw.attn_layer_idx]
                paged_kv_write_decode(k_layer, v_layer, k, v, self.bb_kv_pool.block_table, slots, pos)
                attn = paged_gqa_decode(
                    q,
                    k_layer,
                    v_layer,
                    self.bb_kv_pool.block_table,
                    slots,
                    slens,
                    max_kv_splits=16,
                    workspace=(ws.bb_splitk_o[:bsz], ws.bb_splitk_lse[:bsz]),
                    out=ws.attn_out,
                ).reshape(bsz, hq * d)
                x = x + F.linear(attn * torch.sigmoid(gate), lw.o_proj)

            post = gemma_rms_norm(x, lw.post_attn_norm, cfg.rms_norm_eps)
            x = x + self._moe_layer_forward(post, lw, use_ws=True)

        ws.hidden[:bsz].copy_(gemma_rms_norm(x, self.final_norm, cfg.rms_norm_eps))

    # ------------------------------------------------------------------
    # Shared-Pool CUDA Graph Capture
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def warmup_and_capture(self, buckets: tuple[int, ...] | None = None) -> None:
        if self.device.type != "cuda" or self.ws is None:
            return
        if buckets is None:
            cand = [b for b in (1, 2, 4, 8, 16, 32) if b <= self.max_streams]
            if self.max_streams not in cand:
                cand.append(self.max_streams)
            buckets = tuple(sorted(cand))
        self._graph_buckets = buckets
        self._tower_graphs.clear()
        self._backbone_graphs.clear()

        scratch = self.gdn_pool.scratch_slot
        with torch.cuda.device(self.device):
            dummy_rows = torch.zeros((16, 1 + self.cfg.num_codebooks), dtype=torch.int64, device=self.device)
            dummy_rows[:, 0] = self.cfg.semantic_start_id
            self.gdn_pool.reset_slot(scratch)
            self.bb_kv_pool.ensure_slot_tokens(scratch, 32)
            self.tw_kv_pool.ensure_slot_tokens(scratch, 32)
            h_pre = self.prefill_backbone_slot(scratch, dummy_rows, 0)
            self.prefill_tower_slot(scratch, h_pre[:-1], dummy_rows[:-1], dummy_rows[1:], 0)

            pool = torch.cuda.graph_pool_handle()
            capture_stream = self._sched_stream or torch.cuda.Stream(self.device)
            ws = self.ws
            ws.slot_ids.fill_(scratch)
            ws.positions.fill_(15)
            ws.seq_lens.fill_(16)
            ws.hidden.zero_()
            ws.in_frames.zero_()
            ws.in_frames[:, 0] = self.cfg.semantic_start_id
            ws.ras_window.fill_(-1)
            ws.temperature.fill_(1.0)
            ws.top_k.fill_(0)
            ws.top_p.fill_(0.9)

            largest = max(buckets)
            capture_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(capture_stream):
                self._decode_tower_body(largest)
                self._decode_backbone_body(largest)
            capture_stream.synchronize()

            for b in reversed(buckets):
                g_tw = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_tw, pool=pool, stream=capture_stream):
                    self._decode_tower_body(b)
                g_bb = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_bb, pool=pool, stream=capture_stream):
                    self._decode_backbone_body(b)
                self._tower_graphs[b] = g_tw
                self._backbone_graphs[b] = g_bb

            torch.cuda.current_stream(self.device).wait_stream(capture_stream)
            self.gdn_pool.reset_slot(scratch)
            self.bb_kv_pool.free_slot(scratch)
            self.tw_kv_pool.free_slot(scratch)
            self._captured_bb_gen = self.bb_kv_pool.generation
            self._captured_tw_gen = self.tw_kv_pool.generation
            torch.cuda.synchronize(self.device)

    def _pick_bucket(self, count: int) -> int | None:
        if not self.capture_graphs:
            return None
        if self._captured_bb_gen != self.bb_kv_pool.generation or self._captured_tw_gen != self.tw_kv_pool.generation:
            self.warmup_and_capture(self._graph_buckets or None)
        for b in self._graph_buckets:
            if b >= count:
                return b
        return None

    # ------------------------------------------------------------------
    # Codec, Prefix Cache & Continuous Scheduler
    # ------------------------------------------------------------------

    def encode_text_ids(self, segment: str) -> list[int]:
        if self.tokenizer is None:
            raise RuntimeError("Drama3ModelRunner has no tokenizer attached")
        return list(self.tokenizer.encode(segment).ids)

    def _codec_context(self):
        if self.device.type == "cuda" and self._codec_stream is not None:
            return CudaStreamContext(self.device, self._codec_stream)
        return nullcontext()

    def stats(self) -> dict[str, Any]:
        return {
            "quantization": self.cfg.quant_kind,
            "active_streams": int(self._active_streams),
            "queued_requests": int(self._job_queue.qsize()),
            "prefix_cache_size": len(self._prefix_cache),
            "ref_cache_size": len(self.ref_cache._mem) if self.ref_cache is not None else 0,
            "kv_pages_allocated": int(self.bb_kv_pool.num_pages + self.tw_kv_pool.num_pages),
        }

    def encode_reference_audio(self, audio_path_or_bytes: str | Path | bytes) -> torch.Tensor:
        if self.codec is None:
            raise RuntimeError("Drama3ModelRunner has no codec attached")
        raw_bytes = Path(audio_path_or_bytes).read_bytes() if isinstance(audio_path_or_bytes, (str, Path)) else bytes(audio_path_or_bytes)
        digest = hashlib.sha256(raw_bytes).hexdigest()[:24]
        if self.ref_cache is not None:
            cached = self.ref_cache.get(digest)
            if cached is not None:
                return cached
        samples = decode_audio_bytes_mono(raw_bytes, SAMPLE_RATE)
        if samples.size == 0:
            raise ValueError("Reference audio clip is empty")
        with self._codec_lock, self._codec_context(), torch.inference_mode():
            wav_t = torch.from_numpy(samples).unsqueeze(0).to(self.device, dtype=torch.float32)
            gpu_codes = self.codec.encode(wav_t)[0]
            codes = gpu_codes.to(device="cpu", dtype=torch.int64, non_blocking=(self._codec_stream is not None)).contiguous()
            if self._codec_stream is not None:
                self._codec_stream.synchronize()
        if self.ref_cache is not None:
            self.ref_cache.put(digest, codes)
        return codes

    def decode_codes_to_wav_bytes(self, codes: torch.Tensor) -> bytes:
        if self.codec is None:
            raise RuntimeError("Drama3ModelRunner has no codec attached")
        if codes.ndim != 2 or codes.shape[1] == 0:
            return b""
        with self._codec_lock, self._codec_context(), torch.inference_mode():
            gpu_codes = codes.unsqueeze(0).to(self.device, dtype=torch.int64)
            gpu_audio = self.codec.decode(gpu_codes)[0].detach()
            cpu_audio = gpu_audio.to(device="cpu", non_blocking=(self._codec_stream is not None))
            if self._codec_stream is not None:
                self._codec_stream.synchronize()
            audio = cpu_audio.numpy()
        return encode_float32_wav(audio, SAMPLE_RATE)

    def _free_slot_resources(self, slot: int) -> None:
        self.gdn_pool.reset_slot(slot)
        self.bb_kv_pool.free_slot(slot)
        self.tw_kv_pool.free_slot(slot)

    @torch.inference_mode()
    def _admit_job(self, slot: int, job: _SpeechJob, *, has_active_peers: bool = False) -> _ActiveSlot:
        prefix_rows, suffix_rows, pkey = build_prompt_prefix_and_suffix(
            job.text,
            job.references,
            self.encode_text_ids,
            semantic_start_id=self.cfg.semantic_start_id,
            num_codebooks=self.cfg.num_codebooks,
        )
        total_prompt_len = prefix_rows.shape[0] + suffix_rows.shape[0]
        max_allowed = self.max_seq_len - 16
        if total_prompt_len >= max_allowed:
            raise ValueError(
                f"Drama 3 prompt ({total_prompt_len} tokens) exceeds max_seq_len ({self.max_seq_len}); "
                "use a shorter reference clip (<25 s) or shorter line."
            )
        job.max_new_tokens = max(1, min(int(job.max_new_tokens), self.max_seq_len - total_prompt_len - 1))
        init_reserve = total_prompt_len + min(64, job.max_new_tokens)
        peer_reserve = total_prompt_len + min(256, job.max_new_tokens)

        snap = self._prefix_cache.get(pkey) if (pkey and self.prefix_cache_entries > 0) else None
        if has_active_peers:
            shared_full = len(snap.bb_kv_snap.shared_full_pages) if (snap is not None and snap.prefix_len == prefix_rows.shape[0]) else 0
            est_blocks = max(1, ((peer_reserve + PAGE_SIZE - 1) // PAGE_SIZE) - shared_full)
            if not self.bb_kv_pool.reclaim_until_satisfiable(est_blocks) or not self.tw_kv_pool.reclaim_until_satisfiable(est_blocks):
                raise _KVCapacityDeferredError()

        restored_from_cache = False
        if snap is not None and snap.prefix_len == prefix_rows.shape[0]:
            self._prefix_cache.move_to_end(pkey)
            bb_ok = self.bb_kv_pool.restore_prefix(slot, snap.bb_kv_snap, init_reserve)
            tw_ok = bb_ok and self.tw_kv_pool.restore_prefix(slot, snap.tw_kv_snap, init_reserve)
            if bb_ok and tw_ok:
                restored_from_cache = True
                self.gdn_pool.restore_slot(slot, snap.gdn_snap)
                suf_gpu = suffix_rows.to(self.device)
                suf_h = self.prefill_backbone_slot(slot, suf_gpu, snap.prefix_len)
                cat_h = torch.cat((snap.last_hidden, suf_h[:-1]), dim=0)
                cat_in = torch.cat((snap.last_frame, suf_gpu[:-1]), dim=0)
                self.prefill_tower_slot(slot, cat_h, cat_in, suf_gpu, snap.prefix_len - 1)
                last_hidden = suf_h[-1].clone()
                last_frame = suf_gpu[-1].clone()
                full_tail = torch.cat((snap.ras_tail, suf_gpu[:, 0]), dim=0)[-RAS_WINDOW:]
                ras = torch.full((RAS_WINDOW,), -1, dtype=torch.int64, device=self.device)
                ras[RAS_WINDOW - full_tail.numel() :] = full_tail
            else:
                self._free_slot_resources(slot)
                if has_active_peers:
                    raise _KVCapacityDeferredError()

        if not restored_from_cache:
            self._free_slot_resources(slot)
            if not self.bb_kv_pool.ensure_slot_tokens(slot, init_reserve) or not self.tw_kv_pool.ensure_slot_tokens(slot, init_reserve):
                self._free_slot_resources(slot)
                if has_active_peers:
                    raise _KVCapacityDeferredError()
                raise EngineOverloadedError("Drama 3 PagedKVPool capacity exhausted during admission")
            if pkey and self.prefix_cache_entries > 0 and prefix_rows.shape[0] >= 16:
                pre_gpu = prefix_rows.to(self.device)
                pre_h = self.prefill_backbone_slot(slot, pre_gpu, 0)
                if pre_gpu.shape[0] > 1:
                    self.prefill_tower_slot(slot, pre_h[:-1], pre_gpu[:-1], pre_gpu[1:], 0)
                pre_ras = torch.full((RAS_WINDOW,), -1, dtype=torch.int64, device=self.device)
                ptail = pre_gpu[-RAS_WINDOW:, 0]
                pre_ras[RAS_WINDOW - ptail.numel() :] = ptail
                snap_new = _Drama3PrefixSnapshot(
                    prefix_len=int(pre_gpu.shape[0]),
                    gdn_snap=self.gdn_pool.capture_slot(slot),
                    bb_kv_snap=self.bb_kv_pool.capture_prefix(slot, int(pre_gpu.shape[0])),
                    tw_kv_snap=self.tw_kv_pool.capture_prefix(slot, max(0, int(pre_gpu.shape[0]) - 1)),
                    last_hidden=pre_h[-1:].clone(),
                    last_frame=pre_gpu[-1:].clone(),
                    ras_tail=pre_ras.clone(),
                )
                old_existing = self._prefix_cache.pop(pkey, None)
                if old_existing is not None:
                    self.bb_kv_pool.release_prefix_snapshot(old_existing.bb_kv_snap)
                    self.tw_kv_pool.release_prefix_snapshot(old_existing.tw_kv_snap)
                self._prefix_cache[pkey] = snap_new
                while len(self._prefix_cache) > self.prefix_cache_entries:
                    _, evicted = self._prefix_cache.popitem(last=False)
                    self.bb_kv_pool.release_prefix_snapshot(evicted.bb_kv_snap)
                    self.tw_kv_pool.release_prefix_snapshot(evicted.tw_kv_snap)

                suf_gpu = suffix_rows.to(self.device)
                suf_h = self.prefill_backbone_slot(slot, suf_gpu, pre_gpu.shape[0])
                cat_h = torch.cat((pre_h[-1:], suf_h[:-1]), dim=0)
                cat_in = torch.cat((pre_gpu[-1:], suf_gpu[:-1]), dim=0)
                self.prefill_tower_slot(slot, cat_h, cat_in, suf_gpu, pre_gpu.shape[0] - 1)
                last_hidden = suf_h[-1].clone()
                last_frame = suf_gpu[-1].clone()
                full_tail = torch.cat((pre_ras, suf_gpu[:, 0]), dim=0)[-RAS_WINDOW:]
                ras = torch.full((RAS_WINDOW,), -1, dtype=torch.int64, device=self.device)
                ras[RAS_WINDOW - full_tail.numel() :] = full_tail
            else:
                all_gpu = torch.cat((prefix_rows, suffix_rows), dim=0).to(self.device)
                all_h = self.prefill_backbone_slot(slot, all_gpu, 0)
                if all_gpu.shape[0] > 1:
                    self.prefill_tower_slot(slot, all_h[:-1], all_gpu[:-1], all_gpu[1:], 0)
                last_hidden = all_h[-1].clone()
                last_frame = all_gpu[-1].clone()
                ras = torch.full((RAS_WINDOW,), -1, dtype=torch.int64, device=self.device)
                tail = all_gpu[-RAS_WINDOW:, 0]
                ras[RAS_WINDOW - tail.numel() :] = tail

        gen: torch.Generator | None = None
        if job.seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed((int(job.seed) + 7919 * job.attempt) & 0x7FFFFFFF)

        return _ActiveSlot(
            slot=slot,
            job=job,
            pos=total_prompt_len - 1,
            hidden=last_hidden,
            last_frame=last_frame,
            ras_window=ras,
            generator=gen,
        )

    def _sync_active_from_ws(self, active: list[_ActiveSlot]) -> None:
        if not self._cohort_tokens or not active or self.ws is None:
            self._cohort_tokens = ()
            return
        if tuple(id(s) for s in active) == self._cohort_tokens:
            ws = self.ws
            for i, s in enumerate(active):
                s.hidden = ws.hidden[i].clone()
                s.last_frame = ws.in_frames[i].clone()
                s.ras_window = ws.ras_window[i].clone()
        self._cohort_tokens = ()

    def _stage_cohort_to_ws(self, active: list[_ActiveSlot], run_b: int) -> None:
        assert self.ws is not None
        n = len(active)
        ws = self.ws
        nb = self.device.type == "cuda"
        scratch = self.gdn_pool.scratch_slot
        for i, s in enumerate(active):
            ws.host_slot_ids[i] = s.slot
            ws.host_positions[i] = s.pos
            ws.host_seq_lens[i] = s.pos + 1
            ws.host_temperature[i] = max(float(s.job.temperature), MIN_TEMPERATURE)
            ws.host_top_k[i] = int(s.job.top_k)
            ws.host_top_p[i] = float(s.job.top_p)
        if run_b > n:
            ws.host_slot_ids[n:run_b] = scratch
            ws.host_positions[n:run_b] = -1
            ws.host_seq_lens[n:run_b] = 0
            ws.host_temperature[n:run_b] = 1.0
            ws.host_top_k[n:run_b] = 0
            ws.host_top_p[n:run_b] = 0.9
        ws.slot_ids[:run_b].copy_(ws.host_slot_ids[:run_b], non_blocking=nb)
        ws.positions[:run_b].copy_(ws.host_positions[:run_b], non_blocking=nb)
        ws.seq_lens[:run_b].copy_(ws.host_seq_lens[:run_b], non_blocking=nb)
        ws.temperature[:run_b].copy_(ws.host_temperature[:run_b], non_blocking=nb)
        ws.top_k[:run_b].copy_(ws.host_top_k[:run_b], non_blocking=nb)
        ws.top_p[:run_b].copy_(ws.host_top_p[:run_b], non_blocking=nb)
        torch.stack([s.hidden for s in active], dim=0, out=ws.hidden[:n])
        torch.stack([s.last_frame for s in active], dim=0, out=ws.in_frames[:n])
        torch.stack([s.ras_window for s in active], dim=0, out=ws.ras_window[:n])

    @torch.inference_mode()
    def _step_active_slots(self, active: list[_ActiveSlot]) -> list[tuple[_ActiveSlot, torch.Tensor, bool]]:
        assert self.ws is not None
        cfg = self.cfg
        ws = self.ws

        if any(s.job.cancel_event.is_set() or s.job.future.cancelled() for s in active):
            self._sync_active_from_ws(active)
            kept: list[_ActiveSlot] = []
            cancelled_out: list[tuple[_ActiveSlot, torch.Tensor, bool]] = []
            empty_codes = torch.zeros((cfg.num_codebooks, 0), dtype=torch.int64)
            for s in active:
                if s.job.cancel_event.is_set() or s.job.future.cancelled():
                    cancelled_out.append((s, empty_codes, False))
                else:
                    kept.append(s)
            active[:] = kept
            if not active:
                self._cohort_tokens = ()
                return cancelled_out
        else:
            cancelled_out = []

        # Ensure PagedKVPool blocks for `pos + 2` before replaying decode graphs
        kv_exhausted: list[_ActiveSlot] = []
        for s in active:
            if not self.bb_kv_pool.ensure_slot_tokens(s.slot, s.pos + 2) or not self.tw_kv_pool.ensure_slot_tokens(s.slot, s.pos + 2):
                kv_exhausted.append(s)
        if kv_exhausted:
            self._sync_active_from_ws(active)
            empty_codes = torch.zeros((cfg.num_codebooks, 0), dtype=torch.int64)
            exhausted_ids = {id(s) for s in kv_exhausted}
            kept_after_kv: list[_ActiveSlot] = []
            for s in active:
                if id(s) in exhausted_ids:
                    if not s.job.future.done():
                        s.job.future.set_exception(
                            EngineOverloadedError("Drama 3 PagedKVPool capacity exhausted during decode")
                        )
                    cancelled_out.append((s, empty_codes, False))
                else:
                    kept_after_kv.append(s)
            active[:] = kept_after_kv
            self._cohort_tokens = ()
            if not active:
                return cancelled_out

        n = len(active)
        bucket = self._pick_bucket(n)
        run_b = bucket if bucket is not None else n
        cur_tokens = tuple(id(s) for s in active)
        if cur_tokens != self._cohort_tokens:
            self._stage_cohort_to_ws(active, run_b)

        if any(s.generator is not None for s in active):
            for i, s in enumerate(active):
                ws.sem_noise[i].exponential_(1.0, generator=s.generator)
                if ws.cb_noise.shape[1] > 0:
                    ws.cb_noise[i].exponential_(1.0, generator=s.generator)
        else:
            ws.sem_noise[:n].exponential_(1.0)
            if ws.cb_noise.shape[1] > 0:
                ws.cb_noise[:n].exponential_(1.0)

        if bucket is not None and bucket in self._tower_graphs:
            self._tower_graphs[bucket].replay()
        else:
            self._decode_tower_body(run_b)

        nb = self.device.type == "cuda"
        ws.host_out_frames[:n].copy_(ws.out_frames[:n], non_blocking=nb)
        if nb:
            torch.cuda.current_stream(self.device).synchronize()
        sampled_cpu = ws.host_out_frames[:n]
        rows_py = sampled_cpu.tolist()

        continuing: list[_ActiveSlot] = []
        cont_indices: list[int] = []
        finished: list[tuple[_ActiveSlot, torch.Tensor, bool]] = list(cancelled_out)

        for i, s in enumerate(active):
            row_py = rows_py[i]
            main_id = int(row_py[0])
            done = False
            stalled = False
            if main_id == cfg.eos_token_id:
                done = True
            else:
                if cfg.semantic_start_id <= main_id <= cfg.semantic_end_id:
                    s.frames.append(sampled_cpu[i, 1:].clone())
                    s.code0_history.append(int(row_py[1]))
                    if len(s.code0_history) >= STALL_WINDOW and len(set(s.code0_history[-STALL_WINDOW:])) <= STALL_DISTINCT:
                        keep = max(0, len(s.frames) - STALL_WINDOW + STALL_TAIL)
                        del s.frames[keep:]
                        done = True
                        stalled = True
                if not done and (len(s.frames) >= s.job.max_new_tokens or s.pos + 2 >= self.max_seq_len):
                    done = True

            if done:
                codes = torch.stack(s.frames, dim=-1).contiguous() if s.frames else torch.zeros((cfg.num_codebooks, 0), dtype=torch.int64)
                finished.append((s, codes, stalled))
            else:
                s.pos += 1
                continuing.append(s)
                cont_indices.append(i)

        nc = len(continuing)
        if nc == n:
            ws.positions[:n].add_(1)
            ws.seq_lens[:n].add_(1)
            ws.in_frames[:n].copy_(ws.out_frames[:n])
            ws.ras_window[:n, :-1].copy_(ws.ras_window[:n, 1:].clone())
            ws.ras_window[:n, -1].copy_(ws.out_frames[:n, 0])
            if bucket is not None and bucket in self._backbone_graphs:
                self._backbone_graphs[bucket].replay()
            else:
                self._decode_backbone_body(run_b)
            self._cohort_tokens = cur_tokens
        elif nc > 0:
            sampled_gpu = ws.out_frames[:n].clone()
            prev_ras = ws.ras_window[:n].clone()
            for s, idx in zip(continuing, cont_indices):
                s.last_frame = sampled_gpu[idx]
                s.ras_window = torch.cat((prev_ras[idx, 1:], sampled_gpu[idx, :1]), dim=0)
            b_bb = self._pick_bucket(nc)
            run_bb = b_bb if b_bb is not None else nc
            scratch = self.gdn_pool.scratch_slot
            for i, s in enumerate(continuing):
                ws.host_slot_ids[i] = s.slot
                ws.host_positions[i] = s.pos
                ws.host_seq_lens[i] = s.pos + 1
            if run_bb > nc:
                ws.host_slot_ids[nc:run_bb] = scratch
                ws.host_positions[nc:run_bb] = -1
                ws.host_seq_lens[nc:run_bb] = 0
            ws.slot_ids[:run_bb].copy_(ws.host_slot_ids[:run_bb], non_blocking=nb)
            ws.positions[:run_bb].copy_(ws.host_positions[:run_bb], non_blocking=nb)
            ws.seq_lens[:run_bb].copy_(ws.host_seq_lens[:run_bb], non_blocking=nb)
            torch.stack([s.last_frame for s in continuing], dim=0, out=ws.in_frames[:nc])
            if b_bb is not None and b_bb in self._backbone_graphs:
                self._backbone_graphs[b_bb].replay()
            else:
                self._decode_backbone_body(run_bb)
            for i, s in enumerate(continuing):
                s.hidden = ws.hidden[i].clone()
            self._cohort_tokens = ()
        else:
            self._cohort_tokens = ()

        active[:] = continuing
        return finished

    def start(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._cohort_tokens = ()
        self._worker_thread = threading.Thread(target=self._scheduler_loop, name="h3-drama3-sched", daemon=True)
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._job_queue.put(None)
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=10.0)
            self._worker_thread = None
        self._active_streams = 0
        self._cohort_tokens = ()
        self._clear_prefix_cache()

    def _scheduler_loop(self) -> None:
        ctx = (
            CudaStreamContext(self.device, self._sched_stream)
            if (self.device.type == "cuda" and self._sched_stream is not None)
            else nullcontext()
        )
        free_slots: collections.deque[int] = collections.deque(range(self.max_streams))
        active: list[_ActiveSlot] = []
        retry_queue: collections.deque[_SpeechJob] = collections.deque()

        with ctx, torch.inference_mode():
            while not self._stop_event.is_set():
                while free_slots:
                    if retry_queue:
                        job: _SpeechJob | None = retry_queue.popleft()
                    else:
                        try:
                            job = self._job_queue.get(timeout=0.05) if not active else self._job_queue.get_nowait()
                        except queue.Empty:
                            break
                    if job is None:
                        for s in active:
                            self._free_slot_resources(s.slot)
                            if not s.job.future.done():
                                s.job.future.set_exception(RuntimeError("h3-serve drama3 shutting down"))
                        self._active_streams = 0
                        return
                    if job.future.cancelled() or job.cancel_event.is_set():
                        if not job.future.done():
                            job.future.cancel()
                        continue
                    if active and self._cohort_tokens:
                        self._sync_active_from_ws(active)
                    slot = free_slots.popleft()
                    try:
                        active.append(self._admit_job(slot, job, has_active_peers=bool(active)))
                    except _KVCapacityDeferredError:
                        self._free_slot_resources(slot)
                        free_slots.appendleft(slot)
                        retry_queue.appendleft(job)
                        break
                    except BaseException as exc:
                        self._free_slot_resources(slot)
                        free_slots.appendleft(slot)
                        if not job.future.done():
                            job.future.set_exception(exc)

                self._active_streams = len(active)
                if not active:
                    continue

                try:
                    finished = self._step_active_slots(active)
                except BaseException as exc:
                    self._cohort_tokens = ()
                    for s in active:
                        self._free_slot_resources(s.slot)
                        free_slots.append(s.slot)
                        if not s.job.future.done():
                            s.job.future.set_exception(exc)
                    active.clear()
                    self._active_streams = 0
                    continue

                for s, codes, stalled in finished:
                    self._free_slot_resources(s.slot)
                    free_slots.append(s.slot)
                    if s.job.future.done():
                        continue
                    if s.job.cancel_event.is_set() or s.job.future.cancelled():
                        if not s.job.future.done():
                            s.job.future.cancel()
                        continue
                    num_frames = int(codes.shape[1])
                    if num_frames < OPENING_FRAMES and (num_frames == 0 or stalled) and s.job.attempt + 1 < OPENING_ATTEMPTS:
                        s.job.attempt += 1
                        retry_queue.append(s.job)
                        continue
                    if not s.job.future.done():
                        s.job.future.set_result(codes)
                self._active_streams = len(active)

    def generate_codes(
        self,
        *,
        text: str,
        references: list[tuple[str, torch.Tensor]] | None = None,
        max_new_tokens: int = 2048,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 0,
        seed: int | None = None,
        timeout: float = 600.0,
        cancel_event: threading.Event | None = None,
    ) -> torch.Tensor:
        if self._job_queue.qsize() >= self.max_pending_requests:
            raise EngineOverloadedError(f"Drama 3 queue is full ({self.max_pending_requests} pending requests)")
        with self._state_lock:
            if self._sleeping:
                raise RuntimeError("Drama 3 runner is asleep; call wake_up() before generating speech.")
            self._inflight_calls += 1
        try:
            self.start()
            fut: concurrent.futures.Future = concurrent.futures.Future()
            ev = cancel_event or threading.Event()
            job = _SpeechJob(
                text=text,
                references=list(references or ()),
                max_new_tokens=int(max_new_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                top_k=int(top_k),
                seed=seed,
                future=fut,
                cancel_event=ev,
            )
            self._job_queue.put(job)
            try:
                return fut.result(timeout=timeout)
            except concurrent.futures.CancelledError:
                if ev.is_set():
                    return torch.zeros((self.cfg.num_codebooks, 0), dtype=torch.int64)
                raise
            except BaseException:
                ev.set()
                fut.cancel()
                raise
        finally:
            with self._state_lock:
                self._inflight_calls -= 1

    def synthesize_wav(
        self,
        *,
        text: str,
        references: list[tuple[Path | bytes, str]] | None = None,
        max_new_tokens: int = 2048,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 0,
        seed: int | None = None,
        timeout: float = 600.0,
        cancel_event: threading.Event | None = None,
    ) -> bytes:
        with self._state_lock:
            if self._sleeping:
                raise RuntimeError("Drama 3 runner is asleep; call wake_up() before synthesizing speech.")
            self._inflight_calls += 1
        try:
            validate_drama3_caller_text(text, "input")
            encoded_refs: list[tuple[str, torch.Tensor]] = []
            for idx, (audio_src, transcript) in enumerate(references or ()):
                validate_drama3_caller_text(transcript, f"references.{idx}")
                codes = self.encode_reference_audio(audio_src)
                encoded_refs.append((transcript, codes))
            gen_codes = self.generate_codes(
                text=text,
                references=encoded_refs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                timeout=timeout,
                cancel_event=cancel_event,
            )
            if gen_codes.shape[1] == 0:
                return b""
            return self.decode_codes_to_wav_bytes(gen_codes)
        finally:
            with self._state_lock:
                self._inflight_calls -= 1


__all__ = [
    "BackboneLayerWeights",
    "Drama3EngineConfig",
    "Drama3ModelRunner",
    "OPENING_ATTEMPTS",
    "OPENING_FRAMES",
    "STALL_DISTINCT",
    "STALL_TAIL",
    "STALL_WINDOW",
    "TowerLayerWeights",
    "build_prompt_prefix_and_suffix",
    "validate_drama3_caller_text",
    "with_speaker_tag",
]
