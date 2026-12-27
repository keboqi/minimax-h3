"""Native PyTorch + Triton `Zyphra/ZONOS3-Small` unified runner (`h3_app.serve.models.zonos3`).

Implements bit-exact numerical parity with `Zyphra/ZONOS3-Small` (`afdf4d000d14`) across all
tasks in one co-resident runner (zero `zonos3`, `vllm_omni`, `sglang_omni`, or `transformers` imports):
- 48-layer Hybrid Backbone (`36` GatedDeltaNet + `12` Global Causal GQA with `temp_abs` & headwise gate)
- `EmbedNorm` (`emb.audio0 + emb.audio1 + emb.text` or `RefComp` override, non-affine RMSNorm `eps=1e-5`)
- `Block Attention Residuals` (`queries [97, 2560]`, `bank_store` + partial-block reset at `l % 4 == 0`,
  `mix_norm` returning `rstd` on rounded output)
- Layer-0 pair-interleaved dense SwiGLU + Layers `1..47` Latent-MoE (`640 -> 2560`, `256` top-8 experts
  with `logits = raw * rstd`, `scores = logits - router_bias`, unbiased softmax, and pair-interleaved
  `w13` across `NVFP4`, `Q8`, and `BF16` expert checkpoints)
- `Zonos3WaveEncoder` (`44.1 kHz -> 15 Hz`) + `Zonos3RefComp` (`x_tts=2, x_user=4`) + `Zonos3CodecDecoder`
- CoW voice prefix cache (`PagedKVPool` + `HybridRecurrentPool` snapshot), lockstep multi-twin CFG
  (`reference_cfg`, `instruction_cfg`, `tag_cfg`), 10-codebook delay shear, and 96-row × 6-codebook
  distinct-code repetition penalty
- Full task suite: TTS, Voice Cloning, Voice Design, Diarized/Descriptive ASR (with `>300s` quiet-cut
  windowing), 195-language Speech Translation, and Multimodal Audio/Text Chat QA
- `<0.5s` pinned-host-RAM `sleep()` & `wake_up()`
"""

from __future__ import annotations

from bisect import bisect_right
import collections
from dataclasses import dataclass, field
import hashlib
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

from ..codecs.modded_dac import decode_audio_bytes_mono, encode_pcm16_wav
from ..codecs.zac1 import (
    ZONOS3_FRAME_RATE,
    ZONOS3_SAMPLE_RATE,
    Zonos3CodecDecoder,
    Zonos3RefComp,
    Zonos3WaveEncoder,
    apply_interleaved_rope_f32,
    build_interleaved_rope_cos_sin,
)
from ..io import PinnedBulkLoader
from ..kernels.linear_attn import gdn_decode_step, gdn_prefill_slot
from ..kernels.moe import bf16_moe_forward, nvfp4_moe_forward, q8_moe_forward
from ..kernels.paged_attn import (
    PAGE_SIZE,
    gather_paged_kv,
    paged_gqa_decode,
    paged_kv_write_decode,
    paged_kv_write_prefill,
)
from ..memory import (
    EngineOverloadedError,
    HybridRecurrentPool,
    PagedKVPool,
    PrefixKVSnapshot,
    RecurrentPrefixSnapshot,
    offload_tensor_refs_to_cpu,
    restore_tensor_refs_to_device,
)

PAUSE_EDGES: tuple[float, ...] = (0.35, 0.5, 0.65, 0.85, 1.15, 1.5, 2.0, 2.8, 3.7, 5.0)
SPECIAL_SURFACE_RE = re.compile(
    r"\[(?P<bc>backchannel:)?speaker[: ](?P<k>\d{1,2})\]|\[pause:(?P<p>\d+(?:\.\d+)?)s?\]",
    re.IGNORECASE,
)
_BRACKET_EXPR_RE = re.compile(r"\[[^\[\]\r\n]+\]")
_QUOTE_PAIRS: dict[str, str] = {
    "\u201c": "\u201d",
    "\u201e": "\u201c",
    "\u00ab": "\u00bb",
    "\u2039": "\u203a",
    "\u300c": "\u300d",
    "\u300e": "\u300f",
    "\u2018": "\u2019",
    '"': '"',
}


# ---------------------------------------------------------------------------
# `SuperBPE` Tokenizer & Dynamic Special Token Layout
# ---------------------------------------------------------------------------


class Zonos3Tokenizer:
    """Pure-`tokenizers` `SuperBPE` wrapper (`BPE_OFFSET = 4`) + special surface parser/decoder."""

    BPE_OFFSET = 4

    def __init__(
        self,
        *,
        text_vocab: int = 41088,
        encode_bpe_fn: Callable[[str], list[int]] | None = None,
        decode_bpe_fn: Callable[[list[int]], str] | None = None,
    ) -> None:
        self.text_vocab = int(text_vocab)
        # For real ZONOS3 (`text_vocab == 41088`), `special_base == 40964` (`41088 - 124 = 40964`)!
        # Scaling `special_base = text_vocab - 124` allows compact synthetic unit-test vocabularies
        # while keeping every single special-token offset 100% identical on real 41088 checkpoints.
        base = max(8, self.text_vocab - 124)
        self.special_base = base
        self.bos_id = 2
        self.eos_id = 3
        self.bpe_min_allowed = 6  # excludes raw 0 (<|endoftext|>=4) and raw 1 (<|pad|>=5)
        self.bpe_max_allowed = base - 1

        self.tok_system = base + 0       # 40964
        self.tok_user = base + 1         # 40965
        self.tok_assistant = base + 2    # 40966
        self.tok_end = base + 3          # 40967
        self.tok_audio = base + 4        # 40968
        self.tok_tts = base + 5          # 40969
        self.tok_asr = base + 6          # 40970
        self.tok_generate = base + 7     # 40971
        self.tok_caption = base + 8      # 40972
        self.tok_chat = base + 9         # 40973
        self.speaker_base = base + 10    # speaker:k = base + 10 + k -> 40975..40990 (k=1..16)
        self.tok_stream = base + 27      # 40991
        self.tok_more = base + 28        # 40992
        self.tok_eot = base + 29         # 40993
        self.tok_ahead = base + 30       # 40994
        self.tok_skip = base + 31        # 40995
        self.bc_base = base + 31         # backchannel:k = base + 31 + k -> 40996..41011 (k=1..16)
        self.pause_base = base + 47      # pause:k = base + 47 + k -> 41012..41021 (k=1..10)
        self.tok_pauses = base + 58      # 41022
        self.text_pad_id = self.text_vocab  # 41088

        self._encode_bpe = encode_bpe_fn
        self._decode_bpe = decode_bpe_fn
        self._masks_cache: dict[tuple[str, torch.device], torch.Tensor] = {}

    @classmethod
    def from_folder(
        cls,
        folder: Path,
        *,
        text_vocab: int = 41088,
        encode_bpe_fn: Callable[[str], list[int]] | None = None,
        decode_bpe_fn: Callable[[list[int]], str] | None = None,
    ) -> "Zonos3Tokenizer":
        if encode_bpe_fn is not None and decode_bpe_fn is not None:
            return cls(text_vocab=text_vocab, encode_bpe_fn=encode_bpe_fn, decode_bpe_fn=decode_bpe_fn)

        tok_path = folder / "tokenizer.json"
        if not tok_path.is_file() and (folder.parent / "tokenizer.json").is_file():
            tok_path = folder.parent / "tokenizer.json"
        from tokenizers import Tokenizer

        tk = Tokenizer.from_file(str(tok_path))
        bos_probe = tk.token_to_id("<|zonos_bos|>")
        offset = 0 if bos_probe == 2 else cls.BPE_OFFSET

        def _enc(s: str) -> list[int]:
            if not s:
                return []
            return [int(i) + offset for i in tk.encode(s, add_special_tokens=False).ids]

        def _dec(model_ids: list[int]) -> str:
            if not model_ids:
                return ""
            raw_ids = [max(0, int(i) - offset) for i in model_ids]
            return tk.decode(raw_ids, skip_special_tokens=False)

        return cls(text_vocab=text_vocab, encode_bpe_fn=_enc, decode_bpe_fn=_dec)

    def speaker_id(self, k: int) -> int:
        kk = max(1, min(16, int(k)))
        return self.speaker_base + kk

    def backchannel_id(self, k: int) -> int:
        kk = max(1, min(16, int(k)))
        return self.bc_base + kk

    def pause_id(self, seconds: float) -> int | None:
        sec = float(seconds)
        if sec + 1e-9 < PAUSE_EDGES[0]:
            return None
        idx = bisect_right(PAUSE_EDGES, sec + 1e-9)  # 1..10
        idx = max(1, min(len(PAUSE_EDGES), idx))
        return self.pause_base + idx

    def encode_plain(self, text: str) -> list[int]:
        if not text or self._encode_bpe is None:
            return []
        ids = self._encode_bpe(text)
        return [max(self.bpe_min_allowed, min(self.bpe_max_allowed, int(i))) for i in ids]

    def chat_text_ids(self, text: str) -> list[int]:
        """Tokenize `text`, mapping `[speaker:k]`, `[backchannel:speaker:k]`, and `[pause:Xs]` to single IDs."""
        s = str(text or "")
        if not s:
            return []
        out: list[int] = []
        pos = 0
        for m in SPECIAL_SURFACE_RE.finditer(s):
            if m.start() > pos:
                out.extend(self.encode_plain(s[pos : m.start()]))
            if m.group("p") is not None:
                pid = self.pause_id(float(m.group("p")))
                if pid is not None:
                    out.append(pid)
            else:
                k = int(m.group("k"))
                if 1 <= k <= 16:
                    out.append(self.backchannel_id(k) if m.group("bc") else self.speaker_id(k))
                else:
                    out.extend(self.encode_plain(m.group(0)))
            pos = m.end()
        if pos < len(s):
            out.extend(self.encode_plain(s[pos:]))
        return out

    def decode_model_ids(self, token_ids: list[int]) -> str:
        """Decode model text token IDs while preserving `[speaker:k]`, `[backchannel:speaker:k]`, and `[pause:x]`."""
        parts: list[str] = []
        bpe_buf: list[int] = []

        def _flush() -> None:
            if not bpe_buf:
                return
            if self._decode_bpe is not None:
                parts.append(self._decode_bpe(list(bpe_buf)))
            bpe_buf.clear()

        sp_lo, sp_hi = self.speaker_base + 1, self.speaker_base + 16
        bc_lo, bc_hi = self.bc_base + 1, self.bc_base + 16
        pa_lo, pa_hi = self.pause_base + 1, self.pause_base + len(PAUSE_EDGES)

        for raw_tid in token_ids:
            tid = int(raw_tid)
            if tid in (self.eos_id, self.tok_end):
                break
            if sp_lo <= tid <= sp_hi:
                _flush()
                parts.append(f" [speaker:{tid - self.speaker_base}] ")
            elif bc_lo <= tid <= bc_hi:
                _flush()
                parts.append(f" [backchannel:speaker:{tid - self.bc_base}] ")
            elif pa_lo <= tid <= pa_hi:
                _flush()
                edge = PAUSE_EDGES[tid - pa_lo]
                parts.append(f" [pause:{edge:g}] ")
            elif 4 <= tid <= self.bpe_max_allowed:
                bpe_buf.append(tid)
        _flush()
        return re.sub(r"[ \t]{2,}", " ", "".join(parts)).strip()

    def text_mask(self, mask_name: str, device: torch.device) -> torch.Tensor:
        """Build `bool [text_vocab]` allowed mask for `PLAIN`, `TRANSCRIPT`, `RAW`, or `STREAM`."""
        key = (mask_name.upper(), device)
        cached = self._masks_cache.get(key)
        if cached is not None:
            return cached
        mask = torch.zeros((self.text_vocab,), dtype=torch.bool, device=device)
        mask[self.bpe_min_allowed : self.bpe_max_allowed + 1] = True
        name = mask_name.upper()
        if name == "RAW":
            mask[self.eos_id] = True
        elif name == "STREAM":
            mask[self.tok_end] = True
            mask[self.tok_more] = True
        elif name == "TRANSCRIPT":
            mask[self.tok_end] = True
            mask[self.speaker_base + 1 : self.speaker_base + 17] = True
            mask[self.bc_base + 1 : self.bc_base + 17] = True
            mask[self.pause_base + 1 : self.pause_base + 1 + len(PAUSE_EDGES)] = True
        else:  # PLAIN
            mask[self.tok_end] = True
        self._masks_cache[key] = mask
        return mask


def drop_short_pauses(text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        if m.group("p") is not None and float(m.group("p")) + 1e-9 < PAUSE_EDGES[0]:
            return " "
        return m.group(0)

    return re.sub(r"[ \t]{2,}", " ", SPECIAL_SURFACE_RE.sub(_repl, str(text or ""))).strip()


def drop_enclosing_quote(text: str) -> str:
    cleaned = str(text or "").strip()
    close = _QUOTE_PAIRS.get(cleaned[:1])
    if close is None:
        return cleaned
    return cleaned[1:-1].strip() if len(cleaned) > 1 and cleaned.endswith(close) else cleaned[1:].strip()


def has_expressive_tags(text: str) -> bool:
    for m in _BRACKET_EXPR_RE.finditer(str(text or "")):
        if not SPECIAL_SURFACE_RE.fullmatch(m.group(0)):
            return True
    return False


def without_expressive_tags(text: str) -> str:
    """Strip expressive `[...]` tags while keeping `[speaker:k]`, `[backchannel:speaker:k]`, and `[pause:x]`."""
    def _repl(m: re.Match[str]) -> str:
        if SPECIAL_SURFACE_RE.fullmatch(m.group(0)):
            return m.group(0)
        return " "

    out = _BRACKET_EXPR_RE.sub(_repl, str(text or ""))
    out = re.sub(r"\s+([,.;:!?，。；：！？])", r"\1", out)
    return re.sub(r"[ \t]{2,}", " ", out).strip()


# ---------------------------------------------------------------------------
# Layer & Prompt Data Structures
# ---------------------------------------------------------------------------


@dataclass
class _Zonos3LayerWeights:
    layer_idx: int
    is_gdn: bool
    is_moe: bool
    attn_layer_ord: int  # 0..11 for GQA layers, -1 for GDN
    gdn_layer_ord: int   # 0..35 for GDN layers, -1 for GQA
    attn_norm: torch.Tensor
    ffn_norm: torch.Tensor
    wo: torch.Tensor
    # GDN (`is_gdn == True`)
    gdn_in: torch.Tensor | None = None
    conv: torch.Tensor | None = None
    g_decay: torch.Tensor | None = None
    dt_bias: torch.Tensor | None = None
    out_weight: torch.Tensor | None = None
    # Global GQA (`is_gdn == False`)
    attn_in: torch.Tensor | None = None
    temp_abs: torch.Tensor | None = None
    # Layer-0 Dense FFN (`is_moe == False`)
    dense_ffn_in: torch.Tensor | None = None
    dense_ffn_out: torch.Tensor | None = None
    # Layers 1..47 Latent-MoE (`is_moe == True`)
    moe_ffn_in: torch.Tensor | None = None
    router_bias: torch.Tensor | None = None
    latent_up: torch.Tensor | None = None
    experts_format: str = "bf16"  # "nvfp4" | "q8" | "bf16"
    w13_packed: torch.Tensor | None = None
    w13_scale: torch.Tensor | None = None
    w13_global: torch.Tensor | None = None
    w2_packed: torch.Tensor | None = None
    w2_scale: torch.Tensor | None = None
    w2_global: torch.Tensor | None = None
    w13_q8: torch.Tensor | None = None
    w13_s8: torch.Tensor | None = None
    w2_q8: torch.Tensor | None = None
    w2_s8: torch.Tensor | None = None
    w13_bf16: torch.Tensor | None = None
    w2_bf16: torch.Tensor | None = None


@dataclass
class RegisteredVoice:
    name: str
    latents: torch.Tensor  # CPU float32 [F, latent_dim] so voice cache survives `/sleep`
    transcript: str
    frames: int


@dataclass
class _Zonos3PrefixSnapshot:
    key: str
    seq_len: int
    kv_snap: PrefixKVSnapshot
    recurrent_snap: RecurrentPrefixSnapshot | None
    last_hidden: torch.Tensor  # [1, dim]


@dataclass
class _PromptProgram:
    """Compiled prompt rows (`int64 [T, 11]`) + `RefComp` overrides (`[G, dim]`) + `override_index [T]`."""

    tokens: torch.Tensor          # CPU int64 [T, 11]
    override_index: torch.Tensor  # CPU int64 [T] (-1 for token rows, 0..G-1 for RefComp rows)
    overrides: torch.Tensor       # device dtype [G, dim]
    prefix_cache_key: str | None = None
    prefix_cache_cut: int = 0


@dataclass
class _Zonos3TwinState:
    slot: int
    seq_len: int
    scale: float
    last_hidden: torch.Tensor | None = None


@dataclass
class _Zonos3ActiveJob:
    req_id: str
    mode: str  # "audio" | "text"
    program: _PromptProgram
    twin_programs: list[tuple[float, _PromptProgram]]
    max_steps: int
    temperature: float
    top_k: int
    top_p: float
    repetition_penalty: float
    text_mask_name: str = "PLAIN"
    stop_id: int = 40967
    seed: int | None = None
    cancel_event: threading.Event | None = None
    on_text_token: Callable[[int], None] | None = None

    # Runtime state managed by worker thread
    main_slot: int = -1
    block_table: list[int] = field(default_factory=list)
    seq_len: int = 0
    last_hidden: torch.Tensor | None = None
    twins: list[_Zonos3TwinState] = field(default_factory=list)
    rng: torch.Generator | None = None
    recent_audio: torch.Tensor | None = None  # CPU int64 [96, 6]
    sampled_audio_rows: list[list[int]] = field(default_factory=list)
    audio_end_frame: int | None = None
    sampled_text_ids: list[int] = field(default_factory=list)
    next_input_row: torch.Tensor | None = None  # CPU int64 [11] for next decode step

    done_event: threading.Event = field(default_factory=threading.Event)
    error: BaseException | None = None


# ---------------------------------------------------------------------------
# `Zonos3SmallRunner`
# ---------------------------------------------------------------------------


class Zonos3SmallRunner:
    """Unified `h3-serve` runner for `Zyphra/ZONOS3-Small` (`NVFP4` / `Q8` / `BF16`)."""

    def __init__(
        self,
        *,
        model_id: str,
        model_dir: Path,
        device: torch.device,
        dtype: torch.dtype,
        experts_format: str,
        tokenizer: Zonos3Tokenizer,
        wave_encoder: Zonos3WaveEncoder,
        refcomp: Zonos3RefComp,
        codec_decoder: Zonos3CodecDecoder,
        emb_audio0: torch.Tensor,
        emb_audio1: torch.Tensor,
        emb_text: torch.Tensor,
        queries: torch.Tensor,
        out_norm: torch.Tensor,
        head_audio: torch.Tensor,
        head_text: torch.Tensor,
        layers: list[_Zonos3LayerWeights],
        kv_pool: PagedKVPool,
        recurrent_pool: HybridRecurrentPool,
        n_layers: int,
        layers_per_block: int,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        rope_theta: float,
        norm_eps: float,
        routed_dim: int,
        moe_topk: int,
        gdn_qk_heads: int,
        gdn_v_heads: int,
        gdn_head_dim: int,
        n_codebooks: int,
        codebook_size: int,
        eoa_id: int,
        audio_pad_id: int,
        loss_softcap: float,
        x_tts: int,
        x_user: int,
        max_streams: int,
        max_seq_len: int,
        prefix_cache_entries: int = 16,
        voices_dir: Path | None = None,
    ) -> None:
        self.model_id = model_id
        self.model_dir = model_dir
        self.device = device
        self.dtype = dtype
        self.experts_format = experts_format
        self.tokenizer = tokenizer
        self.wave_encoder = wave_encoder
        self.refcomp = refcomp
        self.codec_decoder = codec_decoder

        self.emb_audio0 = emb_audio0
        self.emb_audio1 = emb_audio1
        self.emb_text = emb_text
        self.queries = queries
        self.out_norm = out_norm
        self.head_audio = head_audio
        self.head_text = head_text
        self.layers = layers

        self.kv_pool = kv_pool
        self.recurrent_pool = recurrent_pool

        self.n_layers = int(n_layers)
        self.layers_per_block = int(layers_per_block)
        self.n_blocks = (self.n_layers + self.layers_per_block - 1) // self.layers_per_block
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.rope_theta = float(rope_theta)
        self.norm_eps = float(norm_eps)
        self.routed_dim = int(routed_dim)
        self.moe_topk = int(moe_topk)
        self.gdn_qk_heads = int(gdn_qk_heads)
        self.gdn_v_heads = int(gdn_v_heads)
        self.gdn_head_dim = int(gdn_head_dim)
        self.gdn_key_dim = self.gdn_qk_heads * self.gdn_head_dim
        self.gdn_val_dim = self.gdn_v_heads * self.gdn_head_dim
        self.gdn_conv_dim = 2 * self.gdn_key_dim + self.gdn_val_dim

        self.n_codebooks = int(n_codebooks)
        self.codebook_size = int(codebook_size)
        self.eoa_id = int(eoa_id)
        self.audio_pad_id = int(audio_pad_id)
        self.audio_vocab = self.codebook_size + 2
        self.loss_softcap = float(loss_softcap)
        self.x_tts = int(x_tts)
        self.x_user = int(x_user)
        self.max_streams = int(max_streams)
        self.max_seq_len = int(max_seq_len)
        self.max_pages_per_stream = (self.max_seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        self.prefix_cache_entries = max(0, int(prefix_cache_entries))
        self.voices_dir = Path(voices_dir) if voices_dir is not None else None

        self.rope_cos, self.rope_sin = build_interleaved_rope_cos_sin(
            self.max_seq_len + 64, self.head_dim, theta=self.rope_theta, device=self.device
        )
        max_kv_splits = 32
        self._splitk_o = torch.empty(
            (self.max_streams, self.n_heads, max_kv_splits, self.head_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self._splitk_lse = torch.empty(
            (self.max_streams, self.n_heads, max_kv_splits),
            dtype=torch.float32,
            device=self.device,
        )

        self._voices: dict[str, RegisteredVoice] = {}
        self._voices_lock = threading.Lock()
        self._prefix_cache: collections.OrderedDict[str, _Zonos3PrefixSnapshot] = collections.OrderedDict()
        self._prefix_lock = threading.Lock()
        self.kv_pool.set_evict_callback(self._evict_oldest_prefix_snapshot)

        self._pending: queue.Queue[_Zonos3ActiveJob] = queue.Queue()
        self._active: list[_Zonos3ActiveJob] = []
        self._free_slots: collections.deque[int] = collections.deque(range(self.max_streams))
        self._gpu_lock = threading.RLock()
        self._stop_ev = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._sleeping = False

        if self.voices_dir is not None and self.voices_dir.is_dir():
            self._load_persisted_voices()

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
        if self.experts_format == "nvfp4":
            return 41.5 * 1024.0
        if self.experts_format == "q8":
            return 66.0 * 1024.0
        return 121.0 * 1024.0

    def stats(self) -> dict[str, Any]:
        return {
            "sleeping": self._sleeping,
            "experts_format": self.experts_format,
            "active_streams": len(self._active),
            "queued_requests": self._pending.qsize(),
            "registered_voices": len(self._voices),
            "prefix_cache_size": len(self._prefix_cache),
            "kv_allocated_pages": self.kv_pool.num_pages - len(self.kv_pool.free_pages),
            "kv_total_pages": self.kv_pool.num_pages,
        }

    def start_worker(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_ev.clear()
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name=f"h3-serve-zonos3-{self.model_id}",
            daemon=True,
        )
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=3.0)
        self._worker_thread = None
        self._clear_prefix_cache()

    def _evict_oldest_prefix_snapshot(self) -> bool:
        with self._prefix_lock:
            if not self._prefix_cache:
                return False
            _, snap = self._prefix_cache.popitem(last=False)
        self.kv_pool.release_prefix_snapshot(snap.kv_snap)
        return True

    def _clear_prefix_cache(self) -> None:
        while self._evict_oldest_prefix_snapshot():
            pass

    def _weight_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, Any]] = [
            *self.wave_encoder.weight_refs(),
            *self.refcomp.weight_refs(),
            *self.codec_decoder.weight_refs(),
            (self, "emb_audio0"),
            (self, "emb_audio1"),
            (self, "emb_text"),
            (self, "queries"),
            (self, "out_norm"),
            (self, "head_audio"),
            (self, "head_text"),
            (self, "rope_cos"),
            (self, "rope_sin"),
            (self, "_splitk_o"),
            (self, "_splitk_lse"),
        ]
        for lw in self.layers:
            for attr in (
                "attn_norm",
                "ffn_norm",
                "wo",
                "gdn_in",
                "conv",
                "g_decay",
                "dt_bias",
                "out_weight",
                "attn_in",
                "temp_abs",
                "dense_ffn_in",
                "dense_ffn_out",
                "moe_ffn_in",
                "router_bias",
                "latent_up",
                "w13_packed",
                "w13_scale",
                "w13_global",
                "w2_packed",
                "w2_scale",
                "w2_global",
                "w13_q8",
                "w13_s8",
                "w2_q8",
                "w2_s8",
                "w13_bf16",
                "w2_bf16",
            ):
                if getattr(lw, attr) is not None:
                    refs.append((lw, attr))
        return refs  # type: ignore[return-value]

    def sleep(self) -> None:
        with self._gpu_lock:
            if self._sleeping:
                return
            if self.active_requests > 0:
                raise RuntimeError("Cannot sleep Zonos3SmallRunner while requests are active.")
            self._clear_prefix_cache()
            self.kv_pool.drop_all()
            self.recurrent_pool.drop_all()
            offload_tensor_refs_to_cpu(self._weight_refs(), self.device, pin=True)
            self._sleeping = True

    def wake_up(self) -> None:
        with self._gpu_lock:
            if not self._sleeping:
                return
            restore_tensor_refs_to_device(self._weight_refs(), self.device)
            self.wave_encoder.device = self.device
            self.refcomp.device = self.device
            self.codec_decoder.device = self.device
            self.kv_pool.restore_initial(self.device)
            self.recurrent_pool.restore_initial(self.device)
            self._sleeping = False

    # ------------------------------------------------------------------
    # Checkpoint Loading
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        model_id: str = "Zyphra/ZONOS3-Small",
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        experts_format: str = "auto",
        max_streams: int = 8,
        max_seq_len: int = 8192,
        initial_kv_pages: int = 128,
        prefix_cache_entries: int = 16,
        voices_dir: Path | None = None,
        cache_dir: Path | None = None,
        capture_graphs: bool = True,
        start_worker: bool = True,
        stamp: Callable[[str], None] = lambda _m: None,
        encode_bpe_fn: Callable[[str], list[int]] | None = None,
        decode_bpe_fn: Callable[[list[int]], str] | None = None,
    ) -> "Zonos3SmallRunner":
        del capture_graphs  # dynamic multi-twin + MoE dispatch
        raw_folder = Path(model_dir).resolve()
        folder = raw_folder / "zonos3" if (raw_folder / "zonos3" / "config.json").is_file() else raw_folder
        dev = torch.device(device)
        target_dtype = dtype or (torch.bfloat16 if dev.type == "cuda" else torch.float32)

        raw_cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        mcfg = raw_cfg.get("model") or raw_cfg
        ccfg = raw_cfg.get("codec") or {}

        n_layers = int(mcfg.get("n_layers", 48))
        dim = int(mcfg.get("dim", 2560))
        head_dim = int(mcfg.get("head_dim", 128))
        n_heads = int(mcfg.get("n_heads", 32))
        n_kv = int(mcfg.get("n_kv_heads", 4))
        block_size = int(mcfg.get("block_attnres_block_size", 8))
        layers_per_block = max(1, block_size // 2)
        norm_eps = float(mcfg.get("norm_eps", 1e-5))
        rope_theta = float(mcfg.get("rope_theta", 10000.0))

        moe_alpha = float(mcfg.get("moe_alpha", 0.25))
        routed_dim = int(round(dim * moe_alpha))
        moe_topk = int(mcfg.get("moe_router_topk", 8))
        moe_start = int(mcfg.get("moe_start_from_layer", 1))

        gdn_inner = int(mcfg.get("gdn_inner_dim", 1536))
        gdn_hd = int(mcfg.get("gdn_head_dim", 128))
        gdn_qk_heads = gdn_inner // gdn_hd
        gdn_v_heads = int(mcfg.get("gdn_v_heads", 24))
        gdn_conv_dim = 2 * gdn_inner + gdn_v_heads * gdn_hd

        n_codebooks = int(mcfg.get("n_codebooks", 10))
        codebook_size = int(mcfg.get("codebook_size", 4096))
        eoa_id = int(mcfg.get("eoa_id", codebook_size))
        audio_pad_id = int(mcfg.get("audio_pad_id", codebook_size + 1))
        text_vocab = int(mcfg.get("text_vocab", 41088))
        loss_softcap = float(mcfg.get("loss_softcap", 15.0))
        x_tts = int(mcfg.get("refcomp_x_tts", 2))
        x_user = int(mcfg.get("refcomp_x_asr") or mcfg.get("refcomp_x", 4))
        headroom_db = float(ccfg.get("headroom_db", 3.0))

        req_fmt = str(experts_format or "auto").strip().lower()
        if req_fmt in {"nvfp4", "q8", "bf16"} and (folder / f"lm_experts_{req_fmt}.safetensors").is_file():
            exp_fmt = req_fmt
        else:
            for cand_fmt in ("nvfp4", "q8", "bf16"):
                if (folder / f"lm_experts_{cand_fmt}.safetensors").is_file():
                    exp_fmt = cand_fmt
                    break
            else:
                raise FileNotFoundError(f"No lm_experts_{{nvfp4,q8,bf16}}.safetensors found in {folder}")

        tokenizer = Zonos3Tokenizer.from_folder(
            folder,
            text_vocab=text_vocab,
            encode_bpe_fn=encode_bpe_fn,
            decode_bpe_fn=decode_bpe_fn,
        )

        stamp(f"DMA-streaming ZONOS3-Small ({exp_fmt}) LM + WaveEncoder + RefComp + ZAC-1 CodecDecoder")
        with PinnedBulkLoader(dev) as bulk:
            wave_st = folder / str(mcfg.get("wave_encoder") or "wave_encoder.safetensors")
            wave_encoder = Zonos3WaveEncoder.load(wave_st, device=dev, dtype=target_dtype, bulk=bulk)
            refcomp = Zonos3RefComp.load(
                folder / "refcomp.safetensors",
                device=dev,
                dtype=target_dtype,
                head_dim=int(mcfg.get("refcomp_enc_head_dim", 128)),
                bulk=bulk,
            )
            codec_decoder = Zonos3CodecDecoder.load(
                folder / "codec_decoder.safetensors",
                device=dev,
                dtype=target_dtype,
                headroom_db=headroom_db,
                bulk=bulk,
            )

            dense_path = folder / "lm_dense.safetensors"
            _, dense_hdr, _ = bulk.read_header(dense_path)
            dense_keys = [k for k in dense_hdr if k != "__metadata__"]
            dense_w, _ = bulk.load_tensors_to_device(
                dense_path,
                dense_keys,
                dtype_for=lambda name, src_dt: (
                    torch.float32
                    if (
                        name in {"queries", "out_norm"}
                        or name.endswith((".attn_norm", ".ffn_norm", ".conv", ".A_log", ".dt_bias", ".out_weight", ".temp_abs", ".router_bias"))
                    )
                    else (target_dtype if src_dt.is_floating_point else src_dt)
                ),
            )

            exp_path = folder / f"lm_experts_{exp_fmt}.safetensors"
            _, exp_hdr, _ = bulk.read_header(exp_path)
            exp_keys = [k for k in exp_hdr if k != "__metadata__"]
            exp_w, _ = bulk.load_tensors_to_device(
                exp_path,
                exp_keys,
                dtype_for=lambda name, src_dt: (
                    torch.float32
                    if (name.endswith((".global_scale", ".s")))
                    else (target_dtype if (exp_fmt == "bf16" and src_dt.is_floating_point) else src_dt)
                ),
            )

        emb_audio0 = dense_w.pop("emb.audio0")
        emb_audio1 = dense_w.pop("emb.audio1")
        emb_text = dense_w.pop("emb.text")
        queries = dense_w.pop("queries")
        out_norm = dense_w.pop("out_norm")
        head_audio = dense_w.pop("head.audio")
        head_text = dense_w.pop("head.text")

        layers: list[_Zonos3LayerWeights] = []
        attn_ord = 0
        gdn_ord = 0
        for l in range(n_layers):
            is_gdn = ((l + 1) % 4 != 0)
            is_moe = (l >= moe_start)
            lw = _Zonos3LayerWeights(
                layer_idx=l,
                is_gdn=is_gdn,
                is_moe=is_moe,
                attn_layer_ord=(-1 if is_gdn else attn_ord),
                gdn_layer_ord=(gdn_ord if is_gdn else -1),
                attn_norm=dense_w.pop(f"l{l}.attn_norm"),
                ffn_norm=dense_w.pop(f"l{l}.ffn_norm"),
                wo=dense_w.pop(f"l{l}.wo"),
                experts_format=exp_fmt,
            )
            if is_gdn:
                lw.gdn_in = dense_w.pop(f"l{l}.gdn_in")
                lw.conv = dense_w.pop(f"l{l}.conv")
                a_log = dense_w.pop(f"l{l}.A_log")
                lw.g_decay = (-torch.exp(a_log.float())).contiguous()
                lw.dt_bias = dense_w.pop(f"l{l}.dt_bias")
                lw.out_weight = dense_w.pop(f"l{l}.out_weight")
                gdn_ord += 1
            else:
                lw.attn_in = dense_w.pop(f"l{l}.attn_in")
                lw.temp_abs = dense_w.pop(f"l{l}.temp_abs")
                attn_ord += 1

            if not is_moe:
                lw.dense_ffn_in = dense_w.pop(f"l{l}.ffn_in")
                lw.dense_ffn_out = dense_w.pop(f"l{l}.ffn_out")
            else:
                lw.moe_ffn_in = dense_w.pop(f"l{l}.ffn_in")
                lw.router_bias = dense_w.pop(f"l{l}.router_bias")
                lw.latent_up = dense_w.pop(f"l{l}.latent_up")
                if exp_fmt == "nvfp4":
                    lw.w13_packed = exp_w.pop(f"l{l}.w13.packed")
                    lw.w13_scale = exp_w.pop(f"l{l}.w13.block_scale")
                    lw.w13_global = exp_w.pop(f"l{l}.w13.global_scale")
                    lw.w2_packed = exp_w.pop(f"l{l}.w2.packed")
                    lw.w2_scale = exp_w.pop(f"l{l}.w2.block_scale")
                    lw.w2_global = exp_w.pop(f"l{l}.w2.global_scale")
                elif exp_fmt == "q8":
                    lw.w13_q8 = exp_w.pop(f"l{l}.w13.q")
                    lw.w13_s8 = exp_w.pop(f"l{l}.w13.s")
                    lw.w2_q8 = exp_w.pop(f"l{l}.w2.q")
                    lw.w2_s8 = exp_w.pop(f"l{l}.w2.s")
                else:
                    lw.w13_bf16 = exp_w.pop(f"l{l}.w13")
                    lw.w2_bf16 = exp_w.pop(f"l{l}.w2")
            layers.append(lw)

        eff_voices_dir = voices_dir or (Path(cache_dir) / "zonos3_voices" if cache_dir is not None else None)
        eff_streams = max(2, int(max_streams))
        kv_pool = PagedKVPool(
            num_layers=max(1, attn_ord),
            num_kv_heads=n_kv,
            head_dim=head_dim,
            max_streams=eff_streams,
            max_context_tokens=int(max_seq_len),
            initial_pages=max(16, int(initial_kv_pages)),
            dtype=target_dtype,
            device=dev,
        )
        recurrent_pool = HybridRecurrentPool(
            num_layers=max(1, gdn_ord),
            max_slots=eff_streams,
            conv_dim=gdn_conv_dim,
            conv_kernel=4,
            num_value_heads=gdn_v_heads,
            value_head_dim=gdn_hd,
            key_head_dim=gdn_hd,
            dtype=target_dtype,
            device=dev,
        )

        runner = cls(
            model_id=model_id,
            model_dir=folder,
            device=dev,
            dtype=target_dtype,
            experts_format=exp_fmt,
            tokenizer=tokenizer,
            wave_encoder=wave_encoder,
            refcomp=refcomp,
            codec_decoder=codec_decoder,
            emb_audio0=emb_audio0,
            emb_audio1=emb_audio1,
            emb_text=emb_text,
            queries=queries,
            out_norm=out_norm,
            head_audio=head_audio,
            head_text=head_text,
            layers=layers,
            kv_pool=kv_pool,
            recurrent_pool=recurrent_pool,
            n_layers=n_layers,
            layers_per_block=layers_per_block,
            dim=dim,
            n_heads=n_heads,
            n_kv_heads=n_kv,
            head_dim=head_dim,
            rope_theta=rope_theta,
            norm_eps=norm_eps,
            routed_dim=routed_dim,
            moe_topk=moe_topk,
            gdn_qk_heads=gdn_qk_heads,
            gdn_v_heads=gdn_v_heads,
            gdn_head_dim=gdn_hd,
            n_codebooks=n_codebooks,
            codebook_size=codebook_size,
            eoa_id=eoa_id,
            audio_pad_id=audio_pad_id,
            loss_softcap=loss_softcap,
            x_tts=x_tts,
            x_user=x_user,
            max_streams=max(2, int(max_streams)),
            max_seq_len=int(max_seq_len),
            prefix_cache_entries=prefix_cache_entries,
            voices_dir=eff_voices_dir,
        )
        if start_worker:
            runner.start_worker()
        return runner

    # ------------------------------------------------------------------
    # Exact 48-Layer Hybrid LM Math (`EmbedNorm`, `AttnRes`, `GDN`, `GQA`, `Latent-MoE`)
    # ------------------------------------------------------------------

    def embed_rows(
        self,
        tokens_2d: torch.Tensor,
        *,
        override_index: torch.Tensor | None = None,
        overrides: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact `EmbedNorm` (`audio0 + audio1 + text` or `RefComp` override -> non-affine RMSNorm `eps=1e-5`)."""
        tok = tokens_2d.to(device=self.device, dtype=torch.long)
        raw = (
            F.embedding(tok[:, 0], self.emb_audio0).float()
            + F.embedding(tok[:, 1], self.emb_audio1).float()
            + F.embedding(tok[:, -1], self.emb_text).float()
        )
        if override_index is not None and overrides is not None and int(overrides.shape[0]) > 0:
            ov_idx = override_index.to(device=self.device, dtype=torch.long)
            mask = ov_idx >= 0
            if bool(mask.any()):
                ov_rows = overrides.to(device=self.device).index_select(0, ov_idx.clamp(min=0)).float()
                raw = torch.where(mask.unsqueeze(-1), ov_rows, raw)
        normed = raw * torch.rsqrt(raw.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)
        return normed.to(self.dtype)

    def _bank_store(
        self,
        x: torch.Tensor,
        bank: torch.Tensor,
        bank_logits: torch.Tensor,
        block_idx: int,
    ) -> None:
        xf = x.float()
        bank[:, block_idx, :] = xf
        r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)
        bank_logits[:, block_idx, :] = (xf @ self.queries.T) * r

    def _mix_norm(
        self,
        partial: torch.Tensor,
        bank: torch.Tensor,
        bank_logits: torch.Tensor,
        *,
        q_index: int,
        n_completed: int,
        gain: torch.Tensor,
        want_rstd: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        pf = partial.float()
        q = self.queries[q_index]
        lp = (pf * q).sum(dim=-1, keepdim=True) * torch.rsqrt(pf.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)
        if n_completed == 0:
            mixed = pf
        else:
            all_logits = torch.cat((bank_logits[:, :n_completed, q_index], lp), dim=-1)
            w = torch.softmax(all_logits, dim=-1)
            sources = torch.cat((bank[:, :n_completed, :], pf.unsqueeze(1)), dim=1)
            mixed = (w.unsqueeze(-1) * sources).sum(dim=1)
        r_mix = torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps)
        out = (mixed * r_mix * gain.float()).to(self.dtype)
        # Router `rstd` is evaluated on the rounded `out` tensor (`zonos3/kernels/attnres.py`)
        rstd = torch.rsqrt(out.float().pow(2).mean(dim=-1) + self.norm_eps) if want_rstd else None
        return out, rstd

    def _ffn_forward(self, lw: _Zonos3LayerWeights, f_in: torch.Tensor, rstd: torch.Tensor | None) -> torch.Tensor:
        if not lw.is_moe:
            assert lw.dense_ffn_in is not None and lw.dense_ffn_out is not None
            u = F.linear(f_in, lw.dense_ffn_in).float()
            # Layer-0 dense SwiGLU is pair-interleaved: even=UP, odd=GATE
            up, gate = u[:, 0::2], u[:, 1::2]
            act = (up * F.silu(gate)).to(self.dtype)
            return F.linear(act, lw.dense_ffn_out)

        assert lw.moe_ffn_in is not None and lw.router_bias is not None and lw.latent_up is not None and rstd is not None
        raw = F.linear(f_in, lw.moe_ffn_in)
        x_lat = raw[:, : self.routed_dim].contiguous()
        logits = raw[:, self.routed_dim :].float() * rstd.unsqueeze(-1)
        # ZONOS3 SUBTRACTS `router_bias` for top-k selection, then applies softmax to UNBIASED logits!
        scores = logits - lw.router_bias.float().unsqueeze(0)
        k_eff = min(self.moe_topk, int(scores.shape[-1]))
        _, topk_ids_i64 = torch.topk(scores, k=k_eff, dim=-1, largest=True, sorted=True)
        selected_logits = logits.gather(-1, topk_ids_i64)
        weights = torch.softmax(selected_logits, dim=-1).to(self.dtype)
        topk_ids = topk_ids_i64.to(torch.int32)

        if lw.experts_format == "nvfp4":
            assert lw.w13_packed is not None and lw.w13_scale is not None and lw.w13_global is not None
            assert lw.w2_packed is not None and lw.w2_scale is not None and lw.w2_global is not None
            y = nvfp4_moe_forward(
                x_lat,
                topk_ids,
                weights,
                lw.w13_packed,
                lw.w13_scale,
                lw.w13_global,
                lw.w2_packed,
                lw.w2_scale,
                lw.w2_global,
                gate_first=False,  # ZONOS3 w13 rows: even=up, odd=gate
            )
        elif lw.experts_format == "q8":
            assert lw.w13_q8 is not None and lw.w13_s8 is not None and lw.w2_q8 is not None and lw.w2_s8 is not None
            y = q8_moe_forward(
                x_lat,
                topk_ids,
                weights,
                lw.w13_q8,
                lw.w13_s8,
                lw.w2_q8,
                lw.w2_s8,
                gate_first=False,
            )
        else:
            assert lw.w13_bf16 is not None and lw.w2_bf16 is not None
            y = bf16_moe_forward(
                x_lat,
                topk_ids,
                weights,
                lw.w13_bf16,
                lw.w2_bf16,
                interleaved=True,
                gate_first=False,
                round_act_dtype=self.dtype,
            )
        return F.linear(y, lw.latent_up)

    def prefill_slot(
        self,
        slot: int,
        x_in: torch.Tensor,
        *,
        start_pos: int = 0,
    ) -> torch.Tensor:
        """Prefill `x_in` `[T, dim]` starting at `start_pos` into `slot`, returning final `[T, dim]`."""
        seq_len = int(x_in.shape[0])
        if seq_len == 0:
            return torch.empty((0, self.dim), dtype=self.dtype, device=self.device)
        end_pos = start_pos + seq_len
        if end_pos > self.rope_cos.shape[0]:
            self.rope_cos, self.rope_sin = build_interleaved_rope_cos_sin(
                end_pos + 256, self.head_dim, theta=self.rope_theta, device=self.device
            )

        if not self.kv_pool.ensure_slot_tokens(slot, end_pos):
            raise EngineOverloadedError("ZONOS3 PagedKVPool capacity exhausted during prefill")
        slot_pages = self.kv_pool.block_table[slot]
        cos = self.rope_cos[start_pos:end_pos]
        sin = self.rope_sin[start_pos:end_pos]

        x = x_in.to(device=self.device, dtype=self.dtype)
        bank = torch.zeros((seq_len, self.n_blocks, self.dim), dtype=torch.float32, device=self.device)
        bank_logits = torch.zeros(
            (seq_len, self.n_blocks, 2 * self.n_layers + 1), dtype=torch.float32, device=self.device
        )

        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        assert self.kv_pool.k_pool is not None and self.kv_pool.v_pool is not None
        assert self.recurrent_pool.conv is not None and self.recurrent_pool.recurrent is not None

        for lw in self.layers:
            l = lw.layer_idx
            boundary = (l % self.layers_per_block == 0)
            if boundary:
                self._bank_store(x, bank, bank_logits, l // self.layers_per_block)

            n_comp_attn = (l // self.layers_per_block) if boundary else (l // self.layers_per_block + 1)
            a_in, _ = self._mix_norm(
                x,
                bank,
                bank_logits,
                q_index=2 * l,
                n_completed=n_comp_attn,
                gain=lw.attn_norm,
                want_rstd=False,
            )

            if lw.is_gdn:
                assert lw.gdn_in is not None and lw.conv is not None and lw.g_decay is not None
                assert lw.dt_bias is not None and lw.out_weight is not None
                mixed = F.linear(a_in, lw.gdn_in)
                x_qkv = mixed[:, : self.gdn_conv_dim].contiguous()
                z = mixed[:, self.gdn_conv_dim : self.gdn_conv_dim + self.gdn_val_dim].contiguous()
                a = mixed[:, self.gdn_conv_dim + self.gdn_val_dim : self.gdn_conv_dim + self.gdn_val_dim + self.gdn_v_heads].contiguous()
                b = mixed[:, self.gdn_conv_dim + self.gdn_val_dim + self.gdn_v_heads :].contiguous()
                o = gdn_prefill_slot(
                    x_qkv,
                    z,
                    b,
                    a,
                    self.recurrent_pool.conv[lw.gdn_layer_ord],
                    self.recurrent_pool.recurrent[lw.gdn_layer_ord],
                    slot,
                    lw.conv,
                    lw.g_decay,
                    lw.dt_bias,
                    lw.out_weight,
                    num_key_heads=self.gdn_qk_heads,
                    num_value_heads=self.gdn_v_heads,
                    head_dim=self.gdn_head_dim,
                    eps=self.norm_eps,
                    qk_eps=1e-6,
                )
            else:
                assert lw.attn_in is not None and lw.temp_abs is not None
                raw = F.linear(a_in, lw.attn_in)
                raw_q = raw[:, :q_dim].view(seq_len, self.n_heads, self.head_dim).float()
                raw_k = raw[:, q_dim : q_dim + kv_dim].view(seq_len, self.n_kv_heads, self.head_dim).float()
                raw_v = raw[:, q_dim + kv_dim : q_dim + 2 * kv_dim].view(
                    seq_len, self.n_kv_heads, self.head_dim
                ).contiguous()
                gate = torch.sigmoid(raw[:, q_dim + 2 * kv_dim :].float())  # [T, n_heads]

                q_norm = (
                    raw_q
                    * torch.rsqrt(raw_q.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    * lw.temp_abs.float().view(1, self.n_heads, 1)
                )
                k_norm = raw_k * torch.rsqrt(raw_k.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

                qr = apply_interleaved_rope_f32(q_norm, cos, sin, out_dtype=self.dtype)
                kr = apply_interleaved_rope_f32(k_norm, cos, sin, out_dtype=self.dtype)

                k_pool = self.kv_pool.k_pool[lw.attn_layer_ord]
                v_pool = self.kv_pool.v_pool[lw.attn_layer_ord]
                paged_kv_write_prefill(k_pool, v_pool, kr, raw_v, slot_pages, start_pos=start_pos)

                if start_pos == 0:
                    k_full, v_full = kr, raw_v
                else:
                    k_full, v_full = gather_paged_kv(k_pool, v_pool, slot_pages, end_pos)

                if self.n_kv_heads != self.n_heads:
                    rep = self.n_heads // self.n_kv_heads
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
                    q_pos = torch.arange(start_pos, end_pos, device=self.device)[:, None]
                    k_pos = torch.arange(0, end_pos, device=self.device)[None, :]
                    cmask = torch.where(
                        k_pos <= q_pos,
                        torch.zeros((seq_len, end_pos), dtype=self.dtype, device=self.device),
                        torch.full((seq_len, end_pos), float("-inf"), dtype=self.dtype, device=self.device),
                    )
                    ao = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=cmask, dropout_p=0.0)
                ao_th = ao.squeeze(0).transpose(0, 1)  # [T, n_heads, head_dim]
                o = (ao_th.float() * gate.unsqueeze(-1)).to(self.dtype).reshape(seq_len, q_dim)

            proj_o = F.linear(o, lw.wo)
            # CRITICAL: At block boundary (`l % layers_per_block == 0`), start a fresh partial block!
            if boundary:
                h = proj_o.to(self.dtype)
            else:
                h = (x.float() + proj_o.float()).to(self.dtype)

            n_comp_ffn = (l // self.layers_per_block) + 1
            f_in, rstd = self._mix_norm(
                h,
                bank,
                bank_logits,
                q_index=2 * l + 1,
                n_completed=n_comp_ffn,
                gain=lw.ffn_norm,
                want_rstd=True,
            )
            ffn_delta = self._ffn_forward(lw, f_in, rstd)
            x = (h.float() + ffn_delta.float()).to(self.dtype)

        hidden, _ = self._mix_norm(
            x,
            bank,
            bank_logits,
            q_index=2 * self.n_layers,
            n_completed=self.n_blocks,
            gain=self.out_norm,
            want_rstd=False,
        )
        return hidden

    def decode_step_batch(
        self,
        x_in: torch.Tensor,
        *,
        slot_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Single-step batched decode for `B` streams (`[B, dim]` -> `[B, dim]`)."""
        bsz = int(x_in.shape[0])
        max_pos = int(positions.max().item()) + 1
        if max_pos > self.rope_cos.shape[0]:
            self.rope_cos, self.rope_sin = build_interleaved_rope_cos_sin(
                max_pos + 256, self.head_dim, theta=self.rope_theta, device=self.device
            )
        for s_val, p_val in zip(slot_ids.tolist(), positions.tolist()):
            if not self.kv_pool.ensure_slot_tokens(int(s_val), int(p_val) + 1):
                raise EngineOverloadedError("ZONOS3 PagedKVPool capacity exhausted during decode")

        cos = self.rope_cos.index_select(0, positions.long())  # [B, head_dim // 2]
        sin = self.rope_sin.index_select(0, positions.long())
        seq_lens = (positions + 1).to(torch.int32)

        x = x_in.to(device=self.device, dtype=self.dtype)
        bank = torch.zeros((bsz, self.n_blocks, self.dim), dtype=torch.float32, device=self.device)
        bank_logits = torch.zeros(
            (bsz, self.n_blocks, 2 * self.n_layers + 1), dtype=torch.float32, device=self.device
        )

        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        assert self.kv_pool.k_pool is not None and self.kv_pool.v_pool is not None
        assert self.recurrent_pool.conv is not None and self.recurrent_pool.recurrent is not None

        for lw in self.layers:
            l = lw.layer_idx
            boundary = (l % self.layers_per_block == 0)
            if boundary:
                self._bank_store(x, bank, bank_logits, l // self.layers_per_block)

            n_comp_attn = (l // self.layers_per_block) if boundary else (l // self.layers_per_block + 1)
            a_in, _ = self._mix_norm(
                x,
                bank,
                bank_logits,
                q_index=2 * l,
                n_completed=n_comp_attn,
                gain=lw.attn_norm,
                want_rstd=False,
            )

            if lw.is_gdn:
                assert lw.gdn_in is not None and lw.conv is not None and lw.g_decay is not None
                assert lw.dt_bias is not None and lw.out_weight is not None
                mixed = F.linear(a_in, lw.gdn_in)
                x_qkv = mixed[:, : self.gdn_conv_dim].contiguous()
                z = mixed[:, self.gdn_conv_dim : self.gdn_conv_dim + self.gdn_val_dim].contiguous()
                a = mixed[:, self.gdn_conv_dim + self.gdn_val_dim : self.gdn_conv_dim + self.gdn_val_dim + self.gdn_v_heads].contiguous()
                b = mixed[:, self.gdn_conv_dim + self.gdn_val_dim + self.gdn_v_heads :].contiguous()
                o = gdn_decode_step(
                    x_qkv,
                    z,
                    b,
                    a,
                    self.recurrent_pool.conv[lw.gdn_layer_ord],
                    self.recurrent_pool.recurrent[lw.gdn_layer_ord],
                    slot_ids,
                    lw.conv,
                    lw.g_decay,
                    lw.dt_bias,
                    lw.out_weight,
                    num_key_heads=self.gdn_qk_heads,
                    num_value_heads=self.gdn_v_heads,
                    head_dim=self.gdn_head_dim,
                    eps=self.norm_eps,
                    qk_eps=1e-6,
                )
            else:
                assert lw.attn_in is not None and lw.temp_abs is not None
                raw = F.linear(a_in, lw.attn_in)
                raw_q = raw[:, :q_dim].view(bsz, self.n_heads, self.head_dim).float()
                raw_k = raw[:, q_dim : q_dim + kv_dim].view(bsz, self.n_kv_heads, self.head_dim).float()
                raw_v = raw[:, q_dim + kv_dim : q_dim + 2 * kv_dim].view(
                    bsz, self.n_kv_heads, self.head_dim
                ).contiguous()
                gate = torch.sigmoid(raw[:, q_dim + 2 * kv_dim :].float())

                q_norm = (
                    raw_q
                    * torch.rsqrt(raw_q.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                    * lw.temp_abs.float().view(1, self.n_heads, 1)
                )
                k_norm = raw_k * torch.rsqrt(raw_k.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

                qr = apply_interleaved_rope_f32(q_norm, cos, sin, out_dtype=self.dtype)
                kr = apply_interleaved_rope_f32(k_norm, cos, sin, out_dtype=self.dtype)

                k_pool = self.kv_pool.k_pool[lw.attn_layer_ord]
                v_pool = self.kv_pool.v_pool[lw.attn_layer_ord]
                paged_kv_write_decode(k_pool, v_pool, kr, raw_v, self.kv_pool.block_table, slot_ids, positions)
                ao = paged_gqa_decode(
                    qr,
                    k_pool,
                    v_pool,
                    self.kv_pool.block_table,
                    slot_ids,
                    seq_lens,
                    workspace=(self._splitk_o[:bsz], self._splitk_lse[:bsz]),
                )
                o = (ao.float() * gate.unsqueeze(-1)).to(self.dtype).reshape(bsz, q_dim)

            proj_o = F.linear(o, lw.wo)
            if boundary:
                h = proj_o.to(self.dtype)
            else:
                h = (x.float() + proj_o.float()).to(self.dtype)

            n_comp_ffn = (l // self.layers_per_block) + 1
            f_in, rstd = self._mix_norm(
                h,
                bank,
                bank_logits,
                q_index=2 * l + 1,
                n_completed=n_comp_ffn,
                gain=lw.ffn_norm,
                want_rstd=True,
            )
            ffn_delta = self._ffn_forward(lw, f_in, rstd)
            x = (h.float() + ffn_delta.float()).to(self.dtype)

        hidden, _ = self._mix_norm(
            x,
            bank,
            bank_logits,
            q_index=2 * self.n_layers,
            n_completed=self.n_blocks,
            gain=self.out_norm,
            want_rstd=False,
        )
        return hidden

    # ------------------------------------------------------------------
    # Exact 6-Step Softcap + CFG + 96x6 Rep-Penalty + 128-Candidate Sampling
    # ------------------------------------------------------------------

    def softcap_logits(self, logits: torch.Tensor) -> torch.Tensor:
        s = self.loss_softcap
        return s * torch.tanh(logits.float() / s)

    def combine_cfg_logits(
        self,
        full_raw: torch.Tensor,
        twins: list[tuple[float, torch.Tensor]],
    ) -> torch.Tensor:
        full_cap = self.softcap_logits(full_raw)
        if not twins:
            return full_cap
        guided = full_cap.clone()
        for scale, twin_raw in twins:
            guided = guided + (float(scale) - 1.0) * (full_cap - self.softcap_logits(twin_raw))
        return guided

    @staticmethod
    def _sample_from_capped_rows(
        x_rows: torch.Tensor,
        *,
        temperature: float,
        top_k: int,
        top_p: float,
        uniforms: torch.Tensor,
    ) -> torch.Tensor:
        """Exact `zonos3/sampling.py` greedy or 128-candidate top-k/top-p inverse-CDF sampler."""
        if temperature <= 0.0:
            return torch.argmax(x_rows, dim=-1)
        scaled = x_rows / max(float(temperature), 1e-8)
        max_cand = min(128, int(scaled.shape[-1]))
        vals, idxs = torch.topk(scaled, k=max_cand, dim=-1, largest=True, sorted=True)
        k_eff = max_cand if top_k <= 0 else min(int(top_k), max_cand)
        if k_eff < max_cand:
            vals[:, k_eff:] = float("-inf")
        probs = torch.softmax(vals, dim=-1)
        if top_p < 1.0:
            csum = torch.cumsum(probs, dim=-1)
            excl = csum - probs
            probs = torch.where(excl > float(top_p), torch.zeros_like(probs), probs)
        row_sums = probs.sum(dim=-1, keepdim=True)
        zero_rows = row_sums.squeeze(-1) <= 0.0
        if bool(zero_rows.any()):
            probs[zero_rows, 0] = 1.0
            row_sums = probs.sum(dim=-1, keepdim=True)
        csum_final = torch.cumsum(probs, dim=-1)
        targets = uniforms.to(device=x_rows.device, dtype=torch.float32).unsqueeze(-1) * row_sums
        hit = (csum_final > targets) & (probs > 0.0)
        # First True index per row (fallback to last positive prob index)
        pos_any = hit.any(dim=-1)
        first_idx = torch.argmax(hit.to(torch.int32), dim=-1)
        if not bool(pos_any.all()):
            last_pos = max_cand - 1 - torch.argmax(torch.flip((probs > 0.0).to(torch.int32), dims=[-1]), dim=-1)
            first_idx = torch.where(pos_any, first_idx, last_pos)
        return idxs.gather(-1, first_idx.unsqueeze(-1)).squeeze(-1)

    def _sample_audio_step(self, job: _Zonos3ActiveJob, guided_10_v: torch.Tensor) -> list[int]:
        """Execute ZONOS3 10-codebook delay-shear validity, 96x6 rep-penalty, sampling, and `recent` update."""
        assert job.rng is not None and job.recent_audio is not None
        u11 = torch.rand((self.n_codebooks + 1,), generator=job.rng, dtype=torch.float32)
        j = len(job.sampled_audio_rows)
        x = guided_10_v.clone()  # [n_cb, audio_vocab] float32

        # Never sample AUDIO_PAD
        x[:, self.audio_pad_id :] = float("-inf")
        for c in range(self.n_codebooks):
            allow_eoa = (j - c) >= 1
            if not allow_eoa:
                x[c, self.eoa_id] = float("-inf")

        # 96-row x 6-codebook distinct-code repetition penalty (`0 <= tok < eoa_id`)
        pen_cbs = min(6, self.n_codebooks)
        pen = float(job.repetition_penalty)
        if abs(pen - 1.0) > 1e-6 and pen > 0.0:
            rec_dev = job.recent_audio[:, :pen_cbs].to(device=x.device)  # [96, pen_cbs]
            for c in range(pen_cbs):
                col = rec_dev[:, c]
                valid = col[(col >= 0) & (col < self.eoa_id)]
                if valid.numel() > 0:
                    uniq = torch.unique(valid)
                    cur = x[c, uniq]
                    x[c, uniq] = torch.where(cur > 0.0, cur / pen, cur * pen)

        picked = self._sample_from_capped_rows(
            x,
            temperature=job.temperature,
            top_k=job.top_k,
            top_p=job.top_p,
            uniforms=u11[: self.n_codebooks],
        )
        out_list = [int(v) for v in picked.detach().cpu().tolist()]

        # Length cap forces codebook 0 to EOA at `j == max_steps`
        if job.audio_end_frame is None and j >= job.max_steps:
            out_list[0] = self.eoa_id

        # Shift `recent_audio` left by 1 row and store codebooks `0..5`
        job.recent_audio[:-1] = job.recent_audio[1:].clone()
        for c in range(pen_cbs):
            job.recent_audio[-1, c] = out_list[c] if out_list[c] < self.eoa_id else -1

        if job.audio_end_frame is None:
            eoa_cbs = [c for c, v in enumerate(out_list) if v == self.eoa_id]
            if eoa_cbs:
                c_max = max(eoa_cbs)
                job.audio_end_frame = max(j - c_max, 0)

        return out_list

    def _sample_text_step(self, job: _Zonos3ActiveJob, raw_text_logits: torch.Tensor) -> int:
        assert job.rng is not None
        u11 = torch.rand((self.n_codebooks + 1,), generator=job.rng, dtype=torch.float32)
        x = self.softcap_logits(raw_text_logits).reshape(1, self.tokenizer.text_vocab)
        allow = self.tokenizer.text_mask(job.text_mask_name, x.device)
        x[:, ~allow] = float("-inf")
        picked = self._sample_from_capped_rows(
            x,
            temperature=job.temperature,
            top_k=job.top_k,
            top_p=job.top_p,
            uniforms=u11[self.n_codebooks : self.n_codebooks + 1],
        )
        return int(picked[0].item())

    # ------------------------------------------------------------------
    # CoW Prefix Cache & Continuous Batching Worker Loop
    # ------------------------------------------------------------------

    def _prefill_program_into_slot(
        self,
        slot: int,
        prog: _PromptProgram,
    ) -> tuple[int, torch.Tensor]:
        """Prefill `prog` into `slot`, reusing/populating CoW `_prefix_cache` when `prog.prefix_cache_key` is set."""
        total_len = int(prog.tokens.shape[0])
        snap: _Zonos3PrefixSnapshot | None = None
        if prog.prefix_cache_key and 0 < prog.prefix_cache_cut <= total_len and self.prefix_cache_entries > 0:
            with self._prefix_lock:
                found = self._prefix_cache.get(prog.prefix_cache_key)
                if found is not None and found.seq_len == prog.prefix_cache_cut:
                    self._prefix_cache.move_to_end(prog.prefix_cache_key)
                    snap = found

        if snap is not None and self.kv_pool.restore_prefix(slot, snap.kv_snap, total_len):
            self.recurrent_pool.restore_slot(slot, snap.recurrent_snap)
            if total_len == snap.seq_len:
                return total_len, snap.last_hidden.clone()
            emb_tail = self.embed_rows(
                prog.tokens[snap.seq_len :],
                override_index=prog.override_index[snap.seq_len :],
                overrides=prog.overrides,
            )
            hid_tail = self.prefill_slot(slot, emb_tail, start_pos=snap.seq_len)
            return total_len, hid_tail[-1:].clone()

        self.kv_pool.free_slot(slot)
        if not self.kv_pool.ensure_slot_tokens(slot, total_len):
            raise EngineOverloadedError("ZONOS3 PagedKVPool capacity exhausted during prefill")
        self.recurrent_pool.reset_slot(slot)
        emb_all = self.embed_rows(prog.tokens, override_index=prog.override_index, overrides=prog.overrides)

        if prog.prefix_cache_key and 0 < prog.prefix_cache_cut <= total_len and self.prefix_cache_entries > 0:
            cut = prog.prefix_cache_cut
            hid_pfx = self.prefill_slot(slot, emb_all[:cut], start_pos=0)
            kv_snap = self.kv_pool.capture_prefix(slot, cut)
            rec_snap = self.recurrent_pool.capture_slot(slot)
            new_snap = _Zonos3PrefixSnapshot(
                key=prog.prefix_cache_key,
                seq_len=cut,
                kv_snap=kv_snap,
                recurrent_snap=rec_snap,
                last_hidden=hid_pfx[-1:].clone(),
            )
            with self._prefix_lock:
                old = self._prefix_cache.pop(prog.prefix_cache_key, None)
                if old is not None:
                    self.kv_pool.release_prefix_snapshot(old.kv_snap)
                while len(self._prefix_cache) >= self.prefix_cache_entries:
                    _, evicted = self._prefix_cache.popitem(last=False)
                    self.kv_pool.release_prefix_snapshot(evicted.kv_snap)
                self._prefix_cache[prog.prefix_cache_key] = new_snap

            if cut == total_len:
                return total_len, hid_pfx[-1:].clone()
            hid_rest = self.prefill_slot(slot, emb_all[cut:], start_pos=cut)
            return total_len, hid_rest[-1:].clone()

        hid = self.prefill_slot(slot, emb_all, start_pos=0)
        return total_len, hid[-1:].clone()

    def _release_job_resources(self, job: _Zonos3ActiveJob) -> None:
        if job.main_slot >= 0:
            self.kv_pool.free_slot(job.main_slot)
            self._free_slots.append(job.main_slot)
            job.main_slot = -1
        for tw in job.twins:
            if tw.slot >= 0:
                self.kv_pool.free_slot(tw.slot)
                self._free_slots.append(tw.slot)
                tw.slot = -1
        job.twins.clear()

    def _admit_job(self, job: _Zonos3ActiveJob) -> bool:
        needed_slots = 1 + len(job.twin_programs)
        if len(self._free_slots) < needed_slots:
            return False
        if job.cancel_event is not None and job.cancel_event.is_set():
            job.error = RuntimeError("Cancelled before prefill")
            job.done_event.set()
            return True

        if self._active:
            all_progs = [job.program, *(tp for _, tp in job.twin_programs)]
            est_pages = sum(
                (min(self.max_seq_len, int(p.tokens.shape[0]) + min(64, job.max_steps)) + PAGE_SIZE - 1) // PAGE_SIZE
                for p in all_progs
            )
            if not self.kv_pool.reclaim_until_satisfiable(est_pages):
                return False

        main_slot = self._free_slots.popleft()
        job.main_slot = main_slot
        try:
            seed_val = int(job.seed) if job.seed is not None else int(uuid.uuid4().int & 0x7FFFFFFF)
            rng = torch.Generator(device="cpu")
            rng.manual_seed(seed_val)
            job.rng = rng
            job.recent_audio = torch.full((96, 6), -1, dtype=torch.int64, device="cpu")

            slen, last_h = self._prefill_program_into_slot(main_slot, job.program)
            job.seq_len = slen
            job.last_hidden = last_h

            for scale, t_prog in job.twin_programs:
                t_slot = self._free_slots.popleft()
                tw_state = _Zonos3TwinState(slot=t_slot, seq_len=0, scale=float(scale))
                job.twins.append(tw_state)
                t_slen, t_h = self._prefill_program_into_slot(t_slot, t_prog)
                tw_state.seq_len = t_slen
                tw_state.last_hidden = t_h

            self._sample_and_advance_job(job)
            if job.done_event.is_set():
                self._release_job_resources(job)
            else:
                self._active.append(job)
        except BaseException as exc:
            self._release_job_resources(job)
            job.error = exc
            job.done_event.set()
        return True

    def _sample_and_advance_job(self, job: _Zonos3ActiveJob) -> None:
        assert job.last_hidden is not None
        if job.cancel_event is not None and job.cancel_event.is_set():
            job.error = RuntimeError("Request cancelled")
            job.done_event.set()
            return

        if job.mode == "audio":
            main_logits = F.linear(job.last_hidden, self.head_audio).view(self.n_codebooks, self.audio_vocab)
            twin_logits = [
                (tw.scale, F.linear(tw.last_hidden, self.head_audio).view(self.n_codebooks, self.audio_vocab))
                for tw in job.twins
                if tw.last_hidden is not None
            ]
            guided = self.combine_cfg_logits(main_logits, twin_logits)
            sampled_cb = self._sample_audio_step(job, guided)
            job.sampled_audio_rows.append(sampled_cb)
            cur_row_idx = len(job.sampled_audio_rows) - 1
            if job.audio_end_frame is not None and cur_row_idx >= job.audio_end_frame + (self.n_codebooks - 1):
                job.done_event.set()
                return
            if job.seq_len + 1 >= self.max_seq_len:
                job.audio_end_frame = max(0, cur_row_idx - (self.n_codebooks - 1))
                job.done_event.set()
                return
            # CRITICAL: Feed sampled codebooks verbatim back into next step (NO forced AUDIO_PAD!)
            next_row = torch.tensor([*sampled_cb, self.tokenizer.text_pad_id], dtype=torch.int64)
            job.next_input_row = next_row
        else:
            raw_t = F.linear(job.last_hidden, self.head_text)
            tok_id = self._sample_text_step(job, raw_t)
            if tok_id == job.stop_id or tok_id == self.tokenizer.eos_id:
                job.done_event.set()
                return
            job.sampled_text_ids.append(tok_id)
            if job.on_text_token is not None:
                job.on_text_token(tok_id)
            if len(job.sampled_text_ids) >= job.max_steps or (job.seq_len + 1) >= self.max_seq_len:
                job.done_event.set()
                return
            next_row = torch.tensor(
                [*([self.audio_pad_id] * self.n_codebooks), tok_id],
                dtype=torch.int64,
            )
            job.next_input_row = next_row

    def _step_active_batch(self) -> None:
        if not self._active:
            return
        try:
            rows_cpu: list[torch.Tensor] = []
            slots_list: list[int] = []
            pos_list: list[int] = []
            stream_map: list[tuple[_Zonos3ActiveJob, _Zonos3TwinState | None]] = []

            for job in list(self._active):
                if job.cancel_event is not None and job.cancel_event.is_set():
                    self._active.remove(job)
                    self._release_job_resources(job)
                    job.error = RuntimeError("Request cancelled")
                    job.done_event.set()
                    continue
                assert job.next_input_row is not None
                if not self.kv_pool.ensure_slot_tokens(job.main_slot, job.seq_len + 1) or any(
                    not self.kv_pool.ensure_slot_tokens(tw.slot, tw.seq_len + 1) for tw in job.twins
                ):
                    self._active.remove(job)
                    self._release_job_resources(job)
                    job.error = EngineOverloadedError("ZONOS3 PagedKVPool capacity exhausted during decode")
                    job.done_event.set()
                    continue
                rows_cpu.append(job.next_input_row)
                slots_list.append(job.main_slot)
                pos_list.append(job.seq_len)
                stream_map.append((job, None))

                for tw in job.twins:
                    rows_cpu.append(job.next_input_row)  # identical token row fed to every CFG twin!
                    slots_list.append(tw.slot)
                    pos_list.append(tw.seq_len)
                    stream_map.append((job, tw))

            if not stream_map:
                return

            tok_batch = torch.stack(rows_cpu, dim=0)
            x_batch = self.embed_rows(tok_batch)
            slot_tensor = torch.tensor(slots_list, dtype=torch.int32, device=self.device)
            pos_tensor = torch.tensor(pos_list, dtype=torch.int32, device=self.device)

            hidden_batch = self.decode_step_batch(
                x_batch,
                slot_ids=slot_tensor,
                positions=pos_tensor,
            )

            for idx, (job, tw) in enumerate(stream_map):
                if tw is None:
                    job.seq_len += 1
                    job.last_hidden = hidden_batch[idx : idx + 1]
                else:
                    tw.seq_len += 1
                    tw.last_hidden = hidden_batch[idx : idx + 1]

            for job in list(self._active):
                self._sample_and_advance_job(job)
                if job.done_event.is_set():
                    self._active.remove(job)
                    self._release_job_resources(job)
        except BaseException as exc:
            for job in list(self._active):
                self._active.remove(job)
                self._release_job_resources(job)
                job.error = exc
                job.done_event.set()

    def _worker_loop(self) -> None:
        deferred: list[_Zonos3ActiveJob] = []
        while not self._stop_ev.is_set():
            if not self._active and not deferred:
                try:
                    first = self._pending.get(timeout=0.05)
                except queue.Empty:
                    continue
                deferred.append(first)

            while True:
                try:
                    deferred.append(self._pending.get_nowait())
                except queue.Empty:
                    break

            with self._gpu_lock:
                if self._sleeping:
                    self.wake_up()
                still_waiting: list[_Zonos3ActiveJob] = []
                for idx, job in enumerate(deferred):
                    if not self._admit_job(job):
                        still_waiting.extend(deferred[idx:])
                        break
                deferred = still_waiting
                if self._active:
                    self._step_active_batch()
            if deferred and not self._active:
                time.sleep(0.002)

    def _execute_job(self, job: _Zonos3ActiveJob) -> _Zonos3ActiveJob:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            if self._pending.qsize() >= 64:
                raise EngineOverloadedError("Zonos3SmallRunner request queue is full")
            self._pending.put(job)
            job.done_event.wait()
        else:
            with self._gpu_lock:
                if self._sleeping:
                    self.wake_up()
                if not self._admit_job(job):
                    raise EngineOverloadedError("Not enough stream slots for Zonos3 request + CFG twins")
                while self._active:
                    self._step_active_batch()
        if job.error is not None:
            raise job.error
        return job

    def _undelay_audio_frames(self, job: _Zonos3ActiveJob) -> torch.Tensor:
        """Assemble `[1, n_codebooks, F]` integer codes (`0..codebook_size-1`) from delay-sheared rows."""
        rows = job.sampled_audio_rows
        if not rows:
            return torch.zeros((1, self.n_codebooks, 0), dtype=torch.long, device=self.device)
        end = job.audio_end_frame
        if end is None:
            end = max(0, len(rows) - (self.n_codebooks - 1))
        valid_end = min(end, max(0, len(rows) - (self.n_codebooks - 1)))
        if valid_end <= 0:
            return torch.zeros((1, self.n_codebooks, 0), dtype=torch.long, device=self.device)
        frames = torch.empty((1, self.n_codebooks, valid_end), dtype=torch.long, device=self.device)
        max_code = self.codebook_size - 1
        for f in range(valid_end):
            for c in range(self.n_codebooks):
                val = rows[f + c][c]
                frames[0, c, f] = min(max(0, val), max_code)
        return frames

    # ------------------------------------------------------------------
    # Prompt Compilation (`tts`, `asr`, `translate`, `chat`)
    # ------------------------------------------------------------------

    def _build_program_from_parts(
        self,
        parts: list[tuple[str, Any]],
        *,
        prefix_cache_key: str | None = None,
        prefix_cache_part_cut: int = 0,
    ) -> _PromptProgram:
        """Assemble `parts` (`("text", list[int])` or `("ctx", (latents, x_s))`) into a `_PromptProgram`."""
        ctx_segments: list[tuple[torch.Tensor, int]] = []
        for kind, val in parts:
            if kind == "ctx":
                ctx_segments.append((val[0], int(val[1])))

        overrides = (
            self.refcomp.encode_segments(ctx_segments)
            if ctx_segments
            else torch.zeros((0, self.dim), dtype=self.dtype, device=self.device)
        )

        token_rows: list[list[int]] = []
        ov_indices: list[int] = []
        ov_cursor = 0
        cache_cut_rows = 0
        pad_audio = [self.audio_pad_id] * self.n_codebooks

        for p_idx, (kind, val) in enumerate(parts):
            if kind == "text":
                for tid in val:
                    token_rows.append([*pad_audio, int(tid)])
                    ov_indices.append(-1)
            elif kind == "ctx":
                lat, x_s = val[0], int(val[1])
                n_f = int(lat.shape[0])
                n_g = (n_f + x_s - 1) // x_s
                for _ in range(n_g):
                    token_rows.append([*pad_audio, self.tokenizer.text_pad_id])
                    ov_indices.append(ov_cursor)
                    ov_cursor += 1
            if prefix_cache_key and (p_idx + 1) == prefix_cache_part_cut:
                cache_cut_rows = len(token_rows)

        tokens_t = (
            torch.tensor(token_rows, dtype=torch.int64)
            if token_rows
            else torch.zeros((0, self.n_codebooks + 1), dtype=torch.int64)
        )
        ov_t = torch.tensor(ov_indices, dtype=torch.int64)
        return _PromptProgram(
            tokens=tokens_t,
            override_index=ov_t,
            overrides=overrides,
            prefix_cache_key=prefix_cache_key if cache_cut_rows > 0 else None,
            prefix_cache_cut=cache_cut_rows,
        )

    def build_tts_program(
        self,
        *,
        text: str,
        voices: list[RegisteredVoice],
        instructions: str = "",
        pauses: bool = False,
    ) -> _PromptProgram:
        tk = self.tokenizer
        pauses_on = bool(pauses) or any(
            m.group("p") is not None and float(m.group("p")) + 1e-9 >= PAUSE_EDGES[0]
            for m in SPECIAL_SURFACE_RE.finditer(text)
        )
        header = [tk.tok_system, tk.tok_tts]
        if pauses_on:
            header.append(tk.tok_pauses)

        parts: list[tuple[str, Any]] = [("text", header)]
        for k, v in enumerate(voices, start=1):
            sp_hdr = [tk.speaker_id(k)]
            if v.transcript.strip():
                sp_hdr.extend(tk.chat_text_ids(" " + v.transcript.strip()))
            sp_hdr.append(tk.tok_audio)
            parts.append(("text", sp_hdr))
            parts.append(("ctx", (v.latents, self.x_tts)))

        pfx_cut = len(parts) if len(voices) == 1 else 0
        pfx_key: str | None = None
        if len(voices) == 1:
            v0 = voices[0]
            raw_sig = f"tts|p={int(pauses_on)}|v={v0.name}|f={v0.frames}|tx={v0.transcript.strip()}"
            pfx_key = hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:24]

        if instructions.strip():
            parts.append(("text", tk.chat_text_ids(" " + instructions.strip())))

        user_ids = [tk.tok_user, *tk.chat_text_ids(text), tk.tok_assistant, tk.tok_audio]
        parts.append(("text", user_ids))
        return self._build_program_from_parts(parts, prefix_cache_key=pfx_key, prefix_cache_part_cut=pfx_cut)

    def build_asr_program(
        self,
        *,
        latents: torch.Tensor,
        instructions: list[str],
        pauses: bool = False,
    ) -> _PromptProgram:
        tk = self.tokenizer
        hdr = [tk.tok_system, tk.tok_asr]
        if pauses:
            hdr.append(tk.tok_pauses)
        for inst in instructions:
            if inst.strip():
                hdr.extend(tk.chat_text_ids(" " + inst.strip()))
        hdr.extend([tk.tok_user, tk.tok_audio])
        parts: list[tuple[str, Any]] = [
            ("text", hdr),
            ("ctx", (latents, self.x_user)),
            ("text", [tk.tok_assistant]),
        ]
        return self._build_program_from_parts(parts)

    def build_chat_program(
        self,
        *,
        messages: list[dict[str, Any]],
        task: str = "chat",
        pauses: bool = False,
    ) -> _PromptProgram:
        tk = self.tokenizer
        t_low = str(task or "chat").strip().lower()
        if t_low == "asr":
            hdr = [tk.tok_system, tk.tok_asr]
            if pauses:
                hdr.append(tk.tok_pauses)
        elif t_low == "caption":
            hdr = [tk.tok_system, tk.tok_caption]
        else:
            hdr = [tk.tok_system, tk.tok_chat]

        parts: list[tuple[str, Any]] = []
        idx = 0
        if messages and str(messages[0].get("role") or "").lower() == "system":
            sys_txt = str(messages[0].get("content") or "").strip()
            if sys_txt and t_low != "caption":
                hdr.extend(tk.chat_text_ids(" " + sys_txt[:8192]))
            idx = 1
        parts.append(("text", hdr))

        for msg in messages[idx:]:
            role = str(msg.get("role") or "user").strip().lower()
            content = msg.get("content")
            if role == "assistant":
                asst_txt = (
                    "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
                    if isinstance(content, list)
                    else str(content or "")
                ).strip()
                parts.append(("text", [tk.tok_assistant, *tk.chat_text_ids(asst_txt), tk.tok_end]))
            else:
                parts.append(("text", [tk.tok_user]))
                if isinstance(content, str):
                    if content.strip():
                        parts.append(("text", tk.chat_text_ids(" " + content.strip())))
                elif isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict):
                            continue
                        ptype = str(part.get("type") or "").lower()
                        if ptype == "text":
                            ptxt = str(part.get("text") or "").strip()
                            if ptxt:
                                parts.append(("text", tk.chat_text_ids(" " + ptxt)))
                        elif ptype in {"input_audio", "audio_url", "audio"}:
                            audio_bytes = self._extract_part_audio_bytes(part)
                            wav = decode_audio_bytes_mono(audio_bytes, ZONOS3_SAMPLE_RATE)
                            with self._gpu_lock:
                                if self._sleeping:
                                    self.wake_up()
                                lat = self.wave_encoder.encode(torch.from_numpy(wav)).detach().cpu()
                            parts.append(("text", [tk.tok_audio]))
                            parts.append(("ctx", (lat, self.x_user)))

        parts.append(("text", [tk.tok_assistant]))
        return self._build_program_from_parts(parts)

    @staticmethod
    def _extract_part_audio_bytes(part: dict[str, Any]) -> bytes:
        import base64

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

    # ------------------------------------------------------------------
    # Voice Registry (`POST/GET/DELETE /v1/voices` & `/v1/audio/voices`)
    # ------------------------------------------------------------------

    def _load_persisted_voices(self) -> None:
        if self.voices_dir is None or not self.voices_dir.is_dir():
            return
        for meta_p in sorted(self.voices_dir.glob("*.json")):
            pt_p = meta_p.with_suffix(".pt")
            if not pt_p.is_file():
                continue
            try:
                info = json.loads(meta_p.read_text(encoding="utf-8"))
                lat = torch.load(str(pt_p), map_location="cpu", weights_only=True)
                name = str(info.get("name") or meta_p.stem)
                self._voices[name] = RegisteredVoice(
                    name=name,
                    latents=lat.float(),
                    transcript=str(info.get("transcript") or ""),
                    frames=int(lat.shape[0]),
                )
            except Exception:
                continue

    def encode_voice_bytes(self, audio_bytes: bytes, *, name: str, transcript: str = "") -> RegisteredVoice:
        wav = decode_audio_bytes_mono(audio_bytes, ZONOS3_SAMPLE_RATE)
        with self._gpu_lock:
            if self._sleeping:
                self.wake_up()
            lat = self.wave_encoder.encode(torch.from_numpy(wav)).detach().cpu()
        return RegisteredVoice(name=name, latents=lat, transcript=str(transcript or "").strip(), frames=int(lat.shape[0]))

    def create_voice_http(self, *, audio_bytes: bytes, params: dict[str, Any]) -> dict[str, Any]:
        raw_name = str(params.get("name") or "").strip()
        if not raw_name:
            raw_name = f"voice_{hashlib.sha256(audio_bytes).hexdigest()[:12]}"
        ref_text = str(params.get("ref_text") or params.get("transcript") or params.get("text") or "").strip()
        voice = self.encode_voice_bytes(audio_bytes, name=raw_name, transcript=ref_text)
        with self._voices_lock:
            self._voices[raw_name] = voice
            if self.voices_dir is not None:
                try:
                    self.voices_dir.mkdir(parents=True, exist_ok=True)
                    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("_") or "voice"
                    torch.save(voice.latents, str(self.voices_dir / f"{safe_stem}.pt"))
                    (self.voices_dir / f"{safe_stem}.json").write_text(
                        json.dumps({"name": raw_name, "transcript": voice.transcript, "frames": voice.frames}),
                        encoding="utf-8",
                    )
                except OSError:
                    pass
        return {"voice_id": raw_name, "name": raw_name, "frames": voice.frames, "ref_text": voice.transcript}

    def list_voices_http(self) -> list[dict[str, Any]]:
        with self._voices_lock:
            return [
                {"voice_id": v.name, "name": v.name, "frames": v.frames, "ref_text": v.transcript}
                for v in self._voices.values()
            ]

    def delete_voice_http(self, name: str) -> bool:
        with self._voices_lock:
            removed = self._voices.pop(str(name or "").strip(), None)
        return removed is not None

    # ------------------------------------------------------------------
    # Speech / Voice Cloning / Voice Design HTTP & Streaming Entrypoints
    # ------------------------------------------------------------------

    def _resolve_request_voices(
        self,
        body: dict[str, Any],
        parsed_refs: list[tuple[Path | bytes, str]],
    ) -> list[RegisteredVoice]:
        if parsed_refs:
            out: list[RegisteredVoice] = []
            for idx, (src, tx) in enumerate(parsed_refs):
                raw = src.read_bytes() if isinstance(src, Path) else bytes(src)
                digest = hashlib.sha256(raw).hexdigest()[:12]
                out.append(self.encode_voice_bytes(raw, name=f"inline_{idx}_{digest}", transcript=tx))
            return out

        ref_audio_b64 = str(body.get("ref_audio") or "").strip()
        if ref_audio_b64:
            import base64

            if ref_audio_b64.startswith("data:") and "," in ref_audio_b64:
                ref_audio_b64 = ref_audio_b64.split(",", 1)[1]
            raw = base64.b64decode(ref_audio_b64)
            tx = str(body.get("ref_text") or "").strip()
            digest = hashlib.sha256(raw).hexdigest()[:12]
            return [self.encode_voice_bytes(raw, name=f"inline_{digest}", transcript=tx)]

        voice_name = str(body.get("voice") or "").strip()
        if voice_name and voice_name.lower() not in {"default", "none", "auto"}:
            with self._voices_lock:
                found = self._voices.get(voice_name)
            if found is None:
                raise ValueError(f"Voice {voice_name!r} is not registered")
            return [found]
        return []

    def synthesize_wav_samples(
        self,
        *,
        text: str,
        voices: list[RegisteredVoice],
        instructions: str = "",
        pauses: bool = False,
        max_new_tokens: int | None = None,
        temperature: float = 0.75,
        top_p: float = 0.69,
        top_k: int = 80,
        repetition_penalty: float = 2.4,
        reference_cfg: float = 1.0,
        instruction_cfg: float = 1.0,
        tag_cfg: float = 1.0,
        seed: int | None = None,
        cancel_event: threading.Event | None = None,
    ) -> np.ndarray:
        cleaned = drop_enclosing_quote(drop_short_pauses(text))
        if not cleaned:
            raise ValueError("input text must not be empty")
        default_budget = min(9000, int(math.ceil(ZONOS3_FRAME_RATE * (5.0 + 0.3 * len(cleaned)))))
        max_frames = max(1, min(9000, int(max_new_tokens) if max_new_tokens else default_budget))

        with self._gpu_lock:
            if self._sleeping:
                self.wake_up()
            main_prog = self.build_tts_program(
                text=cleaned,
                voices=voices,
                instructions=instructions,
                pauses=pauses,
            )
            twins: list[tuple[float, _PromptProgram]] = []
            max_twins = max(0, self.max_streams - 1)
            if float(reference_cfg) > 1.0 and voices and len(twins) < max_twins:
                twins.append(
                    (
                        min(5.0, float(reference_cfg)),
                        self.build_tts_program(text=cleaned, voices=[], instructions=instructions, pauses=pauses),
                    )
                )
            if float(instruction_cfg) > 1.0 and instructions.strip() and len(twins) < max_twins:
                twins.append(
                    (
                        min(5.0, float(instruction_cfg)),
                        self.build_tts_program(text=cleaned, voices=voices, instructions="", pauses=pauses),
                    )
                )
            if float(tag_cfg) > 1.0 and has_expressive_tags(cleaned) and len(twins) < max_twins:
                stripped = without_expressive_tags(cleaned)
                if stripped:
                    twins.append(
                        (
                            min(5.0, float(tag_cfg)),
                            self.build_tts_program(
                                text=stripped, voices=voices, instructions=instructions, pauses=pauses
                            ),
                        )
                    )

        job = _Zonos3ActiveJob(
            req_id=uuid.uuid4().hex[:12],
            mode="audio",
            program=main_prog,
            twin_programs=twins,
            max_steps=max_frames,
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=float(top_p),
            repetition_penalty=float(repetition_penalty),
            seed=seed,
            cancel_event=cancel_event,
        )
        self._execute_job(job)
        codes_3d = self._undelay_audio_frames(job)
        if int(codes_3d.shape[-1]) == 0:
            return np.zeros(0, dtype=np.float32)
        with self._gpu_lock:
            if self._sleeping:
                self.wake_up()
            wav_t = self.codec_decoder.decode(codes_3d)[0]
        return wav_t.detach().cpu().float().numpy()

    def synthesize_speech_http(
        self,
        *,
        body: dict[str, Any],
        references: list[tuple[Path | bytes, str]],
        cancel_event: threading.Event | None = None,
    ) -> bytes:
        text = str(body.get("input") if body.get("input") is not None else body.get("text") or "")
        extra = body.get("extra_params") if isinstance(body.get("extra_params"), dict) else {}
        instructions = str(body.get("instructions") or extra.get("instructions") or "").strip()
        pauses = bool(body.get("pauses") or extra.get("pauses") or False)
        voices = self._resolve_request_voices(body, references)

        temperature = float(body.get("temperature", extra.get("temperature", 0.75)))
        top_p = float(body.get("top_p", extra.get("top_p", 0.69)))
        top_k = int(body.get("top_k", extra.get("top_k", 80)))
        rep_pen = float(body.get("repetition_penalty", extra.get("repetition_penalty", 2.4)))
        ref_cfg = float(body.get("reference_cfg", extra.get("reference_cfg", 1.0)) or 1.0)
        inst_cfg = float(body.get("instruction_cfg", extra.get("instruction_cfg", 1.0)) or 1.0)
        tag_cfg = float(body.get("tag_cfg", extra.get("tag_cfg", 1.0)) or 1.0)
        raw_max = body.get("max_new_tokens") or extra.get("max_new_tokens")
        max_new = int(raw_max) if raw_max is not None else None
        raw_seed = body.get("seed", extra.get("seed"))
        seed = int(raw_seed) if raw_seed is not None and int(raw_seed) >= 0 else None

        samples = self.synthesize_wav_samples(
            text=text,
            voices=voices,
            instructions=instructions,
            pauses=pauses,
            max_new_tokens=max_new,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=rep_pen,
            reference_cfg=ref_cfg,
            instruction_cfg=inst_cfg,
            tag_cfg=tag_cfg,
            seed=seed,
            cancel_event=cancel_event,
        )
        if samples.size == 0:
            return b""
        return encode_pcm16_wav(samples, self.codec_decoder.sample_rate)

    def design_voice_http(
        self,
        *,
        body: dict[str, Any],
        cancel_event: threading.Event | None = None,
    ) -> bytes | dict[str, Any]:
        import base64

        if isinstance(body.get("items"), list):
            results: list[dict[str, Any]] = []
            for item in body["items"]:
                try:
                    desc = str(item.get("description") or item.get("instructions") or "").strip()
                    txt = str(item.get("text") or item.get("input") or "").strip()
                    samples = self.synthesize_wav_samples(
                        text=txt,
                        voices=[],
                        instructions=desc,
                        max_new_tokens=int(item["max_new_tokens"]) if item.get("max_new_tokens") else None,
                        seed=int(item["seed"]) if item.get("seed") is not None else None,
                        cancel_event=cancel_event,
                    )
                    wav_b = encode_pcm16_wav(samples, self.codec_decoder.sample_rate) if samples.size > 0 else b""
                    results.append(
                        {
                            "audio_base64": base64.b64encode(wav_b).decode("ascii") if wav_b else "",
                            "error": "" if wav_b else "ZONOS3 Voice Design generated no audio frames",
                        }
                    )
                except Exception as exc:
                    results.append({"audio_base64": "", "error": str(exc)})
            return {"ok": True, "items": results}

        desc = str(body.get("description") or body.get("instructions") or "").strip()
        txt = str(body.get("text") or body.get("input") or "").strip()
        samples = self.synthesize_wav_samples(
            text=txt,
            voices=[],
            instructions=desc,
            max_new_tokens=int(body["max_new_tokens"]) if body.get("max_new_tokens") else None,
            temperature=float(body.get("temperature", 0.75)),
            top_p=float(body.get("top_p", 0.69)),
            top_k=int(body.get("top_k", 80)),
            repetition_penalty=float(body.get("repetition_penalty", 2.4)),
            instruction_cfg=float(body.get("instruction_cfg", 1.0) or 1.0),
            seed=int(body["seed"]) if body.get("seed") is not None else None,
            cancel_event=cancel_event,
        )
        return encode_pcm16_wav(samples, self.codec_decoder.sample_rate) if samples.size > 0 else b""

    # ------------------------------------------------------------------
    # ASR, Speech Translation & Multimodal Chat Completions
    # ------------------------------------------------------------------

    @staticmethod
    def _split_asr_windows(samples: np.ndarray, sr: int, window_seconds: float = 300.0) -> list[tuple[int, int]]:
        n = int(len(samples))
        win = max(1, int(window_seconds * sr))
        tail = min(win, max(1, int(30.0 * sr)))
        hop = max(1, int(0.5 * sr))
        out: list[tuple[int, int]] = []
        a = 0
        while n - a > win:
            lo = a + win - tail
            seg = samples[lo : a + win]
            k = len(seg) // hop
            if k >= 1:
                energy = np.mean(seg[: k * hop].reshape(k, hop) ** 2, axis=1)
                cut = lo + int(np.argmin(energy)) * hop + hop // 2
            else:
                cut = a + win
            out.append((a, cut))
            a = cut
        out.append((a, n))
        return out

    def transcribe_or_translate_http(
        self,
        *,
        audio_source: Path | bytes,
        params: dict[str, Any],
        task: str = "transcribe",
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        raw_bytes = audio_source.read_bytes() if isinstance(audio_source, Path) else bytes(audio_source)
        wav = decode_audio_bytes_mono(raw_bytes, ZONOS3_SAMPLE_RATE)
        if wav.size == 0:
            return {"text": ""}

        temperature = float(params.get("temperature") or 0.0)
        top_p = float(params.get("top_p") or 1.0)
        top_k = int(params.get("top_k") or 0)
        rep_pen = float(params.get("repetition_penalty") or 1.0)
        raw_max = params.get("max_new_tokens")
        speaker_labels = str(params.get("speaker_labels") or "").strip().lower() in {"1", "true", "yes"}
        pauses = (not speaker_labels) and str(params.get("pauses") or "").strip().lower() in {"1", "true", "yes"}
        caller_inst = str(params.get("instructions") or "").strip()
        context_so_far = str(params.get("prompt") or "").strip()
        target_lang = str(params.get("language") or "English").strip() or "English"

        windows = self._split_asr_windows(wav, ZONOS3_SAMPLE_RATE, window_seconds=300.0)
        pieces: list[str] = []
        for a, b in windows:
            seg = wav[a:b]
            dur_s = max(1.0, float(len(seg)) / float(ZONOS3_SAMPLE_RATE))
            budget = int(raw_max) if raw_max not in (None, "") else min(4096, int(64 + 12 * dur_s))
            with self._gpu_lock:
                if self._sleeping:
                    self.wake_up()
                lat = self.wave_encoder.encode(torch.from_numpy(seg)).detach().cpu()
                inst_list: list[str] = []
                if task == "translate":
                    inst_list.append(f"Translate the speech into {target_lang}.")
                else:
                    if speaker_labels:
                        inst_list.append("Label each speaker turn as [speaker:k].")
                    if caller_inst:
                        inst_list.append(caller_inst)
                    if context_so_far:
                        tail_words = " ".join(context_so_far.split())[-400:]
                        inst_list.append(f"Earlier in this recording: \u201c{tail_words}\u201d")
                prog = self.build_asr_program(latents=lat, instructions=inst_list, pauses=pauses)

            job = _Zonos3ActiveJob(
                req_id=uuid.uuid4().hex[:12],
                mode="text",
                program=prog,
                twin_programs=[],
                max_steps=max(1, budget),
                temperature=temperature,
                top_k=max(0, top_k),
                top_p=top_p,
                repetition_penalty=rep_pen,
                text_mask_name="TRANSCRIPT",
                stop_id=self.tokenizer.tok_end,
                cancel_event=cancel_event,
            )
            self._execute_job(job)
            part_txt = self.tokenizer.decode_model_ids(job.sampled_text_ids)
            if part_txt:
                pieces.append(part_txt)
                context_so_far = f"{context_so_far} {part_txt}".strip()

        return {"text": " ".join(pieces).strip()}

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
        task = str(body.get("task") or ct_kw.get("task") or "chat").strip().lower()
        pauses = bool(body.get("pauses") or ct_kw.get("pauses") or False)
        max_tokens = max(1, min(4096, int(body.get("max_tokens") or 1024)))
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 1.0))
        top_k = max(0, int(body.get("top_k", 0) or 0))
        raw_seed = body.get("seed")
        seed = int(raw_seed) if raw_seed is not None and int(raw_seed) >= 0 else None

        with self._gpu_lock:
            if self._sleeping:
                self.wake_up()
            prog = self.build_chat_program(messages=messages, task=task, pauses=pauses)

        mask_name = "TRANSCRIPT" if task == "asr" else "PLAIN"
        job = _Zonos3ActiveJob(
            req_id=uuid.uuid4().hex[:12],
            mode="text",
            program=prog,
            twin_programs=[],
            max_steps=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=1.0,
            text_mask_name=mask_name,
            stop_id=self.tokenizer.tok_end,
            seed=seed,
            cancel_event=cancel_event,
        )
        self._execute_job(job)
        text_out = self.tokenizer.decode_model_ids(job.sampled_text_ids)
        choice: dict[str, Any] = {
            "index": 0,
            "message": {"role": "assistant", "content": text_out},
            "finish_reason": "length" if len(job.sampled_text_ids) >= max_tokens else "stop",
        }
        if bool(body.get("return_token_ids", False)):
            choice["token_ids"] = list(job.sampled_text_ids)
        return {
            "id": f"chatcmpl-{job.req_id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_id,
            "choices": [choice],
            "usage": {
                "prompt_tokens": int(prog.tokens.shape[0]),
                "completion_tokens": len(job.sampled_text_ids),
                "total_tokens": int(prog.tokens.shape[0]) + len(job.sampled_text_ids),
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
        task = str(body.get("task") or ct_kw.get("task") or "chat").strip().lower()
        pauses = bool(body.get("pauses") or ct_kw.get("pauses") or False)
        max_tokens = max(1, min(4096, int(body.get("max_tokens") or 1024)))
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 1.0))
        top_k = max(0, int(body.get("top_k", 0) or 0))

        with self._gpu_lock:
            if self._sleeping:
                self.wake_up()
            prog = self.build_chat_program(messages=messages, task=task, pauses=pauses)

        tok_q: queue.Queue[int | None] = queue.Queue()
        req_id = uuid.uuid4().hex[:12]
        job = _Zonos3ActiveJob(
            req_id=req_id,
            mode="text",
            program=prog,
            twin_programs=[],
            max_steps=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=1.0,
            text_mask_name="TRANSCRIPT" if task == "asr" else "PLAIN",
            stop_id=self.tokenizer.tok_end,
            cancel_event=cancel_event,
            on_text_token=tok_q.put,
        )

        def _run() -> None:
            try:
                self._execute_job(job)
            finally:
                tok_q.put(None)

        threading.Thread(target=_run, daemon=True).start()
        created = int(time.time())
        emitted_text = ""
        all_ids: list[int] = []
        while True:
            tid = tok_q.get()
            if tid is None:
                break
            all_ids.append(tid)
            full_now = self.tokenizer.decode_model_ids(all_ids)
            if len(full_now) > len(emitted_text):
                delta = full_now[len(emitted_text) :]
                emitted_text = full_now
                yield json.dumps(
                    {
                        "id": f"chatcmpl-{req_id}",
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": self.model_id,
                        "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                    }
                )
        if job.error is not None:
            raise job.error
        yield json.dumps(
            {
                "id": f"chatcmpl-{req_id}",
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
        )


__all__ = [
    "PAUSE_EDGES",
    "RegisteredVoice",
    "Zonos3SmallRunner",
    "Zonos3Tokenizer",
    "drop_enclosing_quote",
    "drop_short_pauses",
    "has_expressive_tags",
    "without_expressive_tags",
]
