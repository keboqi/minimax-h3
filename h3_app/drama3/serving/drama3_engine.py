"""Continuous-batched Native `drama3-serve` engine & zero-page-fault bulk loader for Drama 3.

Key optimizations for fast startup and low-latency parallel inference:
1. `Drama3BulkLoader`: coalesced 16 MiB parallel `preadv` into a reusable pinned-memory ring
   buffer with async CUDA H2D copies, plus a **Contiguous 768-Slice Expert Slab Fast Path** that
   loads all 256 experts (`gate_proj`, `up_proj`, `down_proj`) of each MoE layer as one contiguous
   GPU slab instead of 123,685 per-tensor Python copies, interleaving `[gate, up]` rows on GPU.
2. Pre-fused dense projections (`GatedDeltaNet.in_proj_all`, `GatedAttention.qkv_proj`,
   `SparseMoE.router_and_shared_up`, `Tower.w13`) and sliced `audio_head` (`4,097` audio candidate
   rows instead of `252,288` vocab rows, saving ~1.01 GiB VRAM).
3. `VoicePrefixCache`: caches post-reference backbone `(DeltaNet conv + recurrent, GQA KV)` and
   codebook-tower `(GQA KV)` states right before user text, skipping >90% of prefill tokens on
   recurring speakers across Soundstage and Dubbing chunks.
4. Continuous-batched multi-stream scheduler (`max_streams = 16`) with shared-pool bucketed CUDA
   graphs (`Graph A: AudioHead + RAS + 13-layer Codebook Tower`, `Graph B: 40-layer MoE Backbone`),
   automatic opening-stall retry (`OPENING_FRAMES = 54`), and runaway silent-tail truncation.
"""

from __future__ import annotations

import collections
import concurrent.futures
import ctypes
from dataclasses import dataclass, field
import hashlib
import io
import json
import math
import os
from pathlib import Path
import queue
import re
import struct
import threading
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .drama3_codec import (
    FRAME_LENGTH,
    NUM_CODEBOOKS,
    ReferenceCodesCache,
    SAMPLE_RATE,
    SEMANTIC_CODEBOOK_SIZE,
    Drama3NativeCodec,
    ensure_folded_codec_safetensors,
)
from .drama3_kernels import (
    CODEBOOK_TOP_K,
    MIN_TEMPERATURE,
    RAS_TEMPERATURE,
    RAS_TOP_K,
    RAS_TOP_P,
    RAS_WINDOW,
    apply_partial_rope,
    build_rope_cache,
    fp8_moe_forward,
    gdn_decode_step,
    gdn_prefill_slot,
    gemma_rms_norm,
    nvfp4_moe_forward,
    route_topk_renorm,
    sample_semantic_ras_gpu,
    sample_top_k_top_p_gpu,
    slot_gqa_decode,
    slot_kv_write_decode,
)

# ---------------------------------------------------------------------------
# Reference-Bracket-V1 Prompt Constants & Helpers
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

# Drama 3 generation guards (matching Fish Audio Space & ComfyUI-Drama3)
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
    encode_ids,
    *,
    semantic_start_id: int,
    num_codebooks: int = NUM_CODEBOOKS,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Build `(prefix_rows [P, 1+N], suffix_rows [S, 1+N], prefix_cache_key)` in CPU int64.

    Each string literal is tokenized on its own so BPE never merges across segment boundaries;
    `torch.cat((prefix_rows, suffix_rows), dim=0)` is bit-for-bit identical to `build_prompt_rows`.
    """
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


# ---------------------------------------------------------------------------
# Parsed Configuration
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Zero-Page-Fault Pinned Ring Bulk Safetensors Loader + Contiguous Slab Fast Path
# ---------------------------------------------------------------------------

_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F8_E4M3": torch.float8_e4m3fn,
    "I8": torch.int8,
    "U8": torch.uint8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
}


class EngineOverloadedError(RuntimeError):
    """Raised when the pending speech request queue exceeds `max_pending_requests`."""


class Drama3BulkLoader:
    """Multi-shard concurrent safetensors loader: thread-local fds + shared pinned DMA ring + out-of-order H2D."""

    def __init__(
        self,
        device: torch.device,
        *,
        chunk_bytes: int = 16 << 20,
        readers: int = 24,
        slots: int = 24,
    ) -> None:
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.chunk_bytes = chunk_bytes
        self.slots = slots
        self._has_preadv = hasattr(os, "preadv")
        self._has_fadvise = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_SEQUENTIAL")
        self._ring = torch.empty((slots, chunk_bytes), dtype=torch.uint8, pin_memory=self.is_cuda)
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=readers, thread_name_prefix="drama3-bulk")
        self._headers: dict[str, tuple[int, dict[str, Any], dict[str, str]]] = {}
        self._hdr_lock = threading.Lock()
        self._tls = threading.local()
        self._fd_lock = threading.Lock()
        self._all_fds: list[int] = []
        self._free_slots: queue.Queue[int] = queue.Queue()
        for s_idx in range(slots):
            self._free_slots.put(s_idx)
        self._slot_events: list[Any] = [None] * slots
        self._cuda_lock = threading.Lock()
        self._copy_stream = torch.cuda.Stream(self.device) if self.is_cuda else None

    def _get_fd(self, rp: str) -> int:
        if not self._has_preadv:
            return -1
        fd_map: dict[str, int] | None = getattr(self._tls, "fds", None)
        if fd_map is None:
            fd_map = {}
            self._tls.fds = fd_map
        fd = fd_map.get(rp)
        if fd is None:
            fd = os.open(rp, os.O_RDONLY)
            if self._has_fadvise:
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
                except OSError:
                    pass
            fd_map[rp] = fd
            with self._fd_lock:
                self._all_fds.append(fd)
        return fd

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        with self._fd_lock:
            fds = list(self._all_fds)
            self._all_fds.clear()
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        if self._copy_stream is not None:
            self._copy_stream.synchronize()
            self._copy_stream = None
        self._slot_events = [None] * self.slots
        self._ring = None

    def read_header(self, path: str | Path) -> tuple[int, dict[str, Any], dict[str, str]]:
        rp = os.path.realpath(path)
        with self._hdr_lock:
            cached = self._headers.get(rp)
        if cached is not None:
            return cached
        with open(rp, "rb") as fp:
            (hdr_len,) = struct.unpack("<Q", fp.read(8))
            header = json.loads(fp.read(hdr_len))
        meta: dict[str, str] = header.pop("__metadata__", {}) or {}
        info = (8 + hdr_len, header, meta)
        with self._hdr_lock:
            self._headers[rp] = info
        return info

    def preload_headers(self, paths: list[Path]) -> None:
        """Warm all safetensors JSON headers concurrently in 1 network RTT across Modal FUSE."""
        unique = list({os.path.realpath(p) for p in paths})
        if len(unique) <= 1:
            for p in unique:
                self.read_header(p)
            return
        futs = [self._pool.submit(self.read_header, p) for p in unique]
        for f in futs:
            f.result()

    @staticmethod
    def coalesce_windows(
        entries: list[tuple[int, int, str]],
        chunk_bytes: int,
        max_gap: int = 256 << 10,
    ) -> list[tuple[int, int, list[tuple[str, int, int, int]]]]:
        windows: list[tuple[int, int, list[tuple[str, int, int, int]]]] = []
        cur_start = -1
        cur_end = -1
        cur_slices: list[tuple[str, int, int, int]] = []
        for t_off, t_len, name in entries:
            if t_len <= 0:
                continue
            pos = 0
            while pos < t_len:
                abs_pos = t_off + pos
                if cur_start < 0:
                    cur_start = abs_pos
                    cur_end = abs_pos
                elif abs_pos - cur_end > max_gap or cur_end - cur_start >= chunk_bytes:
                    windows.append((cur_start, cur_end - cur_start, cur_slices))
                    cur_slices = []
                    cur_start = abs_pos
                    cur_end = abs_pos
                room = chunk_bytes - (abs_pos - cur_start)
                if room <= 0:
                    windows.append((cur_start, cur_end - cur_start, cur_slices))
                    cur_slices = []
                    cur_start = abs_pos
                    cur_end = abs_pos
                    room = chunk_bytes
                take = min(t_len - pos, room)
                cur_slices.append((name, abs_pos - cur_start, pos, take))
                cur_end = abs_pos + take
                pos += take
        if cur_slices:
            windows.append((cur_start, cur_end - cur_start, cur_slices))
        return windows

    def _read_into_slot(self, rp: str, slot_idx: int, file_off: int, nbytes: int) -> None:
        assert self._ring is not None
        fd = self._get_fd(rp)
        if self._has_preadv and fd >= 0:
            ptr = self._ring[slot_idx].data_ptr()
            done = 0
            while done < nbytes:
                got = os.preadv(
                    fd,
                    [(ctypes.c_char * (nbytes - done)).from_address(ptr + done)],
                    file_off + done,
                )
                if got <= 0:
                    raise IOError(f"{rp}: short read at {file_off + done}")
                done += got
            return
        # Portable Windows / non-preadv fallback
        mv = memoryview(self._ring[slot_idx].numpy())[:nbytes]
        with open(rp, "rb") as fp:
            fp.seek(file_off)
            done = 0
            while done < nbytes:
                got = fp.readinto(mv[done:])
                if not got:
                    raise IOError(f"{rp}: short read at {file_off + done}")
                done += got

    def load_f32_scalars_cpu(self, path: str | Path, names: list[str]) -> dict[str, float]:
        """Read 4-byte `F32` scalar tensors (e.g. 30,720 NVFP4 `weight_scale_2`) into a CPU dict in 1 coalesced read.

        Eliminates 30,720 individual CUDA tensor allocations + 30,720 4-byte `cuMemcpyHtoDAsync` calls!
        """
        if not names:
            return {}
        rp = os.path.realpath(path)
        base, header, _ = self.read_header(rp)
        entries: list[tuple[int, str]] = []
        for name in names:
            v = header[name]
            s0, s1 = v["data_offsets"]
            if v["dtype"] != "F32" or (s1 - s0) != 4:
                t_map, _ = self.load_tensors_to_device(rp, [name])
                entries_fallback = float(t_map[name].float().reshape(()).item())
                del t_map
                out_fb = self.load_f32_scalars_cpu(rp, [n for n in names if n != name])
                out_fb[name] = entries_fallback
                return out_fb
            entries.append((base + s0, name))
        entries.sort(key=lambda item: item[0])
        out: dict[str, float] = {}
        windows = self.coalesce_windows([(off, 4, nm) for off, nm in entries], self.chunk_bytes)
        fd = self._get_fd(rp)
        for w_off, w_len, w_slices in windows:
            buf = bytearray(w_len)
            if self._has_preadv and fd >= 0:
                mv = memoryview(buf)
                done = 0
                while done < w_len:
                    got = os.preadv(fd, [mv[done:]], w_off + done)
                    if got <= 0:
                        raise IOError(f"{rp}: short scalar read at {w_off + done}")
                    done += got
            else:
                with open(rp, "rb") as fp:
                    fp.seek(w_off)
                    fp.readinto(buf)
            for nm, w_rel, _t_rel, _slen in w_slices:
                (out[nm],) = struct.unpack_from("<f", buf, w_rel)
        return out

    def load_row_slices_2d(
        self,
        path: str | Path,
        name: str,
        row_spans: list[tuple[int, int]],
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Read only selected `[start_row, end_row)` slices of a 2D safetensors matrix directly to GPU.

        Used to load only the `1 + 4,096` audio-head rows (`16.78 MiB`) of `lm_head.weight` (`1.033 GiB`),
        skipping `1.016 GiB` (98.4%) of disk/Modal-FUSE network transfer and peak VRAM!
        """
        rp = os.path.realpath(path)
        base, header, _ = self.read_header(rp)
        v = header[name]
        src_dt = _SAFETENSORS_DTYPES[v["dtype"]]
        shape = tuple(v["shape"])
        if len(shape) != 2:
            t_map, _ = self.load_tensors_to_device(rp, [name])
            full = t_map.pop(name)
            parts = [full[r0:r1] for r0, r1 in row_spans]
            out = torch.cat(parts, dim=0)
            return out.to(out_dtype).contiguous() if out_dtype is not None else out.contiguous()
        rows_total, cols = shape
        elem_bytes = torch.empty((), dtype=src_dt).element_size()
        row_bytes = cols * elem_bytes
        s0, _s1 = v["data_offsets"]
        tensor_abs = base + s0
        total_rows = sum(r1 - r0 for r0, r1 in row_spans)
        ctx = torch.cuda.device(self.device) if self.is_cuda else _NullCtx()
        with ctx:
            dst = torch.empty((total_rows, cols), dtype=src_dt, device=self.device)
        cur_row = 0
        for r0, r1 in row_spans:
            if r0 < 0 or r1 > rows_total or r1 <= r0:
                raise IndexError(f"{name}: invalid row slice [{r0}:{r1}] for shape {shape}")
            cnt = r1 - r0
            span_t = self.load_raw_span(rp, tensor_abs + r0 * row_bytes, cnt * row_bytes, (cnt, cols), src_dt)
            dst[cur_row : cur_row + cnt].copy_(span_t)
            del span_t
            cur_row += cnt
        if out_dtype is not None and dst.dtype != out_dtype:
            dst = dst.to(out_dtype)
        return dst.contiguous()

    def load_raw_span(
        self,
        path: str | Path,
        abs_offset: int,
        total_bytes: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Thread-safe out-of-order DMA of `[abs_offset, abs_offset + total_bytes)` directly to GPU."""
        assert self._ring is not None
        rp = os.path.realpath(path)
        copy_stream = self._copy_stream
        if self.is_cuda and copy_stream is not None:
            with self._cuda_lock, torch.cuda.device(self.device), torch.cuda.stream(copy_stream):
                dst = torch.empty(shape, dtype=dtype, device=self.device)
        else:
            dst = torch.empty(shape, dtype=dtype, device=self.device)
        dst_bytes = dst.view(torch.uint8).reshape(-1)
        assert dst_bytes.numel() == total_bytes

        pending: dict[concurrent.futures.Future, tuple[int, int, int]] = {}
        max_inflight = max(2, self.slots)

        def _drain_completed(done_futs) -> None:
            assert self._ring is not None
            first_exc: BaseException | None = None
            for fut in done_futs:
                s_idx, rel_off, slen = pending.pop(fut)
                try:
                    fut.result()
                    slot_t = self._ring[s_idx]
                    if self.is_cuda and copy_stream is not None:
                        with self._cuda_lock, torch.cuda.device(self.device), torch.cuda.stream(copy_stream):
                            dst_bytes[rel_off : rel_off + slen].copy_(slot_t[:slen], non_blocking=True)
                            ev = torch.cuda.Event()
                            ev.record(copy_stream)
                            self._slot_events[s_idx] = ev
                    else:
                        dst_bytes[rel_off : rel_off + slen].copy_(slot_t[:slen])
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
                finally:
                    self._free_slots.put(s_idx)
            if first_exc is not None:
                raise first_exc

        done_ev = None
        try:
            for rel in range(0, total_bytes, self.chunk_bytes):
                while len(pending) >= max_inflight or (pending and self._free_slots.empty()):
                    done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                    _drain_completed(done)
                s_idx = self._free_slots.get()
                ev_prev = self._slot_events[s_idx]
                if ev_prev is not None:
                    ev_prev.synchronize()
                    self._slot_events[s_idx] = None
                slen = min(self.chunk_bytes, total_bytes - rel)
                fut = self._pool.submit(self._read_into_slot, rp, s_idx, abs_offset + rel, slen)
                pending[fut] = (s_idx, rel, slen)
            while pending:
                done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                _drain_completed(done)
            if self.is_cuda and copy_stream is not None:
                with self._cuda_lock, torch.cuda.device(self.device), torch.cuda.stream(copy_stream):
                    done_ev = torch.cuda.Event()
                    done_ev.record(copy_stream)
        finally:
            if pending:
                done, _ = concurrent.futures.wait(pending)
                for fut in done:
                    s_idx, _, _ = pending.pop(fut)
                    self._free_slots.put(s_idx)
        if done_ev is not None:
            done_ev.synchronize()
        return dst

    def load_tensors_to_device(
        self,
        path: str | Path,
        names: list[str] | None = None,
        dtype_map: dict[str, torch.dtype] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
        assert self._ring is not None
        rp = os.path.realpath(path)
        base, header, meta = self.read_header(rp)
        wanted = list(header.keys()) if names is None else names
        entries: list[tuple[int, int, str, torch.dtype, tuple[int, ...], torch.dtype]] = []
        for name in wanted:
            v = header[name]
            src_dt = _SAFETENSORS_DTYPES[v["dtype"]]
            dst_dt = dtype_map.get(name, src_dt) if dtype_map else src_dt
            s0, s1 = v["data_offsets"]
            entries.append((base + s0, s1 - s0, name, src_dt, tuple(v["shape"]), dst_dt))
        entries.sort(key=lambda e: e[0])
        if not entries:
            return {}, meta

        out: dict[str, torch.Tensor] = {}
        raw_gpu: dict[str, torch.Tensor] = {}
        copy_stream = self._copy_stream
        if self.is_cuda and copy_stream is not None:
            with self._cuda_lock, torch.cuda.device(self.device), torch.cuda.stream(copy_stream):
                for _off, nbytes, name, src_dt, shape, dst_dt in entries:
                    if nbytes == 0:
                        out[name] = torch.empty(shape, dtype=dst_dt, device=self.device)
                        continue
                    t = torch.empty(shape, dtype=src_dt, device=self.device)
                    raw_gpu[name] = t
                    out[name] = t
        else:
            for _off, nbytes, name, src_dt, shape, dst_dt in entries:
                if nbytes == 0:
                    out[name] = torch.empty(shape, dtype=dst_dt, device=self.device)
                    continue
                t = torch.empty(shape, dtype=src_dt, device=self.device)
                raw_gpu[name] = t
                out[name] = t

        windows = self.coalesce_windows([(e[0], e[1], e[2]) for e in entries], self.chunk_bytes)
        pending: dict[concurrent.futures.Future, tuple[int, list[tuple[str, int, int, int]]]] = {}
        max_inflight = max(2, self.slots)

        def _drain_completed(done_futs) -> None:
            assert self._ring is not None
            first_exc: BaseException | None = None
            for fut in done_futs:
                s_idx, slices = pending.pop(fut)
                try:
                    fut.result()
                    slot_t = self._ring[s_idx]
                    if self.is_cuda and copy_stream is not None:
                        with self._cuda_lock, torch.cuda.device(self.device), torch.cuda.stream(copy_stream):
                            for name, w_rel, t_rel, slen in slices:
                                dst_b = raw_gpu[name].reshape(-1).view(torch.uint8)
                                dst_b[t_rel : t_rel + slen].copy_(slot_t[w_rel : w_rel + slen], non_blocking=True)
                            ev = torch.cuda.Event()
                            ev.record(copy_stream)
                            self._slot_events[s_idx] = ev
                    else:
                        for name, w_rel, t_rel, slen in slices:
                            dst_b = raw_gpu[name].reshape(-1).view(torch.uint8)
                            dst_b[t_rel : t_rel + slen].copy_(slot_t[w_rel : w_rel + slen])
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
                finally:
                    self._free_slots.put(s_idx)
            if first_exc is not None:
                raise first_exc

        done_ev = None
        try:
            for w_off, w_len, w_slices in windows:
                while len(pending) >= max_inflight or (pending and self._free_slots.empty()):
                    done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                    _drain_completed(done)
                s_idx = self._free_slots.get()
                ev_prev = self._slot_events[s_idx]
                if ev_prev is not None:
                    ev_prev.synchronize()
                    self._slot_events[s_idx] = None
                fut = self._pool.submit(self._read_into_slot, rp, s_idx, w_off, w_len)
                pending[fut] = (s_idx, w_slices)
            while pending:
                done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                _drain_completed(done)
            if self.is_cuda and copy_stream is not None:
                with self._cuda_lock, torch.cuda.device(self.device), torch.cuda.stream(copy_stream):
                    done_ev = torch.cuda.Event()
                    done_ev.record(copy_stream)
        finally:
            if pending:
                done, _ = concurrent.futures.wait(pending)
                for fut in done:
                    s_idx, _ = pending.pop(fut)
                    self._free_slots.put(s_idx)
        if done_ev is not None:
            done_ev.synchronize()
        if dtype_map:
            ctx = torch.cuda.device(self.device) if self.is_cuda else _NullCtx()
            with ctx:
                for _off, _nbytes, name, src_dt, _shape, dst_dt in entries:
                    if dst_dt != src_dt and name in out:
                        out[name] = out[name].to(dst_dt)
        return out, meta


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class _CudaStreamCtx:
    """Enter both `torch.cuda.device(dev)` and `torch.cuda.stream(stream)` safely on worker threads."""

    def __init__(self, device: torch.device, stream: torch.cuda.Stream) -> None:
        self._dev_ctx = torch.cuda.device(device)
        self._stream_ctx = torch.cuda.stream(stream)

    def __enter__(self):
        self._dev_ctx.__enter__()
        self._stream_ctx.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            return self._stream_ctx.__exit__(exc_type, exc_val, exc_tb)
        finally:
            self._dev_ctx.__exit__(exc_type, exc_val, exc_tb)


# ---------------------------------------------------------------------------
# Pre-Fused Layer Parameter Containers
# ---------------------------------------------------------------------------


@dataclass
class BackboneLayerWeights:
    layer_type: str  # "linear_attention" | "full_attention"
    attn_layer_idx: int  # index in full-attention KV pool (or linear-attention state pool)
    input_norm: torch.Tensor
    post_attn_norm: torch.Tensor
    # Linear attention (`GatedDeltaNet`):
    in_proj_all: torch.Tensor | None = None  # [conv_dim + val_dim + 2*HV, hidden]
    conv_weight: torch.Tensor | None = None  # [conv_dim, 4]
    g_decay: torch.Tensor | None = None  # [HV] float32 = -exp(A_log)
    dt_bias: torch.Tensor | None = None  # [HV] float32
    gdn_norm: torch.Tensor | None = None  # [D_v]
    out_proj: torch.Tensor | None = None  # [hidden, val_dim]
    # Full attention (`GatedAttention`):
    qkv_proj: torch.Tensor | None = None  # [2*HQ*D + 2*HKV*D, hidden]
    q_norm: torch.Tensor | None = None
    k_norm: torch.Tensor | None = None
    o_proj: torch.Tensor | None = None
    # SparseMoE:
    router_and_shared_up: torch.Tensor | None = None  # [E + 1 + 2*shared_inter, hidden]
    shared_down_proj: torch.Tensor | None = None  # [hidden, shared_inter]
    # Routed experts (NVFP4 | FP8 | BF16):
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
    wqkv: torch.Tensor  # [2*HQ*D + 2*HKV*D, dim] ([Q | gate | K | V])
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    wo: torch.Tensor
    ffn_norm: torch.Tensor
    w13: torch.Tensor  # [2*inter, dim] ([w1; w3])
    w2: torch.Tensor  # [dim, inter]
    final_norm: torch.Tensor


# ---------------------------------------------------------------------------
# Voice Prefix State Cache & Slot State Pool
# ---------------------------------------------------------------------------


@dataclass
class CachedPrefixState:
    prefix_len: int
    gdn_conv: torch.Tensor  # [num_gdn, conv_dim, 3]
    gdn_recurrent: torch.Tensor  # [num_gdn, HV, D_v, D_k]
    bb_k: torch.Tensor  # [num_full, HKV, P, D]
    bb_v: torch.Tensor  # [num_full, HKV, P, D]
    tw_k: torch.Tensor  # [num_tower, HKV, P - 1, D]
    tw_v: torch.Tensor  # [num_tower, HKV, P - 1, D]
    last_hidden: torch.Tensor  # [1, hidden]
    last_frame: torch.Tensor  # [1, 1 + N]
    ras_tail: torch.Tensor  # [RAS_WINDOW]


class SlotStatePool:
    """Fixed-address GPU state pool across `max_slots` (+ 1 scratch slot for padded graph rows)."""

    def __init__(
        self,
        cfg: Drama3EngineConfig,
        *,
        max_slots: int,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.cfg = cfg
        self.max_slots = max_slots
        self.scratch_slot = max_slots
        total_slots = max_slots + 1
        self.max_seq_len = max_seq_len
        self.device = device
        self.dtype = dtype

        num_gdn = sum(1 for t in cfg.layer_types if t == "linear_attention")
        num_full = sum(1 for t in cfg.layer_types if t == "full_attention")
        num_tower = cfg.tower_shared_layers + cfg.num_codebooks - 1
        conv_dim = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim

        self.gdn_conv = torch.zeros(
            (num_gdn, total_slots, conv_dim, cfg.linear_conv_kernel - 1), dtype=dtype, device=device
        )
        self.gdn_recurrent = torch.zeros(
            (num_gdn, total_slots, cfg.linear_num_value_heads, cfg.linear_value_head_dim, cfg.linear_key_head_dim),
            dtype=torch.float32,
            device=device,
        )
        self.bb_k = torch.zeros(
            (num_full, total_slots, cfg.num_kv_heads, max_seq_len, cfg.head_dim), dtype=dtype, device=device
        )
        self.bb_v = torch.zeros(
            (num_full, total_slots, cfg.num_kv_heads, max_seq_len, cfg.head_dim), dtype=dtype, device=device
        )
        self.tw_k = torch.zeros(
            (num_tower, total_slots, cfg.tower_kv_heads, max_seq_len, cfg.tower_head_dim), dtype=dtype, device=device
        )
        self.tw_v = torch.zeros(
            (num_tower, total_slots, cfg.tower_kv_heads, max_seq_len, cfg.tower_head_dim), dtype=dtype, device=device
        )

    def reset_slot(self, slot: int) -> None:
        self.gdn_conv[:, slot].zero_()
        self.gdn_recurrent[:, slot].zero_()

    def capture_prefix(
        self,
        slot: int,
        prefix_len: int,
        last_hidden: torch.Tensor,
        last_frame: torch.Tensor,
        ras_tail: torch.Tensor,
    ) -> CachedPrefixState:
        tw_len = max(0, prefix_len - 1)
        return CachedPrefixState(
            prefix_len=prefix_len,
            gdn_conv=self.gdn_conv[:, slot].clone(),
            gdn_recurrent=self.gdn_recurrent[:, slot].clone(),
            bb_k=self.bb_k[:, slot, :, :prefix_len, :].clone(),
            bb_v=self.bb_v[:, slot, :, :prefix_len, :].clone(),
            tw_k=self.tw_k[:, slot, :, :tw_len, :].clone(),
            tw_v=self.tw_v[:, slot, :, :tw_len, :].clone(),
            last_hidden=last_hidden.clone(),
            last_frame=last_frame.clone(),
            ras_tail=ras_tail.clone(),
        )

    def restore_prefix(self, slot: int, snap: CachedPrefixState) -> None:
        p = snap.prefix_len
        self.gdn_conv[:, slot].copy_(snap.gdn_conv)
        self.gdn_recurrent[:, slot].copy_(snap.gdn_recurrent)
        self.bb_k[:, slot, :, :p, :].copy_(snap.bb_k)
        self.bb_v[:, slot, :, :p, :].copy_(snap.bb_v)
        if p > 1:
            self.tw_k[:, slot, :, : p - 1, :].copy_(snap.tw_k)
            self.tw_v[:, slot, :, : p - 1, :].copy_(snap.tw_v)


class DecodeWorkspace:
    """Fixed-address tensors shared across bucketed `(Graph A: Tower)` and `(Graph B: Backbone)` CUDA graphs."""

    def __init__(self, cfg: Drama3EngineConfig, max_batch: int, scratch_slot: int, device: torch.device, dtype: torch.dtype):
        self.max_batch = max_batch
        self.scratch_slot = scratch_slot
        self.slot_ids = torch.full((max_batch,), scratch_slot, dtype=torch.int32, device=device)
        self.positions = torch.full((max_batch,), -1, dtype=torch.int32, device=device)
        self.hidden = torch.zeros((max_batch, cfg.hidden_size), dtype=dtype, device=device)
        self.in_frames = torch.zeros((max_batch, 1 + cfg.num_codebooks), dtype=torch.int64, device=device)
        self.out_frames = torch.zeros((max_batch, 1 + cfg.num_codebooks), dtype=torch.int64, device=device)
        self.ras_window = torch.full((max_batch, RAS_WINDOW), -1, dtype=torch.int64, device=device)
        self.temperature = torch.ones((max_batch,), dtype=torch.float32, device=device)
        self.top_k = torch.zeros((max_batch,), dtype=torch.int64, device=device)
        self.top_p = torch.full((max_batch,), 0.9, dtype=torch.float32, device=device)

        conv_dim = 2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim
        self.gdn_mixed = torch.empty((max_batch, conv_dim), dtype=dtype, device=device)
        self.gdn_raw_out = torch.empty(
            (max_batch, cfg.linear_num_value_heads, cfg.linear_value_head_dim), dtype=torch.float32, device=device
        )
        max_pairs = max_batch * cfg.num_experts_per_tok
        self.moe_act = torch.empty((max_pairs, cfg.moe_intermediate_size), dtype=torch.float32, device=device)
        self.moe_yr = torch.empty((max_pairs, cfg.hidden_size), dtype=torch.float32, device=device)
        self.attn_out = torch.empty((max_batch, cfg.num_attention_heads, cfg.head_dim), dtype=dtype, device=device)
        self.tower_attn_out = torch.empty((max_batch, cfg.tower_heads, cfg.tower_head_dim), dtype=dtype, device=device)
        self.sem_noise = torch.ones((max_batch, 2, 1 + cfg.codebook_size), dtype=torch.float32, device=device)
        self.cb_noise = torch.ones(
            (max_batch, max(0, cfg.num_codebooks - 1), cfg.codebook_size),
            dtype=torch.float32,
            device=device,
        )
        pin = device.type == "cuda"
        self.host_slot_ids = torch.full((max_batch,), scratch_slot, dtype=torch.int32, pin_memory=pin)
        self.host_positions = torch.full((max_batch,), -1, dtype=torch.int32, pin_memory=pin)
        self.host_temperature = torch.ones((max_batch,), dtype=torch.float32, pin_memory=pin)
        self.host_top_k = torch.zeros((max_batch,), dtype=torch.int64, pin_memory=pin)
        self.host_top_p = torch.full((max_batch,), 0.9, dtype=torch.float32, pin_memory=pin)
        self.host_out_frames = torch.zeros((max_batch, 1 + cfg.num_codebooks), dtype=torch.int64, pin_memory=pin)


# ---------------------------------------------------------------------------
# Main Continuous-Batched Drama3NativeEngine
# ---------------------------------------------------------------------------


@dataclass
class _SpeechJob:
    text: str
    references: list[tuple[str, torch.Tensor]]  # (transcript, codes [10, frames])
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
    pos: int  # current tower position (`prompt_len - 1 + generated_count`)
    hidden: torch.Tensor  # [hidden_size]
    last_frame: torch.Tensor  # [1 + N]
    ras_window: torch.Tensor  # [RAS_WINDOW]
    generator: torch.Generator | None = None
    frames: list[torch.Tensor] = field(default_factory=list)
    code0_history: list[int] = field(default_factory=list)


class Drama3NativeEngine:
    """Single-process GPU inference engine for Fish Audio Drama 3 (`dangvansam/drama-3-nvfp4` & `fishaudio/drama-3`)."""

    def __init__(
        self,
        cfg: Drama3EngineConfig,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        max_streams: int = 16,
        max_seq_len: int = 4096,
        prefix_cache_entries: int = 8,
        max_pending_requests: int = 128,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_streams = max(1, int(max_streams))
        self.max_seq_len = max(512, int(max_seq_len))
        self.prefix_cache_entries = max(0, int(prefix_cache_entries))
        self.max_pending_requests = max(self.max_streams, int(max_pending_requests))

        self.embed_tokens: torch.Tensor | None = None
        self.final_norm: torch.Tensor | None = None
        self.audio_head: torch.Tensor | None = None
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
        self.backbone_layers: list[BackboneLayerWeights] = []
        self.codebook_embeddings: torch.Tensor | None = None
        self.tower_shared_layers: list[TowerLayerWeights] = []
        self.tower_residual_layers: list[TowerLayerWeights] = []
        self.codebook_heads: list[torch.Tensor] = []

        self.bb_rope_cos, self.bb_rope_sin = build_rope_cache(
            self.max_seq_len, cfg.rotary_dim, cfg.rope_theta, self.device
        )
        self.tw_rope_cos, self.tw_rope_sin = build_rope_cache(
            self.max_seq_len, cfg.tower_rotary_dim, cfg.tower_rope_base, self.device
        )

        self.state_pool = SlotStatePool(
            cfg,
            max_slots=self.max_streams,
            max_seq_len=self.max_seq_len,
            device=self.device,
            dtype=dtype,
        )
        self.ws = DecodeWorkspace(cfg, self.max_streams, self.state_pool.scratch_slot, self.device, dtype)
        self.codec: Drama3NativeCodec | None = None
        self.tokenizer: Any = None
        self.ref_cache: ReferenceCodesCache | None = None

        self._prefix_cache: collections.OrderedDict[str, CachedPrefixState] = collections.OrderedDict()
        self._tower_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._backbone_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._graph_buckets: tuple[int, ...] = ()
        self._cohort_tokens: tuple[int, ...] = ()
        self._active_count = 0

        self._sched_stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
        self._codec_stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None

        self._job_queue: queue.Queue[_SpeechJob | None] = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._codec_lock = threading.Lock()
        self._stop_event = threading.Event()

    # ------------------------------------------------------------------
    # Weight Loading (Contiguous Expert Slab + Pre-Fused Dense Linears)
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        device: str | torch.device = "cuda:0",
        max_streams: int = 16,
        max_seq_len: int = 4096,
        cache_dir: Path | None = None,
        load_codec: bool = True,
        capture_graphs: bool = True,
        start_worker: bool = True,
        stamp=lambda _msg: None,
    ) -> "Drama3NativeEngine":
        from tokenizers import Tokenizer

        mpath = Path(model_dir).resolve()
        cpath = Path(cache_dir).resolve() if cache_dir is not None else None
        raw_cfg = json.loads((mpath / "config.json").read_text(encoding="utf-8"))
        cfg = Drama3EngineConfig.from_dict(raw_cfg)
        dev = torch.device(device)
        eng = cls(cfg, device=dev, dtype=torch.bfloat16, max_streams=max_streams, max_seq_len=max_seq_len)
        eng.ref_cache = ReferenceCodesCache((cpath / "ref_codes") if cpath is not None else None)

        def _load_tok(path_str: str):
            tok = Tokenizer.from_file(path_str)
            if not hasattr(tok, "encode") and hasattr(tok, "compile"):
                tok = tok.compile()
            return tok

        def _prep_codec(pth: Path, cdir: Path | None) -> tuple[Path, Drama3NativeCodec]:
            folded_path = ensure_folded_codec_safetensors(pth, cdir)
            with torch.device("meta"):
                meta_codec = Drama3NativeCodec(dtype=torch.float32)
            return folded_path, meta_codec

        cpu_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="drama3-init")
        tok_fut = cpu_pool.submit(_load_tok, str(mpath / "tokenizer.json"))
        codec_pth = mpath / "codec.pth"
        codec_fut = (
            cpu_pool.submit(_prep_codec, codec_pth, cpath)
            if (load_codec and codec_pth.is_file())
            else None
        )

        # Use 24 parallel FUSE/disk readers + 24 pinned 16 MiB DMA slots (384 MiB) across all shards
        is_modal = bool(os.environ.get("H3_MODAL_COMMIT_VOLUME", "").strip())
        bulk_readers = 24 if is_modal else min(24, max(8, (os.cpu_count() or 8) * 2))
        bulk = Drama3BulkLoader(dev, chunk_bytes=16 << 20, readers=bulk_readers, slots=24)
        try:
            t_w0 = time.monotonic()
            eng._load_checkpoint_weights(mpath, bulk, stamp=stamp)
            stamp(f"backbone_and_tower_weights_ready ({time.monotonic() - t_w0:.2f}s)")

            if codec_fut is not None:
                t_c0 = time.monotonic()
                folded_st, codec = codec_fut.result()
                c_tensors, _ = bulk.load_tensors_to_device(folded_st)
                codec.load_state_dict(c_tensors, strict=True, assign=True)
                codec.eval()
                eng.codec = codec
                stamp(f"codec_weights_ready ({time.monotonic() - t_c0:.2f}s)")

            eng.tokenizer = tok_fut.result()
        finally:
            cpu_pool.shutdown(wait=False)
            bulk.close()

        if capture_graphs and dev.type == "cuda":
            t_g0 = time.monotonic()
            eng.warmup_and_capture()
            stamp(f"cuda_graphs_captured ({time.monotonic() - t_g0:.2f}s)")

        if start_worker:
            eng.start()
        return eng

    def _load_checkpoint_weights(self, mpath: Path, bulk: Drama3BulkLoader, *, stamp=lambda _m: None) -> None:
        index_file = mpath / "model.safetensors.index.json"
        if index_file.is_file():
            weight_map: dict[str, str] = json.loads(index_file.read_text(encoding="utf-8"))["weight_map"]
        else:
            single = mpath / "model.safetensors"
            _, hdr, _ = bulk.read_header(single)
            weight_map = {k: "model.safetensors" for k in hdr}

        all_shards = sorted({mpath / s for s in weight_map.values()})
        bulk.preload_headers(all_shards)

        # 1. Group non-expert keys and 4-byte NVFP4 `weight_scale_2` scalar keys separately by shard.
        #    - Reading `weight_scale_2` directly into a CPU float dict eliminates 30,720 CUDA allocations!
        #    - Slicing `lm_head.weight` directly on disk to `(eos_token_id, semantic_start..end)` skips
        #      reading 1.016 GiB (98.4%) of unused text vocabulary rows over Modal FUSE!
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

        def _load_non_expert_shard(shard: str) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
            loc_g2 = bulk.load_f32_scalars_cpu(mpath / shard, g2_by_shard[shard]) if shard in g2_by_shard else {}
            loc_dense, _ = bulk.load_tensors_to_device(mpath / shard, non_expert_by_shard[shard]) if shard in non_expert_by_shard else ({}, {})
            return loc_g2, loc_dense

        g2_scalars: dict[str, float] = {}
        dense: dict[str, torch.Tensor] = {}
        init_shards = sorted(set(non_expert_by_shard) | set(g2_by_shard))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(init_shards) + 1), thread_name_prefix="drama3-dense") as dpool:
            lm_fut = (
                dpool.submit(
                    bulk.load_row_slices_2d,
                    mpath / lm_head_shard,
                    "lm_head.weight",
                    [(cfg.eos_token_id, cfg.eos_token_id + 1), (cfg.semantic_start_id, cfg.semantic_start_id + cfg.codebook_size)],
                    out_dtype=self.dtype,
                )
                if lm_head_shard is not None
                else None
            )
            shard_futs = [dpool.submit(_load_non_expert_shard, s) for s in init_shards]
            for sf in shard_futs:
                sg2, sdense = sf.result()
                g2_scalars.update(sg2)
                dense.update(sdense)
            if lm_fut is not None:
                self.audio_head = lm_fut.result()
        self.embed_tokens = dense.pop("model.language_model.embed_tokens.weight").to(self.dtype).contiguous()
        self.final_norm = dense.pop("model.language_model.norm.weight").to(self.dtype).contiguous()
        if self.audio_head is None:
            raise ValueError("Missing lm_head.weight in Drama 3 checkpoint")

        # 2. Bind Audio Decoder Codebook Tower weights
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

        # 3. Bind 40 Backbone layers (pre-fusing dense projections + bulk-slab loading 256 experts)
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
                a_log = dense.pop(f"{pfx}.linear_attn.A_log").float()
                g_decay = (-a_log.exp()).contiguous()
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

        # 4. Stream MoE expert weights in strictly monotonic `(shard, file_offset)` order:
        #    In safetensors shards, all layers' `weight_scale` blocks sit before all layers' `weight`
        #    blocks (`[2.89..3.09 GB]` then `[3.09..4.70 GB]`). Loading all `weight_scale` slabs per shard
        #    first and all `weight` slabs per shard second reads every 4.5 GB shard strictly forward
        #    (`0 -> EOF`) with ZERO backward FUSE seeks and single-copy fused `[gate, up]` interleaving!
        self._load_all_layers_experts_monotonic(mpath, bulk, weight_map, g2_scalars)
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

    def _probe_contiguous_expert_slab(
        self,
        mpath: Path,
        bulk: Drama3BulkLoader,
        weight_map: dict[str, str],
        keys_by_proj: dict[str, list[str]],
        expected_dtype: torch.dtype,
    ) -> tuple[Path, int, int, int, dict[str, list[int]], dict[str, tuple[int, ...]]] | None:
        """Check whether `3 * E` expert tensors form one contiguous fixed-grid slab; return metadata without I/O."""
        all_keys = [k for klist in keys_by_proj.values() for k in klist]
        shards = {weight_map[k] for k in all_keys}
        if len(shards) != 1:
            return None
        shard_path = mpath / next(iter(shards))
        base, hdr, _ = bulk.read_header(shard_path)
        spans = [hdr[k]["data_offsets"] for k in all_keys]
        sizes = {s1 - s0 for s0, s1 in spans}
        if len(sizes) != 1:
            return None
        item_bytes = next(iter(sizes))
        elem_size = torch.empty((), dtype=expected_dtype).element_size()
        if item_bytes <= 0 or item_bytes % elem_size != 0:
            return None
        lo = min(s0 for s0, _ in spans)
        hi = max(s1 for _, s1 in spans)
        total_bytes = len(all_keys) * item_bytes
        if hi - lo != total_bytes:
            return None
        if any((hdr[k]["data_offsets"][0] - lo) % item_bytes != 0 for k in all_keys):
            return None
        slots_by_proj = {
            proj: [(hdr[k]["data_offsets"][0] - lo) // item_bytes for k in klist]
            for proj, klist in keys_by_proj.items()
        }
        shapes_by_proj = {proj: tuple(hdr[klist[0]]["shape"]) for proj, klist in keys_by_proj.items()}
        return (shard_path, base + lo, total_bytes, item_bytes // elem_size, slots_by_proj, shapes_by_proj)

    def _materialize_interleaved_slab(
        self,
        info: tuple[Path, int, int, int, dict[str, list[int]], dict[str, tuple[int, ...]]],
        bulk: Drama3BulkLoader,
        expected_dtype: torch.dtype,
        work_stream: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """DMA one contiguous `3 * E` slab to GPU and produce `(w13_interleaved, w2)` in ONE `index_select` each.

        Avoids the previous double-copy (`slab -> ordered` + `torch.stack((gate, up), dim=2).contiguous()`),
        saving ~670 MiB of VRAM copy traffic per layer (~26.8 GiB across 40 layers)!
        """
        shard_path, abs_off, total_bytes, elems_per_item, slots_by_proj, shapes_by_proj = info
        n_exp = len(slots_by_proj["gate_proj"])
        inter, cols_13 = shapes_by_proj["gate_proj"]
        d_rows, cols_2 = shapes_by_proj["down_proj"]

        slab = bulk.load_raw_span(
            shard_path,
            abs_off,
            total_bytes,
            (3 * n_exp, elems_per_item),
            expected_dtype,
        )
        ctx = _CudaStreamCtx(self.device, work_stream) if (self.device.type == "cuda" and work_stream is not None) else _NullCtx()
        with ctx:
            row_arange = torch.arange(inter, dtype=torch.int64, device=self.device)
            g_slots = torch.tensor(slots_by_proj["gate_proj"], dtype=torch.int64, device=self.device)[:, None] * inter + row_arange[None, :]
            u_slots = torch.tensor(slots_by_proj["up_proj"], dtype=torch.int64, device=self.device)[:, None] * inter + row_arange[None, :]
            w13_row_idx = torch.stack((g_slots, u_slots), dim=2).reshape(-1)
            w13 = slab.view(3 * n_exp * inter, cols_13).index_select(0, w13_row_idx).view(n_exp, 2 * inter, cols_13)

            d_slots = torch.tensor(slots_by_proj["down_proj"], dtype=torch.int64, device=self.device)
            w2 = slab.index_select(0, d_slots).view(n_exp, d_rows, cols_2)
        if work_stream is not None:
            work_stream.synchronize()
        del slab
        return w13, w2

    def _load_all_layers_experts_monotonic(
        self,
        mpath: Path,
        bulk: Drama3BulkLoader,
        weight_map: dict[str, str],
        g2_scalars: dict[str, float],
    ) -> None:
        cfg = self.cfg
        n_exp = cfg.num_experts
        if cfg.quant_kind == "nvfp4":
            # Probe all 40 layers' contiguous `weight_scale` and `weight` slabs upfront (pure cached JSON header lookup)
            tasks_by_shard: dict[str, list[tuple[int, str, Any, torch.dtype]]] = collections.defaultdict(list)
            fallback_layers: list[int] = []
            for l_idx, lw in enumerate(self.backbone_layers):
                epfx = f"model.language_model.layers.{l_idx}.mlp.experts"
                w_keys = {
                    proj: [f"{epfx}.{e}.{proj}.weight" for e in range(n_exp)]
                    for proj in ("gate_proj", "up_proj", "down_proj")
                }
                s_keys = {
                    proj: [f"{epfx}.{e}.{proj}.weight_scale" for e in range(n_exp)]
                    for proj in ("gate_proj", "up_proj", "down_proj")
                }
                w_info = self._probe_contiguous_expert_slab(mpath, bulk, weight_map, w_keys, torch.uint8)
                s_info = self._probe_contiguous_expert_slab(mpath, bulk, weight_map, s_keys, torch.float8_e4m3fn)
                if w_info is None or s_info is None:
                    fallback_layers.append(l_idx)
                    continue
                tasks_by_shard[str(s_info[0])].append((s_info[1], "scale", (l_idx, s_info), torch.float8_e4m3fn))
                tasks_by_shard[str(w_info[0])].append((w_info[1], "weight", (l_idx, w_info), torch.uint8))

                # Bind `w13_global` `[E, 2]` and `w2_global` `[E]` directly from pre-unpacked CPU floats
                g2_keys = [
                    f"{epfx}.{e}.{proj}.weight_scale_2"
                    for e in range(n_exp)
                    for proj in ("gate_proj", "up_proj", "down_proj")
                ]
                if not all(k in g2_scalars for k in g2_keys):
                    g2_scalars.update(self._load_f32_scalars_across_shards(mpath, bulk, weight_map, g2_keys))
                w13_g = [[g2_scalars[f"{epfx}.{e}.gate_proj.weight_scale_2"], g2_scalars[f"{epfx}.{e}.up_proj.weight_scale_2"]] for e in range(n_exp)]
                w2_g = [g2_scalars[f"{epfx}.{e}.down_proj.weight_scale_2"] for e in range(n_exp)]
                lw.w13_global = torch.tensor(w13_g, dtype=torch.float32, device=self.device)
                lw.w2_global = torch.tensor(w2_g, dtype=torch.float32, device=self.device)

            # Stream up to 5 shards concurrently (each shard reads strictly forward `0 -> EOF`!)
            # so Modal Volume FUSE pipelines across all backing shard objects simultaneously!
            def _run_shard_tasks(shard_tasks: list[tuple[int, str, Any, torch.dtype]]) -> None:
                shard_tasks.sort(key=lambda item: item[0])
                w_stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None
                for _off, kind, (l_idx, info), dt in shard_tasks:
                    w13_t, w2_t = self._materialize_interleaved_slab(info, bulk, dt, work_stream=w_stream)
                    lw = self.backbone_layers[l_idx]
                    if kind == "scale":
                        lw.w13_scale = w13_t
                        lw.w2_scale = w2_t
                    else:
                        lw.w13_packed = w13_t
                        lw.w2_packed = w2_t

            if len(tasks_by_shard) > 1:
                max_par = min(5, len(tasks_by_shard))
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_par, thread_name_prefix="drama3-shard") as spool:
                    sfuts = [spool.submit(_run_shard_tasks, stasks) for _s, stasks in sorted(tasks_by_shard.items())]
                    for sf in sfuts:
                        sf.result()
            else:
                for stasks in tasks_by_shard.values():
                    _run_shard_tasks(stasks)

            for l_idx in fallback_layers:
                self._load_layer_experts_fallback(mpath, bulk, weight_map, l_idx, self.backbone_layers[l_idx], g2_scalars)
            return

        for l_idx, lw in enumerate(self.backbone_layers):
            self._load_layer_experts_fallback(mpath, bulk, weight_map, l_idx, lw, g2_scalars)

    @staticmethod
    def _load_f32_scalars_across_shards(
        mpath: Path,
        bulk: Drama3BulkLoader,
        weight_map: dict[str, str],
        keys: list[str],
    ) -> dict[str, float]:
        by_shard: dict[str, list[str]] = collections.defaultdict(list)
        for k in keys:
            by_shard[weight_map[k]].append(k)
        out: dict[str, float] = {}
        for shard, skeys in by_shard.items():
            out.update(bulk.load_f32_scalars_cpu(mpath / shard, skeys))
        return out

    def _load_layer_experts_fallback(
        self,
        mpath: Path,
        bulk: Drama3BulkLoader,
        weight_map: dict[str, str],
        layer_idx: int,
        lw: BackboneLayerWeights,
        g2_scalars: dict[str, float] | None = None,
    ) -> None:
        cfg = self.cfg
        n_exp = cfg.num_experts
        inter = cfg.moe_intermediate_size
        hidden = cfg.hidden_size
        epfx = f"model.language_model.layers.{layer_idx}.mlp.experts"

        if cfg.quant_kind == "nvfp4":
            w_keys = {
                proj: [f"{epfx}.{e}.{proj}.weight" for e in range(n_exp)]
                for proj in ("gate_proj", "up_proj", "down_proj")
            }
            s_keys = {
                proj: [f"{epfx}.{e}.{proj}.weight_scale" for e in range(n_exp)]
                for proj in ("gate_proj", "up_proj", "down_proj")
            }
            g2_keys = [
                f"{epfx}.{e}.{proj}.weight_scale_2"
                for e in range(n_exp)
                for proj in ("gate_proj", "up_proj", "down_proj")
            ]
            fallback = self._load_keys_across_shards(
                mpath,
                bulk,
                weight_map,
                [*(k for kl in w_keys.values() for k in kl), *(k for kl in s_keys.values() for k in kl)],
            )
            w_slabs = {
                proj: torch.stack([fallback.pop(k) for k in w_keys[proj]], dim=0)
                for proj in ("gate_proj", "up_proj", "down_proj")
            }
            s_slabs = {
                proj: torch.stack([fallback.pop(k) for k in s_keys[proj]], dim=0)
                for proj in ("gate_proj", "up_proj", "down_proj")
            }
            scalars = g2_scalars if (g2_scalars is not None and all(k in g2_scalars for k in g2_keys)) else self._load_f32_scalars_across_shards(mpath, bulk, weight_map, g2_keys)
            w13_g = [[scalars[f"{epfx}.{e}.gate_proj.weight_scale_2"], scalars[f"{epfx}.{e}.up_proj.weight_scale_2"]] for e in range(n_exp)]
            w2_g = [scalars[f"{epfx}.{e}.down_proj.weight_scale_2"] for e in range(n_exp)]
            lw.w13_packed = (
                torch.stack((w_slabs["gate_proj"], w_slabs["up_proj"]), dim=2)
                .reshape(n_exp, 2 * inter, hidden // 2)
                .contiguous()
            )
            lw.w13_scale = (
                torch.stack((s_slabs["gate_proj"], s_slabs["up_proj"]), dim=2)
                .reshape(n_exp, 2 * inter, hidden // 16)
                .contiguous()
            )
            lw.w13_global = torch.tensor(w13_g, dtype=torch.float32, device=self.device)
            lw.w2_packed = w_slabs["down_proj"].contiguous()
            lw.w2_scale = s_slabs["down_proj"].contiguous()
            lw.w2_global = torch.tensor(w2_g, dtype=torch.float32, device=self.device)
            return

        if cfg.quant_kind == "fp8":
            w_keys = {
                proj: [f"{epfx}.{e}.{proj}.weight" for e in range(n_exp)]
                for proj in ("gate_proj", "up_proj", "down_proj")
            }
            s_keys = [
                f"{epfx}.{e}.{proj}.weight_scale_inv"
                for e in range(n_exp)
                for proj in ("gate_proj", "up_proj", "down_proj")
            ]
            w_info = self._probe_contiguous_expert_slab(mpath, bulk, weight_map, w_keys, torch.float8_e4m3fn)
            if w_info is not None:
                lw.w13_packed, lw.w2_packed = self._materialize_interleaved_slab(w_info, bulk, torch.float8_e4m3fn)
            else:
                fallback = self._load_keys_across_shards(
                    mpath, bulk, weight_map, [k for kl in w_keys.values() for k in kl]
                )
                w_slabs = {
                    proj: torch.stack([fallback.pop(k) for k in w_keys[proj]], dim=0)
                    for proj in ("gate_proj", "up_proj", "down_proj")
                }
                lw.w13_packed = (
                    torch.stack((w_slabs["gate_proj"], w_slabs["up_proj"]), dim=2)
                    .reshape(n_exp, 2 * inter, hidden)
                    .contiguous()
                )
                lw.w2_packed = w_slabs["down_proj"].contiguous()
            s_map = self._load_keys_across_shards(mpath, bulk, weight_map, s_keys)
            lw.w13_scale = torch.stack(
                [
                    torch.cat(
                        (
                            s_map[f"{epfx}.{e}.gate_proj.weight_scale_inv"].float(),
                            s_map[f"{epfx}.{e}.up_proj.weight_scale_inv"].float(),
                        ),
                        dim=0,
                    )
                    for e in range(n_exp)
                ],
                dim=0,
            ).contiguous()
            lw.w2_scale = torch.stack(
                [s_map[f"{epfx}.{e}.down_proj.weight_scale_inv"].float() for e in range(n_exp)],
                dim=0,
            ).contiguous()
            s_map.clear()
            return

        # Unquantized BF16 expert fallback (synthetic unit tests / BF16 checkpoints)
        bf16_keys = [
            f"{epfx}.{e}.{proj}.weight"
            for e in range(n_exp)
            for proj in ("gate_proj", "up_proj", "down_proj")
        ]
        bmap = self._load_keys_across_shards(mpath, bulk, weight_map, bf16_keys)
        lw.w13_packed = torch.stack(
            [
                torch.stack(
                    (bmap[f"{epfx}.{e}.gate_proj.weight"].to(self.dtype), bmap[f"{epfx}.{e}.up_proj.weight"].to(self.dtype)),
                    dim=1,
                ).reshape(2 * inter, hidden)
                for e in range(n_exp)
            ],
            dim=0,
        ).contiguous()
        lw.w2_packed = torch.stack(
            [bmap[f"{epfx}.{e}.down_proj.weight"].to(self.dtype) for e in range(n_exp)],
            dim=0,
        ).contiguous()
        bmap.clear()

    @staticmethod
    def _load_keys_across_shards(
        mpath: Path,
        bulk: Drama3BulkLoader,
        weight_map: dict[str, str],
        keys: list[str],
    ) -> dict[str, torch.Tensor]:
        by_shard: dict[str, list[str]] = collections.defaultdict(list)
        for k in keys:
            by_shard[weight_map[k]].append(k)
        out: dict[str, torch.Tensor] = {}
        for shard, skeys in by_shard.items():
            part, _ = bulk.load_tensors_to_device(mpath / shard, skeys)
            out.update(part)
        return out

    # ------------------------------------------------------------------
    # Backbone & Tower Forward Primitives (Prefill + CUDA-Graphed Decode)
    # ------------------------------------------------------------------

    def embed_backbone_rows(self, frames: torch.Tensor) -> torch.Tensor:
        assert self.embed_tokens is not None and self.codebook_embeddings is not None
        cfg = self.cfg
        text_emb = F.embedding(frames[:, 0], self.embed_tokens)
        count = cfg.backbone_codebooks
        cb_ids = frames[:, 2 : 2 + count].clamp(0, cfg.codebook_size - 1) + self._bb_cb_offsets
        extra = F.embedding(cb_ids, self.codebook_embeddings).sum(dim=1)
        mixed = (text_emb + extra) * (1.0 / math.sqrt(1.0 + count))
        is_sem = (frames[:, 0] >= cfg.semantic_start_id) & (frames[:, 0] <= cfg.semantic_end_id)
        return torch.where(is_sem.unsqueeze(-1), mixed, text_emb)

    def tower_shared_input(self, frames: torch.Tensor) -> torch.Tensor:
        assert self.codebook_embeddings is not None
        cfg = self.cfg
        first = 1 + cfg.backbone_codebooks
        end = cfg.num_codebooks
        if first >= end:
            return torch.zeros((frames.shape[0], cfg.tower_dim), dtype=self.dtype, device=frames.device)
        cb_ids = frames[:, 1 + first : 1 + end].clamp(0, cfg.codebook_size - 1) + self._tw_cb_offsets
        extra = F.embedding(cb_ids, self.codebook_embeddings).sum(dim=1)
        is_sem = (frames[:, 0] >= cfg.semantic_start_id) & (frames[:, 0] <= cfg.semantic_end_id)
        return torch.where(is_sem.unsqueeze(-1), extra, torch.zeros_like(extra))

    def _moe_layer_forward(self, normed: torch.Tensor, lw: BackboneLayerWeights, *, use_ws: bool) -> torch.Tensor:
        cfg = self.cfg
        assert lw.router_and_shared_up is not None and lw.shared_down_proj is not None
        sh_inter = cfg.shared_expert_intermediate_size
        rs = F.linear(normed, lw.router_and_shared_up)
        router_logits, sh_gate_logit, sh_g, sh_u = rs.split((cfg.num_experts, 1, sh_inter, sh_inter), dim=-1)
        topk_ids, topk_weights = route_topk_renorm(router_logits, cfg.num_experts_per_tok)

        if cfg.quant_kind == "nvfp4":
            assert lw.w13_packed is not None and lw.w13_scale is not None and lw.w13_global is not None
            assert lw.w2_packed is not None and lw.w2_scale is not None and lw.w2_global is not None
            routed = nvfp4_moe_forward(
                normed,
                topk_ids,
                topk_weights,
                lw.w13_packed,
                lw.w13_scale,
                lw.w13_global,
                lw.w2_packed,
                lw.w2_scale,
                lw.w2_global,
                act_buf=self.ws.moe_act if use_ws else None,
                yr_buf=self.ws.moe_yr if use_ws else None,
            )
        elif cfg.quant_kind == "fp8":
            assert lw.w13_packed is not None and lw.w13_scale is not None
            assert lw.w2_packed is not None and lw.w2_scale is not None
            routed = fp8_moe_forward(
                normed,
                topk_ids,
                topk_weights,
                lw.w13_packed,
                lw.w13_scale,
                lw.w2_packed,
                lw.w2_scale,
                act_buf=self.ws.moe_act if use_ws else None,
                yr_buf=self.ws.moe_yr if use_ws else None,
            )
        else:
            # BF16 fallback
            assert lw.w13_packed is not None and lw.w2_packed is not None
            rows, hidden = normed.shape
            routed_f = torch.zeros((rows, hidden), dtype=torch.float32, device=normed.device)
            for b in range(rows):
                for k in range(cfg.num_experts_per_tok):
                    e = int(topk_ids[b, k].item())
                    proj = F.linear(normed[b : b + 1].float(), lw.w13_packed[e].float())
                    act = F.silu(proj[:, 0::2]) * proj[:, 1::2]
                    y = F.linear(act, lw.w2_packed[e].float())
                    routed_f[b : b + 1] += y * topk_weights[b, k].float()
            routed = routed_f.to(normed.dtype)

        shared = torch.sigmoid(sh_gate_logit) * F.linear(F.silu(sh_g) * sh_u, lw.shared_down_proj)
        return routed + shared

    def prefill_backbone_slot(self, slot: int, frames: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Prefill `frames` `[T, 1 + N]` into `slot` starting at `start_pos`; returns normed `[T, hidden]`."""
        assert self.final_norm is not None
        cfg = self.cfg
        seq_len = frames.shape[0]
        x = self.embed_backbone_rows(frames)
        positions = torch.arange(start_pos, start_pos + seq_len, device=self.device, dtype=torch.int64)
        total_len = start_pos + seq_len
        q_idx = torch.arange(start_pos, total_len, device=self.device).unsqueeze(1)
        k_idx = torch.arange(0, total_len, device=self.device).unsqueeze(0)
        causal_mask = k_idx <= q_idx  # [T, start_pos + T] bool mask for SDPA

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
                gdn_out = gdn_prefill_slot(
                    qkv,
                    z,
                    b_in,
                    a_in,
                    self.state_pool.gdn_conv[lw.attn_layer_idx],
                    self.state_pool.gdn_recurrent[lw.attn_layer_idx],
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
                q = gemma_rms_norm(q_raw, lw.q_norm, cfg.rms_norm_eps)
                k = gemma_rms_norm(k_raw.view(seq_len, hkv, d), lw.k_norm, cfg.rms_norm_eps)
                q = apply_partial_rope(q, self.bb_rope_cos, self.bb_rope_sin, positions, cfg.rotary_dim, interleaved=False)
                k = apply_partial_rope(k, self.bb_rope_cos, self.bb_rope_sin, positions, cfg.rotary_dim, interleaved=False)
                v = v_raw.view(seq_len, hkv, d)

                kc = self.state_pool.bb_k[lw.attn_layer_idx]
                vc = self.state_pool.bb_v[lw.attn_layer_idx]
                kc[slot, :, start_pos:total_len, :] = k.transpose(0, 1)
                vc[slot, :, start_pos:total_len, :] = v.transpose(0, 1)

                attn = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    kc[slot, :, :total_len, :].unsqueeze(0),
                    vc[slot, :, :total_len, :].unsqueeze(0),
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
        """Prefill codebook tower KV caches at `start_pos..start_pos + T - 1` (`next_frames` labels each row)."""
        seq_len = hidden_states.shape[0]
        if seq_len == 0:
            return
        cfg = self.cfg
        positions = torch.arange(start_pos, start_pos + seq_len, device=self.device, dtype=torch.int64)
        total_len = start_pos + seq_len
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
                slot,
                cfg.tower_shared_layers + r_idx,
                tlw,
                h,
                next_frames[:, 1 + r_idx],
                is_sem,
                None,
                positions,
                start_pos,
                total_len,
                causal_mask,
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
        cfg = self.cfg
        seq_len = hidden.shape[0]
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
        kc = self.state_pool.tw_k[layer_idx]
        vc = self.state_pool.tw_v[layer_idx]
        kc[slot, :, start_pos:total_len, :] = k.transpose(0, 1)
        vc[slot, :, start_pos:total_len, :] = v.transpose(0, 1)

        attn = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            kc[slot, :, :total_len, :].unsqueeze(0),
            vc[slot, :, :total_len, :].unsqueeze(0),
            attn_mask=causal_mask,
            enable_gqa=(hq != hkv),
        )[0].transpose(0, 1).reshape(seq_len, hq * d)
        x = mixed + F.linear(attn * torch.sigmoid(gate), tlw.wo)
        w1, w3 = F.linear(gemma_rms_norm(x, tlw.ffn_norm, cfg.tower_norm_eps), tlw.w13).chunk(2, dim=-1)
        x = x + F.linear(F.silu(w1) * w3, tlw.w2)
        return gemma_rms_norm(x, tlw.final_norm, cfg.tower_norm_eps)

    def _decode_tower_body(self, bsz: int) -> None:
        """Graph A body: `AudioHead + RAS + 13-layer Codebook Tower` writing `ws.out_frames[:bsz]`."""
        assert self.audio_head is not None
        cfg = self.cfg
        ws = self.ws
        slots = ws.slot_ids[:bsz]
        pos = ws.positions[:bsz]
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
                bsz, idx, tlw, h, code0, is_sem, sh_in if idx == 0 else None, slots, pos, safe_pos
            )

        raw_k = ws.top_k[:bsz]
        cb_top_k = torch.where((raw_k > 0) & (raw_k < CODEBOOK_TOP_K), raw_k, torch.full_like(raw_k, CODEBOOK_TOP_K))
        codes = [code0]
        for r_idx, (tlw, head_w) in enumerate(zip(self.tower_residual_layers, self.codebook_heads)):
            h = self._decode_one_tower_layer(
                bsz, cfg.tower_shared_layers + r_idx, tlw, h, codes[-1], is_sem, None, slots, pos, safe_pos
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
        # Non-semantic rows zero out columns 1..N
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
        safe_pos: torch.Tensor,
    ) -> torch.Tensor:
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
        kc = self.state_pool.tw_k[layer_idx]
        vc = self.state_pool.tw_v[layer_idx]
        slot_kv_write_decode(kc, vc, k, v, slots, pos)
        attn = slot_gqa_decode(q, kc, vc, slots, pos, out=self.ws.tower_attn_out).reshape(bsz, hq * d)
        x = mixed + F.linear(attn * torch.sigmoid(gate), tlw.wo)
        w1, w3 = F.linear(gemma_rms_norm(x, tlw.ffn_norm, cfg.tower_norm_eps), tlw.w13).chunk(2, dim=-1)
        x = x + F.linear(F.silu(w1) * w3, tlw.w2)
        return gemma_rms_norm(x, tlw.final_norm, cfg.tower_norm_eps)

    def _decode_backbone_body(self, bsz: int) -> None:
        """Graph B body: `Embed + 40-Layer MoE Backbone` reading `ws.in_frames[:bsz]` -> `ws.hidden[:bsz]`."""
        assert self.final_norm is not None
        cfg = self.cfg
        ws = self.ws
        slots = ws.slot_ids[:bsz]
        pos = ws.positions[:bsz]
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
                    self.state_pool.gdn_conv[lw.attn_layer_idx],
                    self.state_pool.gdn_recurrent[lw.attn_layer_idx],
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
                kc = self.state_pool.bb_k[lw.attn_layer_idx]
                vc = self.state_pool.bb_v[lw.attn_layer_idx]
                slot_kv_write_decode(kc, vc, k, v, slots, pos)
                attn = slot_gqa_decode(q, kc, vc, slots, pos, out=ws.attn_out).reshape(bsz, hq * d)
                x = x + F.linear(attn * torch.sigmoid(gate), lw.o_proj)

            post = gemma_rms_norm(x, lw.post_attn_norm, cfg.rms_norm_eps)
            x = x + self._moe_layer_forward(post, lw, use_ws=True)

        ws.hidden[:bsz].copy_(gemma_rms_norm(x, self.final_norm, cfg.rms_norm_eps))

    # ------------------------------------------------------------------
    # Lean Shared-Pool CUDA Graph Capture
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def warmup_and_capture(self, buckets: tuple[int, ...] | None = None) -> None:
        if self.device.type != "cuda":
            return
        if buckets is None:
            cand = [b for b in (1, 2, 4, 8, 16, 32) if b <= self.max_streams]
            if self.max_streams not in cand:
                cand.append(self.max_streams)
            buckets = tuple(sorted(cand))
        self._graph_buckets = buckets

        with torch.cuda.device(self.device):
            # 1. Warm prefill kernels once (persisted in TRITON_CACHE_DIR)
            dummy_rows = torch.zeros((16, 1 + self.cfg.num_codebooks), dtype=torch.int64, device=self.device)
            dummy_rows[:, 0] = self.cfg.semantic_start_id
            self.state_pool.reset_slot(self.state_pool.scratch_slot)
            h_pre = self.prefill_backbone_slot(self.state_pool.scratch_slot, dummy_rows, 0)
            self.prefill_tower_slot(self.state_pool.scratch_slot, h_pre[:-1], dummy_rows[:-1], dummy_rows[1:], 0)

            # 2. Capture bucketed decode graphs from largest bucket down in one shared graph pool
            pool = torch.cuda.graph_pool_handle()
            capture_stream = self._sched_stream or torch.cuda.Stream(self.device)
            ws = self.ws
            ws.slot_ids.fill_(self.state_pool.scratch_slot)
            ws.positions.fill_(15)
            ws.hidden.zero_()
            ws.in_frames.zero_()
            ws.in_frames[:, 0] = self.cfg.semantic_start_id
            ws.ras_window.fill_(-1)
            ws.temperature.fill_(1.0)
            ws.top_k.fill_(0)
            ws.top_p.fill_(0.9)

            largest = max(buckets)
            capture_stream.wait_stream(torch.cuda.current_stream(self.device))
            # Single warmup pass on capture_stream compiles all Triton decode kernels & initializes cuBLAS handles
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
            self.state_pool.reset_slot(self.state_pool.scratch_slot)
            torch.cuda.synchronize(self.device)

    def _pick_bucket(self, count: int) -> int | None:
        for b in self._graph_buckets:
            if b >= count:
                return b
        return None

    # ------------------------------------------------------------------
    # Admission, Prefix Cache, and Continuous-Batched Worker Loop
    # ------------------------------------------------------------------

    def encode_text_ids(self, segment: str) -> list[int]:
        if self.tokenizer is None:
            raise RuntimeError("Drama3NativeEngine has no tokenizer attached")
        return list(self.tokenizer.encode(segment).ids)

    def _codec_context(self):
        if self.device.type == "cuda" and self._codec_stream is not None:
            return _CudaStreamCtx(self.device, self._codec_stream)
        return _NullCtx()

    def stats(self) -> dict[str, int]:
        return {
            "active_streams": int(self._active_count),
            "queued_requests": int(self._job_queue.qsize()),
            "prefix_cache_size": len(self._prefix_cache),
            "ref_cache_size": len(self.ref_cache._mem) if self.ref_cache is not None else 0,
        }

    def encode_reference_audio(self, audio_path_or_bytes: str | Path | bytes) -> torch.Tensor:
        """Encode a reference clip into `[10, frames]` int64 codes (cached by SHA-256)."""
        if self.codec is None:
            raise RuntimeError("Drama3NativeEngine has no codec attached")
        if isinstance(audio_path_or_bytes, (str, Path)):
            p = Path(audio_path_or_bytes)
            raw_bytes = p.read_bytes()
        else:
            raw_bytes = bytes(audio_path_or_bytes)
        digest = hashlib.sha256(raw_bytes).hexdigest()[:24]
        if self.ref_cache is not None:
            cached = self.ref_cache.get(digest)
            if cached is not None:
                return cached

        samples = _decode_audio_bytes_44k_mono(raw_bytes)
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
        """Decode `[10, frames]` int64 codes through Modded-DAC into 44.1 kHz float32 WAV bytes."""
        if self.codec is None:
            raise RuntimeError("Drama3NativeEngine has no codec attached")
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

    @torch.inference_mode()
    def _admit_job(self, slot: int, job: _SpeechJob) -> _ActiveSlot:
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
        budget = min(int(job.max_new_tokens), self.max_seq_len - total_prompt_len - 1)
        job.max_new_tokens = max(1, budget)

        snap = self._prefix_cache.get(pkey) if (pkey and self.prefix_cache_entries > 0) else None
        if snap is not None and snap.prefix_len == prefix_rows.shape[0]:
            self._prefix_cache.move_to_end(pkey)
            self.state_pool.restore_prefix(slot, snap)
            suf_gpu = suffix_rows.to(self.device)
            suf_h = self.prefill_backbone_slot(slot, suf_gpu, snap.prefix_len)
            # Label prefix's final row (`snap.prefix_len - 1`) with `suf_gpu[0]`, then suffix rows `0..S-2`
            cat_h = torch.cat((snap.last_hidden, suf_h[:-1]), dim=0)
            cat_in = torch.cat((snap.last_frame, suf_gpu[:-1]), dim=0)
            self.prefill_tower_slot(slot, cat_h, cat_in, suf_gpu, snap.prefix_len - 1)
            last_hidden = suf_h[-1].clone()
            last_frame = suf_gpu[-1].clone()
            full_tail = torch.cat((snap.ras_tail, suf_gpu[:, 0]), dim=0)[-RAS_WINDOW:]
            ras = torch.full((RAS_WINDOW,), -1, dtype=torch.int64, device=self.device)
            ras[RAS_WINDOW - full_tail.numel() :] = full_tail
        else:
            self.state_pool.reset_slot(slot)
            if pkey and self.prefix_cache_entries > 0 and prefix_rows.shape[0] >= 16:
                pre_gpu = prefix_rows.to(self.device)
                pre_h = self.prefill_backbone_slot(slot, pre_gpu, 0)
                if pre_gpu.shape[0] > 1:
                    self.prefill_tower_slot(slot, pre_h[:-1], pre_gpu[:-1], pre_gpu[1:], 0)
                pre_ras = torch.full((RAS_WINDOW,), -1, dtype=torch.int64, device=self.device)
                ptail = pre_gpu[-RAS_WINDOW:, 0]
                pre_ras[RAS_WINDOW - ptail.numel() :] = ptail
                snap_new = self.state_pool.capture_prefix(
                    slot, pre_gpu.shape[0], pre_h[-1:], pre_gpu[-1:], pre_ras
                )
                self._prefix_cache[pkey] = snap_new
                while len(self._prefix_cache) > self.prefix_cache_entries:
                    self._prefix_cache.popitem(last=False)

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
        """Flush cohort-resident `DecodeWorkspace` state back into `_ActiveSlot` before cohort mutation."""
        if not self._cohort_tokens or not active:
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
        n = len(active)
        ws = self.ws
        nb = self.device.type == "cuda"
        scratch = self.state_pool.scratch_slot
        for i, s in enumerate(active):
            ws.host_slot_ids[i] = s.slot
            ws.host_positions[i] = s.pos
            ws.host_temperature[i] = max(float(s.job.temperature), MIN_TEMPERATURE)
            ws.host_top_k[i] = int(s.job.top_k)
            ws.host_top_p[i] = float(s.job.top_p)
        if run_b > n:
            ws.host_slot_ids[n:run_b] = scratch
            ws.host_positions[n:run_b] = -1
            ws.host_temperature[n:run_b] = 1.0
            ws.host_top_k[n:run_b] = 0
            ws.host_top_p[n:run_b] = 0.9
        ws.slot_ids[:run_b].copy_(ws.host_slot_ids[:run_b], non_blocking=nb)
        ws.positions[:run_b].copy_(ws.host_positions[:run_b], non_blocking=nb)
        ws.temperature[:run_b].copy_(ws.host_temperature[:run_b], non_blocking=nb)
        ws.top_k[:run_b].copy_(ws.host_top_k[:run_b], non_blocking=nb)
        ws.top_p[:run_b].copy_(ws.host_top_p[:run_b], non_blocking=nb)
        torch.stack([s.hidden for s in active], dim=0, out=ws.hidden[:n])
        torch.stack([s.last_frame for s in active], dim=0, out=ws.in_frames[:n])
        torch.stack([s.ras_window for s in active], dim=0, out=ws.ras_window[:n])

    @torch.inference_mode()
    def _step_active_slots(self, active: list[_ActiveSlot]) -> list[tuple[_ActiveSlot, torch.Tensor, bool]]:
        """Advance all `active` slots by one frame; return `[(slot_state, semantic_codes [10, F], stalled), ...]` for finished ones."""
        cfg = self.cfg
        ws = self.ws

        # 0. Immediately reap any cancelled slots before spending GPU compute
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

        # 1. Run Graph A (AudioHead + RAS + 13-layer Codebook Tower)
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
                is_sem = cfg.semantic_start_id <= main_id <= cfg.semantic_end_id
                if is_sem:
                    s.frames.append(sampled_cpu[i, 1:].clone())  # [10] codes
                    s.code0_history.append(int(row_py[1]))
                    if (
                        len(s.code0_history) >= STALL_WINDOW
                        and len(set(s.code0_history[-STALL_WINDOW:])) <= STALL_DISTINCT
                    ):
                        keep = max(0, len(s.frames) - STALL_WINDOW + STALL_TAIL)
                        del s.frames[keep:]
                        done = True
                        stalled = True
                if not done and (len(s.frames) >= s.job.max_new_tokens or s.pos + 2 >= self.max_seq_len):
                    done = True

            if done:
                codes = (
                    torch.stack(s.frames, dim=-1).contiguous()
                    if s.frames
                    else torch.zeros((cfg.num_codebooks, 0), dtype=torch.int64)
                )
                finished.append((s, codes, stalled))
            else:
                s.pos += 1
                continuing.append(s)
                cont_indices.append(i)

        # 2. Run Graph B (40-Layer MoE Backbone) only for continuing slots
        nc = len(continuing)
        if nc == n:
            # Cohort-resident fast path (~98% of steps): update workspace in-place with 4 batched GPU ops
            ws.positions[:n].add_(1)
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
            scratch = self.state_pool.scratch_slot
            for i, s in enumerate(continuing):
                ws.host_slot_ids[i] = s.slot
                ws.host_positions[i] = s.pos
            if run_bb > nc:
                ws.host_slot_ids[nc:run_bb] = scratch
                ws.host_positions[nc:run_bb] = -1
            ws.slot_ids[:run_bb].copy_(ws.host_slot_ids[:run_bb], non_blocking=nb)
            ws.positions[:run_bb].copy_(ws.host_positions[:run_bb], non_blocking=nb)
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
        self._worker_thread = threading.Thread(target=self._scheduler_loop, name="drama3-gpu-sched", daemon=True)
        self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._job_queue.put(None)
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=10.0)
            self._worker_thread = None
        self._active_count = 0
        self._cohort_tokens = ()

    def _scheduler_loop(self) -> None:
        ctx = (
            _CudaStreamCtx(self.device, self._sched_stream)
            if (self.device.type == "cuda" and self._sched_stream is not None)
            else _NullCtx()
        )
        free_slots: collections.deque[int] = collections.deque(range(self.max_streams))
        active: list[_ActiveSlot] = []
        retry_queue: collections.deque[_SpeechJob] = collections.deque()

        with ctx, torch.inference_mode():
            while not self._stop_event.is_set():
                # 1. Block briefly when completely idle; drain without blocking when active
                while free_slots:
                    job: _SpeechJob | None = None
                    if retry_queue:
                        job = retry_queue.popleft()
                    else:
                        try:
                            job = (
                                self._job_queue.get(timeout=0.05)
                                if not active
                                else self._job_queue.get_nowait()
                            )
                        except queue.Empty:
                            break
                    if job is None:
                        for s in active:
                            if not s.job.future.done():
                                s.job.future.set_exception(RuntimeError("drama3-serve shutting down"))
                        self._active_count = 0
                        return
                    if job.future.cancelled() or job.cancel_event.is_set():
                        if not job.future.done():
                            job.future.cancel()
                        continue
                    if active and self._cohort_tokens:
                        self._sync_active_from_ws(active)
                    slot = free_slots.popleft()
                    try:
                        state = self._admit_job(slot, job)
                        active.append(state)
                    except BaseException as exc:
                        free_slots.appendleft(slot)
                        if not job.future.done():
                            job.future.set_exception(exc)

                self._active_count = len(active)
                if not active:
                    continue

                try:
                    finished = self._step_active_slots(active)
                except BaseException as exc:
                    self._cohort_tokens = ()
                    for s in active:
                        free_slots.append(s.slot)
                        if not s.job.future.done():
                            s.job.future.set_exception(exc)
                    active.clear()
                    self._active_count = 0
                    continue

                for s, codes, stalled in finished:
                    free_slots.append(s.slot)
                    if s.job.cancel_event.is_set() or s.job.future.cancelled():
                        if not s.job.future.done():
                            s.job.future.cancel()
                        continue
                    num_frames = int(codes.shape[1])
                    if (
                        num_frames < OPENING_FRAMES
                        and (num_frames == 0 or stalled)
                        and s.job.attempt + 1 < OPENING_ATTEMPTS
                    ):
                        s.job.attempt += 1
                        retry_queue.append(s.job)
                        continue
                    if not s.job.future.done():
                        s.job.future.set_result(codes)
                self._active_count = len(active)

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
        """Submit a speech generation request to the continuous-batched GPU scheduler and return `[10, F]` codes."""
        if self._job_queue.qsize() >= self.max_pending_requests:
            raise EngineOverloadedError(
                f"drama3-serve request queue is full ({self.max_pending_requests} pending requests); retry shortly."
            )
        self.start()
        fut: concurrent.futures.Future = concurrent.futures.Future()
        ev = cancel_event if cancel_event is not None else threading.Event()
        job = _SpeechJob(
            text=text,
            references=list(references or ()),
            max_new_tokens=max(1, min(4096, int(max_new_tokens))),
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
        except BaseException:
            ev.set()
            fut.cancel()
            raise

    def synthesize_wav(
        self,
        *,
        text: str,
        references: list[tuple[str | Path | bytes, str]] | None = None,
        max_new_tokens: int = 2048,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 0,
        seed: int | None = None,
        timeout: float = 600.0,
        cancel_event: threading.Event | None = None,
    ) -> bytes:
        """Full TTS synthesis: cache/encode references -> batched AR + Tower -> Modded-DAC WAV bytes."""
        ev = cancel_event if cancel_event is not None else threading.Event()
        if ev.is_set():
            return b""
        encoded_refs: list[tuple[str, torch.Tensor]] = []
        for audio_src, transcript in references or ():
            if ev.is_set():
                return b""
            codes = self.encode_reference_audio(audio_src)
            encoded_refs.append((transcript, codes))
        if ev.is_set():
            return b""
        try:
            gen_codes = self.generate_codes(
                text=text,
                references=encoded_refs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                timeout=timeout,
                cancel_event=ev,
            )
        except concurrent.futures.CancelledError:
            if ev.is_set():
                return b""
            raise
        if gen_codes.shape[1] == 0 or ev.is_set():
            return b""
        return self.decode_codes_to_wav_bytes(gen_codes)


# ---------------------------------------------------------------------------
# Lightweight WAV I/O (44.1 kHz Mono Float32 / PCM16 / SoundFile Fallback)
# ---------------------------------------------------------------------------


def encode_float32_wav(samples: np.ndarray, rate: int = SAMPLE_RATE) -> bytes:
    pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
    pcm = np.nan_to_num(pcm, nan=0.0, posinf=1.0, neginf=-1.0)
    payload = pcm.astype("<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, int(rate), int(rate) * 4, 4, 32)
    return (
        b"RIFF"
        + struct.pack("<I", 36 + len(payload))
        + b"WAVEfmt "
        + struct.pack("<I", 16)
        + fmt
        + b"data"
        + struct.pack("<I", len(payload))
        + payload
    )


def _resample_linear_1d(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    try:
        from scipy.signal import resample_poly

        gcd = math.gcd(int(src_rate), int(dst_rate))
        return resample_poly(samples, int(dst_rate) // gcd, int(src_rate) // gcd).astype(np.float32)
    except Exception:
        out_len = max(1, int(round(len(samples) * float(dst_rate) / float(src_rate))))
        x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=out_len, endpoint=False)
        return np.interp(x_new, x_old, samples).astype(np.float32)


def _parse_riff_wav(raw: bytes) -> tuple[np.ndarray, int] | None:
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return None
    pos = 12
    fmt_tag = 0
    channels = 1
    rate = SAMPLE_RATE
    bits = 16
    data_bytes: bytes | None = None
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        (csize,) = struct.unpack_from("<I", raw, pos + 4)
        body_start = pos + 8
        body_end = min(len(raw), body_start + csize)
        if cid == b"fmt " and csize >= 16:
            fmt_tag, channels, rate, _byte_rate, _align, bits = struct.unpack_from("<HHIIHH", raw, body_start)
            if fmt_tag == 0xFFFE and csize >= 40:
                (fmt_tag,) = struct.unpack_from("<H", raw, body_start + 24)
        elif cid == b"data":
            data_bytes = raw[body_start:body_end]
            break
        pos = body_start + csize + (csize & 1)
    if data_bytes is None or channels <= 0:
        return None
    if fmt_tag == 3 and bits == 32:
        arr = np.frombuffer(data_bytes[: len(data_bytes) // 4 * 4], dtype="<f4").astype(np.float32)
    elif fmt_tag == 1 and bits == 16:
        arr = np.frombuffer(data_bytes[: len(data_bytes) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
    elif fmt_tag == 1 and bits == 32:
        arr = np.frombuffer(data_bytes[: len(data_bytes) // 4 * 4], dtype="<i4").astype(np.float32) / 2147483648.0
    elif fmt_tag == 1 and bits == 24:
        n = len(data_bytes) // 3
        b3 = np.frombuffer(data_bytes[: n * 3], dtype=np.uint8).reshape(n, 3)
        i32 = (b3[:, 0].astype(np.int32) | (b3[:, 1].astype(np.int32) << 8) | (b3[:, 2].astype(np.int32) << 16))
        i32 = np.where(i32 & 0x800000, i32 - 0x1000000, i32)
        arr = i32.astype(np.float32) / 8388608.0
    else:
        return None
    if channels > 1:
        frames = len(arr) // channels
        arr = arr[: frames * channels].reshape(frames, channels).mean(axis=1)
    return arr, int(rate)


def _decode_audio_bytes_44k_mono(raw: bytes) -> np.ndarray:
    parsed = _parse_riff_wav(raw)
    if parsed is not None:
        arr, rate = parsed
        return _resample_linear_1d(arr, rate, SAMPLE_RATE)
    try:
        import soundfile as sf

        arr, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        mono = arr.mean(axis=1)
        return _resample_linear_1d(mono, int(rate), SAMPLE_RATE)
    except Exception as exc:
        raise ValueError(f"Unsupported reference audio format (expected WAV/FLAC/OGG): {exc}") from exc
