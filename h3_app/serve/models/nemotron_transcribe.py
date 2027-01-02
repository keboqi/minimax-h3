"""Zero-vLLM native `h3-serve` runner for Nemotron 3.5 Transcribe 30B-A4B NVFP4 (`h3_app.serve.models.nemotron_transcribe`).

Implements `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4` natively on PyTorch + `h3-serve` kernels:
- **Audio Perception (`perception.safetensors`)**: 128-bin 16 kHz log-mel frontend + 8× feature-stacking
  32-layer TransformerEncoder (FP8/BF16, QK-norm, partial RoPE) + 2688-dim projection, with contextual windows
  for up to 60-minute recordings.
- **CTC Word-Timing Head (`model-ctc-bf16.safetensors`)**: 2-layer Transformer + 1×1 Conv CTC head producing
  40 ms frame-level word timestamps.
- **Nemotron-H 30B-A4B Hybrid Backbone (`model-00001..00002.safetensors`)**:
  - 23 Mamba-2 (SSD) layers (FP8 `in_proj`/`out_proj`) via `mamba2_ssd_prefill` & `mamba2_ssm_decode_step`.
  - 23 Sparse MoE layers (128 routed experts top-6 + 1 shared expert, `relu2` activation, sigmoid routing
    with `e_score_correction_bias` and `routed_scaling_factor=2.5`) kept in packed ModelOpt **NVFP4** (`U8` +
    group-16 `F8_E4M3` block scales + `F32` global scale).
  - 6 GQA Attention layers (`32` Q / `2` KV heads, `head_dim=128`, NeoX RoPE) backed by `PagedKVPool` +
    `paged_gqa_decode` (~384 MiB KV cache even at 65K context).
- `<0.5s` pinned-RAM `/sleep` & `/wake_up` with zero `vllm` / `nemo` / `flashinfer` dependency.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
import time
import unicodedata
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from h3_app.serve.audio_io import decode_audio_to_mono_16k
from h3_app.serve.cuda_graphs import TokenGraphs
from h3_app.serve.kernels.moe import (
    fp8_w8a8_linear,
    nvfp4_w4a4_linear,
    supports_fp8_scaled_mm,
    supports_nvfp4_scaled_mm,
    swizzle_nvfp4_block_scale,
    unpack_nvfp4_matrix,
)
from h3_app.serve.kernels.paged_attn import supports_paged_decode_graph
from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.kernels import (
    apply_neox_rope,
    apply_partial_rope,
    build_rope_cache,
    mamba2_ssd_prefill,
    mamba2_ssm_decode_step,
    nvfp4_relu2_moe_forward,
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

DEFAULT_NEMOTRON_TRANSCRIBE_MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4"
DEFAULT_PROMPT = (
    "Transcribe this audio with punctuation and capitalization. Include all spoken words and verbal "
    "fillers. Write numbers in their standard written form. Put speaker tags <spk:0> <spk:1> <spk:2> "
    "<spk:3> on the transcription."
)
AUDIO_LOCATOR_TAG = "<|audio|>"
SAMPLE_RATE = 16000
_SPEAKER_TAG_RE = re.compile(r"<spk:(\d+)>")
_SPECIAL_TAG_RE = re.compile(r"<\|[^|>]+\|>")


def _parse_speaker_tagged_words(text: str) -> list[tuple[str, str | None]]:
    """Extract ordered `(word, speaker_tag)` pairs from Nemotron's `<spk:N>` tagged output."""
    cleaned = _SPECIAL_TAG_RE.sub(" ", str(text or "")).strip()
    if not cleaned:
        return []
    words: list[tuple[str, str | None]] = []
    current_speaker: str | None = None if _SPEAKER_TAG_RE.search(cleaned) else "0"
    pos = 0
    for match in _SPEAKER_TAG_RE.finditer(cleaned):
        chunk = cleaned[pos : match.start()].strip()
        if chunk:
            for tok in chunk.split():
                words.append((tok, current_speaker))
        current_speaker = match.group(1)
        pos = match.end()
    tail = cleaned[pos:].strip()
    if tail:
        for tok in tail.split():
            words.append((tok, current_speaker))
    return words


def _character_timestamps(text: str) -> bool:
    """NeMo auto-selects lexical characters for Japanese and Chinese."""
    return bool(re.search(r"[ぁ-ヿ㐀-鿿]", text)) and not re.search(r"[가-힣]", text)


def _lexical_units(words: list[tuple[str, str | None]]) -> list[tuple[str, str | None]]:
    units = []
    for word, tag in words:
        if re.fullmatch(r"<[^<>]+>", word):
            units.append((word, tag))
        else:
            units.extend((c, tag) for c in unicodedata.normalize("NFC", word) if unicodedata.category(c)[0] in "LMN")
    return units


def _align_words_to_audio(
    tagged_words: list[tuple[str, str | None]],
    samples: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    frame_s: float = 0.08,
) -> list[dict[str, Any]]:
    """Distribute speaker-tagged words across speech-active 80 ms audio frames."""
    duration_s = float(samples.size) / float(sample_rate) if samples.size else 0.0
    if not tagged_words or duration_s <= 0.0:
        return []

    hop = max(1, int(round(frame_s * sample_rate)))
    n_frames = max(1, int(math.ceil(samples.size / float(hop))))
    padded = np.pad(samples.astype(np.float32, copy=False), (0, n_frames * hop - samples.size))
    frames = padded.reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak = float(np.max(rms)) if rms.size else 0.0
    if peak > 1e-4:
        # Weight speech-active frames much higher than silence while keeping monotonic cumulative mass.
        thresh = max(1e-4, peak * 0.08)
        weights = np.where(rms >= thresh, np.maximum(rms / peak, 0.25), 0.02)
    else:
        weights = np.ones(n_frames, dtype=np.float64)

    cum = np.concatenate(([0.0], np.cumsum(weights, dtype=np.float64)))
    total_mass = float(cum[-1]) or 1.0
    frame_times = np.linspace(0.0, duration_s, n_frames + 1, dtype=np.float64)

    char_weights = np.array([max(1.0, float(len(w))) for w, _ in tagged_words], dtype=np.float64)
    word_edges = np.concatenate(([0.0], np.cumsum(char_weights))) / float(np.sum(char_weights))
    time_edges = np.interp(word_edges * total_mass, cum, frame_times)

    out: list[dict[str, Any]] = []
    for idx, (word_text, speaker) in enumerate(tagged_words):
        start = max(0.0, min(duration_s, float(time_edges[idx])))
        end = max(start, min(duration_s, float(time_edges[idx + 1])))
        out.append(
            {
                "word": word_text,
                "start": round(start, 3),
                "end": round(end, 3),
                "speaker": speaker,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NemotronTranscribeConfig:
    # Backbone (Nemotron-H)
    vocab_size: int = 131072
    hidden_size: int = 2688
    layers_block_type: tuple[str, ...] = ("mamba", "moe", "attention")
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    max_position_embeddings: int = 65536
    bos_token_id: int = 1
    eos_token_id: int = 2
    # Mamba-2
    mamba_num_heads: int = 64
    mamba_head_dim: int = 64
    ssm_state_size: int = 128
    n_groups: int = 8
    conv_kernel: int = 4
    chunk_size: int = 128
    time_step_min: float = 0.0
    time_step_max: float = float("inf")
    # MoE
    n_routed_experts: int = 128
    num_experts_per_tok: int = 6
    moe_intermediate_size: int = 1856
    moe_shared_expert_intermediate_size: int = 3712
    n_shared_experts: int = 1
    routed_scaling_factor: float = 2.5
    norm_topk_prob: bool = True
    # Perception (ASR TransformerEncoder)
    asr_feat_in: int = 128
    asr_d_model: int = 1280
    asr_n_heads: int = 10
    asr_n_layers: int = 32
    asr_ff_expansion: int = 4
    asr_subsampling_factor: int = 8
    asr_rotary_fraction: float = 0.5
    asr_rope_base: float = 10000.0
    encoder_chunk_size_seconds: float = 30.0
    audio_locator_tag: str = AUDIO_LOCATOR_TAG

    @property
    def num_hidden_layers(self) -> int:
        return len(self.layers_block_type)

    @property
    def mamba_d_inner(self) -> int:
        return self.mamba_num_heads * self.mamba_head_dim

    @classmethod
    def from_dir(cls, model_dir: Path) -> "NemotronTranscribeConfig":
        top = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        llm_path = model_dir / str(top.get("pretrained_llm") or "llm_backbone") / "config.json"
        llm = json.loads(llm_path.read_text(encoding="utf-8")) if llm_path.is_file() else top
        perc = top.get("perception") or {}
        enc = perc.get("encoder") or {}
        ts_limit = llm.get("time_step_limit") or [0.0, float("inf")]
        ts_min = float(ts_limit[0]) if isinstance(ts_limit[0], (int, float)) else 0.0
        ts_max = float(ts_limit[1]) if isinstance(ts_limit[1], (int, float)) else float("inf")
        return cls(
            vocab_size=int(llm.get("vocab_size", 131072)),
            hidden_size=int(llm.get("hidden_size", perc.get("output_dim", 2688))),
            layers_block_type=tuple(str(x) for x in llm.get("layers_block_type", ("mamba", "moe", "attention"))),
            num_attention_heads=int(llm.get("num_attention_heads", 32)),
            num_key_value_heads=int(llm.get("num_key_value_heads", 2)),
            head_dim=int(llm.get("head_dim", 128)),
            rope_theta=float(llm.get("rope_theta", 10000.0)),
            norm_eps=float(llm.get("layer_norm_epsilon", llm.get("norm_eps", 1e-5))),
            max_position_embeddings=min(65536, int(llm.get("max_position_embeddings", 65536))),
            bos_token_id=int(llm.get("bos_token_id", 1)),
            eos_token_id=int(llm.get("eos_token_id", 2)),
            mamba_num_heads=int(llm.get("mamba_num_heads", 64)),
            mamba_head_dim=int(llm.get("mamba_head_dim", 64)),
            ssm_state_size=int(llm.get("ssm_state_size", 128)),
            n_groups=int(llm.get("n_groups", 8)),
            conv_kernel=int(llm.get("conv_kernel", 4)),
            chunk_size=int(llm.get("chunk_size", 128)),
            time_step_min=ts_min,
            time_step_max=ts_max,
            n_routed_experts=int(llm.get("n_routed_experts", 128)),
            num_experts_per_tok=int(llm.get("num_experts_per_tok", 6)),
            moe_intermediate_size=int(llm.get("moe_intermediate_size", 1856)),
            moe_shared_expert_intermediate_size=int(llm.get("moe_shared_expert_intermediate_size", 3712)),
            n_shared_experts=int(llm.get("n_shared_experts", 1)),
            routed_scaling_factor=float(llm.get("routed_scaling_factor", 2.5)),
            norm_topk_prob=bool(llm.get("norm_topk_prob", True)),
            asr_feat_in=int(enc.get("feat_in", 128)),
            asr_d_model=int(enc.get("d_model", 1280)),
            asr_n_heads=int(enc.get("n_heads", 10)),
            asr_n_layers=int(enc.get("n_layers", 32)),
            asr_ff_expansion=int(enc.get("ff_expansion", 4)),
            asr_subsampling_factor=int(enc.get("subsampling_factor", 8)),
            asr_rotary_fraction=float(enc.get("rotary_fraction", 0.5)),
            asr_rope_base=float(enc.get("rope_base", 10000.0)),
            encoder_chunk_size_seconds=float(top.get("encoder_chunk_size_seconds") or 30.0),
            audio_locator_tag=str(top.get("audio_locator_tag") or AUDIO_LOCATOR_TAG),
        )


# ---------------------------------------------------------------------------
# Quantized Linear (BF16 / FP8 E4M3 / ModelOpt NVFP4 W4A16)
# ---------------------------------------------------------------------------


@dataclass
class _QuantLinear:
    """Stores dense linear weights in native BF16, FP8 E4M3 (W8A8/W8A16), or packed ModelOpt NVFP4 (W4A4/W4A16)."""

    weight: torch.Tensor
    bias: Optional[torch.Tensor] = None
    weight_scale: Optional[torch.Tensor] = None  # scalar F32 for FP8, or [out, in//16] F8_E4M3 for NVFP4
    weight_scale_2: Optional[torch.Tensor] = None  # scalar F32 global scale for NVFP4
    input_scale: Optional[torch.Tensor] = None  # scalar F32 activation scale for W8A8/W4A4
    weight_scale_swz: Optional[torch.Tensor] = None  # pre-swizzled 128x4 NVFP4 block scales for SM120 _scaled_mm
    quant_kind: str = "dense"  # "dense" | "fp8" | "nvfp4"

    @classmethod
    def take(cls, tensors: dict[str, torch.Tensor], prefix: str, device: torch.device, dtype: torch.dtype) -> "_QuantLinear":
        w = tensors.pop(f"{prefix}.weight")
        b = tensors.pop(f"{prefix}.bias", None)
        ws = tensors.pop(f"{prefix}.weight_scale", None)
        ws2 = tensors.pop(f"{prefix}.weight_scale_2", None)
        in_s = tensors.pop(f"{prefix}.input_scale", None)

        if b is not None:
            b = b.to(device=device, dtype=dtype)
        in_s_dev = in_s.to(device=device, dtype=torch.float32).reshape(()) if in_s is not None else None
        if w.dtype == torch.uint8 and ws is not None and ws2 is not None:
            w_dev = w.to(device=device).contiguous()
            ws_dev = ws.to(device=device).contiguous()
            use_w4a4 = os.environ.get("NEMOTRON_NVFP4_W4A4", "").strip().lower() in ("1", "true", "yes")
            ws_swz = (
                swizzle_nvfp4_block_scale(ws_dev)
                if use_w4a4 and in_s_dev is not None and supports_nvfp4_scaled_mm(device) and w_dev.shape[1] % 8 == 0
                else None
            )
            return cls(
                weight=w_dev,
                bias=b,
                weight_scale=ws_dev,
                weight_scale_2=ws2.to(device=device, dtype=torch.float32).reshape(()),
                input_scale=in_s_dev if use_w4a4 else None,
                weight_scale_swz=ws_swz,
                quant_kind="nvfp4",
            )
        if ws is not None and w.dtype in (getattr(torch, "float8_e4m3fn", None), torch.int8):
            return cls(
                weight=w.to(device=device).contiguous(),
                bias=b,
                weight_scale=ws.to(device=device, dtype=torch.float32).reshape(()),
                input_scale=in_s_dev,
                quant_kind="fp8",
            )
        return cls(weight=w.to(device=device, dtype=dtype), bias=b, quant_kind="dense")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quant_kind == "dense":
            return F.linear(x, self.weight.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)
        if self.quant_kind == "fp8":
            assert self.weight_scale is not None
            if (
                self.input_scale is not None
                and self.weight.dtype == getattr(torch, "float8_e4m3fn", None)
                and supports_fp8_scaled_mm(x.device)
                and self.weight.shape[0] % 16 == 0
                and self.weight.shape[1] % 16 == 0
            ):
                return fp8_w8a8_linear(x, self.weight, self.weight_scale, self.input_scale, self.bias)
            w = self.weight.to(x.dtype) * self.weight_scale.to(x.dtype)
            return F.linear(x, w, self.bias.to(x.dtype) if self.bias is not None else None)
        # NVFP4: native SM120 W4A4 when calibrated input_scale + swizzled scales are available, else W4A16
        assert self.weight_scale is not None and self.weight_scale_2 is not None
        if (
            self.input_scale is not None
            and self.weight_scale_swz is not None
            and supports_nvfp4_scaled_mm(x.device)
            and x.shape[-1] % 16 == 0
            and self.weight.shape[0] % 16 == 0
        ):
            return nvfp4_w4a4_linear(
                x, self.weight, self.weight_scale_swz, self.weight_scale_2, self.input_scale, self.bias
            )
        w = unpack_nvfp4_matrix(
            self.weight,
            self.weight_scale,
            self.weight_scale_2,
            out_dtype=x.dtype,
        )
        return F.linear(x, w, self.bias.to(x.dtype) if self.bias is not None else None)

    def tensor_attrs(self) -> list[tuple[Any, str]]:
        out: list[tuple[Any, str]] = [(self, "weight")]
        if self.bias is not None:
            out.append((self, "bias"))
        if self.weight_scale is not None:
            out.append((self, "weight_scale"))
        if self.weight_scale_2 is not None:
            out.append((self, "weight_scale_2"))
        if self.input_scale is not None:
            out.append((self, "input_scale"))
        if self.weight_scale_swz is not None:
            out.append((self, "weight_scale_swz"))
        return out


# ---------------------------------------------------------------------------
# Audio Perception Frontend (Feature-Stacking TransformerEncoder + Projector)
# ---------------------------------------------------------------------------


def _build_sinusoid_speaker_kernel(max_speakers: int, d_model: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Exact NeMo `ParallelExpertEncoder._build_sinusoid_position_encoding(n_spk, asr_d_model)`."""
    position = torch.arange(max_speakers, dtype=torch.float32, device=device).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32, device=device) * -(math.log(10000.0) / float(d_model))
    )
    encoding = torch.zeros(max_speakers, d_model, dtype=torch.float32, device=device)
    encoding[:, 0::2] = torch.sin(position * div_term)
    encoding[:, 1::2] = torch.cos(position * div_term)
    return encoding.to(dtype)


def _extract_diarization_segments(spk_probs: np.ndarray, frame_s: float = 0.08, threshold: float = 0.5) -> list[dict[str, Any]]:
    """Convert `[T, S]` framewise speaker probabilities into `[{"start", "end", "speaker"}]` spans."""
    if spk_probs.ndim != 2 or spk_probs.shape[0] == 0:
        return []
    t_len, n_spk = spk_probs.shape
    out: list[dict[str, Any]] = []
    for spk in range(n_spk):
        active = spk_probs[:, spk] > threshold
        in_seg = False
        s_idx = 0
        for i in range(t_len):
            if active[i] and not in_seg:
                in_seg = True
                s_idx = i
            elif not active[i] and in_seg:
                in_seg = False
                out.append({"start": round(s_idx * frame_s, 3), "end": round(i * frame_s, 3), "speaker": f"speaker_{spk}"})
        if in_seg:
            out.append({"start": round(s_idx * frame_s, 3), "end": round(t_len * frame_s, 3), "speaker": f"speaker_{spk}"})
    out.sort(key=lambda d: (d["start"], d["end"]))
    return out


def _speaker_columns(
    log_probs: np.ndarray, blank: int, tokens: list[list[int]],
    words: list[tuple[str, str | None]], activity: np.ndarray, threshold: float,
) -> dict[str, int]:
    """Match transcript tags to Sortformer columns by their CTC token distributions."""
    from scipy.optimize import linear_sum_assignment

    tags = list(dict.fromkeys(tag for _, tag in words if tag is not None))
    if not tags or not len(activity):
        return {}
    # NeMo evaluates greedy onsets over only the transcript vocabulary plus blank.
    ids = [blank, *sorted({t for row in tokens for t in row if t != blank})]
    column = {t: i for i, t in enumerate(ids)}
    best = log_probs[:, ids].argmax(axis=1)
    starts = (best != 0) & (best != np.roll(best, 1))
    starts[0] = best[0] != 0
    observed = np.stack([
        np.bincount(best[starts & (track >= threshold)], minlength=len(ids)) for track in activity.T
    ])
    expected = np.zeros((len(tags), len(ids)))
    for (_, tag), pieces in zip(words, tokens, strict=True):
        if tag is not None:
            for token in pieces:
                expected[tags.index(tag), column[token]] += 1
    weights = np.log1p(len(observed) / (1 + np.count_nonzero(observed, axis=0)))
    def unit_vectors(counts: np.ndarray) -> np.ndarray:
        vectors = np.sqrt(counts * weights)
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)

    scores = unit_vectors(expected) @ unit_vectors(observed).T
    scores -= 0.1 * np.abs(np.log1p(expected.sum(1))[:, None] - np.log1p(observed.sum(1)))
    rows, cols = linear_sum_assignment(-scores)
    return {tags[r]: int(c) for r, c in zip(rows, cols)}


def _refine_word_timestamps(
    words: list[dict[str, Any]],
    diar_segments: list[dict[str, Any]],
    mapping: dict[str, int],
    *,
    frame_s: float,
    duration_s: float,
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    """NeMo `diarization_boundary_refinement`: snap segment-initial onsets and blend word ends."""
    if not words or not diar_segments or not mapping:
        return words
    max_frames = int(params.get("max_word_frames", 19))
    limit = max_frames * min(float(frame_s), 0.08)
    onset_snap = params.get("onset_snap_seconds")
    snap_limit = limit if onset_snap is None else float(onset_snap)
    end_blend = float(params.get("refinement_end_blend", 1.0))
    min_spacing = float(params.get("boundary_min_onset_spacing_seconds", 0.01))

    segments: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for seg in diar_segments:
        s0, s1 = float(seg["start"]), float(seg["end"])
        if s1 > s0:
            spk = seg["speaker"]
            col = int(spk.split("_")[-1]) if isinstance(spk, str) else int(spk)
            segments[col].append((s0, s1))
    for intervals in segments.values():
        intervals.sort()

    by_tag: dict[str | None, list[dict[str, Any]]] = defaultdict(list)
    for w in words:
        by_tag[w.get("speaker")].append(dict(w))

    refined: list[dict[str, Any]] = []
    for tag, group in by_tag.items():
        group.sort(key=lambda w: float(w["start"]))
        col = mapping.get(str(tag)) if tag is not None else None
        intervals = segments.get(col, []) if col is not None else []
        starts = [s for s, _ in intervals]
        memberships: list[int | None] = []
        for w in group:
            st = float(w["start"])
            idx = bisect_right(starts, st) - 1
            memberships.append(idx if idx >= 0 and st < intervals[idx][1] else None)

        seen: set[int] = set()
        for i, (w, idx) in enumerate(zip(group, memberships)):
            if idx is not None and idx not in seen:
                onset = intervals[idx][0]
                if i > 0:
                    onset = max(onset, min(float(w["start"]), float(group[i - 1]["start"]) + min_spacing))
                if 0.0 < float(w["start"]) - onset <= snap_limit:
                    w["start"] = onset
                seen.add(idx)

        for i, (w, idx) in enumerate(zip(group, memberships)):
            cur_s = float(w["start"])
            cur_e = float(w["end"])
            if idx is None:
                target_e = float(group[i + 1]["start"]) if i + 1 < len(group) else cur_e
            elif i + 1 < len(group) and memberships[i + 1] == idx:
                target_e = float(group[i + 1]["start"])
            else:
                target_e = intervals[idx][1]
            if end_blend != 1.0:
                target_e = cur_e + end_blend * (target_e - cur_e)
            new_e = max(cur_s, min(target_e, cur_s + limit, duration_s if duration_s > 0 else float("inf")))
            w["start"] = round(cur_s, 3)
            w["end"] = round(new_e, 3)
            refined.append(w)

    refined.sort(key=lambda w: float(w["start"]))
    return refined


def _ctc_viterbi_align_words(
    log_probs: np.ndarray,
    tagged_words: list[tuple[str, str | None]],
    token_ids_per_word: list[list[int]],
    *,
    blank_id: int,
    frame_s: float = 0.04,
    duration_s: float = 0.0,
    activity: np.ndarray | None = None,
    prior_weight: float = 0.0,
    support_threshold: float = 0.0,
) -> list[dict[str, Any]]:
    """Exact CTC Viterbi forced alignment of word subword tokens onto `[T, V]` 40 ms log-probabilities."""
    positions = np.arange(len(log_probs)) if activity is None else np.flatnonzero(activity >= support_threshold)
    t_len = len(positions)
    if t_len == 0 or not tagged_words:
        return []
    flat_tokens: list[int] = []
    word_token_spans: list[tuple[int, int]] = []
    for toks in token_ids_per_word:
        s0 = len(flat_tokens)
        flat_tokens.extend(toks)
        word_token_spans.append((s0, len(flat_tokens)))
    if not flat_tokens or len(flat_tokens) > t_len:
        return []

    # Expanded CTC state sequence: [blank, tok0, blank, tok1, ..., blank]
    states = [blank_id]
    for tok in flat_tokens:
        states.append(tok)
        states.append(blank_id)
    n_s = len(states)
    state_arr = np.asarray(states, dtype=np.int64)
    emit = log_probs[np.ix_(positions, state_arr)]
    if activity is not None:
        emit[:, 1::2] += prior_weight * np.log(np.maximum(activity[positions, None], 1e-8))

    neg_inf = -1e30
    dp = np.full((t_len, n_s), neg_inf, dtype=np.float64)
    bp = np.zeros((t_len, n_s), dtype=np.int32)
    dp[0, 0] = emit[0, 0]
    if n_s > 1:
        dp[0, 1] = emit[0, 1]

    can_skip = np.zeros(n_s, dtype=bool)
    for s in range(2, n_s):
        if states[s] != blank_id and states[s] != states[s - 2]:
            can_skip[s] = True

    idx_s = np.arange(n_s, dtype=np.int32)
    for t in range(1, t_len):
        prev = dp[t - 1]
        best_val = prev.copy()
        best_prev = idx_s.copy()

        # From s - 1
        cand1 = np.empty_like(prev)
        cand1[0] = neg_inf
        cand1[1:] = prev[:-1]
        better1 = cand1 > best_val
        best_val = np.where(better1, cand1, best_val)
        best_prev = np.where(better1, idx_s - 1, best_prev)

        # From s - 2 (when allowed)
        cand2 = np.full_like(prev, neg_inf)
        cand2[2:] = np.where(can_skip[2:], prev[:-2], neg_inf)
        better2 = cand2 > best_val
        best_val = np.where(better2, cand2, best_val)
        best_prev = np.where(better2, idx_s - 2, best_prev)

        dp[t] = best_val + emit[t]
        bp[t] = best_prev

    end_state = n_s - 1 if (n_s == 1 or dp[t_len - 1, n_s - 1] >= dp[t_len - 1, n_s - 2]) else (n_s - 2)
    if dp[t_len - 1, end_state] <= neg_inf * 0.5:
        return []

    path = np.empty(t_len, dtype=np.int32)
    cur = int(end_state)
    for t in range(t_len - 1, -1, -1):
        path[t] = cur
        cur = int(bp[t, cur])

    # Extract [start_frame, end_frame] for each token state (odd indices 1, 3, 5, ...)
    tok_frames: list[tuple[int, int]] = []
    for k in range(len(flat_tokens)):
        st_idx = 2 * k + 1
        hits = np.flatnonzero(path == st_idx)
        if hits.size > 0:
            tok_frames.append((int(hits[0]), int(hits[-1]) + 1))
        else:
            prev_end = tok_frames[-1][1] if tok_frames else 0
            tok_frames.append((prev_end, min(t_len, prev_end + 1)))

    out: list[dict[str, Any]] = []
    max_t = duration_s if duration_s > 0.0 else (t_len * frame_s)
    for (word_text, speaker), (s0, s1) in zip(tagged_words, word_token_spans):
        if s1 > s0:
            f_start = tok_frames[s0][0]
            f_end = tok_frames[s1 - 1][1]
        else:
            f_start = int(round((out[-1]["end"] / frame_s))) if out else 0
            f_end = min(t_len, f_start + 1)
        start_s = min(max_t, positions[min(t_len - 1, f_start)] * frame_s)
        end_s = min(max_t, (positions[min(t_len - 1, f_end - 1)] + 1) * frame_s)
        out.append({"word": word_text, "start": round(start_s, 3), "end": round(end_s, 3), "speaker": speaker})
    return out


@dataclass
class _DiarEncoderLayer:
    norm1_w: torch.Tensor
    norm1_b: torch.Tensor
    w_qkv_w: torch.Tensor
    out_proj_w: torch.Tensor
    out_proj_b: torch.Tensor
    norm2_w: torch.Tensor
    norm2_b: torch.Tensor
    ffn_0_w: torch.Tensor
    ffn_0_b: torch.Tensor
    ffn_3_w: torch.Tensor
    ffn_3_b: torch.Tensor


class _EmbeddedSortformerDiarizer:
    """Embedded Nemotron-3-Diarization Sortformer inside `ParallelExpertEncoderPT` (`perception.safetensors`)."""

    def __init__(
        self,
        *,
        pre_encode_w: torch.Tensor,
        embed_norm_w: torch.Tensor,
        embed_norm_b: torch.Tensor,
        layers: list[_DiarEncoderLayer],
        final_norm_w: torch.Tensor,
        final_norm_b: torch.Tensor,
        encoder_proj_w: torch.Tensor,
        encoder_proj_b: torch.Tensor,
        first_h2h_w: torch.Tensor,
        first_h2h_b: torch.Tensor,
        single_h2spks_w: torch.Tensor,
        single_h2spks_b: torch.Tensor,
        diar_norm_w: torch.Tensor,
        diar_norm_b: torch.Tensor,
        subpixel_w: Optional[torch.Tensor] = None,
        subpixel_b: Optional[torch.Tensor] = None,
        silence_embedding: Optional[torch.Tensor] = None,
        asr_d_model: int,
        subsampling_factor: int,
        spk_kernel_scale: float,
        n_heads: int = 8,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.pre_encode_w = pre_encode_w
        self.embed_norm_w = embed_norm_w
        self.embed_norm_b = embed_norm_b
        self.layers = layers
        self.final_norm_w = final_norm_w
        self.final_norm_b = final_norm_b
        self.encoder_proj_w = encoder_proj_w
        self.encoder_proj_b = encoder_proj_b
        self.first_h2h_w = first_h2h_w
        self.first_h2h_b = first_h2h_b
        self.single_h2spks_w = single_h2spks_w
        self.single_h2spks_b = single_h2spks_b
        self.diar_norm_w = diar_norm_w
        self.diar_norm_b = diar_norm_b
        self.subpixel_w = subpixel_w
        self.subpixel_b = subpixel_b
        self.silence_embedding = silence_embedding
        self.upsample_factor = (
            max(1, int(subpixel_w.shape[0]) // int(subpixel_w.shape[1]))
            if subpixel_w is not None and subpixel_w.ndim == 3 and int(subpixel_w.shape[1]) > 0
            else 1
        )
        self.d_model = int(pre_encode_w.shape[0])
        self.n_heads = int(n_heads)
        self.n_spk = int(diar_norm_w.shape[0])
        self.subsampling_factor = subsampling_factor
        self.spk_kernel_scale = float(spk_kernel_scale)
        self.device = device
        self.dtype = dtype
        self.diar_kernel = _build_sinusoid_speaker_kernel(self.n_spk, asr_d_model, device, dtype)
        hd = self.d_model // self.n_heads
        self._rope_cos, self._rope_sin = build_rope_cache(4096, hd, 10000.0, device, dtype=dtype)

    def tensor_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            (self, "pre_encode_w"), (self, "embed_norm_w"), (self, "embed_norm_b"),
            (self, "final_norm_w"), (self, "final_norm_b"),
            (self, "encoder_proj_w"), (self, "encoder_proj_b"),
            (self, "first_h2h_w"), (self, "first_h2h_b"),
            (self, "single_h2spks_w"), (self, "single_h2spks_b"),
            (self, "diar_norm_w"), (self, "diar_norm_b"),
            (self, "diar_kernel"), (self, "_rope_cos"), (self, "_rope_sin"),
        ]
        if self.subpixel_w is not None:
            refs.append((self, "subpixel_w"))
        if self.subpixel_b is not None:
            refs.append((self, "subpixel_b"))
        if self.silence_embedding is not None:
            refs.append((self, "silence_embedding"))
        for layer in self.layers:
            for attr in (
                "norm1_w", "norm1_b", "w_qkv_w", "out_proj_w", "out_proj_b",
                "norm2_w", "norm2_b", "ffn_0_w", "ffn_0_b", "ffn_3_w", "ffn_3_b",
            ):
                refs.append((layer, attr))
        return refs

    @torch.inference_mode()
    def pre_encode(self, raw_mel: torch.Tensor) -> torch.Tensor:
        t_frames, f_dim = raw_mel.shape
        sf = self.subsampling_factor
        pad_t = (sf - (t_frames % sf)) % sf
        mel = F.pad(raw_mel, (0, 0, 0, pad_t)) if pad_t > 0 else raw_mel
        t_sub = mel.shape[0] // sf
        return F.linear(mel.reshape(t_sub, sf * f_dim), self.pre_encode_w)

    def predict_frames(self, x: torch.Tensor) -> torch.Tensor:
        """Run Sortformer on stacked frames, retaining the native 10 ms output."""
        t_sub = x.shape[0]
        x = F.layer_norm(x, (self.d_model,), self.embed_norm_w, self.embed_norm_b)

        hd = self.d_model // self.n_heads
        if t_sub > self._rope_cos.shape[0]:
            self._rope_cos, self._rope_sin = build_rope_cache(t_sub + 256, hd, 10000.0, self.device, dtype=self.dtype)
        pos_ids = torch.arange(t_sub, device=self.device, dtype=torch.long)

        for layer in self.layers:
            h1 = F.layer_norm(x, (self.d_model,), layer.norm1_w, layer.norm1_b)
            qkv = F.linear(h1, layer.w_qkv_w).view(t_sub, 3, self.n_heads, hd)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            q, k = apply_neox_rope(q, k, self._rope_cos, self._rope_sin, pos_ids)
            attn = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
                is_causal=False,
            ).squeeze(0).transpose(0, 1).reshape(t_sub, self.d_model)
            x = x + F.linear(attn, layer.out_proj_w, layer.out_proj_b)
            h2 = F.layer_norm(x, (self.d_model,), layer.norm2_w, layer.norm2_b)
            x = x + F.linear(F.gelu(F.linear(h2, layer.ffn_0_w, layer.ffn_0_b)), layer.ffn_3_w, layer.ffn_3_b)

        enc = F.layer_norm(x, (self.d_model,), self.final_norm_w, self.final_norm_b)
        h = F.linear(enc, self.encoder_proj_w, self.encoder_proj_b)  # [T_sub, tf_d_model]
        if self.subpixel_w is not None and self.upsample_factor > 1:
            up = F.conv1d(h.transpose(0, 1).unsqueeze(0), self.subpixel_w, self.subpixel_b, padding=1)
            h = up.squeeze(0).transpose(0, 1).reshape(t_sub, self.upsample_factor, -1).reshape(t_sub * self.upsample_factor, -1)
        # Exact SortformerModules.forward_speaker_logits: ReLU -> first_hidden_to_hidden -> ReLU -> single_hidden_to_spks
        h = F.relu(h)
        h = F.relu(F.linear(h, self.first_h2h_w, self.first_h2h_b))
        return torch.sigmoid(F.linear(h, self.single_h2spks_w, self.single_h2spks_b))

    def downsample(self, probs: torch.Tensor) -> torch.Tensor:
        if self.upsample_factor > 1:
            # Exact SortformerModules.downsample_preds back to 80 ms ASR frame grid
            probs = (
                F.avg_pool1d(
                    probs.transpose(0, 1).unsqueeze(0),
                    kernel_size=self.upsample_factor,
                    stride=self.upsample_factor,
                    ceil_mode=True,
                    count_include_pad=False,
                )
                .squeeze(0)
                .transpose(0, 1)
            )
        return probs  # [T_sub, 8]

    def predict_probs(self, raw_mel: torch.Tensor) -> torch.Tensor:
        return self.downsample(self.predict_frames(self.pre_encode(raw_mel)))

    def speaker_cache(self, frames: torch.Tensor, probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Select representative pre-encoder frames for the next NeMo online window."""
        capacity = 188
        if len(frames) <= capacity:
            return frames, probs
        # The bundled Sortformer reserves one silence frame per speaker. Rank
        # speech by the probability that only the selected speaker is active.
        quota = capacity // self.n_spk - 1
        off = (1 - probs).clamp_min(0.25).log()
        scores = probs.clamp_min(0.25).log() - off + off.sum(1, keepdim=True) + math.log(2)
        scores.masked_fill_(probs <= 0.5, -torch.inf)
        scores.masked_fill_((scores <= 0) & ((scores > 0).sum(0) >= quota // 2), -torch.inf)
        scores[capacity:] += 0.05
        for rate, boost in ((0.75, 2), (1.5, 1)):
            indices = scores.topk(int(quota * rate), dim=0, sorted=False).indices
            scores.scatter_add_(0, indices, scores.new_full(indices.shape, boost * math.log(2)))
        ranked = F.pad(scores.float().T, (0, 1), value=torch.inf)
        values, indices = ranked.flatten().topk(capacity)
        # Preserve time order within each speaker and fill unused slots with silence.
        indices = indices.masked_fill(values == -torch.inf, ranked.numel()).sort().values
        selected = indices % ranked.shape[1]
        silent = ((selected == len(frames)) | (indices == ranked.numel()))[:, None]
        selected = selected.clamp_max(len(frames) - 1)
        silence = self.silence_embedding if self.silence_embedding is not None else frames.new_zeros(frames.shape[1])
        return torch.where(silent, silence, frames[selected]), probs[selected].masked_fill(silent, 0)

    def fuse(self, normalized_asr: torch.Tensor, spk_probs: torch.Tensor) -> torch.Tensor:
        t_asr = normalized_asr.shape[0]
        if spk_probs.shape[0] > t_asr:
            spk_probs = spk_probs[:t_asr]
        elif spk_probs.shape[0] < t_asr:
            pad_n = t_asr - spk_probs.shape[0]
            spk_probs = torch.cat((spk_probs, spk_probs[-1:].expand(pad_n, -1)), dim=0)
        spk_feats = (spk_probs > 0.5).to(normalized_asr.dtype)
        norm_targets = F.layer_norm(spk_feats, (self.n_spk,), self.diar_norm_w, self.diar_norm_b)
        infusion = torch.matmul(norm_targets, self.diar_kernel.to(norm_targets.dtype))
        return normalized_asr + self.spk_kernel_scale * infusion


class _CTCATimestampHead:
    """Native `model-ctc-bf16.safetensors` 2× upsample + 2-layer Transformer + CTC head (`40 ms` word alignment)."""

    def __init__(
        self,
        *,
        upsample_w: torch.Tensor,
        upsample_b: torch.Tensor,
        embed_norm_w: torch.Tensor,
        embed_norm_b: torch.Tensor,
        layers: list[_ASREncoderLayer],
        final_norm_w: torch.Tensor,
        final_norm_b: torch.Tensor,
        residual_scale: float,
        decoder_w: torch.Tensor,
        decoder_b: torch.Tensor,
        sp_model: Any,
        vocab: list[str],
        alignment_params: dict[str, Any],
        n_heads: int = 16,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.upsample_w = upsample_w
        self.upsample_b = upsample_b
        self.embed_norm_w = embed_norm_w
        self.embed_norm_b = embed_norm_b
        self.layers = layers
        self.final_norm_w = final_norm_w
        self.final_norm_b = final_norm_b
        self.residual_scale = float(residual_scale)
        self.decoder_w = decoder_w  # [23863, 1280, 1]
        self.decoder_b = decoder_b  # [23863]
        self.sp_model = sp_model
        self.alignment_params = alignment_params
        self.vocab = vocab
        self.vocab_map = {tok: idx for idx, tok in enumerate(vocab)}
        self.blank_id = int(decoder_w.shape[0]) - 1
        self.d_model = int(embed_norm_w.shape[0])
        self.n_heads = int(n_heads)
        self.rotary_dim = max(2, ((self.d_model // self.n_heads) // 2) // 2 * 2)
        self.device = device
        self.dtype = dtype
        self._rope_cos, self._rope_sin = build_rope_cache(8192, self.rotary_dim, 10000.0, device, dtype=dtype)

    def tensor_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            (self, "upsample_w"), (self, "upsample_b"),
            (self, "embed_norm_w"), (self, "embed_norm_b"),
            (self, "final_norm_w"), (self, "final_norm_b"),
            (self, "decoder_w"), (self, "decoder_b"),
            (self, "_rope_cos"), (self, "_rope_sin"),
        ]
        for layer in self.layers:
            refs.extend([
                (layer, "norm1_w"), (layer, "norm1_b"),
                (layer, "q_norm_w"), (layer, "q_norm_b"),
                (layer, "k_norm_w"), (layer, "k_norm_b"),
                (layer, "norm2_w"), (layer, "norm2_b"),
            ])
            refs.extend(layer.w_qkv.tensor_attrs())
            refs.extend(layer.out_proj.tensor_attrs())
            refs.extend(layer.ffn_0.tensor_attrs())
            refs.extend(layer.ffn_3.tensor_attrs())
        return refs

    def encode_word_tokens(self, word: str, *, character: bool = False) -> list[int]:
        if self.sp_model is not None:
            if character and len(word) == 1:
                piece = self.sp_model.piece_to_id(word)
                if piece != self.sp_model.unk_id() and 0 <= piece < self.blank_id:
                    return [piece]
            ids = list(self.sp_model.encode(word, out_type=int))
            if character:
                ids = [k for k in ids if self.sp_model.id_to_piece(k) != "▁"]
            if ids:
                return [i for i in ids if 0 <= i < self.blank_id]
        # Greedy subword lookup fallback using vocab_map
        clean = word.strip()
        if not clean:
            return []
        cand = "▁" + clean
        if cand in self.vocab_map:
            return [self.vocab_map[cand]]
        if clean in self.vocab_map:
            return [self.vocab_map[clean]]
        ids = []
        for ch in clean:
            if ch in self.vocab_map:
                ids.append(self.vocab_map[ch])
        return ids or [0]

    def align(self, logits, words, native_probs, frame_s, duration_s, character):
        params = self.alignment_params
        tokens = [self.encode_word_tokens(w, character=character) for w, _ in words]
        mapping = {}
        if params and native_probs is not None and len(native_probs):
            # The CTC grid is twice as dense as the ASR encoder output.
            x = np.linspace(0, len(native_probs) - 1, len(logits))
            activity = np.stack([np.interp(x, np.arange(len(track)), track) for track in native_probs.T], axis=1)
            mapping = _speaker_columns(
                logits, self.blank_id, tokens, words, activity, params.get("speaker_activity_threshold", 0.5)
            )
            aligned = []
            for tag, column in mapping.items():
                indices = [i for i, (_, speaker) in enumerate(words) if speaker == tag]
                aligned.extend(_ctc_viterbi_align_words(
                    logits, [words[i] for i in indices], [tokens[i] for i in indices],
                    blank_id=self.blank_id, frame_s=frame_s, duration_s=duration_s,
                    activity=activity[:, column], prior_weight=params.get("speaker_logprob_weight", 0.0),
                    support_threshold=params.get("support_activity_threshold", 0.0),
                ))
            if len(aligned) == len(words):
                return sorted(aligned, key=lambda row: row["start"]), mapping
        # Unattributed speech or insufficient active frames: retain the full transcript.
        return _ctc_viterbi_align_words(
            logits, words, tokens, blank_id=self.blank_id, frame_s=frame_s, duration_s=duration_s,
        ), mapping

    @torch.inference_mode()
    def compute_log_probs(self, enc_h: torch.Tensor) -> np.ndarray:
        """Compute `[2*T', 23863]` CTC log-probabilities (40 ms/frame) from `[T', 1280]` ASR encoder hidden states."""
        # enc_h: [T', 1280] -> [1, 1280, T']
        h_in = enc_h.to(device=self.device, dtype=self.dtype).transpose(0, 1).unsqueeze(0)
        up = F.conv_transpose1d(h_in, self.upsample_w, self.upsample_b, stride=2)  # [1, 1280, 2*T']
        x_up = up.squeeze(0).transpose(0, 1)  # [T2, 1280]
        t2 = x_up.shape[0]
        x = F.layer_norm(x_up, (self.d_model,), self.embed_norm_w, self.embed_norm_b)

        if t2 > self._rope_cos.shape[0]:
            self._rope_cos, self._rope_sin = build_rope_cache(t2 + 256, self.rotary_dim, 10000.0, self.device, dtype=self.dtype)
        pos_ids = torch.arange(t2, device=self.device, dtype=torch.long)
        nh = self.n_heads
        hd = self.d_model // nh
        for layer in self.layers:
            h1 = F.layer_norm(x, (self.d_model,), layer.norm1_w, layer.norm1_b)
            qkv = layer.w_qkv.forward(h1).view(t2, 3, nh, hd)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            q = F.layer_norm(q, (hd,), layer.q_norm_w, layer.q_norm_b)
            k = F.layer_norm(k, (hd,), layer.k_norm_w, layer.k_norm_b)
            q = apply_partial_rope(q, self._rope_cos, self._rope_sin, pos_ids, self.rotary_dim, interleaved=False)
            k = apply_partial_rope(k, self._rope_cos, self._rope_sin, pos_ids, self.rotary_dim, interleaved=False)
            attn = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
                is_causal=False,
            ).squeeze(0).transpose(0, 1).reshape(t2, self.d_model)
            x = x + layer.out_proj.forward(attn)
            h2 = F.layer_norm(x, (self.d_model,), layer.norm2_w, layer.norm2_b)
            x = x + layer.ffn_3.forward(F.gelu(layer.ffn_0.forward(h2)))

        tf_out = F.layer_norm(x, (self.d_model,), self.final_norm_w, self.final_norm_b)
        trunk = (x_up + self.residual_scale * tf_out).transpose(0, 1).unsqueeze(0)  # [1, 1280, T2]
        logits = F.conv1d(trunk, self.decoder_w, self.decoder_b).squeeze(0).transpose(0, 1)  # [T2, 23863]
        return F.log_softmax(logits.float(), dim=-1).cpu().numpy()


@dataclass
class _ASREncoderLayer:
    norm1_w: torch.Tensor
    norm1_b: torch.Tensor
    q_norm_w: torch.Tensor
    q_norm_b: torch.Tensor
    k_norm_w: torch.Tensor
    k_norm_b: torch.Tensor
    w_qkv: _QuantLinear
    out_proj: _QuantLinear
    norm2_w: torch.Tensor
    norm2_b: torch.Tensor
    ffn_0: _QuantLinear
    ffn_3: _QuantLinear


class _NemotronAudioPerception:
    """128-bin log-mel + 8× stacked TransformerEncoder (QK-norm, partial RoPE) + 2688-dim projector."""

    def __init__(
        self,
        cfg: NemotronTranscribeConfig,
        *,
        fb: torch.Tensor,
        window: torch.Tensor,
        pre_encode_w: torch.Tensor,
        embed_norm_w: torch.Tensor,
        embed_norm_b: torch.Tensor,
        layers: list[_ASREncoderLayer],
        final_norm_w: torch.Tensor,
        final_norm_b: torch.Tensor,
        asr_norm_w: torch.Tensor,
        asr_norm_b: torch.Tensor,
        proj_w: torch.Tensor,
        proj_b: torch.Tensor,
        diarizer: Optional[_EmbeddedSortformerDiarizer] = None,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.fb = fb  # [1, 128, 257]
        self.window = window  # [400]
        self.pre_encode_w = pre_encode_w  # [d_model, feat_in * subsampling_factor]
        self.embed_norm_w = embed_norm_w
        self.embed_norm_b = embed_norm_b
        self.layers = layers
        self.final_norm_w = final_norm_w
        self.final_norm_b = final_norm_b
        self.asr_norm_w = asr_norm_w
        self.asr_norm_b = asr_norm_b
        self.proj_w = proj_w
        self.proj_b = proj_b
        self.diarizer = diarizer

        head_dim = cfg.asr_d_model // cfg.asr_n_heads
        rotary_dim = max(2, int(round(head_dim * cfg.asr_rotary_fraction)) // 2 * 2)
        self.rotary_dim = rotary_dim
        self._rope_cos, self._rope_sin = build_rope_cache(4096, rotary_dim, cfg.asr_rope_base, device, dtype=dtype)

    def tensor_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            (self, "fb"),
            (self, "window"),
            (self, "pre_encode_w"),
            (self, "embed_norm_w"),
            (self, "embed_norm_b"),
            (self, "final_norm_w"),
            (self, "final_norm_b"),
            (self, "asr_norm_w"),
            (self, "asr_norm_b"),
            (self, "proj_w"),
            (self, "proj_b"),
            (self, "_rope_cos"),
            (self, "_rope_sin"),
        ]
        for layer in self.layers:
            refs.extend(
                [
                    (layer, "norm1_w"),
                    (layer, "norm1_b"),
                    (layer, "q_norm_w"),
                    (layer, "q_norm_b"),
                    (layer, "k_norm_w"),
                    (layer, "k_norm_b"),
                    (layer, "norm2_w"),
                    (layer, "norm2_b"),
                ]
            )
            refs.extend(layer.w_qkv.tensor_attrs())
            refs.extend(layer.out_proj.tensor_attrs())
            refs.extend(layer.ffn_0.tensor_attrs())
            refs.extend(layer.ffn_3.tensor_attrs())
        if self.diarizer is not None:
            refs.extend(self.diarizer.tensor_refs())
        return refs

    @torch.inference_mode()
    def _mel_spectrogram(self, samples: np.ndarray) -> torch.Tensor:
        """Exact NeMo `AudioToMelSpectrogramPreprocessor` / `FilterbankFeatures` (preemph=0.97, pad_mode='constant', log(mel + 2^-24))."""
        wav = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)).to(self.device)
        if wav.numel() > 1:
            wav = torch.cat((wav[:1], wav[1:] - 0.97 * wav[:-1]), dim=0)
        if wav.numel() < 400:
            wav = F.pad(wav, (0, 400 - wav.numel()))
        stft = torch.stft(
            wav,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self.window.float(),
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        power = stft.abs().pow(2.0)  # [257, T]
        mel = torch.matmul(self.fb[0].float(), power)  # [128, T]
        # NeMo excludes the final centered STFT frame from the valid length.
        return torch.log(mel[:, :-1] + (2.0 ** -24)).transpose(0, 1)

    @torch.inference_mode()
    def _asr_window(self, mel: torch.Tensor) -> torch.Tensor:
        t_frames, f_dim = mel.shape
        sf = self.cfg.asr_subsampling_factor
        pad_t = (sf - (t_frames % sf)) % sf
        if pad_t > 0:
            mel = F.pad(mel, (0, 0, 0, pad_t))
        t_sub = mel.shape[0] // sf
        stacked = mel.reshape(t_sub, sf * f_dim)
        x = F.linear(stacked, self.pre_encode_w)
        x = F.layer_norm(x, (self.cfg.asr_d_model,), self.embed_norm_w, self.embed_norm_b)

        if t_sub > self._rope_cos.shape[0]:
            self._rope_cos, self._rope_sin = build_rope_cache(
                t_sub + 256, self.rotary_dim, self.cfg.asr_rope_base, self.device, dtype=self.dtype
            )
        pos_ids = torch.arange(t_sub, device=self.device, dtype=torch.long)
        nh = self.cfg.asr_n_heads
        hd = self.cfg.asr_d_model // nh

        for layer in self.layers:
            h1 = F.layer_norm(x, (self.cfg.asr_d_model,), layer.norm1_w, layer.norm1_b)
            qkv = layer.w_qkv.forward(h1).view(t_sub, 3, nh, hd)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            q = F.layer_norm(q, (hd,), layer.q_norm_w, layer.q_norm_b)
            k = F.layer_norm(k, (hd,), layer.k_norm_w, layer.k_norm_b)
            q = apply_partial_rope(q, self._rope_cos, self._rope_sin, pos_ids, self.rotary_dim, interleaved=False)
            k = apply_partial_rope(k, self._rope_cos, self._rope_sin, pos_ids, self.rotary_dim, interleaved=False)
            attn = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
                is_causal=False,
            )
            attn = attn.squeeze(0).transpose(0, 1).reshape(t_sub, nh * hd)
            x = x + layer.out_proj.forward(attn)

            h2 = F.layer_norm(x, (self.cfg.asr_d_model,), layer.norm2_w, layer.norm2_b)
            x = x + layer.ffn_3.forward(F.gelu(layer.ffn_0.forward(h2)))

        return F.layer_norm(x, (self.cfg.asr_d_model,), self.final_norm_w, self.final_norm_b)

    @torch.inference_mode()
    def encode_waveform(self, samples: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, Optional[np.ndarray]]:
        # ParallelExpertEncoder normalizes once per recording. Its online
        # windows are measured in stacked frames, not waveform samples.
        raw = self._mel_spectrogram(samples)
        mel = (raw - raw.mean(0)) / (raw.std(0) + 1e-5) if len(raw) > 1 else raw
        mel = mel.to(self.dtype)
        sf = self.cfg.asr_subsampling_factor
        length = (len(raw) + sf - 1) // sf
        diar = self.diarizer
        enc_parts, spk_parts = [], []
        if diar is not None:
            stacked = diar.pre_encode(raw.to(self.dtype))
            cache = stacked[:0]
            cached_probs = stacked.new_empty((0, diar.n_spk))
        for start in range(0, length, 500):
            end = min(start + 500, length)
            lo, hi = max(0, start - 50), min(length, end + 50)
            encoded = self._asr_window(mel[lo * sf : hi * sf])
            enc_parts.append(encoded[start - lo : end - lo])
            if diar is not None:
                preds = diar.predict_frames(torch.cat((cache, stacked[lo:hi])))
                first = len(cache) + start - lo
                last = first + end - start
                up = diar.upsample_factor
                spk_parts.append(preds[first * up : last * up])
                if end < length:
                    current = diar.downsample(spk_parts[-1])
                    cache, cached_probs = diar.speaker_cache(
                        torch.cat((cache, stacked[start:end])), torch.cat((cached_probs, current))
                    )
        enc_h = torch.cat(enc_parts)
        normed = F.layer_norm(enc_h, (self.cfg.asr_d_model,), self.asr_norm_w, self.asr_norm_b)
        spk_probs_np = None
        if diar is not None:
            native = torch.cat(spk_parts)
            normed = diar.fuse(normed, diar.downsample(native))
            spk_probs_np = native[:len(raw)].float().cpu().numpy()
        return F.linear(normed, self.proj_w, self.proj_b), enc_h, spk_probs_np


# ---------------------------------------------------------------------------
# Nemotron-H Hybrid Backbone Layers (Mamba-2, NVFP4 MoE, NVFP4 GQA)
# ---------------------------------------------------------------------------


@dataclass
class _Mamba2LayerWeights:
    norm_w: torch.Tensor
    in_proj: _QuantLinear
    conv_w: torch.Tensor
    conv_b: Optional[torch.Tensor]
    A_log: torch.Tensor
    D: torch.Tensor
    dt_bias: torch.Tensor
    ssm_norm_w: torch.Tensor
    out_proj: _QuantLinear
    mamba_idx: int


@dataclass
class _MoELayerWeights:
    norm_w: torch.Tensor
    gate_w: torch.Tensor  # [E, H]
    e_score_bias: Optional[torch.Tensor]  # [E]
    experts_up: list[_QuantLinear]
    experts_down: list[_QuantLinear]
    shared_up: Optional[_QuantLinear] = None
    shared_down: Optional[_QuantLinear] = None
    # Stacked 3D NVFP4 expert tensors for fused Triton `nvfp4_relu2_moe_forward`
    up_packed: Optional[torch.Tensor] = None
    up_scale: Optional[torch.Tensor] = None
    up_global: Optional[torch.Tensor] = None
    up_input_scale: Optional[torch.Tensor] = None
    down_packed: Optional[torch.Tensor] = None
    down_scale: Optional[torch.Tensor] = None
    down_global: Optional[torch.Tensor] = None
    down_input_scale: Optional[torch.Tensor] = None


@dataclass
class _AttnLayerWeights:
    norm_w: torch.Tensor
    q_proj: _QuantLinear
    k_proj: _QuantLinear
    v_proj: _QuantLinear
    o_proj: _QuantLinear
    attn_idx: int


# ---------------------------------------------------------------------------
# NemotronTranscribeRunner (`ManagedModelRunner`)
# ---------------------------------------------------------------------------


class NemotronTranscribeRunner:
    """Zero-vLLM native `h3-serve` runner for Nemotron 3.5 Transcribe 30B-A4B NVFP4."""

    model_id: str = DEFAULT_NEMOTRON_TRANSCRIBE_MODEL_ID

    def __init__(
        self,
        cfg: NemotronTranscribeConfig,
        *,
        perception: _NemotronAudioPerception,
        embed_tokens_w: torch.Tensor,
        layers: list[Any],
        final_norm_w: torch.Tensor,
        lm_head_w: torch.Tensor,
        encode_fn: Callable[[str], list[int]],
        decode_fn: Callable[[list[int]], str],
        device: torch.device,
        dtype: torch.dtype,
        ctc_head: Optional[_CTCATimestampHead] = None,
        model_id: str = DEFAULT_NEMOTRON_TRANSCRIBE_MODEL_ID,
        capture_graphs: bool = True,
    ) -> None:
        self._capture_graphs_enabled = capture_graphs
        self.cfg = cfg
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.perception = perception
        self.ctc_head = ctc_head
        self.embed_tokens_w = embed_tokens_w
        self.layers = layers
        self.final_norm_w = final_norm_w
        self.lm_head_w = lm_head_w
        self.encode_fn = encode_fn
        self.decode_fn = decode_fn
        self._stop_token_ids: set[int] = {int(cfg.eos_token_id)}
        self._use_chat_template: bool = False
        for tok_str in ("<|im_end|>", "<|endoftext|>", "</s>"):
            ids = encode_fn(tok_str)
            if len(ids) == 1:
                self._stop_token_ids.add(int(ids[0]))
        if len(encode_fn("<|im_start|>")) == 1 and len(encode_fn("<|im_end|>")) == 1:
            self._use_chat_template = True

        self.num_attn_layers = sum(1 for l in layers if isinstance(l, _AttnLayerWeights))
        self.num_mamba_layers = sum(1 for l in layers if isinstance(l, _Mamba2LayerWeights))

        self.kv_pool = PagedKVPool(
            num_layers=self.num_attn_layers,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            max_streams=1,
            max_context_tokens=cfg.max_position_embeddings,
            initial_pages=min(256, (cfg.max_position_embeddings + 63) // 64),
            device=device,
            dtype=dtype,
        )
        self._conv_dim = cfg.mamba_d_inner + 2 * cfg.n_groups * cfg.ssm_state_size
        self._mamba_conv_states: list[torch.Tensor] = []
        self._mamba_ssm_states: list[torch.Tensor] = []
        self._alloc_mamba_states(device)
        self._rope_cos, self._rope_sin = build_rope_cache(
            cfg.max_position_embeddings, cfg.head_dim, cfg.rope_theta, device, dtype=dtype
        )

        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sleeping = False
        self._active_requests = 0
        self._total_transcriptions = 0
        self._graphs = TokenGraphs(self.kv_pool, position_dtype=torch.int32)

    def _capture_decoder(self) -> None:
        if not self._capture_graphs_enabled:
            return
        cfg = self.cfg
        if not supports_paged_decode_graph(self.device, cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads):
            return
        # The unpacked expert path iterates over data-dependent host indices.
        if any(isinstance(layer, _MoELayerWeights) and layer.up_packed is None for layer in self.layers):
            return
        try:
            self._graphs.capture_tokens((1,), lambda _: self._decode_forward)
        except RuntimeError:
            logging.getLogger(__name__).warning("Using eager Nemotron transcription", exc_info=True)
        finally:
            # Graph warmups must not become part of the first transcript.
            for state in self._mamba_conv_states + self._mamba_ssm_states:
                state.zero_()

    def _alloc_mamba_states(self, device: torch.device) -> None:
        self._mamba_conv_states = [
            torch.zeros((1, self._conv_dim, self.cfg.conv_kernel), dtype=self.dtype, device=device)
            for _ in range(self.num_mamba_layers)
        ]
        self._mamba_ssm_states = [
            torch.zeros(
                (1, self.cfg.mamba_num_heads, self.cfg.mamba_head_dim, self.cfg.ssm_state_size),
                dtype=torch.float32,
                device=device,
            )
            for _ in range(self.num_mamba_layers)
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
        # ~20 GB NVFP4/FP8 weights + ~2 GiB perception + ~0.5 GiB KV/Mamba states
        return 24.0 * 1024.0

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "active_requests": int(self._active_requests),
                "total_transcriptions": int(self._total_transcriptions),
                "kv_pages_allocated": int(self.kv_pool.num_pages),
                "mamba_layers": int(self.num_mamba_layers),
                "attn_layers": int(self.num_attn_layers),
                "has_diarizer": bool(self.perception.diarizer is not None),
                "has_ctc_head": bool(self.ctc_head is not None),
            }

    def weight_refs(self) -> list[tuple[Any, str]]:
        refs = self.perception.tensor_refs()
        if self.ctc_head is not None:
            refs.extend(self.ctc_head.tensor_refs())
        refs.extend(
            [
                (self, "embed_tokens_w"),
                (self, "final_norm_w"),
                (self, "lm_head_w"),
                (self, "_rope_cos"),
                (self, "_rope_sin"),
            ]
        )
        for layer in self.layers:
            refs.append((layer, "norm_w"))
            if isinstance(layer, _Mamba2LayerWeights):
                refs.extend(layer.in_proj.tensor_attrs())
                refs.extend(layer.out_proj.tensor_attrs())
                refs.extend([(layer, "conv_w"), (layer, "A_log"), (layer, "D"), (layer, "dt_bias"), (layer, "ssm_norm_w")])
                if layer.conv_b is not None:
                    refs.append((layer, "conv_b"))
            elif isinstance(layer, _MoELayerWeights):
                refs.append((layer, "gate_w"))
                if layer.e_score_bias is not None:
                    refs.append((layer, "e_score_bias"))
                if layer.up_packed is not None:
                    refs.extend(
                        [
                            (layer, "up_packed"),
                            (layer, "up_scale"),
                            (layer, "up_global"),
                            (layer, "down_packed"),
                            (layer, "down_scale"),
                            (layer, "down_global"),
                        ]
                    )
                    if layer.up_input_scale is not None:
                        refs.append((layer, "up_input_scale"))
                    if layer.down_input_scale is not None:
                        refs.append((layer, "down_input_scale"))
                for ql in layer.experts_up:
                    refs.extend(ql.tensor_attrs())
                for ql in layer.experts_down:
                    refs.extend(ql.tensor_attrs())
                if layer.shared_up is not None:
                    refs.extend(layer.shared_up.tensor_attrs())
                if layer.shared_down is not None:
                    refs.extend(layer.shared_down.tensor_attrs())
            elif isinstance(layer, _AttnLayerWeights):
                for ql in (layer.q_proj, layer.k_proj, layer.v_proj, layer.o_proj):
                    refs.extend(ql.tensor_attrs())
        return refs

    def sleep(self) -> None:
        with self._lock:
            if self._sleeping:
                return
            self._graphs.clear()
            offload_tensor_refs_to_pinned_cpu(self.weight_refs(), self.device)
            self.kv_pool.drop_all()
            self._mamba_conv_states.clear()
            self._mamba_ssm_states.clear()
            cuda_sync_and_empty_cache(self.device)
            with self._state_lock:
                self._sleeping = True

    def wake_up(self) -> None:
        with self._lock:
            if not self._sleeping:
                return
            restore_tensor_refs_to_device(self.weight_refs(), self.device)
            self.kv_pool.restore_initial(self.device)
            self._alloc_mamba_states(self.device)
            self._capture_decoder()
            cuda_sync(self.device)
            with self._state_lock:
                self._sleeping = False

    def stop(self) -> None:
        with self._lock:
            self._graphs.clear()
            self.kv_pool.drop_all()
            self._mamba_conv_states.clear()
            self._mamba_ssm_states.clear()
            cuda_sync_and_empty_cache(self.device)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        model_id: str = DEFAULT_NEMOTRON_TRANSCRIBE_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        capture_graphs: bool = True,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "NemotronTranscribeRunner":
        dev = torch.device(device)
        dt = dtype if dtype is not None else (torch.bfloat16 if dev.type == "cuda" else torch.float32)
        root = Path(model_dir).resolve()
        cfg = NemotronTranscribeConfig.from_dir(root)
        top_cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        encode_fn, decode_fn = load_hf_tokenizer(root, skip_special_tokens=False)

        stamp(f"Loading Nemotron 3.5 Transcribe ({root.name}) onto {dev}")
        ctc_files = sorted(root.glob("model-ctc-*.safetensors"))
        ctc_tensors: dict[str, torch.Tensor] = {}
        with PinnedBulkLoader(dev) as bulk:
            tensors: dict[str, torch.Tensor] = {}
            shard_files = sorted(
                p for p in root.glob("*.safetensors")
                if not p.name.startswith("model-mtp-") and not p.name.startswith("model-ctc-")
            )
            if not shard_files:
                raise FileNotFoundError(f"No Nemotron safetensors shards found in {root}")
            bulk.preload_headers(shard_files + ctc_files)
            for sf in shard_files:
                _, hdr, _ = bulk.read_header(sf)
                sd, _ = bulk.load_tensors_to_device(sf, list(hdr.keys()))
                tensors.update(sd)
            for cf in ctc_files:
                _, hdr, _ = bulk.read_header(cf)
                sd, _ = bulk.load_tensors_to_device(cf, list(hdr.keys()))
                ctc_tensors.update(sd)

        def _take(name: str, cast_dt: torch.dtype | None = dt) -> torch.Tensor:
            t = tensors.pop(name)
            if cast_dt is not None and t.is_floating_point():
                return t.to(device=dev, dtype=cast_dt)
            return t.to(device=dev)

        # 1. Audio Perception (ASR Encoder + optional Embedded Sortformer Diarizer)
        asr_layers: list[_ASREncoderLayer] = []
        for li in range(cfg.asr_n_layers):
            p = f"perception.encoder.asr_encoder.layers.{li}"
            asr_layers.append(
                _ASREncoderLayer(
                    norm1_w=_take(f"{p}.norm1.weight"),
                    norm1_b=_take(f"{p}.norm1.bias"),
                    q_norm_w=_take(f"{p}.attn.q_norm.weight"),
                    q_norm_b=_take(f"{p}.attn.q_norm.bias"),
                    k_norm_w=_take(f"{p}.attn.k_norm.weight"),
                    k_norm_b=_take(f"{p}.attn.k_norm.bias"),
                    w_qkv=_QuantLinear.take(tensors, f"{p}.attn.w_qkv", dev, dt),
                    out_proj=_QuantLinear.take(tensors, f"{p}.attn.out_proj", dev, dt),
                    norm2_w=_take(f"{p}.norm2.weight"),
                    norm2_b=_take(f"{p}.norm2.bias"),
                    ffn_0=_QuantLinear.take(tensors, f"{p}.ffn.net.0", dev, dt),
                    ffn_3=_QuantLinear.take(tensors, f"{p}.ffn.net.3", dev, dt),
                )
            )

        diarizer: Optional[_EmbeddedSortformerDiarizer] = None
        diar_prefix = "perception.encoder.diarization_model"
        if f"{diar_prefix}.encoder.pre_encode.proj.weight" in tensors:
            diar_layer_indices: list[int] = []
            for k in tensors:
                if k.startswith(f"{diar_prefix}.encoder.layers.") and k.endswith(".norm1.weight"):
                    parts = k.split(".")
                    # perception.encoder.diarization_model.encoder.layers.<idx>.norm1.weight
                    diar_layer_indices.append(int(parts[5]))
            diar_layer_indices.sort()
            diar_layers: list[_DiarEncoderLayer] = []
            for li in diar_layer_indices:
                dp = f"{diar_prefix}.encoder.layers.{li}"
                diar_layers.append(
                    _DiarEncoderLayer(
                        norm1_w=_take(f"{dp}.norm1.weight"),
                        norm1_b=_take(f"{dp}.norm1.bias"),
                        w_qkv_w=_take(f"{dp}.attn.w_qkv.weight"),
                        out_proj_w=_take(f"{dp}.attn.out_proj.weight"),
                        out_proj_b=_take(f"{dp}.attn.out_proj.bias"),
                        norm2_w=_take(f"{dp}.norm2.weight"),
                        norm2_b=_take(f"{dp}.norm2.bias"),
                        ffn_0_w=_take(f"{dp}.ffn.net.0.weight"),
                        ffn_0_b=_take(f"{dp}.ffn.net.0.bias"),
                        ffn_3_w=_take(f"{dp}.ffn.net.3.weight"),
                        ffn_3_b=_take(f"{dp}.ffn.net.3.bias"),
                    )
                )
            pe_cfg = top_cfg.get("pe_encoder_config") or {}
            perc_enc_cfg = top_cfg.get("perception", {}).get("encoder", {})
            diar_enc_cfg = (
                pe_cfg.get("diarization_model_cfg", {}).get("encoder", {})
                or perc_enc_cfg.get("diarization_model", {}).get("encoder", {})
            )
            diar_pre_w = _take(f"{diar_prefix}.encoder.pre_encode.proj.weight")
            diar_d = int(diar_pre_w.shape[0])
            diar_n_heads = int(diar_enc_cfg.get("n_heads", 8 if diar_d >= 64 else max(1, diar_d // 8)))
            spk_kernel_scale = float(
                pe_cfg.get("spk_kernel_scale", perc_enc_cfg.get("spk_kernel_scale", top_cfg.get("spk_kernel_scale", 1.0)))
            )
            subpixel_w = (
                _take(f"{diar_prefix}.sortformer_modules.subpixel_upsample.weight")
                if f"{diar_prefix}.sortformer_modules.subpixel_upsample.weight" in tensors
                else None
            )
            subpixel_b = (
                _take(f"{diar_prefix}.sortformer_modules.subpixel_upsample.bias")
                if f"{diar_prefix}.sortformer_modules.subpixel_upsample.bias" in tensors
                else None
            )
            diarizer = _EmbeddedSortformerDiarizer(
                pre_encode_w=diar_pre_w,
                embed_norm_w=_take(f"{diar_prefix}.encoder.embed_norm.weight"),
                embed_norm_b=_take(f"{diar_prefix}.encoder.embed_norm.bias"),
                layers=diar_layers,
                final_norm_w=_take(f"{diar_prefix}.encoder.final_norm.weight"),
                final_norm_b=_take(f"{diar_prefix}.encoder.final_norm.bias"),
                encoder_proj_w=_take(f"{diar_prefix}.sortformer_modules.encoder_proj.weight"),
                encoder_proj_b=_take(f"{diar_prefix}.sortformer_modules.encoder_proj.bias"),
                first_h2h_w=_take(f"{diar_prefix}.sortformer_modules.first_hidden_to_hidden.weight"),
                first_h2h_b=_take(f"{diar_prefix}.sortformer_modules.first_hidden_to_hidden.bias"),
                single_h2spks_w=_take(f"{diar_prefix}.sortformer_modules.single_hidden_to_spks.weight"),
                single_h2spks_b=_take(f"{diar_prefix}.sortformer_modules.single_hidden_to_spks.bias"),
                diar_norm_w=_take("perception.encoder.diar_norm.weight"),
                diar_norm_b=_take("perception.encoder.diar_norm.bias"),
                subpixel_w=subpixel_w,
                subpixel_b=subpixel_b,
                silence_embedding=(
                    _take(f"{diar_prefix}.sortformer_modules.learnable_sil_emb")
                    if f"{diar_prefix}.sortformer_modules.learnable_sil_emb" in tensors else None
                ),
                asr_d_model=cfg.asr_d_model,
                subsampling_factor=cfg.asr_subsampling_factor,
                spk_kernel_scale=spk_kernel_scale,
                n_heads=diar_n_heads,
                device=dev,
                dtype=dt,
            )

        perception = _NemotronAudioPerception(
            cfg,
            fb=_take("perception.preprocessor.featurizer.fb", torch.float32),
            window=_take("perception.preprocessor.featurizer.window", torch.float32),
            pre_encode_w=_take("perception.encoder.asr_encoder.pre_encode.proj.weight"),
            embed_norm_w=_take("perception.encoder.asr_encoder.embed_norm.weight"),
            embed_norm_b=_take("perception.encoder.asr_encoder.embed_norm.bias"),
            layers=asr_layers,
            final_norm_w=_take("perception.encoder.asr_encoder.final_norm.weight"),
            final_norm_b=_take("perception.encoder.asr_encoder.final_norm.bias"),
            asr_norm_w=_take("perception.encoder.asr_norm.weight"),
            asr_norm_b=_take("perception.encoder.asr_norm.bias"),
            proj_w=_take("perception.proj.weight"),
            proj_b=_take("perception.proj.bias"),
            diarizer=diarizer,
            device=dev,
            dtype=dt,
        )

        # 1b. Optional 40 ms CTC Timestamp Head (`model-ctc-bf16.safetensors`)
        ctc_head: Optional[_CTCATimestampHead] = None
        ctc_prefix = "ctc_timestamp.decoder"
        if f"{ctc_prefix}.upsample.weight" in ctc_tensors:
            def _take_ctc(name: str, cast_dt: torch.dtype | None = dt) -> torch.Tensor:
                t = ctc_tensors.pop(name)
                if cast_dt is not None and t.is_floating_point():
                    return t.to(device=dev, dtype=cast_dt)
                return t.to(device=dev)

            ctc_layer_indices: list[int] = []
            for k in ctc_tensors:
                if k.startswith(f"{ctc_prefix}.transformer.layers.") and k.endswith(".norm1.weight"):
                    ctc_layer_indices.append(int(k.split(".")[4]))
            ctc_layer_indices.sort()
            ctc_layers: list[_ASREncoderLayer] = []
            for li in ctc_layer_indices:
                cp = f"{ctc_prefix}.transformer.layers.{li}"
                ctc_layers.append(
                    _ASREncoderLayer(
                        norm1_w=_take_ctc(f"{cp}.norm1.weight"),
                        norm1_b=_take_ctc(f"{cp}.norm1.bias"),
                        q_norm_w=_take_ctc(f"{cp}.attn.q_norm.weight"),
                        q_norm_b=_take_ctc(f"{cp}.attn.q_norm.bias"),
                        k_norm_w=_take_ctc(f"{cp}.attn.k_norm.weight"),
                        k_norm_b=_take_ctc(f"{cp}.attn.k_norm.bias"),
                        w_qkv=_QuantLinear.take(ctc_tensors, f"{cp}.attn.w_qkv", dev, dt),
                        out_proj=_QuantLinear.take(ctc_tensors, f"{cp}.attn.out_proj", dev, dt),
                        norm2_w=_take_ctc(f"{cp}.norm2.weight"),
                        norm2_b=_take_ctc(f"{cp}.norm2.bias"),
                        ffn_0=_QuantLinear.take(ctc_tensors, f"{cp}.ffn.net.0", dev, dt),
                        ffn_3=_QuantLinear.take(ctc_tensors, f"{cp}.ffn.net.3", dev, dt),
                    )
                )
            sp_model: Any = None
            proto_t = ctc_tensors.pop("ctc_timestamp.tokenizer.model_proto", None)
            if proto_t is not None:
                try:
                    import sentencepiece as spm  # type: ignore[import-untyped]

                    sp = spm.SentencePieceProcessor()
                    sp.load_from_serialized_proto(bytes(proto_t.detach().cpu().numpy().tobytes()))
                    sp_model = sp
                except Exception:
                    sp_model = None
            ctc_cfg = top_cfg.get("ctc_timestamps", {}).get("decoder_config", {})
            ctc_vocab = list(ctc_cfg.get("vocabulary") or [])
            res_scale_t = ctc_tensors.pop(f"{ctc_prefix}.residual_scale", None)
            res_scale = float(res_scale_t.detach().float().item()) if res_scale_t is not None else 0.1
            ctc_embed_norm_w = _take_ctc(f"{ctc_prefix}.transformer.embed_norm.weight")
            ctc_d = int(ctc_embed_norm_w.shape[0])
            ctc_n_heads = int(
                ctc_cfg.get("transformer", {}).get("n_heads", 16 if ctc_d >= 128 else max(1, ctc_d // 16))
            )
            ctc_head = _CTCATimestampHead(
                upsample_w=_take_ctc(f"{ctc_prefix}.upsample.weight"),
                upsample_b=_take_ctc(f"{ctc_prefix}.upsample.bias"),
                embed_norm_w=ctc_embed_norm_w,
                embed_norm_b=_take_ctc(f"{ctc_prefix}.transformer.embed_norm.bias"),
                layers=ctc_layers,
                final_norm_w=_take_ctc(f"{ctc_prefix}.transformer.final_norm.weight"),
                final_norm_b=_take_ctc(f"{ctc_prefix}.transformer.final_norm.bias"),
                residual_scale=res_scale,
                decoder_w=_take_ctc(f"{ctc_prefix}.decoder_layers.0.weight"),
                decoder_b=_take_ctc(f"{ctc_prefix}.decoder_layers.0.bias"),
                sp_model=sp_model,
                vocab=ctc_vocab,
                alignment_params=top_cfg.get("ctc_timestamps", {}).get("alignment_config", {}).get("parameters", {}),
                n_heads=ctc_n_heads,
                device=dev,
                dtype=dt,
            )
        ctc_tensors.clear()

        # 2. Nemotron-H Hybrid Backbone
        embed_tokens_w = _take("backbone.embeddings.weight")
        final_norm_w = _take("backbone.norm_f.weight") if "backbone.norm_f.weight" in tensors else _take("backbone.norm.weight")
        lm_head_w = _take("lm_head.weight") if "lm_head.weight" in tensors else embed_tokens_w

        layers: list[Any] = []
        mamba_idx = 0
        attn_idx = 0
        for li, btype in enumerate(cfg.layers_block_type):
            p = f"backbone.layers.{li}"
            norm_w = _take(f"{p}.norm.weight")
            if btype == "mamba":
                layers.append(
                    _Mamba2LayerWeights(
                        norm_w=norm_w,
                        in_proj=_QuantLinear.take(tensors, f"{p}.mixer.in_proj", dev, dt),
                        conv_w=_take(f"{p}.mixer.conv1d.weight"),
                        conv_b=_take(f"{p}.mixer.conv1d.bias") if f"{p}.mixer.conv1d.bias" in tensors else None,
                        A_log=_take(f"{p}.mixer.A_log", torch.float32),
                        D=_take(f"{p}.mixer.D", torch.float32),
                        dt_bias=_take(f"{p}.mixer.dt_bias", torch.float32),
                        ssm_norm_w=_take(f"{p}.mixer.norm.weight"),
                        out_proj=_QuantLinear.take(tensors, f"{p}.mixer.out_proj", dev, dt),
                        mamba_idx=mamba_idx,
                    )
                )
                mamba_idx += 1
            elif btype == "moe":
                gate_w = _take(f"{p}.mixer.gate.weight")
                e_bias = (
                    _take(f"{p}.mixer.gate.e_score_correction_bias", torch.float32)
                    if f"{p}.mixer.gate.e_score_correction_bias" in tensors
                    else None
                )
                ex_up = [_QuantLinear.take(tensors, f"{p}.mixer.experts.{e}.up_proj", dev, dt) for e in range(cfg.n_routed_experts)]
                ex_down = [_QuantLinear.take(tensors, f"{p}.mixer.experts.{e}.down_proj", dev, dt) for e in range(cfg.n_routed_experts)]
                sh_up = (
                    _QuantLinear.take(tensors, f"{p}.mixer.shared_experts.up_proj", dev, dt)
                    if cfg.n_shared_experts > 0 and f"{p}.mixer.shared_experts.up_proj.weight" in tensors
                    else None
                )
                sh_down = (
                    _QuantLinear.take(tensors, f"{p}.mixer.shared_experts.down_proj", dev, dt)
                    if cfg.n_shared_experts > 0 and f"{p}.mixer.shared_experts.down_proj.weight" in tensors
                    else None
                )
                all_nvfp4 = (
                    bool(ex_up)
                    and all(q.quant_kind == "nvfp4" for q in ex_up)
                    and all(q.quant_kind == "nvfp4" for q in ex_down)
                )
                if all_nvfp4:
                    up_packed = torch.stack([q.weight for q in ex_up], dim=0).contiguous()
                    up_scale = torch.stack([q.weight_scale for q in ex_up], dim=0).contiguous()  # type: ignore[arg-type]
                    up_global = torch.stack([q.weight_scale_2.reshape(()) for q in ex_up], dim=0).contiguous()  # type: ignore[union-attr]
                    up_in_scale = (
                        torch.stack([q.input_scale.reshape(()) for q in ex_up], dim=0).contiguous()  # type: ignore[union-attr]
                        if all(q.input_scale is not None for q in ex_up)
                        else None
                    )
                    down_packed = torch.stack([q.weight for q in ex_down], dim=0).contiguous()
                    down_scale = torch.stack([q.weight_scale for q in ex_down], dim=0).contiguous()  # type: ignore[arg-type]
                    down_global = torch.stack([q.weight_scale_2.reshape(()) for q in ex_down], dim=0).contiguous()  # type: ignore[union-attr]
                    down_in_scale = (
                        torch.stack([q.input_scale.reshape(()) for q in ex_down], dim=0).contiguous()  # type: ignore[union-attr]
                        if all(q.input_scale is not None for q in ex_down)
                        else None
                    )
                    ex_up = []
                    ex_down = []
                else:
                    up_packed = up_scale = up_global = up_in_scale = None
                    down_packed = down_scale = down_global = down_in_scale = None
                layers.append(
                    _MoELayerWeights(
                        norm_w=norm_w,
                        gate_w=gate_w,
                        e_score_bias=e_bias,
                        experts_up=ex_up,
                        experts_down=ex_down,
                        shared_up=sh_up,
                        shared_down=sh_down,
                        up_packed=up_packed,
                        up_scale=up_scale,
                        up_global=up_global,
                        up_input_scale=up_in_scale,
                        down_packed=down_packed,
                        down_scale=down_scale,
                        down_global=down_global,
                        down_input_scale=down_in_scale,
                    )
                )
            elif btype == "attention":
                layers.append(
                    _AttnLayerWeights(
                        norm_w=norm_w,
                        q_proj=_QuantLinear.take(tensors, f"{p}.mixer.q_proj", dev, dt),
                        k_proj=_QuantLinear.take(tensors, f"{p}.mixer.k_proj", dev, dt),
                        v_proj=_QuantLinear.take(tensors, f"{p}.mixer.v_proj", dev, dt),
                        o_proj=_QuantLinear.take(tensors, f"{p}.mixer.o_proj", dev, dt),
                        attn_idx=attn_idx,
                    )
                )
                attn_idx += 1
            else:
                raise ValueError(f"Unsupported Nemotron-H layer block type: {btype!r}")
        tensors.clear()

        runner = cls(
            cfg,
            perception=perception,
            embed_tokens_w=embed_tokens_w,
            layers=layers,
            final_norm_w=final_norm_w,
            lm_head_w=lm_head_w,
            encode_fn=encode_fn,
            decode_fn=decode_fn,
            device=dev,
            dtype=dt,
            ctc_head=ctc_head,
            model_id=model_id,
            capture_graphs=capture_graphs,
        )
        runner._capture_decoder()
        return runner

    # ------------------------------------------------------------------
    # Backbone Forward (Prefill + Decode)
    # ------------------------------------------------------------------

    def _moe_forward(self, x: torch.Tensor, layer: _MoELayerWeights) -> torch.Tensor:
        """Nemotron-H ReLU² MoE (`sigmoid` + `e_score_correction_bias`, `routed_scaling_factor=2.5`)."""
        n_tok, _ = x.shape
        logits = F.linear(x.float(), layer.gate_w.float())
        scores = torch.sigmoid(logits)
        sel_scores = scores + layer.e_score_bias.unsqueeze(0) if layer.e_score_bias is not None else scores
        _, topk_idx = torch.topk(sel_scores, k=self.cfg.num_experts_per_tok, dim=-1, sorted=False)
        topk_w = scores.gather(-1, topk_idx)
        if self.cfg.norm_topk_prob:
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
        topk_w = (topk_w * self.cfg.routed_scaling_factor).to(x.dtype)

        if layer.up_packed is not None:
            assert (
                layer.up_scale is not None
                and layer.up_global is not None
                and layer.down_packed is not None
                and layer.down_scale is not None
                and layer.down_global is not None
            )
            y = nvfp4_relu2_moe_forward(
                x,
                topk_idx.to(torch.int32),
                topk_w,
                layer.up_packed,
                layer.up_scale,
                layer.up_global,
                layer.down_packed,
                layer.down_scale,
                layer.down_global,
                up_input_scale=layer.up_input_scale,
                down_input_scale=layer.down_input_scale,
            )
        else:
            y = torch.zeros_like(x)
            flat_idx = topk_idx.reshape(-1)
            flat_w = topk_w.reshape(-1)
            tok_ids = torch.arange(n_tok, device=x.device).repeat_interleave(self.cfg.num_experts_per_tok)
            order = torch.argsort(flat_idx)
            sorted_exp = flat_idx[order]
            sorted_tok = tok_ids[order]
            sorted_w = flat_w[order]
            unique_exps, counts = torch.unique_consecutive(sorted_exp, return_counts=True)
            offset = 0
            for exp_id_t, cnt_t in zip(unique_exps.tolist(), counts.tolist()):
                sl = slice(offset, offset + cnt_t)
                offset += cnt_t
                t_idx = sorted_tok[sl]
                inp = x.index_select(0, t_idx)
                act = F.relu(layer.experts_up[exp_id_t].forward(inp)).square()
                out_e = layer.experts_down[exp_id_t].forward(act)
                y.index_add_(0, t_idx, out_e * sorted_w[sl].unsqueeze(-1))

        if layer.shared_up is not None and layer.shared_down is not None:
            s_act = F.relu(layer.shared_up.forward(x)).square()
            y = y + layer.shared_down.forward(s_act)
        return y

    @torch.inference_mode()
    def _prefill(self, embeds: torch.Tensor, slot: int = 0) -> torch.Tensor:
        seq_len, _ = embeds.shape
        hq = self.cfg.num_attention_heads
        hk = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim
        d_inner = self.cfg.mamba_d_inner
        conv_dim = self._conv_dim

        if self.num_attn_layers > 0:
            self.kv_pool.require_slot_tokens(slot, seq_len)
            slot_pages = self.kv_pool.block_table[slot]
        pos_ids = torch.arange(seq_len, device=self.device, dtype=torch.long)

        h = embeds
        for layer in self.layers:
            normed = qwen3_rms_norm(h, layer.norm_w, self.cfg.norm_eps)
            if isinstance(layer, _Mamba2LayerWeights):
                proj = layer.in_proj.forward(normed)  # [S, d_inner + conv_dim + mamba_num_heads]
                z = proj[:, :d_inner]
                xbc = proj[:, d_inner : d_inner + conv_dim]
                dt = proj[:, d_inner + conv_dim :]
                out = mamba2_ssd_prefill(
                    xbc,
                    z,
                    dt,
                    layer.conv_w,
                    layer.conv_b,
                    layer.A_log,
                    layer.D,
                    layer.dt_bias,
                    layer.ssm_norm_w,
                    self._mamba_conv_states[layer.mamba_idx],
                    self._mamba_ssm_states[layer.mamba_idx],
                    slot,
                    n_heads=self.cfg.mamba_num_heads,
                    head_dim=self.cfg.mamba_head_dim,
                    state_size=self.cfg.ssm_state_size,
                    n_groups=self.cfg.n_groups,
                    chunk_size=self.cfg.chunk_size,
                    time_step_min=self.cfg.time_step_min,
                    time_step_max=self.cfg.time_step_max,
                    eps=self.cfg.norm_eps,
                )
                h = h + layer.out_proj.forward(out)
            elif isinstance(layer, _MoELayerWeights):
                h = h + self._moe_forward(normed, layer)
            elif isinstance(layer, _AttnLayerWeights):
                # Nemotron-H attention is NoPE (no rotary positional embedding; Mamba-2 provides position).
                q = layer.q_proj.forward(normed).view(seq_len, hq, hd)
                k = layer.k_proj.forward(normed).view(seq_len, hk, hd)
                v = layer.v_proj.forward(normed).view(seq_len, hk, hd)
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
                )
                h = h + layer.o_proj.forward(attn.squeeze(0).transpose(0, 1).reshape(seq_len, hq * hd))

        last_h = qwen3_rms_norm(h[-1:], self.final_norm_w, self.cfg.norm_eps)
        return F.linear(last_h, self.lm_head_w).squeeze(0).float()

    @torch.inference_mode()
    def _decode_step(self, token_id: int, pos: int, slot: int = 0) -> torch.Tensor:
        if self.num_attn_layers > 0:
            self.kv_pool.require_slot_tokens(slot, pos + 1)
        return self._graphs.run([token_id], [slot], [pos], [pos + 1], self._decode_forward)[0]

    def _decode_forward(
        self, tok_t: torch.Tensor, active_slots: torch.Tensor, positions: torch.Tensor, seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        hq = self.cfg.num_attention_heads
        hk = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim
        d_inner = self.cfg.mamba_d_inner
        conv_dim = self._conv_dim

        h = F.embedding(tok_t, self.embed_tokens_w)  # [1, H]

        for layer in self.layers:
            normed = qwen3_rms_norm(h, layer.norm_w, self.cfg.norm_eps)
            if isinstance(layer, _Mamba2LayerWeights):
                proj = layer.in_proj.forward(normed)
                z = proj[:, :d_inner]
                xbc = proj[:, d_inner : d_inner + conv_dim]
                dt = proj[:, d_inner + conv_dim :]
                out = mamba2_ssm_decode_step(
                    xbc,
                    z,
                    dt,
                    layer.conv_w,
                    layer.conv_b,
                    layer.A_log,
                    layer.D,
                    layer.dt_bias,
                    layer.ssm_norm_w,
                    self._mamba_conv_states[layer.mamba_idx],
                    self._mamba_ssm_states[layer.mamba_idx],
                    active_slots,
                    n_heads=self.cfg.mamba_num_heads,
                    head_dim=self.cfg.mamba_head_dim,
                    state_size=self.cfg.ssm_state_size,
                    n_groups=self.cfg.n_groups,
                    time_step_min=self.cfg.time_step_min,
                    time_step_max=self.cfg.time_step_max,
                    eps=self.cfg.norm_eps,
                )
                h = h + layer.out_proj.forward(out)
            elif isinstance(layer, _MoELayerWeights):
                h = h + self._moe_forward(normed, layer)
            elif isinstance(layer, _AttnLayerWeights):
                # Nemotron-H attention is NoPE (no rotary positional embedding).
                q = layer.q_proj.forward(normed).view(1, hq, hd)
                k = layer.k_proj.forward(normed).view(1, hk, hd)
                v = layer.v_proj.forward(normed).view(1, hk, hd)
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
                ).reshape(1, hq * hd)
                h = h + layer.o_proj.forward(attn)

        last_h = qwen3_rms_norm(h, self.final_norm_w, self.cfg.norm_eps)
        return F.linear(last_h, self.lm_head_w).float()

    # ------------------------------------------------------------------
    # Transcription API
    # ------------------------------------------------------------------

    def transcribe_waveform(
        self,
        samples: np.ndarray,
        *,
        prompt: str = DEFAULT_PROMPT,
        max_new_tokens: int = 16384,
        temperature: float = 0.0,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        with self._state_lock:
            self._active_requests += 1
        try:
            with self._lock:
                if self._sleeping:
                    raise RuntimeError("NemotronTranscribeRunner is sleeping; wake_up() before inference")
                t0 = time.monotonic()
                dur_s = float(samples.size) / float(SAMPLE_RATE) if samples.size else 0.0
                print(f"[nemotron-transcribe] Encoding {dur_s:.1f}s audio...", flush=True)
                audio_emb, enc_h, spk_probs_np = self.perception.encode_waveform(samples)
                t_enc = time.monotonic()
                if self._use_chat_template:
                    prefix_ids = self.encode_fn(f"<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{prompt} ")
                    suffix_ids = self.encode_fn("<|im_end|>\n<|im_start|>assistant\n<think></think>")
                    prefix_emb = F.embedding(
                        torch.tensor(prefix_ids, dtype=torch.long, device=self.device),
                        self.embed_tokens_w,
                    )
                    suffix_emb = F.embedding(
                        torch.tensor(suffix_ids, dtype=torch.long, device=self.device),
                        self.embed_tokens_w,
                    )
                    embeds = torch.cat([prefix_emb, audio_emb.to(self.dtype), suffix_emb], dim=0)
                else:
                    prefix_ids = [self.cfg.bos_token_id] + self.encode_fn(prompt)
                    prefix_emb = F.embedding(
                        torch.tensor(prefix_ids, dtype=torch.long, device=self.device),
                        self.embed_tokens_w,
                    )
                    embeds = torch.cat([prefix_emb, audio_emb.to(self.dtype)], dim=0)
                prompt_len = int(embeds.shape[0])
                max_gen = min(max(1, int(max_new_tokens)), max(1, self.cfg.max_position_embeddings - prompt_len))

                slot = 0
                if self.num_attn_layers > 0:
                    self.kv_pool.free_slot(slot)
                    self.kv_pool.require_slot_tokens(
                        slot, min(self.cfg.max_position_embeddings, prompt_len + max_gen)
                    )
                    if self._graphs.stale:
                        self._capture_decoder()
                for cs in self._mamba_conv_states:
                    cs.zero_()
                for ss in self._mamba_ssm_states:
                    ss.zero_()

                out_ids: list[int] = []
                hit_eos = False
                repeat_run = 0
                last_tok = -1
                try:
                    ae_f = audio_emb.float()
                    diar_info = (
                        f"diar_active={(spk_probs_np > 0.5).mean():.3f}"
                        if spk_probs_np is not None
                        else "diar=none"
                    )
                    print(
                        f"[nemotron-transcribe] Perception done in {t_enc - t0:.2f}s "
                        f"({audio_emb.shape[0]} frames, emb_std={ae_f.std().item():.3f}, {diar_info}); "
                        f"prefilling {prompt_len} tokens...",
                        flush=True,
                    )
                    logits = self._prefill(embeds, slot=slot)
                    t_pre = time.monotonic()
                    print(
                        f"[nemotron-transcribe] Prefill done in {t_pre - t_enc:.2f}s; decoding up to {max_gen} tokens...",
                        flush=True,
                    )
                    for step in range(max_gen):
                        if cancel_event is not None and cancel_event.is_set():
                            break
                        if temperature <= 0.0:
                            next_id = int(torch.argmax(logits).item())
                        else:
                            probs = torch.softmax(logits / float(temperature), dim=-1)
                            next_id = int(torch.multinomial(probs, num_samples=1).item())
                        if next_id in self._stop_token_ids:
                            hit_eos = True
                            break
                        out_ids.append(next_id)
                        if next_id == last_tok:
                            repeat_run += 1
                            if repeat_run >= 32:
                                print(
                                    f"[nemotron-transcribe] Stopping early on 32x repeated token {next_id} at step {step + 1}",
                                    flush=True,
                                )
                                break
                        else:
                            last_tok = next_id
                            repeat_run = 1
                        if (step + 1) % 64 == 0:
                            elapsed = max(1e-3, time.monotonic() - t_pre)
                            print(
                                f"[nemotron-transcribe] Decoded {step + 1} tokens ({(step + 1) / elapsed:.1f} tok/s)...",
                                flush=True,
                            )
                        if step + 1 < max_gen:
                            logits = self._decode_step(next_id, prompt_len + step, slot=slot)
                finally:
                    if self.num_attn_layers > 0:
                        self.kv_pool.free_slot(slot)

                text = self.decode_fn(out_ids).strip()
                tagged_words = _parse_speaker_tagged_words(text)
                character = _character_timestamps(text)
                if character and self.ctc_head is not None:
                    tagged_words = _lexical_units(tagged_words)
                ctc_log_probs: Optional[np.ndarray] = None
                if self.ctc_head is not None and tagged_words:
                    ctc_log_probs = self.ctc_head.compute_log_probs(enc_h)

            t_done = time.monotonic()
            print(
                f"[nemotron-transcribe] Completed {len(out_ids)} tokens in {t_done - t0:.2f}s (eos={hit_eos})",
                flush=True,
            )

            duration_s = round(float(samples.size) / float(SAMPLE_RATE), 3)
            finish_reason = "length" if (len(out_ids) >= max_gen and not hit_eos) else "stop"
            frame_s = float(self.cfg.asr_subsampling_factor) * 0.01
            timed_words: list[dict[str, Any]] = []
            mapping = {}
            params = self.ctc_head.alignment_params if self.ctc_head else {}
            if self.ctc_head is not None and ctc_log_probs is not None and tagged_words:
                timed_words, mapping = self.ctc_head.align(
                    ctc_log_probs, tagged_words, spk_probs_np, frame_s / 2.0, duration_s, character,
                )
            if not timed_words and tagged_words:
                timed_words = _align_words_to_audio(
                    tagged_words,
                    samples,
                    sample_rate=SAMPLE_RATE,
                    frame_s=frame_s,
                )
            diar_segments = (
                _extract_diarization_segments(
                    spk_probs_np, frame_s=frame_s / self.perception.diarizer.upsample_factor,
                    threshold=params.get("vad_threshold", 0.5),
                )
                if spk_probs_np is not None
                else []
            )
            if params:
                for segment in diar_segments:
                    segment["speaker"] = int(segment["speaker"].split("_")[-1])
                    segment["end"] = min(segment["end"], duration_s)
                if timed_words and diar_segments and mapping:
                    timed_words = _refine_word_timestamps(
                        timed_words,
                        diar_segments,
                        mapping,
                        frame_s=frame_s / 2.0,
                        duration_s=duration_s,
                        params=params,
                    )
            with self._state_lock:
                self._total_transcriptions += 1
            return {
                "text": text,
                "tokens": len(out_ids),
                "duration_s": duration_s,
                "choices": [{"finish_reason": finish_reason, "message": {"content": text}}],
                "ctc_timestamps": {
                    "words": timed_words,
                    "diarization": diar_segments,
                    "speaker_tag_to_diarization_speaker": mapping,
                    "error": None,
                },
            }
        finally:
            with self._state_lock:
                self._active_requests = max(0, self._active_requests - 1)

    def transcribe_audio_bytes(
        self,
        audio_bytes: bytes,
        *,
        prompt: str = DEFAULT_PROMPT,
        max_new_tokens: int = 16384,
        temperature: float = 0.0,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        samples, _dur = decode_audio_to_mono_16k(audio_bytes)
        return self.transcribe_waveform(
            samples,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            cancel_event=cancel_event,
        )

    def transcribe_http(
        self,
        *,
        audio_bytes: bytes | None = None,
        audio_path: Path | None = None,
        prompt: str = "",
        max_new_tokens: int = 16384,
        temperature: float = 0.0,
        cancel_event: threading.Event | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        raw = audio_bytes if audio_bytes is not None else (Path(audio_path).read_bytes() if audio_path is not None else None)
        if not raw:
            raise ValueError("Missing audio input for Nemotron 3.5 Transcribe")
        return self.transcribe_audio_bytes(
            raw,
            prompt=prompt or DEFAULT_PROMPT,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            cancel_event=cancel_event,
        )


__all__ = [
    "DEFAULT_NEMOTRON_TRANSCRIBE_MODEL_ID",
    "NemotronTranscribeConfig",
    "NemotronTranscribeRunner",
]
