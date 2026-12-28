"""Unified MOSS-Transcribe-Diarize runner on `h3-serve` (`h3_app.serve.models.moss`).

Self-contained zero-`transformers` implementation of `MossTranscribeDiarizeForConditionalGeneration` +
`MossTranscribeDiarizeProcessor` (`OpenMOSS-Team/MOSS-Transcribe-Diarize` and
`jaykwok/MOSS-Transcribe-Diarize-JA-NSFW`) powered by `h3_app.serve` primitives:
- `PinnedBulkLoader`: DMA safetensors streaming with pre-fused Whisper-Medium `qkv` and Qwen3-0.6B
  `qkv` + `gate_up` weights and tied `lm_head`.
- `MossWhisperFrontend`: Slaney 80-bin Whisper log-mel filterbank (`build_slaney_mel_filters`) with
  single-window trimmed STFT fast-path, GPU-batched 30s chunking, mini-batched 24-layer Whisper-Medium
  encoder + 4x time-merge + `VQAdaptor`, SHA-256 LRU audio embedding cache, and numeric time-anchor
  token expansion (`build_audio_span_ids`).
- `PagedKVPool` + continuous-batched multi-stream scheduler (`max_streams = 8` default) with chunked
  prefill (`PREFILL_CHUNK_SIZE = 4096`), bucketed decode CUDA graphs, and `<0.5s` pinned-RAM `/sleep` & `/wake_up`.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from h3_app.serve.audio_io import build_slaney_mel_filters, decode_audio_to_mono_16k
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
    sample_next_tokens,
)
from h3_app.serve.memory import (
    EngineOverloadedError,
    PagedKVPool,
    offload_tensor_refs_to_cpu,
    restore_tensor_refs_to_device,
)
from h3_app.serve.models._common import load_hf_tokenizer

SAMPLE_RATE = 16000
WHISPER_ENCODER_STRIDE = 2
FRAME_BUCKET = 64
LOG_FLOOR = -10.0
DYNAMIC_RANGE = 8.0

AUDIO_PAD_TOKEN = "<|audio_pad|>"
AUDIO_START_TOKEN = "<|audio_start|>"
AUDIO_END_TOKEN = "<|audio_end|>"
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
DEFAULT_TRANSCRIBE_DIARIZE_PROMPT = (
    "请将音频转写为文本，每一段需以起始时间戳和说话人编号"
    "（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，"
    "并在段末标注结束时间戳，以清晰标明该段语音范围。"
)

OUTPUT_TOKENS_PER_AUDIO_SECOND = 16.0
MIN_SCALED_OUTPUT_TOKENS = 2048
EMPTY_AUDIO_OUTPUT_TOKENS = 128
MAX_SCALED_OUTPUT_TOKENS = 65536

PREFILL_CHUNK_SIZE = 4096
ENCODER_CHUNK_BATCH = 16
DEFAULT_INITIAL_KV_PAGES = 256
DEFAULT_MAX_STREAMS = 8
TIMESTAMP_TOLERANCE_S = 5.0

_SPECIAL_TOKEN_RE = re.compile(r"<\|(?:im_start|im_end|endoftext)\|>")
_SEGMENT_START_RE = re.compile(r"\[(?P<start>\d+(?:\.\d+)?)\]\s*\[(?P<speaker>S\d+)\]", re.IGNORECASE)
_TRAILING_END_RE = re.compile(r"\[(?P<end>\d+(?:\.\d+)?)\]\s*$")
_INLINE_TIMESTAMP_RE = re.compile(r"\[\d+(?:\.\d+)?\]")


@dataclass(frozen=True)
class MossEngineConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    pad_token_id: int
    eos_token_ids: tuple[int, ...]

    num_mel_bins: int
    audio_d_model: int
    encoder_layers: int
    encoder_attention_heads: int
    encoder_ffn_dim: int
    max_source_positions: int
    scale_embedding: bool
    audio_token_id: int
    audio_merge_size: int
    adaptor_input_dim: int

    sampling_rate: int = SAMPLE_RATE
    n_fft: int = 400
    hop_length: int = 160
    n_samples: int = 480000
    nb_max_frames: int = 3000
    audio_tokens_per_second: float = 12.5
    time_marker_every_seconds: int = 5
    enable_time_marker: bool = True
    default_max_new_tokens: int = 5120

    @classmethod
    def from_dir(cls, model_dir: Path) -> "MossEngineConfig":
        raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        proc_path = model_dir / "processor_config.json"
        proc = json.loads(proc_path.read_text(encoding="utf-8")) if proc_path.is_file() else {}
        pre_path = model_dir / "preprocessor_config.json"
        pre = (
            json.loads(pre_path.read_text(encoding="utf-8"))
            if pre_path.is_file()
            else dict(proc.get("feature_extractor") or {})
        )
        gen_path = model_dir / "generation_config.json"
        gen = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.is_file() else {}
        return cls.from_dicts(raw, processor_cfg=proc, preprocessor_cfg=pre, generation_cfg=gen)

    @classmethod
    def from_dicts(
        cls,
        raw: dict[str, Any],
        *,
        processor_cfg: dict[str, Any] | None = None,
        preprocessor_cfg: dict[str, Any] | None = None,
        generation_cfg: dict[str, Any] | None = None,
    ) -> "MossEngineConfig":
        proc = processor_cfg or {}
        pre = preprocessor_cfg or dict(proc.get("feature_extractor") or {})
        gen = generation_cfg or {}
        tc = raw["text_config"]
        ac = raw["audio_config"]

        rope_params = tc.get("rope_parameters") or {}
        rope_theta = float(rope_params.get("rope_theta", tc.get("rope_theta", 1_000_000.0)))
        hidden = int(tc["hidden_size"])
        q_heads = int(tc["num_attention_heads"])
        head_dim = int(tc.get("head_dim") or (hidden // q_heads))
        tie = bool(raw.get("tie_word_embeddings", tc.get("tie_word_embeddings", True)))
        pad_id = int(raw.get("pad_token_id", tc.get("pad_token_id", gen.get("pad_token_id", 151643))) or 151643)

        eos_set: list[int] = []
        for candidate in (gen.get("eos_token_id"), raw.get("eos_token_id"), tc.get("eos_token_id"), 151645, 151643):
            if isinstance(candidate, (list, tuple)):
                for item in candidate:
                    if item is not None and int(item) not in eos_set:
                        eos_set.append(int(item))
            elif candidate is not None and int(candidate) not in eos_set:
                eos_set.append(int(candidate))

        audio_d = int(ac["d_model"])
        merge_size = int(proc.get("audio_merge_size", raw.get("audio_merge_size", 4)))
        adaptor_in = int(raw.get("adaptor_input_dim") or (audio_d * merge_size))
        sr = int(pre.get("sampling_rate", SAMPLE_RATE))
        hop = int(pre.get("hop_length", 160))
        chunk_s = int(pre.get("chunk_length", 30))
        n_samples = int(pre.get("n_samples") or (chunk_s * sr))
        nb_max_frames = int(pre.get("nb_max_frames") or (n_samples // hop))

        return cls(
            vocab_size=int(tc["vocab_size"]),
            hidden_size=hidden,
            intermediate_size=int(tc["intermediate_size"]),
            num_layers=int(tc["num_hidden_layers"]),
            num_attention_heads=q_heads,
            num_kv_heads=int(tc["num_key_value_heads"]),
            head_dim=head_dim,
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            rope_theta=rope_theta,
            max_position_embeddings=int(tc.get("max_position_embeddings", 131072)),
            tie_word_embeddings=tie,
            pad_token_id=pad_id,
            eos_token_ids=tuple(eos_set),
            num_mel_bins=int(pre.get("feature_size", ac.get("num_mel_bins", 80))),
            audio_d_model=audio_d,
            encoder_layers=int(ac["encoder_layers"]),
            encoder_attention_heads=int(ac["encoder_attention_heads"]),
            encoder_ffn_dim=int(ac["encoder_ffn_dim"]),
            max_source_positions=int(ac.get("max_source_positions", 1500)),
            scale_embedding=bool(ac.get("scale_embedding", False)),
            audio_token_id=int(raw.get("audio_token_id", 151671)),
            audio_merge_size=merge_size,
            adaptor_input_dim=adaptor_in,
            sampling_rate=sr,
            n_fft=int(pre.get("n_fft", 400)),
            hop_length=hop,
            n_samples=n_samples,
            nb_max_frames=nb_max_frames,
            audio_tokens_per_second=float(proc.get("audio_tokens_per_second", 12.5)),
            time_marker_every_seconds=int(proc.get("time_marker_every_seconds", 5)),
            enable_time_marker=bool(proc.get("enable_time_marker", True)),
            default_max_new_tokens=int(gen.get("max_new_tokens", 5120)),
        )


class MossWhisperFrontend:
    """Exact Whisper 80-bin log-mel extractor + numeric time-anchor prompt builder."""

    def __init__(self, cfg: MossEngineConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        mel_np = build_slaney_mel_filters(
            num_frequency_bins=1 + cfg.n_fft // 2,
            num_mel_filters=cfg.num_mel_bins,
            min_frequency=0.0,
            max_frequency=float(cfg.sampling_rate // 2),
            sampling_rate=cfg.sampling_rate,
        )
        self.mel_filters_cpu = torch.from_numpy(mel_np).to(torch.float32)
        self.window_cpu = torch.hann_window(cfg.n_fft, dtype=torch.float32)
        self.mel_filters_dev = self.mel_filters_cpu.to(device)
        self.window_dev = self.window_cpu.to(device)

    def to(self, device: torch.device) -> None:
        self.device = device
        self.mel_filters_dev = self.mel_filters_cpu.to(device)
        self.window_dev = self.window_cpu.to(device)

    @property
    def sample_stride(self) -> int:
        return int(self.cfg.hop_length) * WHISPER_ENCODER_STRIDE * int(self.cfg.audio_merge_size)

    def chunk_token_lengths(self, num_samples: int) -> list[int]:
        if num_samples <= 0:
            raise ValueError("Audio must contain at least one sample.")
        n_samples = int(self.cfg.n_samples)
        stride = self.sample_stride
        return [
            (min(n_samples, num_samples - start) - 1) // stride + 1
            for start in range(0, num_samples, n_samples)
        ]

    def extract_features(self, audio_1d: np.ndarray) -> tuple[torch.Tensor, list[int]]:
        """Return `(input_features [num_chunks, num_mel_bins, nb_max_frames], token_lengths)` on `self.device`."""
        audio = np.asarray(audio_1d, dtype=np.float32).reshape(-1)
        num_samples = int(audio.shape[0])
        token_lengths = self.chunk_token_lengths(num_samples)
        n_samples = int(self.cfg.n_samples)
        n_frames = int(self.cfg.nb_max_frames)
        n_fft = int(self.cfg.n_fft)
        hop = int(self.cfg.hop_length)
        dev = self.device
        mel_T = self.mel_filters_dev.T
        win = self.window_dev

        if num_samples <= n_samples:
            half_window = n_fft // 2
            last_real_frame = (num_samples - 1 + half_window) // hop + 1
            needed_frames = min(n_frames, last_real_frame + 1)
            frames = min(n_frames, -(-needed_frames // FRAME_BUCKET) * FRAME_BUCKET)
            span_samples = min(n_samples, (frames - 1) * hop + half_window + 1)
            buf = torch.zeros(max(span_samples, n_fft), dtype=torch.float32, device=dev)
            buf[:num_samples] = torch.from_numpy(audio).to(device=dev, dtype=torch.float32)
            stft = torch.stft(buf, n_fft, hop, window=win, return_complex=True)[..., :frames]
            log_spec = torch.clamp(mel_T @ stft.abs().square(), min=1e-10).log10()
            features = torch.full((self.cfg.num_mel_bins, n_frames), LOG_FLOOR, dtype=torch.float32, device=dev)
            features[:, :frames] = log_spec
            features = torch.maximum(features, features.max() - DYNAMIC_RANGE)
            features = (features + 4.0) / 4.0
            return features.unsqueeze(0), token_lengths

        num_chunks = len(token_lengths)
        out_batches: list[torch.Tensor] = []
        stft_batch_size = 32
        for b_start in range(0, num_chunks, stft_batch_size):
            b_end = min(num_chunks, b_start + stft_batch_size)
            batch_np = np.zeros((b_end - b_start, n_samples), dtype=np.float32)
            for local_i, chunk_i in enumerate(range(b_start, b_end)):
                s0 = chunk_i * n_samples
                seg = audio[s0 : s0 + n_samples]
                batch_np[local_i, : seg.shape[0]] = seg
            wav_batch = torch.from_numpy(batch_np).to(device=dev, dtype=torch.float32)
            stft = torch.stft(wav_batch, n_fft, hop, window=win, return_complex=True)
            magnitudes = stft[..., :-1].abs().square()
            mel_spec = torch.matmul(mel_T.unsqueeze(0), magnitudes)
            log_spec = torch.clamp(mel_spec, min=1e-10).log10()
            max_val = log_spec.amax(dim=(1, 2), keepdim=True)
            log_spec = torch.maximum(log_spec, max_val - DYNAMIC_RANGE)
            log_spec = (log_spec + 4.0) / 4.0
            out_batches.append(log_spec)
        return torch.cat(out_batches, dim=0), token_lengths


def build_audio_span_ids(
    audio_seq_len: int,
    *,
    audio_token_id: int,
    digit_token_ids: dict[str, int],
    audio_tokens_per_second: float = 12.5,
    time_marker_every_seconds: int = 5,
    enable_time_marker: bool = True,
) -> list[int]:
    """Exact replica of `MossTranscribeDiarizeProcessor._audio_span_ids`."""
    audio_seq_len = int(audio_seq_len)
    if not enable_time_marker or audio_seq_len <= 0 or time_marker_every_seconds <= 0:
        return [audio_token_id] * max(audio_seq_len, 0)

    tokens_per_marker = int(audio_tokens_per_second * time_marker_every_seconds)
    if tokens_per_marker <= 0:
        return [audio_token_id] * audio_seq_len

    duration = audio_seq_len / float(audio_tokens_per_second)
    output: list[int] = []
    consumed = 0
    for sec in range(time_marker_every_seconds, int(duration) + 1, time_marker_every_seconds):
        pos = (sec // time_marker_every_seconds) * tokens_per_marker
        segment_len = pos - consumed
        if segment_len > 0:
            output.extend([audio_token_id] * segment_len)
            consumed += segment_len
        output.extend(digit_token_ids[d] for d in str(sec))

    remainder = audio_seq_len - consumed
    if remainder > 0:
        output.extend([audio_token_id] * remainder)
    return output


def render_moss_chat_prompt(
    user_prompt: str = "",
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """Render `chat_template.jinja` for a single-audio MOSS transcription turn."""
    instruction = str(user_prompt or "").strip() or DEFAULT_TRANSCRIBE_DIARIZE_PROMPT
    if AUDIO_PAD_TOKEN in instruction and "<|im_start|>" in instruction:
        return instruction
    sys_body = str(system_prompt or DEFAULT_SYSTEM_PROMPT)
    return (
        f"<|im_start|>system\n{sys_body}<|im_end|>\n"
        f"<|im_start|>user\n{AUDIO_START_TOKEN}{AUDIO_PAD_TOKEN}{AUDIO_END_TOKEN}\n"
        f"{instruction}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


@dataclass
class WhisperLayerWeights:
    ln1_w: torch.Tensor
    ln1_b: torch.Tensor
    qkv_w: torch.Tensor
    qkv_b: torch.Tensor
    out_w: torch.Tensor
    out_b: torch.Tensor
    ln2_w: torch.Tensor
    ln2_b: torch.Tensor
    fc1_w: torch.Tensor
    fc1_b: torch.Tensor
    fc2_w: torch.Tensor
    fc2_b: torch.Tensor


@dataclass
class Qwen3LayerWeights:
    input_ln_w: torch.Tensor
    qkv_w: torch.Tensor
    q_norm_w: torch.Tensor
    k_norm_w: torch.Tensor
    o_w: torch.Tensor
    post_ln_w: torch.Tensor
    gate_up_w: torch.Tensor
    down_w: torch.Tensor


@dataclass
class _PendingRequest:
    request_id: str
    prompt_ids: list[int]
    audio_embeds: torch.Tensor
    audio_duration_s: float
    language: str
    max_new_tokens: int
    temperature: float
    top_p: float
    top_k: int
    repetition_penalty: float
    cancel_event: threading.Event | None
    done_event: threading.Event = field(default_factory=threading.Event)
    output_ids: list[int] = field(default_factory=list)
    finish_reason: str = "stop"
    error: BaseException | None = None
    enqueued_at: float = field(default_factory=time.perf_counter)


@dataclass
class _ActiveStream:
    slot: int
    req: _PendingRequest
    prompt_embeds: torch.Tensor | None
    prompt_len: int
    prefilled_len: int = 0
    seq_len: int = 0
    last_token_id: int = 0
    seen_mask: torch.Tensor | None = None


@dataclass
class _DecodeGraphBucket:
    batch_size: int
    pool_generation: int
    graph: Any
    static_tokens: torch.Tensor
    static_slots: torch.Tensor
    static_positions: torch.Tensor
    static_seq_lens: torch.Tensor
    static_logits: torch.Tensor


def postprocess_moss_text(raw_text: str) -> str:
    return _SPECIAL_TOKEN_RE.sub("", str(raw_text or "")).strip()


def parse_moss_verbose_segments(text: str, audio_duration_s: float = 0.0) -> list[dict[str, Any]]:
    """Parse `[start][Sxx]body[end]` transcript into OpenAI `verbose_json` segments."""
    cleaned = postprocess_moss_text(text)
    if not cleaned:
        return []

    limit = round(float(audio_duration_s) + TIMESTAMP_TOLERANCE_S, 3) if audio_duration_s > 0 else None
    marks = list(_SEGMENT_START_RE.finditer(cleaned))
    if not marks:
        prefixed = cleaned if re.match(r"^\[S\d+\]", cleaned, re.IGNORECASE) else f"[S01]{cleaned}"
        return [
            {
                "id": 0,
                "start": 0.0,
                "end": round(max(float(audio_duration_s), 0.0), 3),
                "text": prefixed,
            }
        ]

    segments: list[dict[str, Any]] = []
    for idx, mark in enumerate(marks):
        nxt = marks[idx + 1] if idx + 1 < len(marks) else None
        chunk = cleaned[mark.end() : nxt.start() if nxt else len(cleaned)].strip()
        start = float(mark["start"])
        ended = _TRAILING_END_RE.search(chunk)
        body_raw = chunk[: ended.start()] if ended else chunk
        body = " ".join(_INLINE_TIMESTAMP_RE.sub(" ", body_raw).split())
        if ended:
            end = float(ended["end"])
        elif nxt is not None:
            end = float(nxt["start"])
        elif audio_duration_s > start:
            end = float(audio_duration_s)
        else:
            end = start + max(0.6, 0.35 * len(body.split()))

        if limit is not None:
            start = min(start, limit)
            end = min(max(end, start), limit)
        else:
            end = max(end, start)

        speaker = mark["speaker"].upper()
        seg_text = f"[{speaker}]{body}" if body else f"[{speaker}]"
        segments.append(
            {
                "id": len(segments),
                "start": round(start, 3),
                "end": round(end, 3),
                "text": seg_text,
            }
        )
    return segments


def build_verbose_transcription_response(
    text: str,
    *,
    audio_duration_s: float,
    language: str | None = None,
) -> dict[str, Any]:
    cleaned = postprocess_moss_text(text)
    segments = parse_moss_verbose_segments(cleaned, audio_duration_s)
    duration = (
        round(float(audio_duration_s), 3)
        if audio_duration_s > 0
        else round(max((float(s["end"]) for s in segments), default=0.0), 3)
    )
    return {
        "task": "transcribe",
        "language": language or "auto",
        "duration": duration,
        "text": cleaned,
        "segments": segments,
    }


class MossModelRunner:
    """Continuous-batched unified `h3-serve` runner for MOSS-Transcribe-Diarize."""

    model_id: str = "OpenMOSS-Team/MOSS-Transcribe-Diarize"

    def __init__(
        self,
        cfg: MossEngineConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
        encode_fn: Callable[[str], list[int]],
        decode_fn: Callable[[list[int]], str],
        digit_token_ids: dict[str, int],
        whisper_conv1_w: torch.Tensor,
        whisper_conv1_b: torch.Tensor,
        whisper_conv2_w: torch.Tensor,
        whisper_conv2_b: torch.Tensor,
        whisper_pos_emb: torch.Tensor,
        whisper_layers: list[WhisperLayerWeights],
        whisper_ln_w: torch.Tensor,
        whisper_ln_b: torch.Tensor,
        vq0_w: torch.Tensor,
        vq0_b: torch.Tensor,
        vq2_w: torch.Tensor,
        vq2_b: torch.Tensor,
        vq3_w: torch.Tensor,
        vq3_b: torch.Tensor,
        embed_tokens_w: torch.Tensor,
        qwen_layers: list[Qwen3LayerWeights],
        final_norm_w: torch.Tensor,
        lm_head_w: torch.Tensor,
        max_streams: int = DEFAULT_MAX_STREAMS,
        max_context_tokens: int | None = None,
        initial_kv_pages: int = DEFAULT_INITIAL_KV_PAGES,
        audio_cache_entries: int = 16,
        capture_graphs: bool = True,
        max_pending_requests: int = 64,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.encode_fn = encode_fn
        self.decode_fn = decode_fn
        self.digit_token_ids = dict(digit_token_ids)

        self.whisper_conv1_w = whisper_conv1_w
        self.whisper_conv1_b = whisper_conv1_b
        self.whisper_conv2_w = whisper_conv2_w
        self.whisper_conv2_b = whisper_conv2_b
        self.whisper_pos_emb = whisper_pos_emb
        self.whisper_layers = whisper_layers
        self.whisper_ln_w = whisper_ln_w
        self.whisper_ln_b = whisper_ln_b

        self.vq0_w = vq0_w
        self.vq0_b = vq0_b
        self.vq2_w = vq2_w
        self.vq2_b = vq2_b
        self.vq3_w = vq3_w
        self.vq3_b = vq3_b

        self.embed_tokens_w = embed_tokens_w
        self.qwen_layers = qwen_layers
        self.final_norm_w = final_norm_w
        self.lm_head_w = lm_head_w
        self._tied_lm_head = lm_head_w.data_ptr() == embed_tokens_w.data_ptr()

        self.max_streams = max(1, int(max_streams))
        self.max_context_tokens = min(
            int(max_context_tokens or cfg.max_position_embeddings),
            int(cfg.max_position_embeddings),
        )
        self.capture_graphs = bool(capture_graphs and device.type == "cuda" and HAS_TRITON)
        self.max_pending_requests = max(1, int(max_pending_requests))
        self.eos_set = frozenset(cfg.eos_token_ids)

        self.frontend = MossWhisperFrontend(cfg, device)
        self.cos_table, self.sin_table = build_rope_cache(
            self.max_context_tokens,
            cfg.head_dim,
            cfg.rope_theta,
            device=device,
            dtype=torch.float32,
        )
        max_blocks = (self.max_context_tokens + PAGE_SIZE - 1) // PAGE_SIZE
        self.kv_pool = PagedKVPool(
            num_layers=cfg.num_layers,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            max_streams=self.max_streams,
            max_context_tokens=self.max_context_tokens,
            initial_pages=initial_kv_pages,
            max_pages=max(int(initial_kv_pages), max_blocks),
            device=device,
            dtype=dtype,
        )

        default_rendered = render_moss_chat_prompt(DEFAULT_TRANSCRIBE_DIARIZE_PROMPT)
        before_def, after_def = default_rendered.split(AUDIO_PAD_TOKEN, maxsplit=1)
        self._default_rendered_prompt = default_rendered
        self._default_prefix_ids = tuple(self.encode_fn(before_def))
        self._default_suffix_ids = tuple(self.encode_fn(after_def))

        self.audio_cache_entries = max(0, int(audio_cache_entries))
        self._audio_cache: collections.OrderedDict[tuple[str, int], torch.Tensor] = collections.OrderedDict()
        self._audio_cache_lock = threading.Lock()
        self._encode_lock = threading.Lock()

        self._max_kv_splits = 32
        self._splitk_mid_o: torch.Tensor | None = None
        self._splitk_mid_lse: torch.Tensor | None = None
        self._graph_pool_handle: Any = None
        self._decode_graphs: dict[int, _DecodeGraphBucket] = {}
        if device.type == "cuda":
            self._alloc_splitk_workspace()

        self._state_lock = threading.RLock()
        self._sleeping = False
        self._active_requests = 0
        self._req_queue: queue.Queue[_PendingRequest | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return int(self._active_requests)

    @property
    def is_sleeping(self) -> bool:
        with self._state_lock:
            return self._sleeping

    def footprint_mib(self) -> float:
        kv_gib = max(self.kv_pool.initial_pages * 7.0 / 1024.0, 1.75)
        return (1.9 + 0.9 + kv_gib) * 1024.0

    def stats(self) -> dict[str, Any]:
        return {
            "active_requests": self.active_requests,
            "queued_requests": int(self._req_queue.qsize()),
            "audio_cache_size": len(self._audio_cache),
            "kv_pages_allocated": int(self.kv_pool.num_pages),
        }

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        model_id: str = "OpenMOSS-Team/MOSS-Transcribe-Diarize",
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        max_streams: int = DEFAULT_MAX_STREAMS,
        max_context_tokens: int | None = None,
        initial_kv_pages: int = DEFAULT_INITIAL_KV_PAGES,
        audio_cache_entries: int = 16,
        capture_graphs: bool = True,
        start_worker: bool = True,
        encode_fn: Callable[[str], list[int]] | None = None,
        decode_fn: Callable[[list[int]], str] | None = None,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "MossModelRunner":
        folder = Path(model_dir).resolve()
        dev = torch.device(device)
        if dtype is None:
            if dev.type == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32

        cfg = MossEngineConfig.from_dir(folder)
        if encode_fn is None or decode_fn is None:
            encode_fn, decode_fn = load_hf_tokenizer(folder, skip_special_tokens=False)

        digit_token_ids: dict[str, int] = {}
        for d in "0123456789":
            ids = encode_fn(d)
            if len(ids) != 1:
                raise ValueError(f"Tokenizer digit {d!r} did not encode to 1 token: {ids}")
            digit_token_ids[d] = int(ids[0])

        stamp("DMA-streaming MOSS safetensors shards")
        with PinnedBulkLoader(dev) as bulk:
            raw_t = bulk.load_all_from_dir(
                folder,
                dtype_for=lambda _name, src_dt: dtype if src_dt.is_floating_point else src_dt,
            )

        whisper_layers: list[WhisperLayerWeights] = []
        zero_k_bias = torch.zeros(cfg.audio_d_model, dtype=dtype, device=dev)
        for i in range(cfg.encoder_layers):
            p = f"model.whisper_encoder.layers.{i}"
            qw = raw_t.pop(f"{p}.self_attn.q_proj.weight")
            kw = raw_t.pop(f"{p}.self_attn.k_proj.weight")
            vw = raw_t.pop(f"{p}.self_attn.v_proj.weight")
            qb = raw_t.pop(f"{p}.self_attn.q_proj.bias")
            kb = raw_t.pop(f"{p}.self_attn.k_proj.bias", zero_k_bias)
            vb = raw_t.pop(f"{p}.self_attn.v_proj.bias")
            whisper_layers.append(
                WhisperLayerWeights(
                    ln1_w=raw_t.pop(f"{p}.self_attn_layer_norm.weight"),
                    ln1_b=raw_t.pop(f"{p}.self_attn_layer_norm.bias"),
                    qkv_w=torch.cat((qw, kw, vw), dim=0).contiguous(),
                    qkv_b=torch.cat((qb, kb, vb), dim=0).contiguous(),
                    out_w=raw_t.pop(f"{p}.self_attn.out_proj.weight"),
                    out_b=raw_t.pop(f"{p}.self_attn.out_proj.bias"),
                    ln2_w=raw_t.pop(f"{p}.final_layer_norm.weight"),
                    ln2_b=raw_t.pop(f"{p}.final_layer_norm.bias"),
                    fc1_w=raw_t.pop(f"{p}.fc1.weight"),
                    fc1_b=raw_t.pop(f"{p}.fc1.bias"),
                    fc2_w=raw_t.pop(f"{p}.fc2.weight"),
                    fc2_b=raw_t.pop(f"{p}.fc2.bias"),
                )
            )
            del qw, kw, vw, qb, vb

        qwen_layers: list[Qwen3LayerWeights] = []
        for i in range(cfg.num_layers):
            p = f"model.language_model.layers.{i}"
            qw = raw_t.pop(f"{p}.self_attn.q_proj.weight")
            kw = raw_t.pop(f"{p}.self_attn.k_proj.weight")
            vw = raw_t.pop(f"{p}.self_attn.v_proj.weight")
            gw = raw_t.pop(f"{p}.mlp.gate_proj.weight")
            uw = raw_t.pop(f"{p}.mlp.up_proj.weight")
            qwen_layers.append(
                Qwen3LayerWeights(
                    input_ln_w=raw_t.pop(f"{p}.input_layernorm.weight"),
                    qkv_w=torch.cat((qw, kw, vw), dim=0).contiguous(),
                    q_norm_w=raw_t.pop(f"{p}.self_attn.q_norm.weight"),
                    k_norm_w=raw_t.pop(f"{p}.self_attn.k_norm.weight"),
                    o_w=raw_t.pop(f"{p}.self_attn.o_proj.weight"),
                    post_ln_w=raw_t.pop(f"{p}.post_attention_layernorm.weight"),
                    gate_up_w=torch.cat((gw, uw), dim=0).contiguous(),
                    down_w=raw_t.pop(f"{p}.mlp.down_proj.weight"),
                )
            )
            del qw, kw, vw, gw, uw

        embed_w = raw_t.pop("model.language_model.embed_tokens.weight")
        lm_head_w = raw_t.pop("lm_head.weight", None)
        if lm_head_w is None:
            lm_head_w = embed_w

        runner = cls(
            cfg,
            device=dev,
            dtype=dtype,
            encode_fn=encode_fn,
            decode_fn=decode_fn,
            digit_token_ids=digit_token_ids,
            whisper_conv1_w=raw_t.pop("model.whisper_encoder.conv1.weight"),
            whisper_conv1_b=raw_t.pop("model.whisper_encoder.conv1.bias"),
            whisper_conv2_w=raw_t.pop("model.whisper_encoder.conv2.weight"),
            whisper_conv2_b=raw_t.pop("model.whisper_encoder.conv2.bias"),
            whisper_pos_emb=raw_t.pop("model.whisper_encoder.embed_positions.weight"),
            whisper_layers=whisper_layers,
            whisper_ln_w=raw_t.pop("model.whisper_encoder.layer_norm.weight"),
            whisper_ln_b=raw_t.pop("model.whisper_encoder.layer_norm.bias"),
            vq0_w=raw_t.pop("model.vq_adaptor.layers.0.weight"),
            vq0_b=raw_t.pop("model.vq_adaptor.layers.0.bias"),
            vq2_w=raw_t.pop("model.vq_adaptor.layers.2.weight"),
            vq2_b=raw_t.pop("model.vq_adaptor.layers.2.bias"),
            vq3_w=raw_t.pop("model.vq_adaptor.layers.3.weight"),
            vq3_b=raw_t.pop("model.vq_adaptor.layers.3.bias"),
            embed_tokens_w=embed_w,
            qwen_layers=qwen_layers,
            final_norm_w=raw_t.pop("model.language_model.norm.weight"),
            lm_head_w=lm_head_w,
            max_streams=max_streams,
            max_context_tokens=max_context_tokens,
            initial_kv_pages=initial_kv_pages,
            audio_cache_entries=audio_cache_entries,
            capture_graphs=capture_graphs,
        )
        runner.model_id = model_id
        raw_t.clear()

        if runner.capture_graphs:
            runner._capture_all_decode_buckets()
        if start_worker:
            runner.start()
        return runner

    def _alloc_splitk_workspace(self) -> None:
        max_b = self._bucket_sizes()[-1]
        self._splitk_mid_o = torch.empty(
            (max_b, self.cfg.num_attention_heads, self._max_kv_splits, self.cfg.head_dim),
            dtype=torch.float32,
            device=self.device,
        )
        self._splitk_mid_lse = torch.empty(
            (max_b, self.cfg.num_attention_heads, self._max_kv_splits),
            dtype=torch.float32,
            device=self.device,
        )

    def _bucket_sizes(self) -> tuple[int, ...]:
        sizes = [b for b in (1, 2, 4, 8, 16, 32) if b <= self.max_streams]
        if not sizes or sizes[-1] != self.max_streams:
            sizes.append(self.max_streams)
        return tuple(sizes)

    def _iter_weight_attrs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            (self, "whisper_conv1_w"),
            (self, "whisper_conv1_b"),
            (self, "whisper_conv2_w"),
            (self, "whisper_conv2_b"),
            (self, "whisper_pos_emb"),
            (self, "whisper_ln_w"),
            (self, "whisper_ln_b"),
            (self, "vq0_w"),
            (self, "vq0_b"),
            (self, "vq2_w"),
            (self, "vq2_b"),
            (self, "vq3_w"),
            (self, "vq3_b"),
            (self, "embed_tokens_w"),
            (self, "final_norm_w"),
            (self, "lm_head_w"),
            (self, "cos_table"),
            (self, "sin_table"),
        ]
        for wl in self.whisper_layers:
            for attr in ("ln1_w", "ln1_b", "qkv_w", "qkv_b", "out_w", "out_b", "ln2_w", "ln2_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b"):
                refs.append((wl, attr))
        for ql in self.qwen_layers:
            for attr in ("input_ln_w", "qkv_w", "q_norm_w", "k_norm_w", "o_w", "post_ln_w", "gate_up_w", "down_w"):
                refs.append((ql, attr))
        return refs

    def sleep(self) -> None:
        """Offload weights to pinned host RAM and free all KV pages + CUDA graphs (<0.4s)."""
        with self._state_lock:
            if self._sleeping:
                return
            if self._active_requests > 0:
                raise RuntimeError("MOSS engine is busy with active transcription requests; sleep refused.")
            if self.device.type == "cuda":
                self._decode_graphs.clear()
                self._graph_pool_handle = None
                self._splitk_mid_o = None
                self._splitk_mid_lse = None
                self.kv_pool.drop_all()
                self.frontend.to(torch.device("cpu"))
                offload_tensor_refs_to_cpu(self._iter_weight_attrs(), self.device, pin=True)
            self._sleeping = True

    def wake_up(self) -> None:
        """Restore weights from pinned host RAM to GPU, reallocate initial KV pool, and recapture graphs."""
        with self._state_lock:
            if not self._sleeping:
                return
            if self.device.type == "cuda":
                restore_tensor_refs_to_device(self._iter_weight_attrs(), self.device)
                self.frontend.to(self.device)
                self.kv_pool.restore_initial(self.device)
                self._alloc_splitk_workspace()
                torch.cuda.synchronize(self.device)
                if self.capture_graphs:
                    self._capture_all_decode_buckets()
            self._sleeping = False

    def start(self) -> None:
        with self._state_lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            self._stop_event.clear()
            self._worker_thread = threading.Thread(
                target=self._scheduler_loop,
                name="moss-native-scheduler",
                daemon=True,
            )
            self._worker_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._req_queue.put(None)
        t = self._worker_thread
        if t is not None and t.is_alive():
            t.join(timeout=5.0)
        self._worker_thread = None

    @torch.inference_mode()
    def encode_audio_features(
        self,
        input_features: torch.Tensor,
        token_lengths: list[int],
    ) -> torch.Tensor:
        """Run Whisper-Medium encoder -> 4x time merge -> VQAdaptor -> `[total_audio_tokens, hidden_size]`."""
        cfg = self.cfg
        n_chunks = int(input_features.shape[0])
        if len(token_lengths) != n_chunks:
            raise ValueError(f"Expected {n_chunks} chunk token lengths, got {len(token_lengths)}.")

        merge_size = cfg.audio_merge_size
        heads = cfg.encoder_attention_heads
        head_dim = cfg.audio_d_model // heads
        embed_scale = math.sqrt(float(cfg.audio_d_model)) if cfg.scale_embedding else 1.0

        valid_parts: list[torch.Tensor] = []
        for b0 in range(0, n_chunks, ENCODER_CHUNK_BATCH):
            b1 = min(n_chunks, b0 + ENCODER_CHUNK_BATCH)
            feats = input_features[b0:b1].to(device=self.device, dtype=self.dtype)
            x = F.gelu(F.conv1d(feats, self.whisper_conv1_w, self.whisper_conv1_b, padding=1))
            x = F.gelu(F.conv1d(x, self.whisper_conv2_w, self.whisper_conv2_b, stride=2, padding=1))
            x = x.transpose(1, 2).contiguous()
            if embed_scale != 1.0:
                x = x * embed_scale
            seq_len = x.shape[1]
            x = x + self.whisper_pos_emb[:seq_len].unsqueeze(0)

            bsz = x.shape[0]
            for wl in self.whisper_layers:
                normed = F.layer_norm(x, (cfg.audio_d_model,), wl.ln1_w, wl.ln1_b, eps=1e-5)
                qkv = F.linear(normed, wl.qkv_w, wl.qkv_b).view(bsz, seq_len, 3, heads, head_dim)
                q = qkv[:, :, 0].transpose(1, 2)
                k = qkv[:, :, 1].transpose(1, 2)
                v = qkv[:, :, 2].transpose(1, 2)
                attn = F.scaled_dot_product_attention(q, k, v)
                attn_flat = attn.transpose(1, 2).reshape(bsz, seq_len, cfg.audio_d_model)
                x = x + F.linear(attn_flat, wl.out_w, wl.out_b)

                normed2 = F.layer_norm(x, (cfg.audio_d_model,), wl.ln2_w, wl.ln2_b, eps=1e-5)
                ff = F.linear(F.gelu(F.linear(normed2, wl.fc1_w, wl.fc1_b)), wl.fc2_w, wl.fc2_b)
                x = x + ff

            x = F.layer_norm(x, (cfg.audio_d_model,), self.whisper_ln_w, self.whisper_ln_b, eps=1e-5)
            for local_i, chunk_i in enumerate(range(b0, b1)):
                keep_frames = int(token_lengths[chunk_i]) * merge_size
                valid_parts.append(x[local_i, :keep_frames])

        cat_feat = torch.cat(valid_parts, dim=0)
        t_trim = (cat_feat.shape[0] // merge_size) * merge_size
        merged = cat_feat[:t_trim].reshape(t_trim // merge_size, cfg.audio_d_model * merge_size)
        h = F.silu(F.linear(merged, self.vq0_w, self.vq0_b))
        h = F.linear(h, self.vq2_w, self.vq2_b)
        h = F.layer_norm(h, (cfg.hidden_size,), self.vq3_w, self.vq3_b, eps=cfg.rms_norm_eps)
        return h.contiguous()

    def _encode_audio_cached(self, waveform_16k: np.ndarray, fingerprint: str) -> torch.Tensor:
        token_lengths = self.frontend.chunk_token_lengths(int(waveform_16k.shape[0]))
        total_audio_tokens = sum(token_lengths)
        cache_key = (fingerprint, total_audio_tokens)
        if self.audio_cache_entries > 0 and fingerprint:
            with self._audio_cache_lock:
                cached = self._audio_cache.get(cache_key)
                if cached is not None:
                    self._audio_cache.move_to_end(cache_key)
                    return cached.to(self.device, non_blocking=(self.device.type == "cuda"))

        with self._encode_lock:
            features, lengths = self.frontend.extract_features(waveform_16k)
            audio_embeds = self.encode_audio_features(features, lengths)
            del features

        if self.audio_cache_entries > 0 and fingerprint:
            cpu_copy = audio_embeds.detach().to("cpu", copy=True)
            with self._audio_cache_lock:
                self._audio_cache[cache_key] = cpu_copy
                self._audio_cache.move_to_end(cache_key)
                while len(self._audio_cache) > self.audio_cache_entries:
                    self._audio_cache.popitem(last=False)
        return audio_embeds

    def build_prompt_ids(self, num_audio_tokens: int, user_prompt: str = "") -> list[int]:
        rendered = render_moss_chat_prompt(user_prompt)
        if rendered == self._default_rendered_prompt:
            prefix_ids, suffix_ids = self._default_prefix_ids, self._default_suffix_ids
        else:
            if rendered.count(AUDIO_PAD_TOKEN) != 1:
                raise ValueError(f"Expected exactly one {AUDIO_PAD_TOKEN!r} in prompt.")
            before, after = rendered.split(AUDIO_PAD_TOKEN, maxsplit=1)
            prefix_ids = tuple(self.encode_fn(before))
            suffix_ids = tuple(self.encode_fn(after))

        span_ids = build_audio_span_ids(
            num_audio_tokens,
            audio_token_id=self.cfg.audio_token_id,
            digit_token_ids=self.digit_token_ids,
            audio_tokens_per_second=self.cfg.audio_tokens_per_second,
            time_marker_every_seconds=self.cfg.time_marker_every_seconds,
            enable_time_marker=self.cfg.enable_time_marker,
        )
        prompt_ids = [*prefix_ids, *span_ids, *suffix_ids]
        if len(prompt_ids) >= self.max_context_tokens:
            raise ValueError(
                f"Prompt/audio sequence ({len(prompt_ids)} tokens) exceeds max_context_tokens={self.max_context_tokens}."
            )
        return prompt_ids

    @torch.inference_mode()
    def build_prompt_embeddings(self, prompt_ids: list[int], audio_embeds: torch.Tensor) -> torch.Tensor:
        ids_t = torch.tensor(prompt_ids, dtype=torch.long, device=self.device)
        embeds = F.embedding(ids_t, self.embed_tokens_w)
        audio_mask = ids_t == self.cfg.audio_token_id
        n_placeholders = int(audio_mask.sum().item())
        if n_placeholders != int(audio_embeds.shape[0]):
            raise ValueError(
                f"Audio placeholder count ({n_placeholders}) != encoded audio features ({audio_embeds.shape[0]})."
            )
        embeds = embeds.clone()
        embeds[audio_mask] = audio_embeds.to(device=self.device, dtype=self.dtype)
        return embeds

    def _gqa_sdpa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        is_causal: bool,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gqa_group = self.cfg.num_attention_heads // self.cfg.num_kv_heads
        if gqa_group > 1:
            try:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=True)
            except TypeError:
                k_rep = k.repeat_interleave(gqa_group, dim=1)
                v_rep = v.repeat_interleave(gqa_group, dim=1)
                out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask, is_causal=is_causal)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        return out.squeeze(0).transpose(0, 1).reshape(q.shape[2], self.cfg.num_attention_heads * self.cfg.head_dim)

    @torch.inference_mode()
    def _prefill_chunk(
        self,
        slot: int,
        chunk_embeds: torch.Tensor,
        start_pos: int,
        *,
        compute_last_logits: bool,
    ) -> torch.Tensor | None:
        cfg = self.cfg
        seq_len = int(chunk_embeds.shape[0])
        total_len = start_pos + seq_len
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        eps = cfg.rms_norm_eps

        assert self.kv_pool.k_pool is not None and self.kv_pool.v_pool is not None
        slot_pages = self.kv_pool.block_table[slot]
        positions = torch.arange(start_pos, total_len, device=self.device, dtype=torch.int32)

        attn_mask: torch.Tensor | None = None
        if start_pos > 0:
            q_idx = torch.arange(start_pos, total_len, device=self.device).unsqueeze(1)
            k_idx = torch.arange(0, total_len, device=self.device).unsqueeze(0)
            attn_mask = (k_idx <= q_idx).unsqueeze(0).unsqueeze(0)

        x = chunk_embeds
        for layer_idx, ql in enumerate(self.qwen_layers):
            residual = x
            h = qwen3_rms_norm(x, ql.input_ln_w, eps)
            qkv = F.linear(h, ql.qkv_w)
            q = qkv[:, :q_dim].view(seq_len, cfg.num_attention_heads, cfg.head_dim).contiguous()
            k = qkv[:, q_dim : q_dim + kv_dim].view(seq_len, cfg.num_kv_heads, cfg.head_dim).contiguous()
            v = qkv[:, q_dim + kv_dim :].view(seq_len, cfg.num_kv_heads, cfg.head_dim).contiguous()

            q = qwen3_rms_norm(q, ql.q_norm_w, eps)
            k = qwen3_rms_norm(k, ql.k_norm_w, eps)
            q, k = apply_neox_rope(q, k, self.cos_table, self.sin_table, positions)

            k_layer = self.kv_pool.k_pool[layer_idx]
            v_layer = self.kv_pool.v_pool[layer_idx]
            paged_kv_write_prefill(k_layer, v_layer, k, v, slot_pages, start_pos)

            q_bhl = q.transpose(0, 1).unsqueeze(0)
            if start_pos == 0:
                k_bhl = k.transpose(0, 1).unsqueeze(0)
                v_bhl = v.transpose(0, 1).unsqueeze(0)
                attn_flat = self._gqa_sdpa(q_bhl, k_bhl, v_bhl, is_causal=(seq_len > 1))
            else:
                k_all, v_all = gather_paged_kv(k_layer, v_layer, slot_pages, total_len)
                k_bhl = k_all.transpose(0, 1).unsqueeze(0)
                v_bhl = v_all.transpose(0, 1).unsqueeze(0)
                attn_flat = self._gqa_sdpa(q_bhl, k_bhl, v_bhl, is_causal=False, attn_mask=attn_mask)

            x = residual + F.linear(attn_flat, ql.o_w)
            residual = x
            h2 = qwen3_rms_norm(x, ql.post_ln_w, eps)
            mlp_mid = fused_silu_mul(F.linear(h2, ql.gate_up_w))
            x = residual + F.linear(mlp_mid, ql.down_w)

        if not compute_last_logits:
            return None
        last_h = qwen3_rms_norm(x[-1:], self.final_norm_w, eps)
        return F.linear(last_h, self.lm_head_w)

    @torch.inference_mode()
    def _decode_forward_eager(
        self,
        token_ids: torch.Tensor,
        active_slots: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.cfg
        bsz = int(token_ids.shape[0])
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        eps = cfg.rms_norm_eps

        assert self.kv_pool.k_pool is not None and self.kv_pool.v_pool is not None
        ws = (
            (self._splitk_mid_o[:bsz], self._splitk_mid_lse[:bsz])
            if (self._splitk_mid_o is not None and self._splitk_mid_lse is not None)
            else None
        )

        x = F.embedding(token_ids, self.embed_tokens_w)
        for layer_idx, ql in enumerate(self.qwen_layers):
            residual = x
            h = qwen3_rms_norm(x, ql.input_ln_w, eps)
            qkv = F.linear(h, ql.qkv_w)
            q = qkv[:, :q_dim].view(bsz, cfg.num_attention_heads, cfg.head_dim).contiguous()
            k = qkv[:, q_dim : q_dim + kv_dim].view(bsz, cfg.num_kv_heads, cfg.head_dim).contiguous()
            v = qkv[:, q_dim + kv_dim :].view(bsz, cfg.num_kv_heads, cfg.head_dim).contiguous()

            q = qwen3_rms_norm(q, ql.q_norm_w, eps)
            k = qwen3_rms_norm(k, ql.k_norm_w, eps)
            q, k = apply_neox_rope(q, k, self.cos_table, self.sin_table, positions)

            k_layer = self.kv_pool.k_pool[layer_idx]
            v_layer = self.kv_pool.v_pool[layer_idx]
            paged_kv_write_decode(
                k_layer,
                v_layer,
                k,
                v,
                self.kv_pool.block_table,
                active_slots,
                positions,
            )
            attn = paged_gqa_decode(
                q,
                k_layer,
                v_layer,
                self.kv_pool.block_table,
                active_slots,
                seq_lens,
                max_kv_splits=self._max_kv_splits,
                workspace=ws,
            )
            x = residual + F.linear(attn.reshape(bsz, q_dim), ql.o_w)
            residual = x
            h2 = qwen3_rms_norm(x, ql.post_ln_w, eps)
            mlp_mid = fused_silu_mul(F.linear(h2, ql.gate_up_w))
            x = residual + F.linear(mlp_mid, ql.down_w)

        x = qwen3_rms_norm(x, self.final_norm_w, eps)
        return F.linear(x, self.lm_head_w)

    def _capture_decode_bucket(self, bucket_size: int) -> _DecodeGraphBucket:
        dev = self.device
        static_tokens = torch.zeros((bucket_size,), dtype=torch.long, device=dev)
        static_slots = torch.zeros((bucket_size,), dtype=torch.int32, device=dev)
        static_positions = torch.full((bucket_size,), -1, dtype=torch.int32, device=dev)
        static_seq_lens = torch.zeros((bucket_size,), dtype=torch.int32, device=dev)

        if self._graph_pool_handle is None:
            self._graph_pool_handle = torch.cuda.graph_pool_handle()

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(2):
                _ = self._decode_forward_eager(static_tokens, static_slots, static_positions, static_seq_lens)
        torch.cuda.current_stream(dev).wait_stream(s)

        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, pool=self._graph_pool_handle, stream=s):
            static_logits = self._decode_forward_eager(
                static_tokens,
                static_slots,
                static_positions,
                static_seq_lens,
            )
        torch.cuda.synchronize(dev)
        bucket = _DecodeGraphBucket(
            batch_size=bucket_size,
            pool_generation=self.kv_pool.generation,
            graph=graph,
            static_tokens=static_tokens,
            static_slots=static_slots,
            static_positions=static_positions,
            static_seq_lens=static_seq_lens,
            static_logits=static_logits,
        )
        self._decode_graphs[bucket_size] = bucket
        return bucket

    def _capture_all_decode_buckets(self) -> None:
        self._decode_graphs.clear()
        self._graph_pool_handle = None
        for bsz in self._bucket_sizes():
            self._capture_decode_bucket(bsz)

    def _run_decode_batch(self, streams: list[_ActiveStream]) -> torch.Tensor:
        n = len(streams)
        if not self.capture_graphs:
            toks = torch.tensor([st.last_token_id for st in streams], dtype=torch.long, device=self.device)
            slots = torch.tensor([st.slot for st in streams], dtype=torch.int32, device=self.device)
            pos = torch.tensor([st.seq_len for st in streams], dtype=torch.int32, device=self.device)
            slens = torch.tensor([st.seq_len + 1 for st in streams], dtype=torch.int32, device=self.device)
            return self._decode_forward_eager(toks, slots, pos, slens)

        bucket_sz = next((b for b in self._bucket_sizes() if b >= n), n)
        bucket = self._decode_graphs.get(bucket_sz)
        if bucket is None or bucket.pool_generation != self.kv_pool.generation:
            if bucket is not None and bucket.pool_generation != self.kv_pool.generation:
                self._decode_graphs.clear()
                self._graph_pool_handle = None
            bucket = self._capture_decode_bucket(bucket_sz)

        tok_cpu = [st.last_token_id for st in streams] + [0] * (bucket_sz - n)
        slot_cpu = [st.slot for st in streams] + [0] * (bucket_sz - n)
        pos_cpu = [st.seq_len for st in streams] + [-1] * (bucket_sz - n)
        len_cpu = [st.seq_len + 1 for st in streams] + [0] * (bucket_sz - n)

        bucket.static_tokens.copy_(torch.tensor(tok_cpu, dtype=torch.long))
        bucket.static_slots.copy_(torch.tensor(slot_cpu, dtype=torch.int32))
        bucket.static_positions.copy_(torch.tensor(pos_cpu, dtype=torch.int32))
        bucket.static_seq_lens.copy_(torch.tensor(len_cpu, dtype=torch.int32))
        bucket.graph.replay()
        return bucket.static_logits[:n]

    def _finish_stream(
        self,
        st: _ActiveStream,
        free_slots: collections.deque[int],
        *,
        reason: str = "stop",
        error: BaseException | None = None,
    ) -> None:
        self.kv_pool.free_slot(st.slot)
        free_slots.append(st.slot)
        st.prompt_embeds = None
        st.seen_mask = None
        st.req.finish_reason = reason
        st.req.error = error
        st.req.done_event.set()

    def _sample_for_stream(self, st: _ActiveStream, logits_1d: torch.Tensor) -> int:
        seen = st.seen_mask.unsqueeze(0) if st.seen_mask is not None else None
        tok = int(
            sample_next_tokens(
                logits_1d.unsqueeze(0),
                temperatures=[st.req.temperature],
                top_ks=[st.req.top_k],
                top_ps=[st.req.top_p],
                repetition_penalties=[st.req.repetition_penalty],
                seen_token_masks=seen,
            )[0].item()
        )
        if st.seen_mask is not None and 0 <= tok < st.seen_mask.numel():
            st.seen_mask[tok] = True
        return tok

    def _scheduler_loop(self) -> None:
        free_slots: collections.deque[int] = collections.deque(range(self.max_streams))
        waiting: collections.deque[_PendingRequest] = collections.deque()
        prefilling: list[_ActiveStream] = []
        decoding: list[_ActiveStream] = []

        while not self._stop_event.is_set():
            if not waiting and not prefilling and not decoding:
                try:
                    item = self._req_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    break
                waiting.append(item)

            while True:
                try:
                    item = self._req_queue.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    self._stop_event.set()
                    break
                waiting.append(item)

            if self._stop_event.is_set():
                break

            while waiting and free_slots:
                cand = waiting[0]
                if cand.cancel_event is not None and cand.cancel_event.is_set():
                    waiting.popleft()
                    cand.finish_reason = "cancelled"
                    cand.done_event.set()
                    continue
                init_pages = (len(cand.prompt_ids) + min(64, cand.max_new_tokens) + PAGE_SIZE - 1) // PAGE_SIZE
                if not self.kv_pool.can_satisfy(init_pages):
                    break
                waiting.popleft()
                slot = free_slots.popleft()
                try:
                    self.kv_pool.ensure_slot_tokens(slot, len(cand.prompt_ids) + min(64, cand.max_new_tokens))
                    p_embeds = self.build_prompt_embeddings(cand.prompt_ids, cand.audio_embeds)
                    cand.audio_embeds = torch.empty((0,), device=self.device)
                    seen_mask = None
                    if abs(cand.repetition_penalty - 1.0) > 1e-6:
                        seen_mask = torch.zeros((self.cfg.vocab_size,), dtype=torch.bool, device=self.device)
                        seen_mask[torch.tensor(cand.prompt_ids, dtype=torch.long, device=self.device)] = True
                    prefilling.append(
                        _ActiveStream(
                            slot=slot,
                            req=cand,
                            prompt_embeds=p_embeds,
                            prompt_len=len(cand.prompt_ids),
                            seen_mask=seen_mask,
                        )
                    )
                except BaseException as exc:
                    self.kv_pool.free_slot(slot)
                    free_slots.append(slot)
                    cand.error = exc
                    cand.done_event.set()

            if prefilling:
                st = prefilling[0]
                if st.req.cancel_event is not None and st.req.cancel_event.is_set():
                    prefilling.pop(0)
                    self._finish_stream(st, free_slots, reason="cancelled")
                else:
                    try:
                        assert st.prompt_embeds is not None
                        c_start = st.prefilled_len
                        c_end = min(st.prompt_len, c_start + PREFILL_CHUNK_SIZE)
                        is_last = c_end >= st.prompt_len
                        logits = self._prefill_chunk(
                            st.slot,
                            st.prompt_embeds[c_start:c_end],
                            c_start,
                            compute_last_logits=is_last,
                        )
                        st.prefilled_len = c_end
                        st.seq_len = c_end
                        if is_last:
                            prefilling.pop(0)
                            st.prompt_embeds = None
                            assert logits is not None
                            first_tok = self._sample_for_stream(st, logits[0])
                            if first_tok in self.eos_set:
                                self._finish_stream(st, free_slots, reason="stop")
                            else:
                                st.req.output_ids.append(first_tok)
                                st.last_token_id = first_tok
                                if len(st.req.output_ids) >= st.req.max_new_tokens or st.seq_len + 1 >= self.max_context_tokens:
                                    self._finish_stream(st, free_slots, reason="length")
                                else:
                                    decoding.append(st)
                    except BaseException as exc:
                        prefilling.pop(0)
                        self._finish_stream(st, free_slots, reason="error", error=exc)

            if decoding:
                ready_decode: list[_ActiveStream] = []
                for st in list(decoding):
                    if st.req.cancel_event is not None and st.req.cancel_event.is_set():
                        decoding.remove(st)
                        self._finish_stream(st, free_slots, reason="cancelled")
                        continue
                    try:
                        if not self.kv_pool.ensure_slot_tokens(st.slot, st.seq_len + 1):
                            continue
                        ready_decode.append(st)
                    except BaseException as exc:
                        decoding.remove(st)
                        self._finish_stream(st, free_slots, reason="error", error=exc)

                if ready_decode:
                    try:
                        batch_logits = self._run_decode_batch(ready_decode)
                        has_rep = any(abs(st.req.repetition_penalty - 1.0) > 1e-6 for st in ready_decode)
                        seen_batch = None
                        if has_rep:
                            seen_batch = torch.stack(
                                [
                                    st.seen_mask
                                    if st.seen_mask is not None
                                    else torch.zeros((self.cfg.vocab_size,), dtype=torch.bool, device=self.device)
                                    for st in ready_decode
                                ],
                                dim=0,
                            )
                        next_toks = sample_next_tokens(
                            batch_logits,
                            temperatures=[st.req.temperature for st in ready_decode],
                            top_ks=[st.req.top_k for st in ready_decode],
                            top_ps=[st.req.top_p for st in ready_decode],
                            repetition_penalties=[st.req.repetition_penalty for st in ready_decode],
                            seen_token_masks=seen_batch,
                        ).tolist()

                        for st, tok_val in zip(ready_decode, next_toks):
                            tok = int(tok_val)
                            st.seq_len += 1
                            if st.seen_mask is not None and 0 <= tok < st.seen_mask.numel():
                                st.seen_mask[tok] = True
                            if tok in self.eos_set:
                                decoding.remove(st)
                                self._finish_stream(st, free_slots, reason="stop")
                            else:
                                st.req.output_ids.append(tok)
                                st.last_token_id = tok
                                if (
                                    len(st.req.output_ids) >= st.req.max_new_tokens
                                    or st.seq_len + 1 >= self.max_context_tokens
                                ):
                                    decoding.remove(st)
                                    self._finish_stream(st, free_slots, reason="length")
                    except BaseException as exc:
                        for st in ready_decode:
                            if st in decoding:
                                decoding.remove(st)
                            self._finish_stream(st, free_slots, reason="error", error=exc)

        for st in [*prefilling, *decoding]:
            self._finish_stream(st, free_slots, reason="cancelled", error=RuntimeError("Engine stopped"))
        while waiting:
            r = waiting.popleft()
            r.error = RuntimeError("Engine stopped")
            r.done_event.set()

    def resolve_max_new_tokens(
        self,
        audio_duration_s: float,
        prompt_len: int,
        requested_max_new_tokens: int | None = None,
    ) -> int:
        remaining_ctx = max(1, self.max_context_tokens - int(prompt_len) - 1)
        if requested_max_new_tokens is not None:
            val = int(requested_max_new_tokens)
            if val < 1:
                raise ValueError("max_new_tokens must be at least 1.")
            return min(val, remaining_ctx)
        if audio_duration_s <= 0.0:
            scaled = min(self.cfg.default_max_new_tokens, EMPTY_AUDIO_OUTPUT_TOKENS)
        else:
            scaled = min(
                MAX_SCALED_OUTPUT_TOKENS,
                max(
                    min(self.cfg.default_max_new_tokens, MIN_SCALED_OUTPUT_TOKENS),
                    math.ceil(float(audio_duration_s) * OUTPUT_TOKENS_PER_AUDIO_SECOND),
                ),
            )
        return min(scaled, remaining_ctx)

    def transcribe(
        self,
        audio: str | Path | bytes | np.ndarray | torch.Tensor,
        *,
        prompt: str = "",
        language: str = "auto",
        max_new_tokens: int | None = None,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 50,
        repetition_penalty: float = 1.0,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Transcribe `audio` (thread-safe; concurrent callers dynamically batch on GPU)."""
        if not (0.0 < float(repetition_penalty) <= 2.0):
            raise ValueError("repetition_penalty must be in (0, 2].")
        if self._req_queue.qsize() >= self.max_pending_requests:
            raise EngineOverloadedError(
                f"MOSS server queue is full ({self.max_pending_requests} pending transcriptions)."
            )

        with self._state_lock:
            if self._sleeping:
                raise RuntimeError("MOSS engine is asleep; call /wake_up before transcribing.")
            self._active_requests += 1

        t0 = time.perf_counter()
        try:
            self.start()
            waveform, fingerprint = decode_audio_to_mono_16k(audio, target_sr=self.cfg.sampling_rate)
            duration_s = float(waveform.shape[0]) / float(self.cfg.sampling_rate)
            audio_embeds = self._encode_audio_cached(waveform, fingerprint)
            prompt_ids = self.build_prompt_ids(int(audio_embeds.shape[0]), prompt)
            budget = self.resolve_max_new_tokens(duration_s, len(prompt_ids), max_new_tokens)

            pending = _PendingRequest(
                request_id=fingerprint or f"req-{int(t0 * 1e6)}",
                prompt_ids=prompt_ids,
                audio_embeds=audio_embeds,
                audio_duration_s=duration_s,
                language=str(language or "auto"),
                max_new_tokens=budget,
                temperature=max(0.0, float(temperature)),
                top_p=float(top_p),
                top_k=int(top_k),
                repetition_penalty=float(repetition_penalty),
                cancel_event=cancel_event,
            )
            self._req_queue.put(pending)
            pending.done_event.wait()
            if pending.error is not None:
                raise pending.error

            raw_text = self.decode_fn(pending.output_ids)
            reply = build_verbose_transcription_response(
                raw_text,
                audio_duration_s=duration_s,
                language=language,
            )
            reply["finish_reason"] = pending.finish_reason
            reply["usage"] = {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(pending.output_ids),
                "total_tokens": len(prompt_ids) + len(pending.output_ids),
                "engine_time_s": round(time.perf_counter() - t0, 4),
            }
            return reply
        finally:
            with self._state_lock:
                self._active_requests -= 1


MossNativeEngine = MossModelRunner

__all__ = [
    "AUDIO_END_TOKEN",
    "AUDIO_PAD_TOKEN",
    "AUDIO_START_TOKEN",
    "DEFAULT_INITIAL_KV_PAGES",
    "DEFAULT_MAX_STREAMS",
    "DEFAULT_SYSTEM_PROMPT",
    "DEFAULT_TRANSCRIBE_DIARIZE_PROMPT",
    "EngineOverloadedError",
    "MossEngineConfig",
    "MossModelRunner",
    "MossNativeEngine",
    "MossWhisperFrontend",
    "PREFILL_CHUNK_SIZE",
    "Qwen3LayerWeights",
    "SAMPLE_RATE",
    "WhisperLayerWeights",
    "build_audio_span_ids",
    "build_slaney_mel_filters",
    "build_verbose_transcription_response",
    "decode_audio_to_mono_16k",
    "parse_moss_verbose_segments",
    "postprocess_moss_text",
    "render_moss_chat_prompt",
]
