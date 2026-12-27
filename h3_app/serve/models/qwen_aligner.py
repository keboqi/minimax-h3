"""Zero-`transformers` / zero-`qwen_asr` Qwen3-ForcedAligner-0.6B runner (`h3_app.serve.models.qwen_aligner`).

Implements `Qwen/Qwen3-ForcedAligner-0.6B` natively on PyTorch + Triton + Rust `tokenizers`:
- Pure-`tokenizers` BPE construction (`vocab.json` + `merges.txt` + `tokenizer_config.json`).
- Exact Whisper 128-bin Slaney log-mel spectrogram on GPU/CPU (variable length, no 30 s truncation).
- Exact 24-layer `Qwen3ASRAudioEncoder` (3× Conv2d stride-2 + `conv_out` + sinusoidal positions +
  windowed bidirectional attention matching `cu_seqlens` + `ln_post` + MLP projector).
- Single-pass non-autoregressive 28-layer Qwen3-0.6B Thinker (`hidden = 1024`, `16` Q / `8` KV × `128`,
  QK-RMSNorm, 1D RoPE `theta = 1e6`) projecting ONLY `<timestamp>` positions through `lm_head` (`5000`
  80 ms bins) + LIS monotonicity repair (`fix_timestamp`).
- `<0.2s` pinned-RAM `sleep()` & `wake_up()` via `offload_tensor_refs_to_cpu` / `restore_tensor_refs_to_device`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import queue
import re
import threading
from typing import Any, Callable, Sequence
import unicodedata

import numpy as np
import torch
import torch.nn.functional as F

from h3_app.dubbing.moss_engine import build_slaney_mel_filters, decode_audio_to_mono_16k
from h3_app.dubbing.tools_worker import (
    AlignmentTimingError,
    aligned_clip_words,
    aligned_line_words,
    alignment_language,
    normalized_text,
)
from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.kernels import apply_neox_rope, build_rope_cache, fused_silu_mul, qwen3_rms_norm
from h3_app.serve.memory import offload_tensor_refs_to_cpu, restore_tensor_refs_to_device
from h3_app.serve.models.qwen_voice import build_qwen3_tts_tokenizer

DEFAULT_QWEN_ALIGNER_MODEL_ID = "Qwen/Qwen3-ForcedAligner-0.6B"
DEFAULT_ALIGNER_BATCH_SIZE = 16
SAMPLE_RATE = 16000


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QwenForcedAlignerConfig:
    timestamp_token_id: int = 151705
    timestamp_segment_time: float = 80.0  # milliseconds per bin
    audio_start_token_id: int = 151669
    audio_end_token_id: int = 151670
    audio_token_id: int = 151676
    classify_num: int = 5000
    support_languages: tuple[str, ...] = (
        "Chinese",
        "Cantonese",
        "English",
        "German",
        "Spanish",
        "French",
        "Italian",
        "Portuguese",
        "Russian",
        "Korean",
        "Japanese",
    )

    # Audio encoder (`Qwen3ASRAudioEncoder`)
    num_mel_bins: int = 128
    audio_d_model: int = 1024
    downsample_hidden_size: int = 480
    encoder_layers: int = 24
    encoder_attention_heads: int = 16
    encoder_ffn_dim: int = 4096
    max_source_positions: int = 1500
    n_window: int = 50
    n_window_infer: int = 800
    conv_chunksize: int = 500
    audio_output_dim: int = 1024

    # Text / Thinker (`Qwen3` 0.6B)
    vocab_size: int = 152064
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 8192

    # Feature extractor (`WhisperFeatureExtractor`)
    sampling_rate: int = SAMPLE_RATE
    n_fft: int = 400
    hop_length: int = 160

    @classmethod
    def from_dir(cls, model_dir: Path) -> "QwenForcedAlignerConfig":
        folder = Path(model_dir)
        raw = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        pre_path = folder / "preprocessor_config.json"
        pre = json.loads(pre_path.read_text(encoding="utf-8")) if pre_path.is_file() else {}
        return cls.from_dicts(raw, preprocessor_cfg=pre)

    @classmethod
    def from_dicts(
        cls,
        raw: dict[str, Any],
        *,
        preprocessor_cfg: dict[str, Any] | None = None,
    ) -> "QwenForcedAlignerConfig":
        pre = preprocessor_cfg or {}
        th = raw.get("thinker_config") or raw
        ac = th.get("audio_config") or {}
        tc = th.get("text_config") or {}

        hidden = int(tc.get("hidden_size", 1024))
        n_heads = int(tc.get("num_attention_heads", 16))
        head_dim = int(tc.get("head_dim") or (hidden // n_heads))
        langs = tuple(str(x) for x in (raw.get("support_languages") or cls.support_languages))

        return cls(
            timestamp_token_id=int(raw.get("timestamp_token_id", 151705)),
            timestamp_segment_time=float(raw.get("timestamp_segment_time", 80.0)),
            audio_start_token_id=int(th.get("audio_start_token_id", 151669)),
            audio_end_token_id=int(th.get("audio_end_token_id", 151670)),
            audio_token_id=int(th.get("audio_token_id", 151676)),
            classify_num=int(th.get("classify_num", 5000)),
            support_languages=langs,
            num_mel_bins=int(pre.get("feature_size", ac.get("num_mel_bins", 128))),
            audio_d_model=int(ac.get("d_model", 1024)),
            downsample_hidden_size=int(ac.get("downsample_hidden_size", 480)),
            encoder_layers=int(ac.get("encoder_layers", 24)),
            encoder_attention_heads=int(ac.get("encoder_attention_heads", 16)),
            encoder_ffn_dim=int(ac.get("encoder_ffn_dim", 4096)),
            max_source_positions=int(ac.get("max_source_positions", 1500)),
            n_window=int(ac.get("n_window", 50)),
            n_window_infer=int(ac.get("n_window_infer", 800)),
            conv_chunksize=int(ac.get("conv_chunksize", 500)),
            audio_output_dim=int(ac.get("output_dim", hidden)),
            vocab_size=int(tc.get("vocab_size", 152064)),
            hidden_size=hidden,
            intermediate_size=int(tc.get("intermediate_size", 3072)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 28)),
            num_attention_heads=n_heads,
            num_key_value_heads=int(tc.get("num_key_value_heads", 8)),
            head_dim=head_dim,
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            rope_theta=float(tc.get("rope_theta", 1_000_000.0)),
            max_position_embeddings=int(tc.get("max_position_embeddings", 8192)),
            sampling_rate=int(pre.get("sampling_rate", SAMPLE_RATE)),
            n_fft=int(pre.get("n_fft", 400)),
            hop_length=int(pre.get("hop_length", 160)),
        )


# ---------------------------------------------------------------------------
# Text Processing & LIS Timestamp Repair (matching `Qwen3ForceAlignProcessor`)
# ---------------------------------------------------------------------------

_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")


def is_kept_char(ch: str) -> bool:
    if ch == "'":
        return True
    cat = unicodedata.category(ch)
    return cat.startswith("L") or cat.startswith("N")


def clean_align_token(token: str) -> str:
    return "".join(ch for ch in token if is_kept_char(ch))


def is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF
        or 0x2A700 <= code <= 0x2B73F
        or 0x2B740 <= code <= 0x2B81F
        or 0x2B820 <= code <= 0x2CEAF
        or 0xF900 <= code <= 0xFAFF
    )


def infer_align_language_from_text(text: str) -> str:
    """Infer a canonical alignment language from transcript script when language is omitted/auto."""
    s = str(text or "")
    if _KANA_RE.search(s):
        return "Japanese"
    if _HANGUL_RE.search(s):
        return "Korean"
    if any(is_cjk_char(ch) for ch in s):
        return "Chinese"
    if _CYRILLIC_RE.search(s):
        return "Russian"
    return "English"


def split_segment_with_chinese(seg: str) -> list[str]:
    tokens: list[str] = []
    buf: list[str] = []

    def _flush() -> None:
        if buf:
            tokens.append("".join(buf))
            buf.clear()

    for ch in seg:
        if is_cjk_char(ch):
            _flush()
            tokens.append(ch)
        else:
            buf.append(ch)
    _flush()
    return tokens


def tokenize_space_lang(text: str) -> list[str]:
    tokens: list[str] = []
    for seg in str(text or "").split():
        cleaned = clean_align_token(seg)
        if cleaned:
            tokens.extend(split_segment_with_chinese(cleaned))
    return tokens


def _tokenize_japanese_fallback(text: str) -> list[str]:
    """Pure-Python Japanese unit splitter used only when `nagisa` is not installed."""
    tokens: list[str] = []
    buf: list[str] = []

    def _flush() -> None:
        if buf:
            cleaned = clean_align_token("".join(buf))
            if cleaned:
                tokens.append(cleaned)
            buf.clear()

    for ch in str(text or ""):
        if is_cjk_char(ch) or _KANA_RE.match(ch):
            _flush()
            tokens.append(ch)
        elif is_kept_char(ch):
            buf.append(ch)
        else:
            _flush()
    _flush()
    return tokens


class QwenForcedAlignTextProcessor:
    """Word/character unit splitter and LIS monotonicity timestamp repairer."""

    def __init__(self) -> None:
        self._nagisa = None
        self._nagisa_checked = False
        self._ko_tokenizer = None
        self._ko_checked = False

    def tokenize_japanese(self, text: str) -> list[str]:
        if not self._nagisa_checked:
            self._nagisa_checked = True
            try:
                import nagisa  # type: ignore[import-not-found]

                self._nagisa = nagisa
            except ImportError:
                self._nagisa = None
        if self._nagisa is not None:
            words = self._nagisa.tagging(text).words
            return [cleaned for w in words if (cleaned := clean_align_token(w))]
        return _tokenize_japanese_fallback(text)

    def tokenize_korean(self, text: str) -> list[str]:
        if not self._ko_checked:
            self._ko_checked = True
            try:
                from soynlp.tokenizer import LTokenizer  # type: ignore[import-not-found]

                self._ko_tokenizer = LTokenizer()
            except ImportError:
                self._ko_tokenizer = None
        if self._ko_tokenizer is not None:
            raw_tokens = self._ko_tokenizer.tokenize(text)
            return [cleaned for w in raw_tokens if (cleaned := clean_align_token(w))]
        return tokenize_space_lang(text)

    def split_words(self, text: str, language: str = "") -> list[str]:
        lang = str(language or "").strip().lower()
        if lang == "japanese":
            return self.tokenize_japanese(text)
        if lang == "korean":
            return self.tokenize_korean(text)
        return tokenize_space_lang(text)

    @staticmethod
    def fix_timestamp(data: Sequence[float] | np.ndarray) -> list[int]:
        """Longest Increasing Subsequence (LIS) monotonicity repair matching `Qwen3ForceAlignProcessor.fix_timestamp`."""
        vals = data.tolist() if isinstance(data, np.ndarray) else list(data)
        n = len(vals)
        if n == 0:
            return []

        dp = [1] * n
        parent = [-1] * n
        for i in range(1, n):
            vi = vals[i]
            best_len = 1
            best_prev = -1
            for j in range(i):
                if vals[j] <= vi and dp[j] + 1 > best_len:
                    best_len = dp[j] + 1
                    best_prev = j
            dp[i] = best_len
            parent[i] = best_prev

        max_length = max(dp)
        idx = dp.index(max_length)
        is_normal = [False] * n
        while idx != -1:
            is_normal[idx] = True
            idx = parent[idx]

        result = list(vals)
        i = 0
        while i < n:
            if not is_normal[i]:
                j = i
                while j < n and not is_normal[j]:
                    j += 1
                anomaly_count = j - i
                left_val = None
                for k in range(i - 1, -1, -1):
                    if is_normal[k]:
                        left_val = result[k]
                        break
                right_val = None
                for k in range(j, n):
                    if is_normal[k]:
                        right_val = result[k]
                        break

                if anomaly_count <= 2:
                    for k in range(i, j):
                        if left_val is None:
                            result[k] = right_val
                        elif right_val is None:
                            result[k] = left_val
                        else:
                            result[k] = left_val if (k - (i - 1)) <= (j - k) else right_val
                else:
                    if left_val is not None and right_val is not None:
                        step = (right_val - left_val) / (anomaly_count + 1)
                        for k in range(i, j):
                            result[k] = left_val + step * (k - i + 1)
                    elif left_val is not None:
                        for k in range(i, j):
                            result[k] = left_val
                    elif right_val is not None:
                        for k in range(i, j):
                            result[k] = right_val
                i = j
            else:
                i += 1

        return [int(res) for res in result]

    def parse_timestamp(self, word_list: list[str], timestamp_ms: np.ndarray | Sequence[float]) -> list[dict[str, Any]]:
        fixed = self.fix_timestamp(timestamp_ms)
        out: list[dict[str, Any]] = []
        for i, word in enumerate(word_list):
            start_ms = fixed[i * 2]
            end_ms = fixed[i * 2 + 1]
            out.append(
                {
                    "text": word,
                    "start": round(start_ms / 1000.0, 3),
                    "end": round(end_ms / 1000.0, 3),
                }
            )
        return out


# ---------------------------------------------------------------------------
# Audio Feature Helpers
# ---------------------------------------------------------------------------


def feat_extract_output_length(input_length: int) -> int:
    """Exact output length of `Qwen3ASRAudioEncoder` 3× Conv2d(stride=2) on 100-frame windows."""
    n = int(input_length)
    leave = n % 100
    feat = (leave - 1) // 2 + 1
    return ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (n // 100) * 13


def build_sinusoids_pos_emb(length: int, channels: int, max_timescale: float = 10000.0) -> torch.Tensor:
    if channels % 2 != 0:
        raise ValueError("SinusoidsPositionEmbedding needs even channels input")
    half = channels // 2
    log_inc = math.log(max_timescale) / max(1, half - 1)
    inv_timescales = torch.exp(-log_inc * torch.arange(half, dtype=torch.float32))
    scaled_time = torch.arange(length, dtype=torch.float32).unsqueeze(1) * inv_timescales.unsqueeze(0)
    return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)


# ---------------------------------------------------------------------------
# Weight Containers
# ---------------------------------------------------------------------------


@dataclass
class _AudioEncoderLayerWeights:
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
class _Qwen3ThinkerLayerWeights:
    input_ln_w: torch.Tensor
    qkv_w: torch.Tensor
    q_norm_w: torch.Tensor
    k_norm_w: torch.Tensor
    o_w: torch.Tensor
    post_ln_w: torch.Tensor
    gate_up_w: torch.Tensor
    down_w: torch.Tensor


# ---------------------------------------------------------------------------
# Native Runner (`ManagedModelRunner`)
# ---------------------------------------------------------------------------


@dataclass
class _AlignWorkItem:
    samples: np.ndarray
    text: str
    language: str
    cancel_event: threading.Event | None
    done: threading.Event = field(default_factory=threading.Event)
    result: list[dict[str, Any]] | None = None
    error: BaseException | None = None


class QwenForcedAlignerRunner:
    """Native PyTorch + Triton runner for `Qwen/Qwen3-ForcedAligner-0.6B` inside `h3-serve`."""

    model_id: str = DEFAULT_QWEN_ALIGNER_MODEL_ID

    def __init__(
        self,
        cfg: QwenForcedAlignerConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
        encode_fn: Callable[[str], list[int]],
        conv2d1_w: torch.Tensor,
        conv2d1_b: torch.Tensor,
        conv2d2_w: torch.Tensor,
        conv2d2_b: torch.Tensor,
        conv2d3_w: torch.Tensor,
        conv2d3_b: torch.Tensor,
        conv_out_w: torch.Tensor,
        audio_layers: list[_AudioEncoderLayerWeights],
        audio_ln_post_w: torch.Tensor,
        audio_ln_post_b: torch.Tensor,
        audio_proj1_w: torch.Tensor,
        audio_proj1_b: torch.Tensor,
        audio_proj2_w: torch.Tensor,
        audio_proj2_b: torch.Tensor,
        embed_tokens_w: torch.Tensor,
        thinker_layers: list[_Qwen3ThinkerLayerWeights],
        final_norm_w: torch.Tensor,
        lm_head_w: torch.Tensor,
        max_batch_size: int = DEFAULT_ALIGNER_BATCH_SIZE,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.encode_fn = encode_fn
        self.max_batch_size = max(1, int(max_batch_size))
        self.text_processor = QwenForcedAlignTextProcessor()

        # Audio encoder weights
        self.conv2d1_w = conv2d1_w
        self.conv2d1_b = conv2d1_b
        self.conv2d2_w = conv2d2_w
        self.conv2d2_b = conv2d2_b
        self.conv2d3_w = conv2d3_w
        self.conv2d3_b = conv2d3_b
        self.conv_out_w = conv_out_w
        self.audio_layers = audio_layers
        self.audio_ln_post_w = audio_ln_post_w
        self.audio_ln_post_b = audio_ln_post_b
        self.audio_proj1_w = audio_proj1_w
        self.audio_proj1_b = audio_proj1_b
        self.audio_proj2_w = audio_proj2_w
        self.audio_proj2_b = audio_proj2_b

        # Thinker weights
        self.embed_tokens_w = embed_tokens_w
        self.thinker_layers = thinker_layers
        self.final_norm_w = final_norm_w
        self.lm_head_w = lm_head_w

        # Precomputed buffers (lightweight, rebuilt on wake)
        self._mel_filters: torch.Tensor | None = None
        self._hann_window: torch.Tensor | None = None
        self._audio_pos_emb: torch.Tensor | None = None
        self._rope_cos: torch.Tensor | None = None
        self._rope_sin: torch.Tensor | None = None
        self._init_buffers(device)

        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sleeping = False
        self._active_requests = 0
        self._align_calls = 0
        self._coalesced_batches = 0
        self._req_queue: queue.Queue[_AlignWorkItem | None] = queue.Queue()
        self._stop_worker = threading.Event()
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="h3-serve-qwen-aligner",
            daemon=True,
        )
        self._worker_thread.start()

    def _init_buffers(self, device: torch.device) -> None:
        mel_np = build_slaney_mel_filters(
            num_frequency_bins=self.cfg.n_fft // 2 + 1,
            num_mel_filters=self.cfg.num_mel_bins,
            min_frequency=0.0,
            max_frequency=float(self.cfg.sampling_rate // 2),
            sampling_rate=self.cfg.sampling_rate,
        )
        self._mel_filters = torch.from_numpy(mel_np.T.copy()).to(device=device, dtype=torch.float32)
        self._hann_window = torch.hann_window(self.cfg.n_fft, dtype=torch.float32, device=device)
        self._audio_pos_emb = build_sinusoids_pos_emb(
            self.cfg.max_source_positions,
            self.cfg.audio_d_model,
        ).to(device=device, dtype=self.dtype)
        cos, sin = build_rope_cache(
            self.cfg.max_position_embeddings,
            self.cfg.head_dim,
            self.cfg.rope_theta,
            device,
            dtype=self.dtype,
        )
        self._rope_cos = cos
        self._rope_sin = sin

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
        # ~0.9B total params in bf16 (~1.8 GiB) + ~0.4 GiB activation headroom
        return 2.2 * 1024.0

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "active_requests": int(self._active_requests),
                "queued_items": int(self._req_queue.qsize()),
                "align_calls": int(self._align_calls),
                "coalesced_batches": int(self._coalesced_batches),
                "max_batch_size": int(self.max_batch_size),
            }

    def _weight_tensor_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            (self, "conv2d1_w"),
            (self, "conv2d1_b"),
            (self, "conv2d2_w"),
            (self, "conv2d2_b"),
            (self, "conv2d3_w"),
            (self, "conv2d3_b"),
            (self, "conv_out_w"),
            (self, "audio_ln_post_w"),
            (self, "audio_ln_post_b"),
            (self, "audio_proj1_w"),
            (self, "audio_proj1_b"),
            (self, "audio_proj2_w"),
            (self, "audio_proj2_b"),
            (self, "embed_tokens_w"),
            (self, "final_norm_w"),
            (self, "lm_head_w"),
        ]
        for layer in self.audio_layers:
            for attr in (
                "ln1_w",
                "ln1_b",
                "qkv_w",
                "qkv_b",
                "out_w",
                "out_b",
                "ln2_w",
                "ln2_b",
                "fc1_w",
                "fc1_b",
                "fc2_w",
                "fc2_b",
            ):
                refs.append((layer, attr))
        for layer in self.thinker_layers:
            for attr in (
                "input_ln_w",
                "qkv_w",
                "q_norm_w",
                "k_norm_w",
                "o_w",
                "post_ln_w",
                "gate_up_w",
                "down_w",
            ):
                refs.append((layer, attr))
        return refs

    def sleep(self) -> None:
        with self._lock:
            with self._state_lock:
                if self._sleeping:
                    return
                if self._active_requests > 0:
                    raise RuntimeError("Cannot sleep QwenForcedAlignerRunner while requests are active")
            self._mel_filters = None
            self._hann_window = None
            self._audio_pos_emb = None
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
            self._init_buffers(self.device)
            with self._state_lock:
                self._sleeping = False

    def stop(self) -> None:
        self._stop_worker.set()
        self._req_queue.put(None)
        if self._worker_thread.is_alive() and threading.current_thread() is not self._worker_thread:
            self._worker_thread.join(timeout=5.0)
        with self._lock:
            for obj, attr in self._weight_tensor_refs():
                if hasattr(obj, attr):
                    setattr(obj, attr, None)
            self.audio_layers.clear()
            self.thinker_layers.clear()
            self._mel_filters = None
            self._hann_window = None
            self._audio_pos_emb = None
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
        model_id: str = DEFAULT_QWEN_ALIGNER_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        max_batch_size: int = DEFAULT_ALIGNER_BATCH_SIZE,
        encode_fn: Callable[[str], list[int]] | None = None,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "QwenForcedAlignerRunner":
        folder = Path(model_dir).resolve()
        dev = torch.device(device)
        if dtype is None:
            if dev.type == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32

        cfg = QwenForcedAlignerConfig.from_dir(folder)
        if encode_fn is None:
            encode_fn = build_qwen3_tts_tokenizer(folder)

        stamp("DMA-streaming Qwen3-ForcedAligner-0.6B weights")
        with PinnedBulkLoader(dev) as bulk:
            raw_t = bulk.load_all_from_dir(
                folder,
                dtype_for=lambda _name, src_dt: dtype if src_dt.is_floating_point else src_dt,
            )

        audio_layers: list[_AudioEncoderLayerWeights] = []
        for i in range(cfg.encoder_layers):
            p = f"thinker.audio_tower.layers.{i}"
            qw = raw_t.pop(f"{p}.self_attn.q_proj.weight")
            kw = raw_t.pop(f"{p}.self_attn.k_proj.weight")
            vw = raw_t.pop(f"{p}.self_attn.v_proj.weight")
            qb = raw_t.pop(f"{p}.self_attn.q_proj.bias")
            kb = raw_t.pop(f"{p}.self_attn.k_proj.bias")
            vb = raw_t.pop(f"{p}.self_attn.v_proj.bias")
            audio_layers.append(
                _AudioEncoderLayerWeights(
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
            del qw, kw, vw, qb, kb, vb

        thinker_layers: list[_Qwen3ThinkerLayerWeights] = []
        for i in range(cfg.num_hidden_layers):
            p = f"thinker.model.layers.{i}"
            qw = raw_t.pop(f"{p}.self_attn.q_proj.weight")
            kw = raw_t.pop(f"{p}.self_attn.k_proj.weight")
            vw = raw_t.pop(f"{p}.self_attn.v_proj.weight")
            gw = raw_t.pop(f"{p}.mlp.gate_proj.weight")
            uw = raw_t.pop(f"{p}.mlp.up_proj.weight")
            thinker_layers.append(
                _Qwen3ThinkerLayerWeights(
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

        runner = cls(
            cfg,
            device=dev,
            dtype=dtype,
            encode_fn=encode_fn,
            conv2d1_w=raw_t.pop("thinker.audio_tower.conv2d1.weight"),
            conv2d1_b=raw_t.pop("thinker.audio_tower.conv2d1.bias"),
            conv2d2_w=raw_t.pop("thinker.audio_tower.conv2d2.weight"),
            conv2d2_b=raw_t.pop("thinker.audio_tower.conv2d2.bias"),
            conv2d3_w=raw_t.pop("thinker.audio_tower.conv2d3.weight"),
            conv2d3_b=raw_t.pop("thinker.audio_tower.conv2d3.bias"),
            conv_out_w=raw_t.pop("thinker.audio_tower.conv_out.weight"),
            audio_layers=audio_layers,
            audio_ln_post_w=raw_t.pop("thinker.audio_tower.ln_post.weight"),
            audio_ln_post_b=raw_t.pop("thinker.audio_tower.ln_post.bias"),
            audio_proj1_w=raw_t.pop("thinker.audio_tower.proj1.weight"),
            audio_proj1_b=raw_t.pop("thinker.audio_tower.proj1.bias"),
            audio_proj2_w=raw_t.pop("thinker.audio_tower.proj2.weight"),
            audio_proj2_b=raw_t.pop("thinker.audio_tower.proj2.bias"),
            embed_tokens_w=raw_t.pop("thinker.model.embed_tokens.weight"),
            thinker_layers=thinker_layers,
            final_norm_w=raw_t.pop("thinker.model.norm.weight"),
            lm_head_w=raw_t.pop("thinker.lm_head.weight"),
            max_batch_size=max_batch_size,
        )
        runner.model_id = model_id
        raw_t.clear()
        return runner

    # ------------------------------------------------------------------
    # Forward Pass (Mel -> Audio Encoder -> Thinker -> Timestamp Bins)
    # ------------------------------------------------------------------

    def _extract_mel(self, samples_16k: np.ndarray) -> torch.Tensor:
        """Compute Whisper log-mel `[num_mel_bins, T]` matching `WhisperFeatureExtractor(truncation=False)`."""
        assert self._mel_filters is not None and self._hann_window is not None
        wav = torch.from_numpy(np.ascontiguousarray(samples_16k, dtype=np.float32)).to(self.device)
        if wav.numel() < self.cfg.n_fft:
            wav = F.pad(wav, (0, self.cfg.n_fft - wav.numel()))
        stft = torch.stft(
            wav,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
            window=self._hann_window,
            return_complex=True,
        )
        magnitudes = stft[..., :-1].abs().pow(2)
        mel = self._mel_filters @ magnitudes
        log_spec = torch.clamp(mel, min=1e-10).log10()
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        return log_spec.to(self.dtype)

    def _encode_audio(self, mel: torch.Tensor) -> torch.Tensor:
        """Run `Qwen3ASRAudioEncoder` on a single unpadded log-mel `[num_mel_bins, L]` -> `[T_audio, output_dim]`."""
        return self._encode_audio_batch([mel])[0]

    def _encode_audio_batch(self, mels: list[torch.Tensor]) -> list[torch.Tensor]:
        """Run `Qwen3ASRAudioEncoder` across multiple unpadded log-mels in one batched GPU pass.

        Preserves exact per-clip chunking and `cu_seqlens` window boundaries (zero cross-clip attention).
        """
        if not mels:
            return []
        assert self._audio_pos_emb is not None
        cfg = self.cfg
        chunk_size = cfg.n_window * 2  # 100
        win_mult = max(1, cfg.n_window_infer // chunk_size)

        all_chunks: list[torch.Tensor] = []
        all_chunk_after_lens: list[int] = []
        clip_after_lens: list[int] = []
        window_spans: list[tuple[int, int]] = []
        token_cursor = 0

        for mel in mels:
            feat_len = int(mel.shape[1])
            num_chunks = max(1, (feat_len + chunk_size - 1) // chunk_size)
            chunk_lengths = [chunk_size] * num_chunks
            rem = feat_len % chunk_size
            if rem != 0:
                chunk_lengths[-1] = rem
            all_chunks.extend(mel.transpose(0, 1).split(chunk_lengths, dim=0))
            c_after = [feat_extract_output_length(cl) for cl in chunk_lengths]
            all_chunk_after_lens.extend(c_after)

            clip_total_t = sum(c_after)
            clip_after_lens.append(clip_total_t)
            clip_win = max(1, max(c_after) * win_mult)
            pos = 0
            while pos < clip_total_t:
                w = min(clip_win, clip_total_t - pos)
                window_spans.append((token_cursor + pos, token_cursor + pos + w))
                pos += w
            token_cursor += clip_total_t

        padded_feature = torch.nn.utils.rnn.pad_sequence(all_chunks, batch_first=True).transpose(1, 2).unsqueeze(1)
        max_t_c = max(all_chunk_after_lens)
        padded_mask_after_cnn = torch.zeros((len(all_chunks), max_t_c), dtype=torch.bool, device=self.device)
        for ci, fl in enumerate(all_chunk_after_lens):
            padded_mask_after_cnn[ci, :fl] = True

        conv_outs: list[torch.Tensor] = []
        for chunk in padded_feature.split(cfg.conv_chunksize, dim=0):
            x = F.gelu(F.conv2d(chunk, self.conv2d1_w, self.conv2d1_b, stride=2, padding=1))
            x = F.gelu(F.conv2d(x, self.conv2d2_w, self.conv2d2_b, stride=2, padding=1))
            x = F.gelu(F.conv2d(x, self.conv2d3_w, self.conv2d3_b, stride=2, padding=1))
            conv_outs.append(x)
        padded_embed = torch.cat(conv_outs, dim=0)
        b, c, f, t = padded_embed.shape
        padded_embed = F.linear(padded_embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f), self.conv_out_w)
        padded_embed = padded_embed + self._audio_pos_emb[:t].unsqueeze(0)
        hidden = padded_embed[padded_mask_after_cnn]  # `[total_T, d_model]`

        total_t = int(hidden.shape[0])
        d_model = cfg.audio_d_model
        n_heads = cfg.encoder_attention_heads
        head_dim = d_model // n_heads
        clamp_fp16 = (torch.finfo(torch.float16).max - 1000.0) if hidden.dtype == torch.float16 else None

        # Group windows by exact length so equal-length windows run in a single batched SDPA call.
        length_groups: dict[int, list[tuple[int, int]]] = {}
        for s_idx, e_idx in window_spans:
            length_groups.setdefault(e_idx - s_idx, []).append((s_idx, e_idx))

        single_uniform = len(length_groups) == 1
        uniform_len = next(iter(length_groups)) if single_uniform else 0
        uniform_count = len(window_spans) if single_uniform else 0

        for layer in self.audio_layers:
            residual = hidden
            x = F.layer_norm(hidden, (d_model,), layer.ln1_w, layer.ln1_b)
            qkv = F.linear(x, layer.qkv_w, layer.qkv_b)
            q, k, v = qkv.chunk(3, dim=-1)

            if single_uniform:
                q_w = q.view(uniform_count, uniform_len, n_heads, head_dim).transpose(1, 2)
                k_w = k.view(uniform_count, uniform_len, n_heads, head_dim).transpose(1, 2)
                v_w = v.view(uniform_count, uniform_len, n_heads, head_dim).transpose(1, 2)
                attn_out = F.scaled_dot_product_attention(q_w, k_w, v_w, is_causal=False)
                attn_out = attn_out.transpose(1, 2).contiguous().view(total_t, d_model)
            else:
                attn_out = torch.empty((total_t, d_model), dtype=hidden.dtype, device=self.device)
                for wlen, spans in length_groups.items():
                    if len(spans) == 1:
                        s0, e0 = spans[0]
                        q_w = q[s0:e0].view(1, wlen, n_heads, head_dim).transpose(1, 2)
                        k_w = k[s0:e0].view(1, wlen, n_heads, head_dim).transpose(1, 2)
                        v_w = v[s0:e0].view(1, wlen, n_heads, head_dim).transpose(1, 2)
                        out_w = F.scaled_dot_product_attention(q_w, k_w, v_w, is_causal=False)
                        attn_out[s0:e0] = out_w.transpose(1, 2).contiguous().view(wlen, d_model)
                    else:
                        q_w = torch.stack([q[s0:e0] for s0, e0 in spans], dim=0).view(len(spans), wlen, n_heads, head_dim).transpose(1, 2)
                        k_w = torch.stack([k[s0:e0] for s0, e0 in spans], dim=0).view(len(spans), wlen, n_heads, head_dim).transpose(1, 2)
                        v_w = torch.stack([v[s0:e0] for s0, e0 in spans], dim=0).view(len(spans), wlen, n_heads, head_dim).transpose(1, 2)
                        out_w = F.scaled_dot_product_attention(q_w, k_w, v_w, is_causal=False)
                        out_w = out_w.transpose(1, 2).contiguous().view(len(spans), wlen, d_model)
                        for idx_w, (s0, e0) in enumerate(spans):
                            attn_out[s0:e0] = out_w[idx_w]

            hidden = residual + F.linear(attn_out, layer.out_w, layer.out_b)
            residual = hidden
            x = F.layer_norm(hidden, (d_model,), layer.ln2_w, layer.ln2_b)
            x = F.gelu(F.linear(x, layer.fc1_w, layer.fc1_b))
            hidden = residual + F.linear(x, layer.fc2_w, layer.fc2_b)
            if clamp_fp16 is not None:
                hidden = hidden.clamp(min=-clamp_fp16, max=clamp_fp16)

        hidden = F.layer_norm(hidden, (d_model,), self.audio_ln_post_w, self.audio_ln_post_b)
        hidden = F.gelu(F.linear(hidden, self.audio_proj1_w, self.audio_proj1_b))
        hidden = F.linear(hidden, self.audio_proj2_w, self.audio_proj2_b)
        return list(hidden.split(clip_after_lens, dim=0))

    def _ensure_rope_capacity(self, seq_len: int) -> None:
        assert self._rope_cos is not None and self._rope_sin is not None
        if seq_len > self._rope_cos.shape[0]:
            new_cap = max(seq_len, self._rope_cos.shape[0] * 2)
            self._rope_cos, self._rope_sin = build_rope_cache(
                new_cap,
                self.cfg.head_dim,
                self.cfg.rope_theta,
                self.device,
                dtype=self.dtype,
            )

    def _forward_thinker_batch(
        self,
        seq_embeds: list[torch.Tensor],
        ts_positions: list[list[int]],
    ) -> list[torch.Tensor]:
        """Run 28-layer Qwen3 Thinker on a batch of `[S_i, H]` embeddings and return argmax bins per sample."""
        cfg = self.cfg
        bsz = len(seq_embeds)
        lengths = [int(e.shape[0]) for e in seq_embeds]
        max_len = max(lengths)
        self._ensure_rope_capacity(max_len)
        assert self._rope_cos is not None and self._rope_sin is not None

        if bsz == 1:
            hidden = seq_embeds[0].unsqueeze(0)  # `[1, S, H]`
            attn_mask: torch.Tensor | None = None
            use_causal_flag = True
        else:
            hidden = torch.zeros((bsz, max_len, cfg.hidden_size), dtype=self.dtype, device=self.device)
            for bi, emb in enumerate(seq_embeds):
                hidden[bi, : emb.shape[0]] = emb
            # Causal mask + right-padding mask (`True` = attend)
            causal = torch.tril(torch.ones((max_len, max_len), dtype=torch.bool, device=self.device))
            key_valid = torch.arange(max_len, device=self.device).unsqueeze(0) < torch.tensor(
                lengths, device=self.device
            ).unsqueeze(1)
            attn_mask = causal.unsqueeze(0).unsqueeze(0) & key_valid.unsqueeze(1).unsqueeze(2)
            use_causal_flag = False

        positions_1d = torch.arange(max_len, dtype=torch.long, device=self.device)
        positions_flat = positions_1d.unsqueeze(0).expand(bsz, max_len).reshape(-1)
        n_rows = bsz * max_len

        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        n_rep = cfg.num_attention_heads // cfg.num_key_value_heads

        for layer in self.thinker_layers:
            residual = hidden
            x = qwen3_rms_norm(hidden, layer.input_ln_w, cfg.rms_norm_eps)
            qkv = F.linear(x, layer.qkv_w)
            q, k, v = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
            q_flat = qwen3_rms_norm(q.view(n_rows, cfg.num_attention_heads, cfg.head_dim), layer.q_norm_w, cfg.rms_norm_eps)
            k_flat = qwen3_rms_norm(k.view(n_rows, cfg.num_key_value_heads, cfg.head_dim), layer.k_norm_w, cfg.rms_norm_eps)
            q_flat, k_flat = apply_neox_rope(q_flat, k_flat, self._rope_cos, self._rope_sin, positions_flat)

            q_t = q_flat.view(bsz, max_len, cfg.num_attention_heads, cfg.head_dim).transpose(1, 2)
            k_t = k_flat.view(bsz, max_len, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
            v_t = v.view(bsz, max_len, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
            if n_rep > 1:
                k_t = k_t.repeat_interleave(n_rep, dim=1)
                v_t = v_t.repeat_interleave(n_rep, dim=1)

            if use_causal_flag:
                attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
            else:
                attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, attn_mask=attn_mask, is_causal=False)
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, max_len, q_dim)
            hidden = residual + F.linear(attn_out, layer.o_w)

            residual = hidden
            x = qwen3_rms_norm(hidden, layer.post_ln_w, cfg.rms_norm_eps)
            x = fused_silu_mul(F.linear(x, layer.gate_up_w))
            hidden = residual + F.linear(x, layer.down_w)

        hidden = qwen3_rms_norm(hidden, self.final_norm_w, cfg.rms_norm_eps)

        # Slice ONLY `<timestamp>` positions before `lm_head` (`[5000, 1024]`)!
        out_bins: list[torch.Tensor] = []
        for bi, pos_list in enumerate(ts_positions):
            if not pos_list:
                out_bins.append(torch.empty((0,), dtype=torch.long))
                continue
            idx_t = torch.tensor(pos_list, dtype=torch.long, device=self.device)
            ts_h = hidden[bi].index_select(0, idx_t)
            logits = F.linear(ts_h, self.lm_head_w)
            out_bins.append(logits.argmax(dim=-1).to("cpu"))
        return out_bins

    @torch.inference_mode()
    def _run_microbatch_locked(self, items: list[_AlignWorkItem]) -> None:
        """Execute one coalesced micro-batch of up to `max_batch_size` clips on the GPU."""
        active_items: list[_AlignWorkItem] = []
        word_lists: list[list[str]] = []
        mels: list[torch.Tensor] = []

        for item in items:
            if item.cancel_event is not None and item.cancel_event.is_set():
                item.result = []
                item.done.set()
                continue
            wlist = self.text_processor.split_words(item.text, item.language)
            if not wlist:
                item.result = []
                item.done.set()
                continue
            mels.append(self._extract_mel(item.samples))
            word_lists.append(wlist)
            active_items.append(item)

        if not active_items:
            return

        audio_embs = self._encode_audio_batch(mels)
        start_emb = self.embed_tokens_w[self.cfg.audio_start_token_id].unsqueeze(0)

        seq_embeds: list[torch.Tensor] = []
        ts_positions: list[list[int]] = []
        for audio_emb, wlist in zip(audio_embs, word_lists):
            t_audio = int(audio_emb.shape[0])
            suffix_ids: list[int] = [self.cfg.audio_end_token_id]
            ts_pos: list[int] = []
            prefix_offset = 1 + t_audio
            for w in wlist:
                suffix_ids.extend(self.encode_fn(w))
                p0 = prefix_offset + len(suffix_ids)
                suffix_ids.append(self.cfg.timestamp_token_id)
                suffix_ids.append(self.cfg.timestamp_token_id)
                ts_pos.append(p0)
                ts_pos.append(p0 + 1)

            suffix_t = torch.tensor(suffix_ids, dtype=torch.long, device=self.device)
            suffix_emb = F.embedding(suffix_t, self.embed_tokens_w)
            seq_embeds.append(torch.cat((start_emb, audio_emb, suffix_emb), dim=0))
            ts_positions.append(ts_pos)

        bin_lists = self._forward_thinker_batch(seq_embeds, ts_positions)
        for item, wlist, bins in zip(active_items, word_lists, bin_lists):
            ts_ms = bins.numpy().astype(np.float64) * self.cfg.timestamp_segment_time
            item.result = self.text_processor.parse_timestamp(wlist, ts_ms)
            item.done.set()

    def _worker_loop(self) -> None:
        """Background micro-batcher coalescing concurrent alignment requests into GPU batches."""
        while not self._stop_worker.is_set():
            first = self._req_queue.get()
            if first is None:
                return
            batch: list[_AlignWorkItem] = [first]
            while len(batch) < self.max_batch_size:
                try:
                    nxt = self._req_queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    self._stop_worker.set()
                    break
                batch.append(nxt)

            try:
                with self._lock:
                    if self._sleeping:
                        raise RuntimeError("QwenForcedAlignerRunner is sleeping; wake_up() before inference")
                    self._run_microbatch_locked(batch)
                with self._state_lock:
                    self._align_calls += len(batch)
                    self._coalesced_batches += 1
            except BaseException as exc:
                for item in batch:
                    if not item.done.is_set():
                        item.error = exc
                        item.done.set()

    def align_batch_samples(
        self,
        samples_list: list[np.ndarray],
        texts: list[str],
        languages: list[str],
        *,
        cancel_event: threading.Event | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Align a batch of `(mono_16k_float32, text, language)` items via the coalescing micro-batch worker."""
        if not samples_list:
            return []
        if not (len(samples_list) == len(texts) == len(languages)):
            raise ValueError("Batch size mismatch between audio, text, and language lists")

        with self._state_lock:
            if self._sleeping:
                raise RuntimeError("QwenForcedAlignerRunner is sleeping; wake_up() before inference")
            self._active_requests += 1
        try:
            work_items = [
                _AlignWorkItem(samples=s, text=t, language=lang, cancel_event=cancel_event)
                for s, t, lang in zip(samples_list, texts, languages)
            ]
            for item in work_items:
                self._req_queue.put(item)
            results: list[list[dict[str, Any]]] = []
            for item in work_items:
                item.done.wait()
                if item.error is not None:
                    raise item.error
                results.append(item.result if item.result is not None else [])
            return results
        finally:
            with self._state_lock:
                self._active_requests = max(0, self._active_requests - 1)

    # ------------------------------------------------------------------
    # High-Level `align_lines` / `align_words` Operations (HTTP Dispatch)
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_clip_items(
        items: list[dict[str, Any]],
        text: str,
        duration: float | None = None,
        offset: float = 0.0,
    ) -> list[dict[str, Any]]:
        if offset:
            items = [{**w, "start": round(float(w["start"]) - offset, 3), "end": round(float(w["end"]) - offset, 3)} for w in items]
        if duration is not None:
            return aligned_clip_words(text, items, float(duration))
        return aligned_line_words([text], items)[0]

    def _padded_retry_align(
        self,
        samples: np.ndarray,
        text: str,
        language: str,
        *,
        duration: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[dict[str, Any]]:
        """Re-align with a 0.24 s silence margin to shift the acoustic window after `AlignmentTimingError`."""
        pad = round(0.24 * SAMPLE_RATE)
        padded = np.pad(samples, (pad, pad))
        retry_items = self.align_batch_samples([padded], [text], [language], cancel_event=cancel_event)[0]
        eff_dur = duration if duration is not None else (len(samples) / float(SAMPLE_RATE))
        return self._validate_clip_items(retry_items, text, eff_dur, offset=pad / float(SAMPLE_RATE))

    def align_lines_request(
        self,
        *,
        audio_source: Path | bytes,
        lines: list[str],
        language: str = "",
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Align a multi-line script against one audio clip, matching `tools_worker.align_lines`."""
        cleaned_lines = [str(ln or "").strip() for ln in lines if str(ln or "").strip()]
        if not cleaned_lines:
            raise ValueError("lines must not be empty")
        requested = str(language or "").strip()
        resolved = alignment_language(requested)
        if resolved is None:
            raise ValueError(f"Word alignment does not support language: {requested}")
        joined_text = " ".join(cleaned_lines)
        effective_lang = resolved or infer_align_language_from_text(joined_text)
        samples, _decoded_dur = decode_audio_to_mono_16k(audio_source)
        if samples.size == 0:
            raise ValueError("Audio clip is empty and cannot be aligned")

        raw_items = self.align_batch_samples([samples], [joined_text], [effective_lang], cancel_event=cancel_event)[0]
        try:
            words = aligned_line_words(cleaned_lines, raw_items)
        except AlignmentTimingError:
            pad = round(0.24 * SAMPLE_RATE)
            padded = np.pad(samples, (pad, pad))
            padded_items = self.align_batch_samples([padded], [joined_text], [effective_lang], cancel_event=cancel_event)[0]
            offset = pad / float(SAMPLE_RATE)
            shifted = [
                {**w, "start": round(float(w["start"]) - offset, 3), "end": round(float(w["end"]) - offset, 3)}
                for w in padded_items
            ]
            words = aligned_line_words(cleaned_lines, shifted)
        bounds = [(line[0]["start"], line[-1]["end"]) for line in words]
        return {"bounds": bounds, "words": words, "language": effective_lang}

    def align_words_request(
        self,
        *,
        clips: list[dict[str, Any]],
        audio_sources: list[Path | bytes | None],
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Batch-align many short clips with per-clip validation and 0.24 s padded retry, matching `tools_worker.align_words`."""
        n = len(clips)
        out: list[list[dict[str, Any]] | None] = [None] * n
        errors: list[str] = [""] * n
        resolved_languages: list[str] = [""] * n

        ready_indices: list[int] = []
        ready_samples: list[np.ndarray] = []
        ready_texts: list[str] = []
        ready_langs: list[str] = []

        decode_candidates: list[tuple[int, Path | bytes, str, str]] = []
        for idx, (clip, src) in enumerate(zip(clips, audio_sources)):
            text = str(clip.get("text") or "")
            requested = str(clip.get("language") or "").strip()
            resolved = alignment_language(requested)
            if resolved is None:
                errors[idx] = f"Word alignment does not support language: {requested}"
                continue
            effective_lang = resolved or infer_align_language_from_text(text)
            resolved_languages[idx] = effective_lang
            if not normalized_text(text):
                errors[idx] = "Clip text has no alignable words"
                continue
            if src is None:
                errors[idx] = "Missing audio source for clip"
                continue
            decode_candidates.append((idx, src, text, effective_lang))

        def _decode_one(entry: tuple[int, Path | bytes, str, str]) -> tuple[int, np.ndarray | None, str, str, str]:
            idx, src, text, lang = entry
            try:
                samples, _decoded_dur = decode_audio_to_mono_16k(src)
                if samples.size == 0:
                    return idx, None, text, lang, "Audio clip is empty"
                return idx, samples, text, lang, ""
            except Exception as exc:
                return idx, None, text, lang, f"Could not decode audio: {exc}"

        if len(decode_candidates) >= 4:
            with ThreadPoolExecutor(max_workers=min(8, len(decode_candidates))) as pool:
                decoded_rows = list(pool.map(_decode_one, decode_candidates))
        else:
            decoded_rows = [_decode_one(c) for c in decode_candidates]

        for idx, samples, text, effective_lang, dec_err in decoded_rows:
            if dec_err or samples is None:
                errors[idx] = dec_err or "Could not decode audio"
                continue
            ready_indices.append(idx)
            ready_samples.append(samples)
            ready_texts.append(text)
            ready_langs.append(effective_lang)

        if ready_indices:
            try:
                batch_items = self.align_batch_samples(
                    ready_samples,
                    ready_texts,
                    ready_langs,
                    cancel_event=cancel_event,
                )
            except Exception as exc:
                batch_items = [[] for _ in ready_indices]
                for idx in ready_indices:
                    errors[idx] = f"Word alignment batch failed: {exc}"

            for pos, idx in enumerate(ready_indices):
                if cancel_event is not None and cancel_event.is_set():
                    break
                text = ready_texts[pos]
                samples = ready_samples[pos]
                lang = ready_langs[pos]
                duration = clips[idx].get("duration")
                dur_val = float(duration) if duration is not None else None
                raw_items = batch_items[pos] if pos < len(batch_items) else []
                try:
                    out[idx] = self._validate_clip_items(raw_items, text, dur_val)
                except AlignmentTimingError as exc:
                    try:
                        out[idx] = self._padded_retry_align(
                            samples, text, lang, duration=dur_val, cancel_event=cancel_event
                        )
                    except Exception as padded_exc:
                        errors[idx] = f"Word alignment failed: {exc}; padded retry: {padded_exc}"
                except Exception as exc:
                    # Retry individually in case batch padding perturbed this item
                    try:
                        single_items = self.align_batch_samples([samples], [text], [lang], cancel_event=cancel_event)[0]
                        out[idx] = self._validate_clip_items(single_items, text, dur_val)
                    except AlignmentTimingError as single_exc:
                        try:
                            out[idx] = self._padded_retry_align(
                                samples, text, lang, duration=dur_val, cancel_event=cancel_event
                            )
                        except Exception as padded_exc:
                            errors[idx] = f"Word alignment failed: {single_exc}; padded retry: {padded_exc}"
                    except Exception as single_exc:
                        errors[idx] = f"Word alignment failed: {single_exc or exc}"

        return {"words": out, "errors": errors, "languages": resolved_languages}


__all__ = [
    "DEFAULT_ALIGNER_BATCH_SIZE",
    "DEFAULT_QWEN_ALIGNER_MODEL_ID",
    "QwenForcedAlignTextProcessor",
    "QwenForcedAlignerConfig",
    "QwenForcedAlignerRunner",
    "build_sinusoids_pos_emb",
    "clean_align_token",
    "feat_extract_output_length",
    "infer_align_language_from_text",
    "is_cjk_char",
    "is_kept_char",
    "tokenize_space_lang",
]
