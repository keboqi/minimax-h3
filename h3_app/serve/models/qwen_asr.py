"""Zero-`transformers` / zero-`qwen_asr` Qwen3-ASR-1.7B runner (`h3_app.serve.models.qwen_asr`).

Implements `Qwen/Qwen3-ASR-1.7B` natively on PyTorch + Triton + Rust `tokenizers`:
- Pure-`tokenizers` BPE construction (`vocab.json` + `merges.txt` + `tokenizer_config.json`).
- Exact Whisper 128-bin Slaney log-mel spectrogram on GPU/CPU (variable length, low-energy chunking).
- Exact 24-layer `Qwen3ASRAudioEncoder` (3× Conv2d stride-2 + `conv_out` + sinusoidal positions +
  windowed bidirectional attention matching `cu_seqlens` + `ln_post` + MLP projector).
- Autoregressive 28-layer Qwen3-1.7B Thinker (`hidden = 2048`, `16` Q / `8` KV × `128`, QK-RMSNorm,
  1D RoPE `theta = 1e6`) with continuous-batching `PagedKVPool` (`PAGE_SIZE = 64`).
- Exact upstream `parse_asr_output` (`language <Lang><asr_text>...`) + repetition repair.
- `<0.3s` pinned-RAM `sleep()` & `wake_up()`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import queue
import threading
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from h3_app.dubbing.moss_engine import build_slaney_mel_filters, decode_audio_to_mono_16k
from h3_app.dubbing.tools_worker import asr_language
from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.kernels import (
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
from h3_app.serve.models.qwen_aligner import (
    _AudioEncoderLayerWeights,
    _Qwen3ThinkerLayerWeights,
    build_sinusoids_pos_emb,
    feat_extract_output_length,
)
from h3_app.serve.models.qwen_voice import build_qwen3_tts_tokenizer

DEFAULT_QWEN_ASR_MODEL_ID = "Qwen/Qwen3-ASR-1.7B"
DEFAULT_MAX_STREAMS = 16
DEFAULT_MAX_CONTEXT_TOKENS = 8192
DEFAULT_INITIAL_KV_PAGES = 256
SAMPLE_RATE = 16000
MAX_ASR_INPUT_SECONDS = 1200.0
MIN_ASR_INPUT_SECONDS = 0.5
_ASR_TEXT_TAG = "<asr_text>"
_LANG_PREFIX = "language "


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QwenASRConfig:
    audio_start_token_id: int = 151669
    audio_end_token_id: int = 151670
    audio_token_id: int = 151676
    im_start_token_id: int = 151644
    im_end_token_id: int = 151645
    endoftext_token_id: int = 151643
    eos_token_ids: tuple[int, ...] = (151645, 151643)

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
    audio_output_dim: int = 2048

    # Text / Thinker (`Qwen3` 1.7B)
    vocab_size: int = 151936
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 65536
    tie_word_embeddings: bool = True

    # Feature extractor
    sampling_rate: int = SAMPLE_RATE
    n_fft: int = 400
    hop_length: int = 160

    @classmethod
    def from_dir(cls, model_dir: Path) -> "QwenASRConfig":
        folder = Path(model_dir)
        raw = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        pre_path = folder / "preprocessor_config.json"
        pre = json.loads(pre_path.read_text(encoding="utf-8")) if pre_path.is_file() else {}
        gen_path = folder / "generation_config.json"
        gen = json.loads(gen_path.read_text(encoding="utf-8")) if gen_path.is_file() else {}
        return cls.from_dicts(raw, preprocessor_cfg=pre, generation_cfg=gen)

    @classmethod
    def from_dicts(
        cls,
        raw: dict[str, Any],
        *,
        preprocessor_cfg: dict[str, Any] | None = None,
        generation_cfg: dict[str, Any] | None = None,
    ) -> "QwenASRConfig":
        pre = preprocessor_cfg or {}
        gen = generation_cfg or {}
        th = raw.get("thinker_config") or raw
        ac = th.get("audio_config") or {}
        tc = th.get("text_config") or {}

        hidden = int(tc.get("hidden_size", 2048))
        n_heads = int(tc.get("num_attention_heads", 16))
        head_dim = int(tc.get("head_dim") or (hidden // n_heads))

        eos_list: list[int] = []
        for cand in (gen.get("eos_token_id"), tc.get("eos_token_id"), raw.get("eos_token_id"), 151645, 151643):
            if isinstance(cand, (list, tuple)):
                for x in cand:
                    if x is not None and int(x) not in eos_list:
                        eos_list.append(int(x))
            elif cand is not None and int(cand) not in eos_list:
                eos_list.append(int(cand))

        return cls(
            audio_start_token_id=int(th.get("audio_start_token_id", 151669)),
            audio_end_token_id=int(th.get("audio_end_token_id", 151670)),
            audio_token_id=int(th.get("audio_token_id", 151676)),
            eos_token_ids=tuple(eos_list),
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
            vocab_size=int(tc.get("vocab_size", 151936)),
            hidden_size=hidden,
            intermediate_size=int(tc.get("intermediate_size", 6144)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 28)),
            num_attention_heads=n_heads,
            num_key_value_heads=int(tc.get("num_key_value_heads", 8)),
            head_dim=head_dim,
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            rope_theta=float(tc.get("rope_theta", 1_000_000.0)),
            max_position_embeddings=int(tc.get("max_position_embeddings", 65536)),
            tie_word_embeddings=bool(tc.get("tie_word_embeddings", raw.get("tie_word_embeddings", True))),
            sampling_rate=int(pre.get("sampling_rate", SAMPLE_RATE)),
            n_fft=int(pre.get("n_fft", 400)),
            hop_length=int(pre.get("hop_length", 160)),
        )


# ---------------------------------------------------------------------------
# Upstream-Exact Audio Chunking & Output Parsing
# ---------------------------------------------------------------------------


def split_audio_into_chunks(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    max_chunk_sec: float = MAX_ASR_INPUT_SECONDS,
    search_expand_sec: float = 5.0,
    min_window_ms: float = 100.0,
) -> list[tuple[np.ndarray, float]]:
    """Split long audio near `max_chunk_sec` at a low-energy boundary (exact `qwen_asr` behavior)."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=-1).astype(np.float32)
    total_len = int(arr.shape[0])
    if total_len / float(sr) <= max_chunk_sec:
        min_len = int(MIN_ASR_INPUT_SECONDS * sr)
        if total_len < min_len:
            arr = np.pad(arr, (0, min_len - total_len), mode="constant").astype(np.float32)
        return [(arr, 0.0)]

    max_len = int(max_chunk_sec * sr)
    expand = int(search_expand_sec * sr)
    win = max(4, int((min_window_ms / 1000.0) * sr))
    chunks: list[tuple[np.ndarray, float]] = []
    start = 0
    offset_sec = 0.0
    while (total_len - start) > max_len:
        cut = start + max_len
        left = max(start, cut - expand)
        right = min(total_len, cut + expand)
        if right - left <= win:
            boundary = cut
        else:
            seg_abs = np.abs(arr[left:right])
            window_sums = np.convolve(seg_abs, np.ones(win, dtype=np.float32), mode="valid")
            min_pos = int(np.argmin(window_sums))
            inner = int(np.argmin(seg_abs[min_pos : min_pos + win]))
            boundary = left + min_pos + inner
        boundary = max(start + 1, min(total_len, int(boundary)))
        chunks.append((arr[start:boundary], offset_sec))
        offset_sec += (boundary - start) / float(sr)
        start = boundary
    chunks.append((arr[start:total_len], offset_sec))

    min_len = int(MIN_ASR_INPUT_SECONDS * sr)
    out: list[tuple[np.ndarray, float]] = []
    for c, off in chunks:
        if c.shape[0] < min_len:
            c = np.pad(c, (0, min_len - int(c.shape[0])), mode="constant").astype(np.float32)
        out.append((c, off))
    return out


def detect_and_fix_repetitions(text: str, threshold: int = 20) -> str:
    """Collapse pathological character and n-gram repetition runs (matching `qwen_asr`)."""
    res: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        count = 1
        while i + count < n and text[i + count] == text[i]:
            count += 1
        res.append(text[i] if count > threshold else text[i : i + count])
        i += count
    s = "".join(res)

    def _fix_pattern(src: str) -> str:
        m = len(src)
        if m < threshold * 2:
            return src
        out: list[str] = []
        idx = 0
        while idx <= m - threshold * 2:
            found = False
            for k in range(1, 21):
                if idx + k * threshold > m:
                    break
                pat = src[idx : idx + k]
                if all(src[idx + r * k : idx + (r + 1) * k] == pat for r in range(1, threshold)):
                    end_idx = idx + threshold * k
                    while end_idx + k <= m and src[end_idx : end_idx + k] == pat:
                        end_idx += k
                    out.append(pat)
                    out.append(_fix_pattern(src[end_idx:]))
                    return "".join(out)
            out.append(src[idx])
            idx += 1
        out.append(src[idx:])
        return "".join(out)

    return _fix_pattern(s)


def parse_asr_output(raw: str, user_language: str | None = None) -> tuple[str, str]:
    """Parse `language <Lang><asr_text>...` output into `(language, text)`."""
    if not raw:
        return "", ""
    s = detect_and_fix_repetitions(str(raw).strip())
    if not s:
        return "", ""
    if user_language:
        return user_language, s
    if _ASR_TEXT_TAG not in s:
        return "", s.strip()
    meta_part, text_part = s.split(_ASR_TEXT_TAG, 1)
    if "language none" in meta_part.lower():
        t = text_part.strip()
        return ("", t) if t else ("", "")
    lang = ""
    for line in meta_part.splitlines():
        st = line.strip()
        if st.lower().startswith(_LANG_PREFIX):
            val = st[len(_LANG_PREFIX) :].strip()
            if val:
                lang = val[:1].upper() + val[1:].lower()
            break
    return lang, text_part.strip()


def merge_languages(langs: list[str]) -> str:
    out: list[str] = []
    prev: str | None = None
    for x in langs:
        v = (x or "").strip()
        if v and v != prev:
            out.append(v)
            prev = v
    return ",".join(out)


# ---------------------------------------------------------------------------
# Continuous-Batching Request State
# ---------------------------------------------------------------------------


@dataclass
class _AsrRequest:
    samples: np.ndarray
    context: str
    force_language: str | None
    max_new_tokens: int
    temperature: float
    top_k: int
    top_p: float
    cancel_event: threading.Event | None = None
    done: threading.Event = field(default_factory=threading.Event)
    output_ids: list[int] = field(default_factory=list)
    error: BaseException | None = None


@dataclass
class _ActiveAsrStream:
    slot: int
    req: _AsrRequest
    seq_len: int
    last_token: int
    generated: list[int]


# ---------------------------------------------------------------------------
# Native Runner (`ManagedModelRunner`)
# ---------------------------------------------------------------------------


class QwenASRModelRunner:
    """Native PyTorch + Triton continuous-batching runner for `Qwen/Qwen3-ASR-1.7B` inside `h3-serve`."""

    model_id: str = DEFAULT_QWEN_ASR_MODEL_ID

    def __init__(
        self,
        cfg: QwenASRConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
        encode_fn: Callable[[str], list[int]],
        decode_fn: Callable[[list[int]], str],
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
        max_streams: int = DEFAULT_MAX_STREAMS,
        max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
        initial_kv_pages: int = DEFAULT_INITIAL_KV_PAGES,
        start_worker: bool = True,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.encode_fn = encode_fn
        self.decode_fn = decode_fn
        self.max_streams = max(1, int(max_streams))
        self.max_context_tokens = max(512, int(max_context_tokens))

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
        self._total_transcriptions = 0
        self._req_queue: queue.Queue[_AsrRequest | None] = queue.Queue()
        self._stop_worker = threading.Event()
        self._worker_thread: threading.Thread | None = None

        if start_worker:
            self.start()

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
            self.max_context_tokens,
            self.cfg.head_dim,
            self.cfg.rope_theta,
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
            name="h3-serve-qwen-asr",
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
        # ~2.0B total params in bf16 (~4.0 GiB) + ~0.8 GiB paged KV + workspace
        return 5.0 * 1024.0

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "active_requests": int(self._active_requests),
                "queued_requests": int(self._req_queue.qsize()),
                "total_transcriptions": int(self._total_transcriptions),
                "kv_pages_allocated": int(self.kv_pool.num_pages),
                "max_streams": int(self.max_streams),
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
                "ln1_w", "ln1_b", "qkv_w", "qkv_b", "out_w", "out_b",
                "ln2_w", "ln2_b", "fc1_w", "fc1_b", "fc2_w", "fc2_b",
            ):
                refs.append((layer, attr))
        for layer in self.thinker_layers:
            for attr in (
                "input_ln_w", "qkv_w", "q_norm_w", "k_norm_w", "o_w",
                "post_ln_w", "gate_up_w", "down_w",
            ):
                if getattr(layer, attr, None) is not None:
                    refs.append((layer, attr))
        return refs

    def sleep(self) -> None:
        with self._lock:
            with self._state_lock:
                if self._sleeping:
                    return
                if self._active_requests > 0:
                    raise RuntimeError("Cannot sleep QwenASRModelRunner while requests are active")
            self.kv_pool.drop_all()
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
            self.kv_pool.restore_initial(self.device)
            self._init_buffers(self.device)
            with self._state_lock:
                self._sleeping = False

    def stop(self) -> None:
        self._stop_worker.set()
        self._req_queue.put(None)
        th = self._worker_thread
        self._worker_thread = None
        if th is not None and th.is_alive():
            th.join(timeout=5.0)
        with self._lock:
            self.kv_pool.drop_all()
            self.audio_layers.clear()
            self.thinker_layers.clear()
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Weight Loader (`PinnedBulkLoader` DMA)
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        model_id: str = DEFAULT_QWEN_ASR_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        max_streams: int = DEFAULT_MAX_STREAMS,
        max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
        initial_kv_pages: int = DEFAULT_INITIAL_KV_PAGES,
        start_worker: bool = True,
        encode_fn: Callable[[str], list[int]] | None = None,
        decode_fn: Callable[[list[int]], str] | None = None,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "QwenASRModelRunner":
        folder = Path(model_dir).resolve()
        dev = torch.device(device)
        prec = dtype or (torch.bfloat16 if dev.type == "cuda" else torch.float32)
        cfg = QwenASRConfig.from_dir(folder)

        if encode_fn is None or decode_fn is None:
            from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers

            tok_json = folder / "tokenizer.json"
            if tok_json.is_file():
                tok_obj = Tokenizer.from_file(str(tok_json))
            else:
                tok_obj = Tokenizer(models.BPE.from_file(str(folder / "vocab.json"), str(folder / "merges.txt")))
                tok_obj.normalizer = normalizers.NFC()  # type: ignore[assignment]
                tok_obj.decoder = decoders.ByteLevel()  # type: ignore[assignment]
            if encode_fn is None:
                encode_fn = build_qwen3_tts_tokenizer(folder)
            if decode_fn is None:
                decode_fn = lambda ids, _t=tok_obj: _t.decode([int(i) for i in ids], skip_special_tokens=True)

        stamp(f"DMA-streaming Qwen3-ASR weights ({cfg.num_hidden_layers}L thinker + {cfg.encoder_layers}L audio)")
        with PinnedBulkLoader(dev) as bulk:
            raw_tensors = bulk.load_all_from_dir(folder, dtype_for=lambda _k, _d: prec)

        def _get(name: str) -> torch.Tensor:
            if name in raw_tensors:
                return raw_tensors[name]
            alt = name[len("thinker.") :] if name.startswith("thinker.") else ("thinker." + name)
            if alt in raw_tensors:
                return raw_tensors[alt]
            raise KeyError(f"Missing Qwen3-ASR weight tensor {name!r}")

        def _get_opt(name: str) -> torch.Tensor | None:
            if name in raw_tensors:
                return raw_tensors[name]
            alt = name[len("thinker.") :] if name.startswith("thinker.") else ("thinker." + name)
            return raw_tensors.get(alt)

        audio_layers: list[_AudioEncoderLayerWeights] = []
        for i in range(cfg.encoder_layers):
            p = f"thinker.audio_tower.layers.{i}"
            qw, kw, vw = _get(f"{p}.self_attn.q_proj.weight"), _get(f"{p}.self_attn.k_proj.weight"), _get(f"{p}.self_attn.v_proj.weight")
            qb, kb, vb = _get(f"{p}.self_attn.q_proj.bias"), _get(f"{p}.self_attn.k_proj.bias"), _get(f"{p}.self_attn.v_proj.bias")
            audio_layers.append(
                _AudioEncoderLayerWeights(
                    ln1_w=_get(f"{p}.self_attn_layer_norm.weight"),
                    ln1_b=_get(f"{p}.self_attn_layer_norm.bias"),
                    qkv_w=torch.cat([qw, kw, vw], dim=0).contiguous(),
                    qkv_b=torch.cat([qb, kb, vb], dim=0).contiguous(),
                    out_w=_get(f"{p}.self_attn.out_proj.weight"),
                    out_b=_get(f"{p}.self_attn.out_proj.bias"),
                    ln2_w=_get(f"{p}.final_layer_norm.weight"),
                    ln2_b=_get(f"{p}.final_layer_norm.bias"),
                    fc1_w=_get(f"{p}.fc1.weight"),
                    fc1_b=_get(f"{p}.fc1.bias"),
                    fc2_w=_get(f"{p}.fc2.weight"),
                    fc2_b=_get(f"{p}.fc2.bias"),
                )
            )

        thinker_layers: list[_Qwen3ThinkerLayerWeights] = []
        for i in range(cfg.num_hidden_layers):
            p = f"thinker.model.layers.{i}"
            qw, kw, vw = _get(f"{p}.self_attn.q_proj.weight"), _get(f"{p}.self_attn.k_proj.weight"), _get(f"{p}.self_attn.v_proj.weight")
            gw, uw = _get(f"{p}.mlp.gate_proj.weight"), _get(f"{p}.mlp.up_proj.weight")
            thinker_layers.append(
                _Qwen3ThinkerLayerWeights(
                    input_ln_w=_get(f"{p}.input_layernorm.weight"),
                    qkv_w=torch.cat([qw, kw, vw], dim=0).contiguous(),
                    q_norm_w=_get(f"{p}.self_attn.q_norm.weight"),
                    k_norm_w=_get(f"{p}.self_attn.k_norm.weight"),
                    o_w=_get(f"{p}.self_attn.o_proj.weight"),
                    post_ln_w=_get(f"{p}.post_attention_layernorm.weight"),
                    gate_up_w=torch.cat([gw, uw], dim=0).contiguous(),
                    down_w=_get(f"{p}.mlp.down_proj.weight"),
                )
            )

        embed_w = _get("thinker.model.embed_tokens.weight")
        lm_head_w = _get_opt("thinker.lm_head.weight")
        if lm_head_w is None:
            lm_head_w = embed_w

        runner = cls(
            cfg,
            device=dev,
            dtype=prec,
            encode_fn=encode_fn,
            decode_fn=decode_fn,
            conv2d1_w=_get("thinker.audio_tower.conv2d1.weight"),
            conv2d1_b=_get("thinker.audio_tower.conv2d1.bias"),
            conv2d2_w=_get("thinker.audio_tower.conv2d2.weight"),
            conv2d2_b=_get("thinker.audio_tower.conv2d2.bias"),
            conv2d3_w=_get("thinker.audio_tower.conv2d3.weight"),
            conv2d3_b=_get("thinker.audio_tower.conv2d3.bias"),
            conv_out_w=_get("thinker.audio_tower.conv_out.weight"),
            audio_layers=audio_layers,
            audio_ln_post_w=_get("thinker.audio_tower.ln_post.weight"),
            audio_ln_post_b=_get("thinker.audio_tower.ln_post.bias"),
            audio_proj1_w=_get("thinker.audio_tower.proj1.weight"),
            audio_proj1_b=_get("thinker.audio_tower.proj1.bias"),
            audio_proj2_w=_get("thinker.audio_tower.proj2.weight"),
            audio_proj2_b=_get("thinker.audio_tower.proj2.bias"),
            embed_tokens_w=embed_w,
            thinker_layers=thinker_layers,
            final_norm_w=_get("thinker.model.norm.weight"),
            lm_head_w=lm_head_w,
            max_streams=max_streams,
            max_context_tokens=max_context_tokens,
            initial_kv_pages=initial_kv_pages,
            start_worker=start_worker,
        )
        runner.model_id = model_id
        return runner

    # ------------------------------------------------------------------
    # Audio Feature Extraction & `Qwen3ASRAudioEncoder` Forward
    # ------------------------------------------------------------------

    @torch.inference_mode()
    def _extract_log_mel(self, samples: np.ndarray) -> torch.Tensor:
        assert self._mel_filters is not None and self._hann_window is not None
        wav = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)).to(self.device)
        if wav.numel() < self.cfg.n_fft:
            wav = F.pad(wav, (0, self.cfg.n_fft - wav.numel()))
        stft = torch.stft(
            wav,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
            window=self._hann_window,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        mag = stft[:, :-1].abs().pow(2.0)
        mel = torch.matmul(self._mel_filters, mag)
        log_spec = torch.clamp(mel, min=1e-10).log10()
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
        log_spec = (log_spec + 4.0) / 4.0
        return log_spec.to(dtype=self.dtype)

    @torch.inference_mode()
    def _encode_audio(self, log_mel: torch.Tensor) -> torch.Tensor:
        """Run `Qwen3ASRAudioEncoder` on `[num_mel_bins, L]` -> `[T_audio, hidden_size]`."""
        assert self._audio_pos_emb is not None
        cfg = self.cfg
        n_mels, total_frames = int(log_mel.shape[0]), int(log_mel.shape[1])
        chunk_w = cfg.n_window * 2  # 100 frames per conv window

        chunks: list[torch.Tensor] = []
        chunk_lens: list[int] = []
        for pos in range(0, total_frames, chunk_w):
            sub = log_mel[:, pos : min(total_frames, pos + chunk_w)]
            clen = int(sub.shape[1])
            chunk_lens.append(clen)
            if clen < chunk_w:
                sub = F.pad(sub, (0, chunk_w - clen), value=0.0)
            chunks.append(sub)

        x = torch.stack(chunks, dim=0).unsqueeze(1)  # [N_chunks, 1, M, chunk_w]
        out_parts: list[torch.Tensor] = []
        for b0 in range(0, x.shape[0], cfg.conv_chunksize):
            h = F.gelu(F.conv2d(x[b0 : b0 + cfg.conv_chunksize], self.conv2d1_w, self.conv2d1_b, stride=2, padding=1))
            h = F.gelu(F.conv2d(h, self.conv2d2_w, self.conv2d2_b, stride=2, padding=1))
            h = F.gelu(F.conv2d(h, self.conv2d3_w, self.conv2d3_b, stride=2, padding=1))
            # [B, C, M', T'] -> [B, T', C * M']
            b_sz, c_sz, f_sz, t_sz = h.shape
            h = h.permute(0, 3, 1, 2).contiguous().view(b_sz, t_sz, c_sz * f_sz)
            h = F.linear(h, self.conv_out_w)
            h = h + self._audio_pos_emb[:t_sz].unsqueeze(0)
            out_parts.append(h)

        conv_out = torch.cat(out_parts, dim=0)  # [N_chunks, T_chunk, d_model]
        valid_frames: list[torch.Tensor] = []
        for idx, clen in enumerate(chunk_lens):
            t_out = feat_extract_output_length(clen)
            valid_frames.append(conv_out[idx, :t_out])
        hidden = torch.cat(valid_frames, dim=0)  # [T_total, d_model]

        # Windowed bidirectional attention matching `n_window_infer`
        t_total = int(hidden.shape[0])
        aftercnn_win = feat_extract_output_length(cfg.n_window * 2) * max(1, cfg.n_window_infer // (cfg.n_window * 2))
        n_heads = cfg.encoder_attention_heads
        head_dim = cfg.audio_d_model // n_heads

        win_outputs: list[torch.Tensor] = []
        for w0 in range(0, t_total, aftercnn_win):
            hw = hidden[w0 : min(t_total, w0 + aftercnn_win)]
            tw = int(hw.shape[0])
            for layer in self.audio_layers:
                residual = hw
                ln1 = F.layer_norm(hw, (cfg.audio_d_model,), layer.ln1_w, layer.ln1_b, eps=1e-5)
                qkv = F.linear(ln1, layer.qkv_w, layer.qkv_b)
                q, k, v = qkv.chunk(3, dim=-1)
                q = q.view(1, tw, n_heads, head_dim).transpose(1, 2)
                k = k.view(1, tw, n_heads, head_dim).transpose(1, 2)
                v = v.view(1, tw, n_heads, head_dim).transpose(1, 2)
                attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
                attn = attn.transpose(1, 2).contiguous().view(tw, cfg.audio_d_model)
                hw = residual + F.linear(attn, layer.out_w, layer.out_b)
                residual = hw
                ln2 = F.layer_norm(hw, (cfg.audio_d_model,), layer.ln2_w, layer.ln2_b, eps=1e-5)
                ff = F.linear(F.gelu(F.linear(ln2, layer.fc1_w, layer.fc1_b)), layer.fc2_w, layer.fc2_b)
                hw = residual + ff
            win_outputs.append(hw)

        hidden = torch.cat(win_outputs, dim=0)
        hidden = F.layer_norm(hidden, (cfg.audio_d_model,), self.audio_ln_post_w, self.audio_ln_post_b, eps=1e-5)
        hidden = F.linear(F.gelu(F.linear(hidden, self.audio_proj1_w, self.audio_proj1_b)), self.audio_proj2_w, self.audio_proj2_b)
        return hidden

    # ------------------------------------------------------------------
    # Prompt Building & Thinker Forward (Prefill + Paged Decode)
    # ------------------------------------------------------------------

    def _build_prompt_ids(self, audio_len: int, context: str, force_language: str | None) -> tuple[list[int], int]:
        """Build ChatML prompt IDs with `audio_len` placeholder tokens; returns `(ids, audio_offset)`."""
        cfg = self.cfg
        prefix_text = f"<|im_start|>system\n{context or ''}<|im_end|>\n<|im_start|>user\n"
        prefix_ids = list(self.encode_fn(prefix_text))
        prefix_ids.append(cfg.audio_start_token_id)
        audio_offset = len(prefix_ids)
        suffix_text = "<|im_end|>\n<|im_start|>assistant\n"
        if force_language:
            suffix_text += f"language {force_language}{_ASR_TEXT_TAG}"
        suffix_ids = [cfg.audio_end_token_id] + list(self.encode_fn(suffix_text))
        full_ids = prefix_ids + ([cfg.audio_token_id] * audio_len) + suffix_ids
        return full_ids, audio_offset

    @torch.inference_mode()
    def _prefill_slot(self, slot: int, prompt_ids: list[int], audio_embeds: torch.Tensor, audio_offset: int) -> torch.Tensor:
        assert self._rope_cos is not None and self._rope_sin is not None
        assert self.kv_pool.k_pool is not None and self.kv_pool.v_pool is not None
        cfg = self.cfg
        seq_len = len(prompt_ids)
        if not self.kv_pool.ensure_slot_tokens(slot, seq_len + 64):
            raise RuntimeError("QwenASRModelRunner KV cache full during prefill")

        ids_t = torch.tensor(prompt_ids, dtype=torch.long, device=self.device)
        x = F.embedding(ids_t, self.embed_tokens_w)  # [T, H]
        t_audio = int(audio_embeds.shape[0])
        x[audio_offset : audio_offset + t_audio] = audio_embeds.to(dtype=x.dtype)

        pos = torch.arange(seq_len, dtype=torch.long, device=self.device)
        bt_row = self.kv_pool.block_table[slot]

        hq, hkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        q_dim, kv_dim = hq * hd, hkv * hd
        repeat_kv = hq // hkv

        for li, layer in enumerate(self.thinker_layers):
            h = qwen3_rms_norm(x, layer.input_ln_w, cfg.rms_norm_eps)
            qkv = F.linear(h, layer.qkv_w)
            q, k, v = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
            q = q.view(seq_len, hq, hd)
            k = k.view(seq_len, hkv, hd)
            v = v.view(seq_len, hkv, hd)
            q = qwen3_rms_norm(q, layer.q_norm_w, cfg.rms_norm_eps)
            k = qwen3_rms_norm(k, layer.k_norm_w, cfg.rms_norm_eps)
            q, k = apply_neox_rope(q, k, self._rope_cos, self._rope_sin, pos)

            paged_kv_write_prefill(
                self.kv_pool.k_pool[li],
                self.kv_pool.v_pool[li],
                k,
                v,
                bt_row,
                0,
            )

            q_sdpa = q.transpose(0, 1).unsqueeze(0)  # [1, Hq, T, D]
            k_sdpa = k.transpose(0, 1).unsqueeze(0)
            v_sdpa = v.transpose(0, 1).unsqueeze(0)
            if repeat_kv > 1:
                k_sdpa = k_sdpa.repeat_interleave(repeat_kv, dim=1)
                v_sdpa = v_sdpa.repeat_interleave(repeat_kv, dim=1)
            attn = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, is_causal=True)
            attn = attn.squeeze(0).transpose(0, 1).contiguous().view(seq_len, q_dim)
            x = x + F.linear(attn, layer.o_w)

            h2 = qwen3_rms_norm(x, layer.post_ln_w, cfg.rms_norm_eps)
            x = x + F.linear(fused_silu_mul(F.linear(h2, layer.gate_up_w)), layer.down_w)

        last_h = qwen3_rms_norm(x[-1:], self.final_norm_w, cfg.rms_norm_eps)
        return F.linear(last_h, self.lm_head_w).squeeze(0).float()

    @torch.inference_mode()
    def _decode_batch(self, streams: list[_ActiveAsrStream]) -> torch.Tensor:
        assert self._rope_cos is not None and self._rope_sin is not None
        assert self.kv_pool.k_pool is not None and self.kv_pool.v_pool is not None
        cfg = self.cfg
        b_sz = len(streams)
        tokens_t = torch.tensor([st.last_token for st in streams], dtype=torch.long, device=self.device)
        slots_t = torch.tensor([st.slot for st in streams], dtype=torch.long, device=self.device)
        pos_t = torch.tensor([st.seq_len for st in streams], dtype=torch.long, device=self.device)
        kv_lens_t = pos_t + 1

        x = F.embedding(tokens_t, self.embed_tokens_w)  # [B, H]

        hq, hkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        q_dim, kv_dim = hq * hd, hkv * hd

        for li, layer in enumerate(self.thinker_layers):
            h = qwen3_rms_norm(x, layer.input_ln_w, cfg.rms_norm_eps)
            qkv = F.linear(h, layer.qkv_w)
            q, k, v = qkv.split((q_dim, kv_dim, kv_dim), dim=-1)
            q = q.view(b_sz, hq, hd)
            k = k.view(b_sz, hkv, hd)
            v = v.view(b_sz, hkv, hd)
            q = qwen3_rms_norm(q, layer.q_norm_w, cfg.rms_norm_eps)
            k = qwen3_rms_norm(k, layer.k_norm_w, cfg.rms_norm_eps)
            q, k = apply_neox_rope(q, k, self._rope_cos, self._rope_sin, pos_t)

            paged_kv_write_decode(
                self.kv_pool.k_pool[li],
                self.kv_pool.v_pool[li],
                k,
                v,
                self.kv_pool.block_table,
                slots_t,
                pos_t,
            )
            attn = paged_gqa_decode(
                q,
                self.kv_pool.k_pool[li],
                self.kv_pool.v_pool[li],
                self.kv_pool.block_table,
                slots_t,
                kv_lens_t,
            )
            x = x + F.linear(attn.reshape(b_sz, q_dim), layer.o_w)

            h2 = qwen3_rms_norm(x, layer.post_ln_w, cfg.rms_norm_eps)
            x = x + F.linear(fused_silu_mul(F.linear(h2, layer.gate_up_w)), layer.down_w)

        final_h = qwen3_rms_norm(x, self.final_norm_w, cfg.rms_norm_eps)
        return F.linear(final_h, self.lm_head_w).float()

    def _sample_token(self, logits_1d: torch.Tensor, req: _AsrRequest) -> int:
        if req.temperature <= 1e-5:
            return int(logits_1d.argmax(dim=-1).item())
        tok = sample_top_k_top_p_gpu(
            logits_1d.unsqueeze(0),
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
        )
        return int(tok[0].item())

    def _worker_loop(self) -> None:
        eos_set = set(self.cfg.eos_token_ids)
        active: list[_ActiveAsrStream] = []
        free_slots: list[int] = list(range(self.max_streams))

        while not self._stop_worker.is_set() or active:
            if not active:
                try:
                    item = self._req_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is None:
                    break
                pending: list[_AsrRequest] = [item]
            else:
                pending = []

            while free_slots and len(pending) < len(free_slots):
                try:
                    nxt = self._req_queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    self._stop_worker.set()
                    break
                pending.append(nxt)

            for req in pending:
                if req.cancel_event is not None and req.cancel_event.is_set():
                    req.done.set()
                    continue
                slot = free_slots.pop(0)
                try:
                    with self._lock:
                        if self._sleeping:
                            raise RuntimeError("QwenASRModelRunner is sleeping; wake_up() before inference")
                        log_mel = self._extract_log_mel(req.samples)
                        audio_emb = self._encode_audio(log_mel)
                        prompt_ids, audio_off = self._build_prompt_ids(
                            int(audio_emb.shape[0]), req.context, req.force_language
                        )
                        first_logits = self._prefill_slot(slot, prompt_ids, audio_emb, audio_off)
                        first_tok = self._sample_token(first_logits, req)
                    if first_tok in eos_set or req.max_new_tokens <= 1:
                        req.output_ids = [] if first_tok in eos_set else [first_tok]
                        with self._lock:
                            self.kv_pool.free_slot(slot)
                        free_slots.append(slot)
                        req.done.set()
                    else:
                        active.append(
                            _ActiveAsrStream(
                                slot=slot,
                                req=req,
                                seq_len=len(prompt_ids),
                                last_token=first_tok,
                                generated=[first_tok],
                            )
                        )
                except BaseException as exc:
                    with self._lock:
                        self.kv_pool.free_slot(slot)
                    free_slots.append(slot)
                    req.error = exc
                    req.done.set()

            if not active:
                continue

            # Ensure KV capacity for next decode step
            still_active: list[_ActiveAsrStream] = []
            with self._lock:
                for st in active:
                    if st.req.cancel_event is not None and st.req.cancel_event.is_set():
                        self.kv_pool.free_slot(st.slot)
                        free_slots.append(st.slot)
                        st.req.done.set()
                        continue
                    if st.seq_len + 2 >= self.max_context_tokens or not self.kv_pool.ensure_slot_tokens(st.slot, st.seq_len + 2):
                        st.req.output_ids = list(st.generated)
                        self.kv_pool.free_slot(st.slot)
                        free_slots.append(st.slot)
                        st.req.done.set()
                        continue
                    still_active.append(st)

                if not still_active:
                    active = []
                    continue

                try:
                    logits_batch = self._decode_batch(still_active)
                except BaseException as exc:
                    for st in still_active:
                        self.kv_pool.free_slot(st.slot)
                        free_slots.append(st.slot)
                        st.req.error = exc
                        st.req.done.set()
                    active = []
                    continue

            next_active: list[_ActiveAsrStream] = []
            for idx, st in enumerate(still_active):
                tok = self._sample_token(logits_batch[idx], st.req)
                st.seq_len += 1
                if tok in eos_set or len(st.generated) >= st.req.max_new_tokens:
                    st.req.output_ids = list(st.generated)
                    with self._lock:
                        self.kv_pool.free_slot(st.slot)
                    free_slots.append(st.slot)
                    st.req.done.set()
                else:
                    st.generated.append(tok)
                    st.last_token = tok
                    next_active.append(st)
            active = next_active

    # ------------------------------------------------------------------
    # Public Transcription APIs
    # ------------------------------------------------------------------

    def transcribe_waveform(
        self,
        samples: np.ndarray,
        *,
        language: str | None = None,
        context: str = "",
        max_new_tokens: int = 4096,
        temperature: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.9,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        if self._req_queue.qsize() >= 128:
            raise EngineOverloadedError("QwenASRModelRunner queue is overloaded")

        forced_lang = asr_language(language) if language else ""
        force_arg = forced_lang or None
        chunks = split_audio_into_chunks(samples, sr=self.cfg.sampling_rate)

        with self._state_lock:
            self._active_requests += 1
        try:
            reqs: list[_AsrRequest] = []
            for c_wav, _off in chunks:
                req = _AsrRequest(
                    samples=c_wav,
                    context=context,
                    force_language=force_arg,
                    max_new_tokens=max(1, int(max_new_tokens)),
                    temperature=float(temperature),
                    top_k=int(top_k),
                    top_p=float(top_p),
                    cancel_event=cancel_event,
                )
                self._req_queue.put(req)
                reqs.append(req)

            langs: list[str] = []
            texts: list[str] = []
            for req in reqs:
                req.done.wait()
                if req.error is not None:
                    raise req.error
                raw_txt = self.decode_fn(req.output_ids)
                lang, txt = parse_asr_output(raw_txt, user_language=force_arg)
                langs.append(lang)
                texts.append(txt)

            with self._state_lock:
                self._total_transcriptions += 1
            return {
                "text": "".join(texts).strip(),
                "language": merge_languages(langs),
            }
        finally:
            with self._state_lock:
                self._active_requests = max(0, self._active_requests - 1)

    def transcribe_audio_bytes(
        self,
        audio_bytes: bytes,
        *,
        language: str | None = None,
        context: str = "",
        max_new_tokens: int = 4096,
        temperature: float = 0.0,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        samples, _dur = decode_audio_to_mono_16k(audio_bytes)
        return self.transcribe_waveform(
            samples,
            language=language,
            context=context,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            cancel_event=cancel_event,
        )

    def transcribe_http(
        self,
        *,
        audio_bytes: bytes | None = None,
        audio_path: Path | None = None,
        clips: list[dict[str, Any]] | None = None,
        language: str | None = None,
        prompt: str = "",
        max_new_tokens: int = 4096,
        temperature: float = 0.0,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Handle both single-file OpenAI `/v1/audio/transcriptions` and batched `clips` requests."""
        if clips is not None:
            results: list[dict[str, Any]] = []
            for clip in clips:
                if cancel_event is not None and cancel_event.is_set():
                    break
                c_bytes = clip.get("audio_bytes")
                c_path = clip.get("audio_path")
                if c_bytes is None and c_path is not None:
                    c_bytes = Path(c_path).read_bytes()
                if not c_bytes:
                    results.append({"text": "", "language": ""})
                    continue
                res = self.transcribe_audio_bytes(
                    c_bytes,
                    language=clip.get("language", language),
                    context=str(clip.get("prompt", prompt) or ""),
                    max_new_tokens=int(clip.get("max_new_tokens", max_new_tokens)),
                    temperature=float(clip.get("temperature", temperature)),
                    cancel_event=cancel_event,
                )
                results.append(res)
            return {"clips": results, "text": "\n".join(r["text"] for r in results if r.get("text"))}

        raw = audio_bytes
        if raw is None and audio_path is not None:
            raw = Path(audio_path).read_bytes()
        if not raw:
            raise ValueError("Missing audio input for Qwen3-ASR transcription")
        return self.transcribe_audio_bytes(
            raw,
            language=language,
            context=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            cancel_event=cancel_event,
        )


__all__ = [
    "DEFAULT_QWEN_ASR_MODEL_ID",
    "QwenASRConfig",
    "QwenASRModelRunner",
    "detect_and_fix_repetitions",
    "merge_languages",
    "parse_asr_output",
    "split_audio_into_chunks",
]
