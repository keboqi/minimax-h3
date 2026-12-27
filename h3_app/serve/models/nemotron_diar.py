"""Zero-`transformers` Nemotron 3 Diarization runner (`h3_app.serve.models.nemotron_diar`).

Implements `nvidia/Nemotron-3-Diarization` (`Nemotron3DiarizationForAudioFrameClassification`)
natively on PyTorch:
- 128-bin 16 kHz log-mel spectrogram (512-FFT / 400-win / 160-hop, 10 ms frame rate).
- 8× feature stacking embedder (`model.audio_tower.embedder.projection`), 31-layer bidirectional
  Transformer with partial/full RoPE, sub-pixel Conv1d upsampler (`model.upsampler.conv`), and
  ReLU speaker activity classifier (`classifier.dense` + `classifier.out_proj`).
- Exact Arrival-Order Speaker Cache + FIFO chunked diarization (`_SpeakerCache`) for long audio.
- Outputs speaker turns (`[{speaker, start, end}]`), exclusive turns, and overlap intervals.
- `PinnedBulkLoader` DMA safetensors loading and `<0.2s` pinned-RAM `/sleep` & `/wake_up`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import threading
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from h3_app.dubbing.diarization_worker import (
    derive_exclusive_turns_from_logits,
    detect_overlaps,
)
from h3_app.dubbing.moss_engine import build_slaney_mel_filters, decode_audio_to_mono_16k
from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.models._common import (
    offload_module_to_pinned_cpu as _offload_module_to_pinned_cpu,
    restore_module_to_device as _restore_module_to_device,
)

DEFAULT_NEMOTRON_DIAR_MODEL_ID = "nvidia/Nemotron-3-Diarization"
SAMPLE_RATE = 16000
_LOG_ZERO_GUARD = 2.0**-24


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Nemotron3DiarizationConfig:
    hidden_size: int = 512
    intermediate_size: int = 2048
    num_hidden_layers: int = 31
    num_attention_heads: int = 8
    num_key_value_heads: int = 8
    num_mel_bins: int = 128
    subsampling_factor: int = 8
    rope_theta: float = 10000.0
    partial_rotary_factor: float = 1.0

    head_hidden_size: int = 192
    num_speakers: int = 8

    chunk_length: int = 340
    chunk_right_context: int = 40
    chunk_left_context: int = 0
    fifo_length: int = 40
    speaker_cache_update_period: int = 300
    speaker_cache_length: int = 264
    speaker_cache_silence_frames_per_speaker: int = 1
    prediction_score_threshold: float = 0.25
    latest_frames_score_boost: float = 0.05
    strong_boost_rate: float = 0.75
    weak_boost_rate: float = 1.5
    min_positive_scores_rate: float = 0.5

    sampling_rate: int = SAMPLE_RATE
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160

    @classmethod
    def from_dir(cls, model_dir: Path) -> "Nemotron3DiarizationConfig":
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Nemotron3DiarizationConfig":
        ac = raw.get("audio_config") or {}
        hc = raw.get("head_config") or {}
        sc = raw.get("streaming_config") or {}
        rp = ac.get("rope_parameters") or {}
        n_heads = int(ac.get("num_attention_heads", 8))
        return cls(
            hidden_size=int(ac.get("hidden_size", 512)),
            intermediate_size=int(ac.get("intermediate_size", 2048)),
            num_hidden_layers=int(ac.get("num_hidden_layers", 31)),
            num_attention_heads=n_heads,
            num_key_value_heads=int(ac.get("num_key_value_heads") or n_heads),
            num_mel_bins=int(ac.get("num_mel_bins", 128)),
            subsampling_factor=int(ac.get("subsampling_factor", 8)),
            rope_theta=float(rp.get("rope_theta", ac.get("rope_theta", 10000.0))),
            partial_rotary_factor=float(rp.get("partial_rotary_factor", ac.get("partial_rotary_factor", 1.0))),
            head_hidden_size=int(hc.get("hidden_size", 192)),
            num_speakers=int(hc.get("num_speakers", 8)),
            chunk_length=int(raw.get("chunk_length", 340)),
            chunk_right_context=int(raw.get("chunk_right_context", 40)),
            chunk_left_context=int(raw.get("chunk_left_context", 0)),
            fifo_length=int(raw.get("fifo_length", 40)),
            speaker_cache_update_period=int(raw.get("speaker_cache_update_period", 300)),
            speaker_cache_length=int(sc.get("speaker_cache_length", 264)),
            speaker_cache_silence_frames_per_speaker=int(sc.get("speaker_cache_silence_frames_per_speaker", 1)),
            prediction_score_threshold=float(sc.get("prediction_score_threshold", 0.25)),
            latest_frames_score_boost=float(sc.get("latest_frames_score_boost", 0.05)),
            strong_boost_rate=float(sc.get("strong_boost_rate", 0.75)),
            weak_boost_rate=float(sc.get("weak_boost_rate", 1.5)),
            min_positive_scores_rate=float(sc.get("min_positive_scores_rate", 0.5)),
        )


# ---------------------------------------------------------------------------
# Pure-PyTorch Nemotron 3 Diarization Modules (Exact Upstream Key Layout)
# ---------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _apply_partial_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rdim = cos.shape[-1]
    qr, qp = q[..., :rdim], q[..., rdim:]
    kr, kp = k[..., :rdim], k[..., rdim:]
    return (
        torch.cat(((qr * cos) + (_rotate_half(qr) * sin), qp), dim=-1),
        torch.cat(((kr * cos) + (_rotate_half(kr) * sin), kp), dim=-1),
    )


class _FeatureStacking(nn.Module):
    def __init__(self, cfg: Nemotron3DiarizationConfig) -> None:
        super().__init__()
        self.subsampling_factor = cfg.subsampling_factor
        self.projection = nn.Linear(cfg.subsampling_factor * cfg.num_mel_bins, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n_frames, n_mels = x.shape
        pad = (-n_frames) % self.subsampling_factor
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        stacked = x.reshape(b, (n_frames + pad) // self.subsampling_factor, n_mels * self.subsampling_factor)
        return self.projection(stacked)


class _DiarAttention(nn.Module):
    def __init__(self, cfg: Nemotron3DiarizationConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.hidden_size // self.num_heads
        self.repeat_kv = self.num_heads // self.num_kv_heads
        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=True)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_partial_rope(q, k, cos, sin)
        if self.repeat_kv > 1:
            k = k.repeat_interleave(self.repeat_kv, dim=1)
            v = v.repeat_interleave(self.repeat_kv, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, t, -1))


class _DiarMLP(nn.Module):
    def __init__(self, cfg: Nemotron3DiarizationConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size)
        self.fc2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _DiarAudioLayer(nn.Module):
    def __init__(self, cfg: Nemotron3DiarizationConfig) -> None:
        super().__init__()
        self.self_attn = _DiarAttention(cfg)
        self.layer_norm1 = nn.LayerNorm(cfg.hidden_size)
        self.mlp = _DiarMLP(cfg)
        self.layer_norm2 = nn.LayerNorm(cfg.hidden_size)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x), cos, sin, attn_mask)
        x = x + self.mlp(self.layer_norm2(x))
        return x


class _DiarAudioTower(nn.Module):
    def __init__(self, cfg: Nemotron3DiarizationConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embedder = _FeatureStacking(cfg)
        self.input_layer_norm = nn.LayerNorm(cfg.hidden_size)
        self.layers = nn.ModuleList([_DiarAudioLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.layer_norm = nn.LayerNorm(cfg.hidden_size)
        head_dim = cfg.hidden_size // cfg.num_attention_heads
        rdim = int(head_dim * cfg.partial_rotary_factor)
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, rdim, 2, dtype=torch.float32) / float(rdim)))
        self.register_buffer("_inv_freq", inv, persistent=False)

    def forward(self, inputs_embeds: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        t = inputs_embeds.shape[1]
        pos = torch.arange(t, device=inputs_embeds.device).unsqueeze(0)
        freqs = pos[..., None].float() * self._inv_freq.to(device=inputs_embeds.device, dtype=torch.float32)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(inputs_embeds.dtype).unsqueeze(1)
        sin = emb.sin().to(inputs_embeds.dtype).unsqueeze(1)
        h = self.input_layer_norm(inputs_embeds)
        for layer in self.layers:
            h = layer(h, cos, sin, attn_mask)
        return self.layer_norm(h)


class _SubpixelUpsampler(nn.Module):
    def __init__(self, cfg: Nemotron3DiarizationConfig) -> None:
        super().__init__()
        self.upsample_factor = cfg.subsampling_factor
        self.conv = nn.Conv1d(cfg.head_hidden_size, cfg.head_hidden_size * cfg.subsampling_factor, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, h = x.shape
        return self.conv(x.transpose(1, 2)).transpose(1, 2).reshape(b, n * self.upsample_factor, h)


class _ClassificationHead(nn.Module):
    def __init__(self, cfg: Nemotron3DiarizationConfig) -> None:
        super().__init__()
        self.dense = nn.Linear(cfg.head_hidden_size, cfg.head_hidden_size)
        self.out_proj = nn.Linear(cfg.head_hidden_size, cfg.num_speakers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(F.relu(self.dense(F.relu(x))))


class _DiarInnerModel(nn.Module):
    def __init__(self, cfg: Nemotron3DiarizationConfig) -> None:
        super().__init__()
        self.audio_tower = _DiarAudioTower(cfg)
        self.proj = nn.Linear(cfg.hidden_size, cfg.head_hidden_size)
        self.upsampler = _SubpixelUpsampler(cfg)

    def forward(self, inputs_embeds: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.upsampler(self.proj(self.audio_tower(inputs_embeds, attn_mask)))


class _SpeakerCache:
    """Exact Arrival-Order Speaker Cache + FIFO queue from `Nemotron3DiarizationSpeakerCache`."""

    def __init__(self, cfg: Nemotron3DiarizationConfig) -> None:
        self.fifo_length = cfg.fifo_length
        self.update_period = cfg.speaker_cache_update_period
        self.cache_len = cfg.speaker_cache_length
        self.num_silence = cfg.speaker_cache_silence_frames_per_speaker
        self.thresh = cfg.prediction_score_threshold
        self.latest_boost = cfg.latest_frames_score_boost
        self.num_speakers = cfg.num_speakers
        self.sub = cfg.subsampling_factor
        budget = max(1, self.cache_len // self.num_speakers - self.num_silence)
        self.min_pos = math.floor(budget * cfg.min_positive_scores_rate)
        self.strong_n = math.floor(budget * cfg.strong_boost_rate)
        self.weak_n = math.floor(budget * cfg.weak_boost_rate)

        self.embeds: torch.Tensor | None = None
        self.probs: torch.Tensor | None = None
        self.fifo: torch.Tensor | None = None
        self.n_cache = 0
        self.n_fifo = 0
        self.compressed = False

    def _init(self, sample: torch.Tensor) -> None:
        b, _, h = sample.shape
        kw = {"device": sample.device, "dtype": sample.dtype}
        self.embeds = torch.zeros(b, self.cache_len, h, **kw)
        self.probs = torch.zeros(b, self.cache_len, self.num_speakers, **kw)
        self.fifo = torch.zeros(b, self.fifo_length, h, **kw)

    def get_embeds(self, chunk: torch.Tensor) -> torch.Tensor:
        if self.embeds is None:
            self._init(chunk)
        assert self.embeds is not None and self.fifo is not None
        return torch.cat((self.embeds[:, : self.n_cache], self.fifo[:, : self.n_fifo]), dim=1)

    def update(self, chunk_input: torch.Tensor, chunk_logits: torch.Tensor, silence_emb: torch.Tensor, n_chunk: int, n_lookback: int) -> None:
        if self.embeds is None:
            self._init(chunk_input)
        assert self.embeds is not None and self.probs is not None and self.fifo is not None
        probs = F.avg_pool1d(chunk_logits.sigmoid().transpose(1, 2), self.sub, self.sub).transpose(1, 2).to(self.probs.dtype)
        c_start = self.n_cache + self.n_fifo + n_lookback
        c_emb = chunk_input[:, c_start : c_start + n_chunk]
        fifo_emb = torch.cat((self.fifo[:, : self.n_fifo], c_emb), dim=1)

        if fifo_emb.shape[1] > self.fifo_length:
            n_pop = min(max(self.update_period, fifo_emb.shape[1] - self.fifo_length), fifo_emb.shape[1])
            fifo_p = torch.cat((probs[:, self.n_cache : self.n_cache + self.n_fifo], probs[:, c_start : c_start + n_chunk]), dim=1)
            stored_p = self.probs[:, : self.n_cache] if self.compressed else probs[:, : self.n_cache]
            c_e = torch.cat((self.embeds[:, : self.n_cache], fifo_emb[:, :n_pop]), dim=1)
            c_p = torch.cat((stored_p, fifo_p[:, :n_pop]), dim=1)
            fifo_emb = fifo_emb[:, n_pop:]
            if c_e.shape[1] > self.cache_len:
                c_e, c_p = self._compress(c_e, c_p, silence_emb)
                self.compressed = True
            self.n_cache = c_e.shape[1]
            self.embeds[:, : self.n_cache] = c_e
            self.probs[:, : self.n_cache] = c_p

        self.n_fifo = fifo_emb.shape[1]
        self.fifo[:, : self.n_fifo] = fifo_emb

    def _compress(self, embeds: torch.Tensor, probs: torch.Tensor, silence_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n_frames, n_spk = probs.shape
        lp = torch.log(probs.float().clamp(min=self.thresh))
        lc = torch.log((1.0 - probs.float()).clamp(min=self.thresh))
        scores = lp - lc + lc.sum(dim=-1, keepdim=True) - math.log(0.5)
        is_sp = probs > 0.5
        scores = scores.masked_fill(~is_sp, float("-inf"))
        has_pos = (scores > 0).sum(dim=1, keepdim=True) >= self.min_pos
        scores = scores.masked_fill(~(scores > 0) & is_sp & has_pos, float("-inf"))
        scores[:, self.cache_len :] += self.latest_boost
        if self.strong_n > 0:
            _, idx = torch.topk(scores, min(self.strong_n, n_frames), dim=1, sorted=False)
            scores = scores.scatter_add(1, idx, scores.new_full(idx.shape, -2.0 * math.log(0.5)))
        if self.weak_n > 0:
            _, idx = torch.topk(scores, min(self.weak_n, n_frames), dim=1, sorted=False)
            scores = scores.scatter_add(1, idx, scores.new_full(idx.shape, -math.log(0.5)))
        scores = F.pad(scores, (0, 0, 0, self.num_silence), value=float("inf"))
        embeds = torch.cat((embeds, silence_emb.to(embeds.dtype).view(1, 1, -1).expand(b, 1, -1)), dim=1)
        probs = F.pad(probs, (0, 0, 0, 1))
        n_scored = n_frames + self.num_silence
        sentinel = n_scored * n_spk
        flat = scores.transpose(1, 2).reshape(b, -1)
        top_s, top_i = torch.topk(flat, self.cache_len, dim=1, sorted=False)
        top_i = top_i.masked_fill(top_s == float("-inf"), sentinel)
        top_i, _ = torch.sort(top_i, dim=1)
        f_idx = torch.where(top_i == sentinel, n_frames, (top_i % n_scored).clamp(max=n_frames))
        b_idx = torch.arange(b, device=embeds.device)[:, None]
        return embeds[b_idx, f_idx], probs[b_idx, f_idx]


class Nemotron3DiarizationModule(nn.Module):
    """Exact state-dict-compatible `Nemotron3DiarizationForAudioFrameClassification`."""

    def __init__(self, cfg: Nemotron3DiarizationConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = _DiarInnerModel(cfg)
        self.classifier = _ClassificationHead(cfg)
        self.silence_embeds = nn.Parameter(torch.zeros(cfg.hidden_size))

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        n_frames = input_features.shape[1]
        embeds = self.model.audio_tower.embedder(input_features)
        n_embeds = embeds.shape[1]
        sub = cfg.subsampling_factor
        cache = _SpeakerCache(cfg)
        parts: list[torch.Tensor] = []
        for s0 in range(0, n_embeds, cfg.chunk_length):
            e0 = min(s0 + cfg.chunk_length, n_embeds)
            n_chunk = e0 - s0
            ctx_s = max(s0 - cfg.chunk_left_context, 0)
            n_lb = s0 - ctx_s
            c_emb = embeds[:, ctx_s : min(e0 + cfg.chunk_right_context, n_embeds)]
            cached = cache.get_embeds(c_emb)
            c_len = cached.shape[1]
            step_in = torch.cat((cached, c_emb), dim=1)
            step_logits = self.classifier(self.model(step_in))
            cache.update(step_in, step_logits, self.silence_embeds, n_chunk, n_lb)
            l0 = (c_len + n_lb) * sub
            parts.append(step_logits[:, l0 : l0 + n_chunk * sub])
        return torch.cat(parts, dim=1)[:, :n_frames]


# ---------------------------------------------------------------------------
# Post-Processing (Frame Logits -> Speaker Turns) & Native Runner
# ---------------------------------------------------------------------------


def logits_to_speaker_turns(
    logits_2d: np.ndarray,
    *,
    frame_seconds: float = 0.01,
    onset: float = 0.5,
    offset: float = 0.5,
    min_duration: float = 0.05,
    duration: float | None = None,
) -> list[dict[str, Any]]:
    """Decode `(T, S)` speaker activity logits into hysteresis-thresholded speaker turns."""
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits_2d.astype(np.float64), -30.0, 30.0)))
    n_frames, n_spk = probs.shape
    max_t = float(duration) if duration is not None else float(n_frames * frame_seconds)
    turns: list[dict[str, Any]] = []
    for spk in range(n_spk):
        active = False
        start_f = 0
        for f in range(n_frames):
            p = probs[f, spk]
            if not active and p >= onset:
                active = True
                start_f = f
            elif active and p < offset:
                active = False
                st = round(start_f * frame_seconds, 3)
                en = round(min(max_t, f * frame_seconds), 3)
                if en - st >= min_duration:
                    turns.append({"speaker": f"SPEAKER_{spk:02d}", "start": st, "end": en})
        if active:
            st = round(start_f * frame_seconds, 3)
            en = round(min(max_t, n_frames * frame_seconds), 3)
            if en - st >= min_duration:
                turns.append({"speaker": f"SPEAKER_{spk:02d}", "start": st, "end": en})
    turns.sort(key=lambda t: (t["start"], t["end"], t["speaker"]))
    return turns


class NemotronDiarizationRunner:
    """Resident `h3-serve` runner for `nvidia/Nemotron-3-Diarization`."""

    model_id: str = DEFAULT_NEMOTRON_DIAR_MODEL_ID

    def __init__(
        self,
        cfg: Nemotron3DiarizationConfig,
        module: Nemotron3DiarizationModule,
        *,
        model_id: str = DEFAULT_NEMOTRON_DIAR_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
    ) -> None:
        self.cfg = cfg
        self.module = module
        self.model_id = model_id
        self.device = torch.device(device)
        if dtype is not None:
            self.dtype = dtype
        elif self.device.type == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.dtype = torch.float32

        self._mel_filters: torch.Tensor | None = None
        self._hann_window: torch.Tensor | None = None
        self._init_fe_buffers(self.device)

        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sleeping = False
        self._active_requests = 0
        self._diarized_clips = 0

    def _init_fe_buffers(self, device: torch.device) -> None:
        mel_np = build_slaney_mel_filters(
            num_frequency_bins=self.cfg.n_fft // 2 + 1,
            num_mel_filters=self.cfg.num_mel_bins,
            min_frequency=0.0,
            max_frequency=float(self.cfg.sampling_rate // 2),
            sampling_rate=self.cfg.sampling_rate,
        )
        self._mel_filters = torch.from_numpy(mel_np.T.copy()).to(device=device, dtype=torch.float32)
        self._hann_window = torch.hann_window(self.cfg.win_length, periodic=False, dtype=torch.float32, device=device)

    @property
    def is_sleeping(self) -> bool:
        with self._state_lock:
            return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return self._active_requests

    def footprint_mib(self) -> float:
        return 1.0 * 1024.0

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "active_requests": int(self._active_requests),
                "diarized_clips": int(self._diarized_clips),
                "max_speakers": int(self.cfg.num_speakers),
            }

    def sleep(self) -> None:
        with self._lock:
            with self._state_lock:
                if self._sleeping:
                    return
                if self._active_requests > 0:
                    raise RuntimeError("Cannot sleep NemotronDiarizationRunner while requests are active")
            self._mel_filters = None
            self._hann_window = None
            _offload_module_to_pinned_cpu(self.module, self.device)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            with self._state_lock:
                self._sleeping = True

    def wake_up(self) -> None:
        with self._lock:
            with self._state_lock:
                if not self._sleeping:
                    return
            _restore_module_to_device(self.module, self.device)
            self._init_fe_buffers(self.device)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            with self._state_lock:
                self._sleeping = False

    def stop(self) -> None:
        with self._lock:
            self._mel_filters = None
            self._hann_window = None
            self.module = None  # type: ignore[assignment]
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        model_id: str = DEFAULT_NEMOTRON_DIAR_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "NemotronDiarizationRunner":
        folder = Path(model_dir).resolve()
        dev = torch.device(device)
        if dtype is not None:
            prec = dtype
        elif dev.type == "cuda":
            prec = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            prec = torch.float32

        cfg = Nemotron3DiarizationConfig.from_dir(folder)
        stamp(f"DMA-streaming Nemotron 3 Diarization ({cfg.num_hidden_layers}L, {cfg.num_speakers} speakers)")
        with PinnedBulkLoader(dev) as bulk:
            sd = bulk.load_all_from_dir(
                folder,
                dtype_for=lambda _k, d: prec if getattr(d, "is_floating_point", False) else d,
            )
        module = Nemotron3DiarizationModule(cfg)
        module.load_state_dict(sd, strict=True, assign=True)
        module.model.audio_tower._inv_freq = module.model.audio_tower._inv_freq.to(dev)
        module.eval()
        return cls(cfg, module, model_id=model_id, device=dev, dtype=prec)

    @torch.inference_mode()
    def _extract_features(self, samples: np.ndarray) -> torch.Tensor:
        assert self._mel_filters is not None and self._hann_window is not None
        cfg = self.cfg
        wav = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)).to(self.device)
        if wav.numel() < cfg.win_length:
            wav = F.pad(wav, (0, cfg.win_length - wav.numel()))
        wav = torch.cat((wav[:1], wav[1:] - 0.97 * wav[:-1]), dim=0)
        stft = torch.stft(
            wav,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            win_length=cfg.win_length,
            window=self._hann_window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )
        mags = stft.abs().pow(2.0)
        mel = torch.log(torch.matmul(self._mel_filters, mags) + _LOG_ZERO_GUARD).transpose(0, 1)  # [T, M]
        return mel.unsqueeze(0).to(dtype=self.dtype)

    @torch.inference_mode()
    def diarize_waveform(
        self,
        samples: np.ndarray,
        *,
        onset: float = 0.5,
        offset: float = 0.5,
    ) -> dict[str, Any]:
        duration = float(len(samples)) / float(self.cfg.sampling_rate)
        with self._state_lock:
            self._active_requests += 1
        try:
            with self._lock:
                if self._sleeping:
                    raise RuntimeError("NemotronDiarizationRunner is sleeping; wake_up() before inference")
                feats = self._extract_features(samples)
                logits_2d = self.module(feats)[0].detach().float().cpu().numpy()
            turns = logits_to_speaker_turns(
                logits_2d,
                frame_seconds=self.cfg.hop_length / float(self.cfg.sampling_rate),
                onset=onset,
                offset=offset,
                duration=duration,
            )
            exclusive = derive_exclusive_turns_from_logits(turns, logits_2d)
            overlaps = detect_overlaps(turns)
            speakers = sorted({t["speaker"] for t in turns})
            with self._state_lock:
                self._diarized_clips += 1
            return {
                "turns": turns,
                "exclusive_turns": exclusive,
                "overlaps": overlaps,
                "speakers": speakers,
                "duration": round(duration, 3),
            }
        finally:
            with self._state_lock:
                self._active_requests = max(0, self._active_requests - 1)

    def diarize_http(
        self,
        *,
        audio_source: Path | bytes,
        onset: float = 0.5,
        offset: float = 0.5,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        del cancel_event
        raw = audio_source.read_bytes() if isinstance(audio_source, Path) else audio_source
        samples, _dur = decode_audio_to_mono_16k(raw)
        return self.diarize_waveform(samples, onset=onset, offset=offset)


__all__ = [
    "DEFAULT_NEMOTRON_DIAR_MODEL_ID",
    "Nemotron3DiarizationConfig",
    "Nemotron3DiarizationModule",
    "NemotronDiarizationRunner",
    "logits_to_speaker_turns",
]
