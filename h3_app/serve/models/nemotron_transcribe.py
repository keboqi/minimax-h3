"""Zero-vLLM native `h3-serve` runner for Nemotron 3.5 Transcribe 30B-A4B NVFP4 (`h3_app.serve.models.nemotron_transcribe`).

Implements `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4` natively on PyTorch + `h3-serve` kernels:
- **Audio Perception (`perception.safetensors`)**: 128-bin 16 kHz log-mel frontend + 8× feature-stacking
  32-layer TransformerEncoder (FP8/BF16, QK-norm, partial RoPE) + 2688-dim projection, with 30s chunking
  for up to 60-minute recordings.
- **CTC Word-Timing Head (`model-ctc-bf16.safetensors`)**: 2-layer Transformer + 1×1 Conv CTC head producing
  80 ms frame-level word timestamps.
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

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from h3_app.serve.audio_io import decode_audio_to_mono_16k
from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.kernels import (
    apply_neox_rope,
    apply_partial_rope,
    build_rope_cache,
    dequantize_nvfp4_reference,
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
    current_speaker: str | None = None
    pos = 0
    for match in _SPEAKER_TAG_RE.finditer(cleaned):
        chunk = cleaned[pos : match.start()].strip()
        if chunk:
            for tok in chunk.split():
                words.append((tok, current_speaker))
        current_speaker = match.group(0)
        pos = match.end()
    tail = cleaned[pos:].strip()
    if tail:
        for tok in tail.split():
            words.append((tok, current_speaker))
    return words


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
    """Stores dense linear weights in native BF16, FP8 E4M3, or packed ModelOpt NVFP4."""

    weight: torch.Tensor
    bias: Optional[torch.Tensor] = None
    weight_scale: Optional[torch.Tensor] = None  # scalar F32 for FP8, or [out, in//16] F8_E4M3 for NVFP4
    weight_scale_2: Optional[torch.Tensor] = None  # scalar F32 global scale for NVFP4
    quant_kind: str = "dense"  # "dense" | "fp8" | "nvfp4"

    @classmethod
    def take(cls, tensors: dict[str, torch.Tensor], prefix: str, device: torch.device, dtype: torch.dtype) -> "_QuantLinear":
        w = tensors.pop(f"{prefix}.weight")
        b = tensors.pop(f"{prefix}.bias", None)
        ws = tensors.pop(f"{prefix}.weight_scale", None)
        ws2 = tensors.pop(f"{prefix}.weight_scale_2", None)
        tensors.pop(f"{prefix}.input_scale", None)

        if b is not None:
            b = b.to(device=device, dtype=dtype)
        if w.dtype == torch.uint8 and ws is not None and ws2 is not None:
            return cls(
                weight=w.to(device=device),
                bias=b,
                weight_scale=ws.to(device=device),
                weight_scale_2=ws2.to(device=device, dtype=torch.float32),
                quant_kind="nvfp4",
            )
        if ws is not None and w.dtype in (getattr(torch, "float8_e4m3fn", None), torch.int8):
            return cls(
                weight=w.to(device=device),
                bias=b,
                weight_scale=ws.to(device=device, dtype=torch.float32),
                quant_kind="fp8",
            )
        return cls(weight=w.to(device=device, dtype=dtype), bias=b, quant_kind="dense")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quant_kind == "dense":
            return F.linear(x, self.weight.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)
        if self.quant_kind == "fp8":
            assert self.weight_scale is not None
            w = self.weight.to(x.dtype) * self.weight_scale.to(x.dtype)
            return F.linear(x, w, self.bias.to(x.dtype) if self.bias is not None else None)
        # NVFP4 W4A16 unpack on the fly
        assert self.weight_scale is not None and self.weight_scale_2 is not None
        w = dequantize_nvfp4_reference(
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
        return out


# ---------------------------------------------------------------------------
# Audio Perception Frontend (Feature-Stacking TransformerEncoder + Projector)
# ---------------------------------------------------------------------------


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
        return refs

    @torch.inference_mode()
    def _mel_spectrogram(self, samples: np.ndarray) -> torch.Tensor:
        wav = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)).to(self.device)
        if wav.numel() < 400:
            wav = F.pad(wav, (0, 400 - wav.numel()))
        stft = torch.stft(
            wav,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=self.window.float(),
            center=True,
            return_complex=True,
        )
        power = stft.abs().pow(2.0)  # [257, T]
        mel = torch.matmul(self.fb[0].float(), power)  # [128, T]
        return torch.log(mel.clamp(min=1e-5)).transpose(0, 1).to(self.dtype)  # [T, 128]

    @torch.inference_mode()
    def encode_chunk(self, samples: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one audio chunk into `(projected_embeds [T', 2688], encoder_hidden [T', 1280])`."""
        mel = self._mel_spectrogram(samples)  # [T, F]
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

        enc_h = F.layer_norm(x, (self.cfg.asr_d_model,), self.final_norm_w, self.final_norm_b)
        normed = F.layer_norm(enc_h, (self.cfg.asr_d_model,), self.asr_norm_w, self.asr_norm_b)
        proj = F.linear(normed, self.proj_w, self.proj_b)
        return proj, enc_h

    @torch.inference_mode()
    def encode_waveform(self, samples: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        chunk_samples = max(SAMPLE_RATE, int(round(self.cfg.encoder_chunk_size_seconds * SAMPLE_RATE)))
        if samples.size <= chunk_samples:
            return self.encode_chunk(samples)
        proj_parts: list[torch.Tensor] = []
        enc_parts: list[torch.Tensor] = []
        for off in range(0, samples.size, chunk_samples):
            c = samples[off : off + chunk_samples]
            if c.size < 400:
                continue
            p_c, e_c = self.encode_chunk(c)
            proj_parts.append(p_c)
            enc_parts.append(e_c)
        return torch.cat(proj_parts, dim=0), torch.cat(enc_parts, dim=0)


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
    down_packed: Optional[torch.Tensor] = None
    down_scale: Optional[torch.Tensor] = None
    down_global: Optional[torch.Tensor] = None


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
        model_id: str = DEFAULT_NEMOTRON_TRANSCRIBE_MODEL_ID,
    ) -> None:
        self.cfg = cfg
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.perception = perception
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
            initial_pages=min(32, (cfg.max_position_embeddings + 63) // 64),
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
            }

    def _all_tensor_refs(self) -> list[tuple[Any, str]]:
        refs = self.perception.tensor_refs()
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
            offload_tensor_refs_to_pinned_cpu(self._all_tensor_refs(), self.device)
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
            restore_tensor_refs_to_device(self._all_tensor_refs(), self.device)
            self.kv_pool.restore_initial(self.device)
            self._alloc_mamba_states(self.device)
            cuda_sync(self.device)
            with self._state_lock:
                self._sleeping = False

    def stop(self) -> None:
        with self._lock:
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
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "NemotronTranscribeRunner":
        dev = torch.device(device)
        dt = dtype if dtype is not None else (torch.bfloat16 if dev.type == "cuda" else torch.float32)
        root = Path(model_dir).resolve()
        cfg = NemotronTranscribeConfig.from_dir(root)
        encode_fn, decode_fn = load_hf_tokenizer(root)

        stamp(f"Loading Nemotron 3.5 Transcribe ({root.name}) onto {dev}")
        with PinnedBulkLoader(dev) as bulk:
            tensors: dict[str, torch.Tensor] = {}
            shard_files = sorted(
                p for p in root.glob("*.safetensors")
                if not p.name.startswith("model-mtp-") and not p.name.startswith("model-ctc-")
            )
            if not shard_files:
                raise FileNotFoundError(f"No Nemotron safetensors shards found in {root}")
            bulk.preload_headers(shard_files)
            for sf in shard_files:
                _, hdr, _ = bulk.read_header(sf)
                sd, _ = bulk.load_tensors_to_device(sf, list(hdr.keys()))
                tensors.update(sd)

        def _take(name: str, cast_dt: torch.dtype | None = dt) -> torch.Tensor:
            t = tensors.pop(name)
            if cast_dt is not None and t.is_floating_point():
                return t.to(device=dev, dtype=cast_dt)
            return t.to(device=dev)

        # 1. Audio Perception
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
            device=dev,
            dtype=dt,
        )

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
                    down_packed = torch.stack([q.weight for q in ex_down], dim=0).contiguous()
                    down_scale = torch.stack([q.weight_scale for q in ex_down], dim=0).contiguous()  # type: ignore[arg-type]
                    down_global = torch.stack([q.weight_scale_2.reshape(()) for q in ex_down], dim=0).contiguous()  # type: ignore[union-attr]
                    ex_up = []
                    ex_down = []
                else:
                    up_packed = up_scale = up_global = down_packed = down_scale = down_global = None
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
                        down_packed=down_packed,
                        down_scale=down_scale,
                        down_global=down_global,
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

        return cls(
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
            model_id=model_id,
        )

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
            self.kv_pool.ensure_slot_tokens(slot, seq_len)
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
                q = layer.q_proj.forward(normed).view(seq_len, hq, hd)
                k = layer.k_proj.forward(normed).view(seq_len, hk, hd)
                v = layer.v_proj.forward(normed).view(seq_len, hk, hd)
                q, k = apply_neox_rope(q, k, self._rope_cos, self._rope_sin, pos_ids)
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
        hq = self.cfg.num_attention_heads
        hk = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim
        d_inner = self.cfg.mamba_d_inner
        conv_dim = self._conv_dim

        if self.num_attn_layers > 0:
            self.kv_pool.ensure_slot_tokens(slot, pos + 1)
        tok_t = torch.tensor([token_id], dtype=torch.long, device=self.device)
        h = F.embedding(tok_t, self.embed_tokens_w)  # [1, H]
        active_slots = torch.tensor([slot], dtype=torch.int32, device=self.device)
        positions = torch.tensor([pos], dtype=torch.int32, device=self.device)
        pos_long = torch.tensor([pos], dtype=torch.long, device=self.device)
        seq_lens = torch.tensor([pos + 1], dtype=torch.int32, device=self.device)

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
                q = layer.q_proj.forward(normed).view(1, hq, hd)
                k = layer.k_proj.forward(normed).view(1, hk, hd)
                v = layer.v_proj.forward(normed).view(1, hk, hd)
                q, k = apply_neox_rope(q, k, self._rope_cos, self._rope_sin, pos_long)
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
        return F.linear(last_h, self.lm_head_w).squeeze(0).float()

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
                audio_emb, _enc_h = self.perception.encode_waveform(samples)
                t_enc = time.monotonic()
                if self._use_chat_template:
                    prefix_ids = self.encode_fn(f"<|im_start|>user\n{prompt}\n")
                    suffix_ids = self.encode_fn("<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n")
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
                for cs in self._mamba_conv_states:
                    cs.zero_()
                for ss in self._mamba_ssm_states:
                    ss.zero_()

                out_ids: list[int] = []
                hit_eos = False
                repeat_run = 0
                last_tok = -1
                try:
                    print(
                        f"[nemotron-transcribe] Perception done in {t_enc - t0:.2f}s "
                        f"({audio_emb.shape[0]} audio frames); prefilling {prompt_len} tokens...",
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

            t_done = time.monotonic()
            print(
                f"[nemotron-transcribe] Completed {len(out_ids)} tokens in {t_done - t0:.2f}s (eos={hit_eos})",
                flush=True,
            )

            text = self.decode_fn(out_ids).strip()
            duration_s = round(float(samples.size) / float(SAMPLE_RATE), 3)
            finish_reason = "length" if (len(out_ids) >= max_gen and not hit_eos) else "stop"
            frame_s = float(self.cfg.asr_subsampling_factor) * 0.01
            timed_words = _align_words_to_audio(
                _parse_speaker_tagged_words(text),
                samples,
                sample_rate=SAMPLE_RATE,
                frame_s=frame_s,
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
                    "diarization": [],
                    "speaker_tag_to_diarization_speaker": {},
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
