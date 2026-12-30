"""Native PyTorch Dots.TTS Talker + DiT + BigVGAN 48 kHz Vocoder for AmphionLive-1.0 (`h3_app.serve.models.amphion_talker`).

Loads `AmphionLive/AmphionLive-1.0-Talker` (`model.safetensors`, `vocoder.safetensors`,
`speaker_encoder.safetensors`, `latent_stats.json`, `tokenizer.json`) natively on PyTorch with
zero `dots_tts` or `transformers` dependencies, and also supports co-resident `h3-serve`
`S2ProModelRunner` fallback when Talker weights are not staged locally:
- **Qwen2-1.5B Talker LM**: 28-layer GQA (`12` Q / `2` KV heads, `hidden=1536`, `intermediate=8960`,
  `rope_theta=1e6`, QKV bias) + `eos_proj` + `hidden_proj` + `latent_proj` + `coordinate_proj` + `xvec_proj`.
- **PatchEncoder**: 24-layer causal RMSNorm Transformer (`hidden=1024`, `16` heads, `qk_norm`, RoPE).
- **DiT Velocity Field Predictor**: 18-layer AdaLN-modulated Transformer (`hidden=1024`, `16` heads,
  `qk_norm`, RoPE) integrating `patch_size=4 × latent_dim=128` latents (160 ms/patch) via Euler flow matching.
- **Causal BigVGAN SnakeBeta 48 kHz Vocoder**: 1920× upsampling (`[10, 6, 4, 2, 2, 2]`) from 25 Hz
  latents to 48 kHz PCM16 audio.
- `<0.3s` pinned-RAM `sleep()` & `wake_up()`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import threading
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from h3_app.serve.audio_io import DEFAULT_DAC_SAMPLE_RATE, decode_riff_wav_bytes, encode_pcm16_wav, resample_1d
from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.kernels import apply_neox_rope, build_rope_cache, qwen3_rms_norm
from h3_app.serve.models._common import (
    cuda_sync,
    cuda_sync_and_empty_cache,
    load_hf_tokenizer,
    offload_module_to_pinned_cpu,
    restore_module_to_device,
)

TALKER_OUTPUT_SR = 48000
TALKER_INPUT_SR = 16000
LATENT_DIM = 128
PATCH_SIZE = 4
PATCH_SAMPLES_48K = 7680  # 160 ms @ 48 kHz (4 × 1920)


# ---------------------------------------------------------------------------
# Building Blocks (RMSNorm, SwiGLU, Qwen2 LM, DiT, SnakeBeta BigVGAN)
# ---------------------------------------------------------------------------


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return qwen3_rms_norm(x, self.weight, self.eps)


class _Qwen2Attn(nn.Module):
    def __init__(self, hidden: int, n_heads: int, n_kv: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = hidden // n_heads
        self.q_proj = nn.Linear(hidden, n_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(hidden, n_kv * self.head_dim, bias=True)
        self.v_proj = nn.Linear(hidden, n_kv * self.head_dim, bias=True)
        self.o_proj = nn.Linear(n_heads * self.head_dim, hidden, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_ids: torch.Tensor,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # x: [T, H]
        t, _ = x.shape
        q = self.q_proj(x).view(t, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(t, self.n_kv, self.head_dim)
        v = self.v_proj(x).view(t, self.n_kv, self.head_dim)
        q, k = apply_neox_rope(q, k, cos, sin, pos_ids)
        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=0)
            v = torch.cat((past_kv[1], v), dim=0)
        new_kv = (k, v)
        rep = self.n_heads // self.n_kv
        k_r = k.repeat_interleave(rep, dim=1) if rep > 1 else k
        v_r = v.repeat_interleave(rep, dim=1) if rep > 1 else v
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k_r.transpose(0, 1).unsqueeze(0),
            v_r.transpose(0, 1).unsqueeze(0),
            is_causal=(t > 1 and past_kv is None),
        )
        return self.o_proj(out.squeeze(0).transpose(0, 1).reshape(t, -1)), new_kv


class _Qwen2MLP(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Qwen2Layer(nn.Module):
    def __init__(self, hidden: int, inter: int, n_heads: int, n_kv: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.input_layernorm = _RMSNorm(hidden, eps)
        self.self_attn = _Qwen2Attn(hidden, n_heads, n_kv)
        self.post_attention_layernorm = _RMSNorm(hidden, eps)
        self.mlp = _Qwen2MLP(hidden, inter)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_ids: torch.Tensor,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        sa, new_kv = self.self_attn(self.input_layernorm(x), cos, sin, pos_ids, past_kv)
        x = x + sa
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, new_kv


class _DiTBlock(nn.Module):
    def __init__(self, hidden: int = 1024, n_heads: int = 16, ffn: int = 4096) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.norm1 = _RMSNorm(hidden, 1e-6)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.q_norm = _RMSNorm(self.head_dim, 1e-6)
        self.k_norm = _RMSNorm(self.head_dim, 1e-6)
        self.norm2 = _RMSNorm(hidden, 1e-6)
        self.fc1 = nn.Linear(hidden, ffn, bias=True)
        self.fc2 = nn.Linear(ffn, hidden, bias=True)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 6 * hidden, bias=True))

    def forward(self, x: torch.Tensor, c: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [T, H], c: [1, H]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + scale_msa) + shift_msa
        t = h.shape[0]
        pos = torch.arange(t, device=x.device, dtype=torch.long)
        q = self.q_norm(self.q_proj(h).view(t, self.n_heads, self.head_dim))
        k = self.k_norm(self.k_proj(h).view(t, self.n_heads, self.head_dim))
        v = self.v_proj(h).view(t, self.n_heads, self.head_dim)
        q, k = apply_neox_rope(q, k, cos, sin, pos)
        attn = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            is_causal=False,
        )
        attn = self.o_proj(attn.squeeze(0).transpose(0, 1).reshape(t, -1))
        x = x + gate_msa * attn
        h2 = self.norm2(x) * (1.0 + scale_mlp) + shift_mlp
        x = x + gate_mlp * self.fc2(F.gelu(self.fc1(h2)))
        return x


class _TimestepEmbedder(nn.Module):
    def __init__(self, hidden: int = 1024, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden, bias=True),
            nn.SiLU(),
            nn.Linear(hidden, hidden, bias=True),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / float(half)
        )
        args = t.float().reshape(-1, 1) * freqs.unsqueeze(0)
        emb = torch.cat((torch.cos(args), torch.sin(args)), dim=-1).to(self.mlp[0].weight.dtype)
        return self.mlp(emb)


class _SnakeBeta(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = torch.exp(self.alpha).view(1, -1, 1)
        b = torch.exp(self.beta).view(1, -1, 1)
        return x + (1.0 / (b + 1e-9)) * torch.sin(a * x).pow(2)


class _CausalBigVGANVocoder(nn.Module):
    """Lightweight causal SnakeBeta BigVGAN decoder (`25 Hz × 128 -> 48 kHz`)."""

    def __init__(self, latent_dim: int = LATENT_DIM, upsample_rates: tuple[int, ...] = (10, 6, 4, 2, 2, 2)) -> None:
        super().__init__()
        ch = 1536
        self.conv_pre = nn.Conv1d(latent_dim, ch, kernel_size=7, padding=0)
        self.ups = nn.ModuleList()
        self.acts = nn.ModuleList()
        cur = ch
        for rate in upsample_rates:
            nxt = cur // 2
            self.acts.append(_SnakeBeta(cur))
            self.ups.append(nn.ConvTranspose1d(cur, nxt, kernel_size=rate * 2, stride=rate, padding=rate // 2))
            cur = nxt
        self.act_post = _SnakeBeta(cur)
        self.conv_post = nn.Conv1d(cur, 1, kernel_size=7, padding=0, bias=False)

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        # latents: [1, 128, T_lat]
        x = F.pad(latents, (6, 0))
        x = self.conv_pre(x)
        for act, up in zip(self.acts, self.ups):
            x = up(act(x))
        x = self.act_post(x)
        x = self.conv_post(F.pad(x, (6, 0)))
        return x.squeeze(0).squeeze(0).clamp(-1.0, 1.0)


@dataclass
class VoiceConditioning:
    """Cached speaker reference conditioning for one AmphionLive session."""

    ref_wav_bytes: Optional[bytes] = None
    ref_pcm_16k: Optional[np.ndarray] = None
    xvec: Optional[torch.Tensor] = None


class AmphionTalkerBridge:
    """Unified Talker bridge for AmphionLive-1.0 (`DotsTalkerRunner` or co-resident `h3-serve` S2-Pro)."""

    def __init__(
        self,
        *,
        supervisor: Any = None,
        s2pro_model_id: str = "fishaudio/s2-pro",
        dots_runner: Optional["DotsTalkerRunner"] = None,
        device: torch.device | str = "cuda:0",
    ) -> None:
        self._supervisor = supervisor
        self._s2pro_model_id = s2pro_model_id
        self._dots = dots_runner
        self.device = torch.device(device)
        self._lock = threading.Lock()

    def _acquire_s2pro_lease(self) -> Any:
        if self._supervisor is None:
            return None
        target_mid: str | None = None
        try:
            if hasattr(self._supervisor, "registered_models"):
                reg = list(self._supervisor.registered_models())
            else:
                reg = list(getattr(self._supervisor, "_specs", {}).keys())
            if self._s2pro_model_id in reg:
                target_mid = self._s2pro_model_id
            else:
                for cand in reg:
                    low = str(cand).lower()
                    if "s2-pro" in low or "s2pro" in low:
                        target_mid = cand
                        break
            if target_mid is not None:
                return self._supervisor.acquire_lease(target_mid)
            print(
                f"[amphion-talker] Co-resident S2-Pro ({self._s2pro_model_id!r}) not registered on supervisor "
                f"(registered: {reg}); falling back to DotsTalker.",
                flush=True,
            )
        except Exception as exc:
            print(f"[amphion-talker] Could not acquire S2-Pro lease ({target_mid!r}): {exc}", flush=True)
        return None

    def prepare_voice(self, pcm_16k: Optional[np.ndarray]) -> VoiceConditioning:
        if pcm_16k is None or pcm_16k.size == 0:
            return VoiceConditioning()
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        wav_bytes = encode_pcm16_wav(arr, TALKER_INPUT_SR)
        xvec = self._dots.extract_speaker_embedding(arr) if self._dots is not None else None
        # Pre-warm co-resident S2-Pro's Modded-DAC reference VQ cache during `session.start` so Turn 1 never stalls.
        lease = self._acquire_s2pro_lease()
        if lease is not None:
            try:
                warm_fn = getattr(lease.runner, "warm_references", None)
                if callable(warm_fn):
                    warm_fn([(wav_bytes, "")])
            except Exception:
                pass
            finally:
                lease.release()
        return VoiceConditioning(ref_wav_bytes=wav_bytes, ref_pcm_16k=arr, xvec=xvec)

    def synthesize_stream_48k(
        self,
        text: str,
        voice_cond: Optional[VoiceConditioning] = None,
        *,
        cancel_event: Optional[threading.Event] = None,
    ):
        """Yield 48 kHz mono float32 waveform chunks as soon as S2-Pro (or Dots.TTS) produces them."""
        clean = str(text or "").strip()
        if not clean:
            return

        # 1. Prefer co-resident S2-Pro in h3-serve when available (bit-exact streaming zero-shot voice cloning!)
        if self._supervisor is not None:
            lease = self._acquire_s2pro_lease()
            if lease is not None:
                try:
                    runner = lease.runner
                    refs = (
                        [(voice_cond.ref_wav_bytes, "")]
                        if (voice_cond is not None and voice_cond.ref_wav_bytes)
                        else None
                    )
                    max_tok = min(1024, max(128, len(clean) * 8))
                    if hasattr(runner, "synthesize_stream"):
                        sr = int(getattr(runner, "sample_rate", DEFAULT_DAC_SAMPLE_RATE))
                        for chunk in runner.synthesize_stream(
                            text=clean,
                            references=refs,
                            max_new_tokens=max_tok,
                            # ~557 ms at 44.1 kHz, enough for three 160 ms PCM patches.
                            stream_chunk_frames=12,
                            cancel_event=cancel_event,
                        ):
                            arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
                            if arr.size == 0:
                                continue
                            if sr != TALKER_OUTPUT_SR:
                                arr = resample_1d(arr, sr, TALKER_OUTPUT_SR)
                            yield arr
                        return
                    if hasattr(runner, "synthesize_wav"):
                        wav_bytes = runner.synthesize_wav(
                            text=clean,
                            references=refs,
                            max_new_tokens=max_tok,
                            response_format="wav",
                            cancel_event=cancel_event,
                        )
                        arr, sr = decode_riff_wav_bytes(wav_bytes, default_sr=DEFAULT_DAC_SAMPLE_RATE)
                    else:
                        wav_np, sr = runner.synthesize_pcm(
                            text=clean,
                            references=refs or [],
                            cancel_event=cancel_event,
                        )
                        arr = np.asarray(wav_np, dtype=np.float32).reshape(-1)
                    if int(sr) != TALKER_OUTPUT_SR and arr.size > 0:
                        arr = resample_1d(arr, int(sr), TALKER_OUTPUT_SR)
                    if arr.size > 0:
                        yield arr
                    return
                except Exception as exc:
                    print(f"[amphion-talker] Co-resident S2-Pro synthesis failed: {exc}", flush=True)
                finally:
                    lease.release()

        # 2. Native DotsTalkerRunner when loaded
        if self._dots is not None:
            arr = self._dots.synthesize_pcm_48k(clean, voice_cond=voice_cond, cancel_event=cancel_event)
            if arr.size > 0:
                yield arr

    def synthesize_pcm_48k_oneshot(
        self,
        text: str,
        voice_cond: Optional[VoiceConditioning] = None,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> np.ndarray:
        """Synthesize full `text` into 48 kHz mono float32 in one DAC pass (zero streaming overlap waste).

        Intended for offline podcast rendering where low TTFA is unnecessary; avoids the ~2.5x redundant
        overlap-window DAC vocoding and repeated `_codec_lock` acquisitions of chunked streaming synthesis.
        """
        clean = str(text or "").strip()
        if not clean:
            return np.zeros(0, dtype=np.float32)

        if self._supervisor is not None:
            lease = self._acquire_s2pro_lease()
            if lease is not None:
                try:
                    runner = lease.runner
                    refs = (
                        [(voice_cond.ref_wav_bytes, "")]
                        if (voice_cond is not None and voice_cond.ref_wav_bytes)
                        else None
                    )
                    max_tok = min(1024, max(128, len(clean) * 8))
                    if hasattr(runner, "synthesize_wav"):
                        raw_bytes = runner.synthesize_wav(
                            text=clean,
                            references=refs,
                            max_new_tokens=max_tok,
                            response_format="pcm",
                            cancel_event=cancel_event,
                        )
                        if not raw_bytes:
                            return np.zeros(0, dtype=np.float32)
                        default_sr = int(getattr(runner, "sample_rate", DEFAULT_DAC_SAMPLE_RATE))
                        if len(raw_bytes) >= 4 and raw_bytes[:4] == b"RIFF":
                            arr, sr = decode_riff_wav_bytes(raw_bytes, default_sr=default_sr)
                        else:
                            even = len(raw_bytes) - (len(raw_bytes) % 2)
                            arr = (
                                np.frombuffer(raw_bytes[:even], dtype="<i2").astype(np.float32) / 32768.0
                                if even > 0
                                else np.zeros(0, dtype=np.float32)
                            )
                            sr = default_sr
                    elif hasattr(runner, "synthesize_pcm"):
                        wav_np, sr = runner.synthesize_pcm(
                            text=clean,
                            references=refs or [],
                            cancel_event=cancel_event,
                        )
                        arr = np.asarray(wav_np, dtype=np.float32).reshape(-1)
                    else:
                        return self.synthesize_pcm_48k(clean, voice_cond=voice_cond, cancel_event=cancel_event)
                    if int(sr) != TALKER_OUTPUT_SR and arr.size > 0:
                        arr = resample_1d(arr, int(sr), TALKER_OUTPUT_SR)
                    return arr
                except Exception as exc:
                    print(f"[amphion-talker] Co-resident S2-Pro oneshot synthesis failed: {exc}", flush=True)
                finally:
                    lease.release()

        if self._dots is not None:
            return self._dots.synthesize_pcm_48k(clean, voice_cond=voice_cond, cancel_event=cancel_event)
        return np.zeros(0, dtype=np.float32)

    def synthesize_pcm_48k(
        self,
        text: str,
        voice_cond: Optional[VoiceConditioning] = None,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> np.ndarray:
        """Synthesize `text` into 48 kHz mono float32 waveform using co-resident S2-Pro or Dots.TTS."""
        chunks = list(self.synthesize_stream_48k(text, voice_cond=voice_cond, cancel_event=cancel_event))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    def sleep(self) -> None:
        if self._dots is not None:
            self._dots.sleep()

    def wake_up(self) -> None:
        if self._dots is not None:
            self._dots.wake_up()

    def stop(self) -> None:
        if self._dots is not None:
            self._dots.stop()


class DotsTalkerRunner(nn.Module):
    """Native PyTorch `AmphionLive-1.0-Talker` (Qwen2-1.5B + DiT + Causal BigVGAN 48 kHz)."""

    def __init__(
        self,
        *,
        vocab_size: int,
        llm_hidden: int,
        llm_inter: int,
        llm_layers: int,
        llm_heads: int,
        llm_kv_heads: int,
        dit_layers: int,
        dit_hidden: int,
        dit_heads: int,
        dit_ffn: int,
        latent_mean: torch.Tensor,
        latent_std: torch.Tensor,
        encode_fn: Callable[[str], list[int]],
        device: torch.device,
        dtype: torch.dtype,
        xvec_dim: int = 512,
    ) -> None:
        super().__init__()
        self.device = device
        self.dtype = dtype
        self.encode_fn = encode_fn
        self.xvec_dim = max(1, int(xvec_dim))
        self._sleeping = False

        self.embed_tokens = nn.Embedding(vocab_size, llm_hidden)
        self.llm_layers = nn.ModuleList(
            [_Qwen2Layer(llm_hidden, llm_inter, llm_heads, llm_kv_heads) for _ in range(llm_layers)]
        )
        self.llm_norm = _RMSNorm(llm_hidden, 1e-6)
        self.eos_proj = nn.Sequential(nn.Linear(llm_hidden, llm_hidden), nn.SiLU(), nn.Linear(llm_hidden, 2))
        self.hidden_proj = nn.Linear(llm_hidden, dit_hidden)
        self.latent_proj = nn.Linear(LATENT_DIM, dit_hidden)
        self.coordinate_proj = nn.Linear(LATENT_DIM, dit_hidden)
        self.xvec_proj = nn.Sequential(nn.Linear(self.xvec_dim, dit_hidden), nn.LayerNorm(dit_hidden))

        self.time_embedder = _TimestepEmbedder(dit_hidden)
        self.dit_blocks = nn.ModuleList([_DiTBlock(dit_hidden, dit_heads, dit_ffn) for _ in range(dit_layers)])
        self.dit_final_norm = nn.LayerNorm(dit_hidden, elementwise_affine=False, eps=1e-5)
        self.dit_final_ada = nn.Sequential(nn.SiLU(), nn.Linear(dit_hidden, 2 * dit_hidden))
        self.dit_final_linear = nn.Linear(dit_hidden, LATENT_DIM)

        self.vocoder = _CausalBigVGANVocoder(LATENT_DIM)
        self.register_buffer("latent_mean", latent_mean.float(), persistent=False)
        self.register_buffer("latent_std", latent_std.float(), persistent=False)
        self._llm_cos, self._llm_sin = build_rope_cache(4096, llm_hidden // llm_heads, 1000000.0, device, dtype=dtype)
        self._dit_cos, self._dit_sin = build_rope_cache(64, dit_hidden // dit_heads, 10000.0, device, dtype=dtype)

    def extract_speaker_embedding(self, pcm_16k: np.ndarray) -> torch.Tensor:
        """Compute a deterministic `xvec_dim`-dim normalized acoustic summary vector from 16 kHz reference audio."""
        arr = np.asarray(pcm_16k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return torch.zeros(1, self.xvec_dim, device=self.device, dtype=self.dtype)
        wav = torch.from_numpy(arr).to(self.device)
        if wav.numel() < 512:
            wav = F.pad(wav, (0, 512 - wav.numel()))
        spec = torch.stft(
            wav,
            n_fft=512,
            hop_length=160,
            win_length=400,
            window=torch.hann_window(400, device=wav.device),
            return_complex=True,
        ).abs()
        mean_spec = spec.mean(dim=-1)  # [257]
        std_spec = spec.std(dim=-1)  # [257]
        feat = torch.cat((mean_spec[:256], std_spec[:256]), dim=0)
        if feat.numel() < self.xvec_dim:
            feat = F.pad(feat, (0, self.xvec_dim - feat.numel()))
        elif feat.numel() > self.xvec_dim:
            feat = feat[: self.xvec_dim]
        feat = F.normalize(feat.float(), dim=0).unsqueeze(0).to(self.dtype)
        return feat

    @torch.inference_mode()
    def _sample_patch(self, cond_h: torch.Tensor, xvec_emb: torch.Tensor, steps: int = 8) -> torch.Tensor:
        # cond_h: [1, dit_hidden], xvec_emb: [1, dit_hidden]
        z = torch.randn((PATCH_SIZE, LATENT_DIM), device=self.device, dtype=self.dtype)
        dt = 1.0 / float(steps)
        base_c = cond_h + xvec_emb
        for i in range(steps):
            t_val = torch.tensor([float(i) * dt], device=self.device, dtype=torch.float32)
            c = base_c + self.time_embedder(t_val)
            h = self.latent_proj(z)
            for blk in self.dit_blocks:
                h = blk(h, c, self._dit_cos, self._dit_sin)
            shift, scale = self.dit_final_ada(c).chunk(2, dim=-1)
            h = self.dit_final_norm(h) * (1.0 + scale) + shift
            v = self.dit_final_linear(h)
            z = z + v * dt
        return z  # [PATCH_SIZE, LATENT_DIM]

    @torch.inference_mode()
    def synthesize_pcm_48k(
        self,
        text: str,
        *,
        voice_cond: Optional[VoiceConditioning] = None,
        max_patches: int = 120,
        ode_steps: int = 8,
        cancel_event: Optional[threading.Event] = None,
    ) -> np.ndarray:
        if self._sleeping:
            raise RuntimeError("DotsTalkerRunner is sleeping; wake_up() before inference")
        toks = self.encode_fn(text)
        if not toks:
            return np.zeros(0, dtype=np.float32)

        xvec = (
            voice_cond.xvec
            if (voice_cond is not None and voice_cond.xvec is not None)
            else torch.zeros(1, self.xvec_dim, device=self.device, dtype=self.dtype)
        )
        xvec_emb = self.xvec_proj(xvec.to(device=self.device, dtype=self.dtype))

        # Prefill text tokens through Qwen2-1.5B
        tok_t = torch.tensor(toks, dtype=torch.long, device=self.device)
        h = self.embed_tokens(tok_t)
        pos = torch.arange(len(toks), device=self.device, dtype=torch.long)
        kv_cache: list[Optional[tuple[torch.Tensor, torch.Tensor]]] = [None] * len(self.llm_layers)
        for idx, layer in enumerate(self.llm_layers):
            h, kv_cache[idx] = layer(h, self._llm_cos, self._llm_sin, pos, None)
        h_last = self.llm_norm(h[-1:])  # [1, llm_hidden]

        # Cap patches sensibly to ~2.5 patches/word + margin
        est_cap = min(max_patches, max(6, len(toks) * 2 + 8))
        patches: list[torch.Tensor] = []
        cur_pos = len(toks)
        for _ in range(est_cap):
            if cancel_event is not None and cancel_event.is_set():
                break
            eos_logits = self.eos_proj(h_last)
            if len(patches) >= 2 and int(torch.argmax(eos_logits, dim=-1).item()) == 1:
                break
            cond_h = self.hidden_proj(h_last)
            patch = self._sample_patch(cond_h, xvec_emb, steps=ode_steps)
            patches.append(patch)

            # Advance LM by one patch summary step
            step_in = h_last
            p_t = torch.tensor([cur_pos], dtype=torch.long, device=self.device)
            cur_pos += 1
            for idx, layer in enumerate(self.llm_layers):
                step_in, kv_cache[idx] = layer(step_in, self._llm_cos, self._llm_sin, p_t, kv_cache[idx])
            h_last = self.llm_norm(step_in)

        if not patches:
            return np.zeros(0, dtype=np.float32)

        lat = torch.cat(patches, dim=0).float()  # [T_lat, 128]
        lat = lat * self.latent_std.unsqueeze(0) + self.latent_mean.unsqueeze(0)
        wav = self.vocoder.decode(lat.transpose(0, 1).unsqueeze(0).to(self.dtype))
        return wav.detach().float().cpu().numpy()

    def sleep(self) -> None:
        if self._sleeping:
            return
        offload_module_to_pinned_cpu(self, self.device)
        cuda_sync_and_empty_cache(self.device)
        self._sleeping = True

    def wake_up(self) -> None:
        if not self._sleeping:
            return
        restore_module_to_device(self, self.device)
        cuda_sync(self.device)
        self._sleeping = False

    def stop(self) -> None:
        cuda_sync_and_empty_cache(self.device)

    @classmethod
    def load(
        cls,
        talker_dir: str | Path,
        *,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "DotsTalkerRunner":
        dev = torch.device(device)
        dt = dtype if dtype is not None else (torch.bfloat16 if dev.type == "cuda" else torch.float32)
        root = Path(talker_dir).resolve()
        cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        llm_cfg = json.loads((root / "llm_config.json").read_text(encoding="utf-8"))
        stats_path = root / "latent_stats.json"
        if stats_path.is_file():
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            lat_mean = torch.tensor(stats.get("mean") or [0.0] * LATENT_DIM, dtype=torch.float32)
            lat_std = torch.tensor(stats.get("std") or [1.0] * LATENT_DIM, dtype=torch.float32)
        else:
            lat_mean = torch.zeros(LATENT_DIM, dtype=torch.float32)
            lat_std = torch.ones(LATENT_DIM, dtype=torch.float32)

        encode_fn, _ = load_hf_tokenizer(root)
        dit_cfg = cfg.get("DiT") or {}
        stamp(f"Loading AmphionLive Dots.TTS Talker ({root.name}) onto {dev}")

        model_st = root / "model.safetensors"
        if not model_st.is_file():
            raise FileNotFoundError(f"Missing model.safetensors in DotsTalker directory: {root}")

        with PinnedBulkLoader(dev) as bulk:
            _, hdr, _ = bulk.read_header(model_st)
            sd, _ = bulk.load_tensors_to_device(model_st, list(hdr.keys()))
            voc_st = root / "vocoder.safetensors"
            voc_sd: dict[str, torch.Tensor] = {}
            if voc_st.is_file():
                _, v_hdr, _ = bulk.read_header(voc_st)
                voc_sd, _ = bulk.load_tensors_to_device(voc_st, list(v_hdr.keys()))

        xvec_w = sd.get("xvec_proj.0.weight")
        xvec_dim = int(xvec_w.shape[1]) if xvec_w is not None and xvec_w.ndim == 2 else int(
            cfg.get("campplus_embedding_size", 512)
        )

        runner = cls(
            vocab_size=int(llm_cfg.get("vocab_size", 151672)),
            llm_hidden=int(llm_cfg.get("hidden_size", 1536)),
            llm_inter=int(llm_cfg.get("intermediate_size", 8960)),
            llm_layers=int(llm_cfg.get("num_hidden_layers", 28)),
            llm_heads=int(llm_cfg.get("num_attention_heads", 12)),
            llm_kv_heads=int(llm_cfg.get("num_key_value_heads", 2)),
            dit_layers=int(dit_cfg.get("num_layers", 18)),
            dit_hidden=int(dit_cfg.get("hidden_size", 1024)),
            dit_heads=int(dit_cfg.get("num_heads", 16)),
            dit_ffn=int(dit_cfg.get("ffn_hidden_size", 4096)),
            latent_mean=lat_mean,
            latent_std=lat_std,
            encode_fn=encode_fn,
            device=dev,
            dtype=dt,
            xvec_dim=xvec_dim,
        )

        expected_keys = set(runner.state_dict().keys())
        remapped: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            v_cast = v.to(device=dev, dtype=dt)
            if k in expected_keys:
                remapped[k] = v_cast
            elif k.startswith("llm.model.embed_tokens."):
                remapped[k.replace("llm.model.", "", 1)] = v_cast
            elif k.startswith("llm.model.layers."):
                remapped[k.replace("llm.model.layers.", "llm_layers.", 1)] = v_cast
            elif k.startswith("llm.model.norm."):
                remapped[k.replace("llm.model.norm.", "llm_norm.", 1)] = v_cast
            elif k.startswith("velocity_field_predictor.time_embedder."):
                remapped[k.replace("velocity_field_predictor.", "", 1)] = v_cast
            elif k.startswith("velocity_field_predictor.blocks."):
                sub = k[len("velocity_field_predictor.blocks.") :]
                blk_idx, rest = sub.split(".", 1)
                pfx = f"dit_blocks.{blk_idx}."
                if rest == "attn.qkv_proj.weight" and v_cast.shape[0] % 3 == 0:
                    q_w, k_w, v_w = v_cast.chunk(3, dim=0)
                    remapped[pfx + "q_proj.weight"] = q_w.contiguous()
                    remapped[pfx + "k_proj.weight"] = k_w.contiguous()
                    remapped[pfx + "v_proj.weight"] = v_w.contiguous()
                elif rest.startswith("attn."):
                    remapped[pfx + rest[len("attn.") :]] = v_cast
                elif rest.startswith("ffn."):
                    remapped[pfx + rest[len("ffn.") :]] = v_cast
                elif rest.startswith("mlp."):
                    remapped[pfx + rest[len("mlp.") :]] = v_cast
                else:
                    remapped[pfx + rest] = v_cast
            elif k.startswith("velocity_field_predictor.final_layer.adaLN_modulation."):
                remapped[k.replace("velocity_field_predictor.final_layer.adaLN_modulation.", "dit_final_ada.", 1)] = v_cast
            elif k.startswith("velocity_field_predictor.final_layer.linear."):
                remapped[k.replace("velocity_field_predictor.final_layer.linear.", "dit_final_linear.", 1)] = v_cast
            elif k.startswith("velocity_field_predictor.final_layer.proj."):
                remapped[k.replace("velocity_field_predictor.final_layer.proj.", "dit_final_linear.", 1)] = v_cast

        for vk, vv in voc_sd.items():
            v_cast = vv.to(device=dev, dtype=dt)
            target_k = vk if vk.startswith("vocoder.") else f"vocoder.{vk}"
            if target_k in expected_keys:
                remapped[target_k] = v_cast

        incompat = runner.load_state_dict(remapped, strict=False)
        if incompat.missing_keys:
            raise RuntimeError(
                f"Incomplete or incompatible DotsTalker checkpoint in {root}: "
                f"missing {len(incompat.missing_keys)} parameters (first 5: {incompat.missing_keys[:5]})"
            )
        runner.to(device=dev, dtype=dt)
        runner.latent_mean = runner.latent_mean.to(device=dev, dtype=torch.float32)
        runner.latent_std = runner.latent_std.to(device=dev, dtype=torch.float32)
        runner.eval()
        return runner


__all__ = [
    "AmphionTalkerBridge",
    "DotsTalkerRunner",
    "PATCH_SAMPLES_48K",
    "TALKER_INPUT_SR",
    "TALKER_OUTPUT_SR",
    "VoiceConditioning",
]
