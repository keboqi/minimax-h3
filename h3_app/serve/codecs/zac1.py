"""Pure-PyTorch `Zyphra/ZONOS3-Small` audio codecs (`WaveEncoder`, `RefComp`, `Zonos3CodecDecoder`).

Implements bit-exact numerical parity with `Zyphra/ZONOS3-Small` (`afdf4d000d14`)
using zero `zonos3`, `transformers`, or `torchaudio` dependencies:
- `Zonos3WaveEncoder` (`wave_encoder.safetensors`): `44.1 kHz` waveform -> `44.16 kHz`
  polyphase Hann-windowed sinc resampling (`width=16, rolloff=0.99`) -> 6 banded local-attention
  interleaved-RoPE stages (`lookahead=4`, `.transpose(1, 2)` temporal merge) -> `[F, 1024]` FP32 latents.
- `Zonos3RefComp` (`refcomp.safetensors`): mixed-compression width-8 grouping (`x_tts=2`, `x_user=4`),
  linear shortcut + 16-layer bidirectional per-segment `RefcompEncoder` (chunked `w13` SwiGLU,
  non-affine QK-RMSNorm `eps=1e-6` with `|temp|`) + `RefcompDequantizer` (`gap=6`) -> `[G, 2560]` overrides.
- `Zonos3CodecDecoder` (`codec_decoder.safetensors`): 4-ConvNeXt semantic + 9 residual quantizers ->
  5 causal local-window `ProjectedTransformer` stages with `patch_up(2)` -> 8-ConvNeXt + dual-FFT
  `(736, 2208)` `IstftHead` -> `736->735` polyphase resampler + `-3.0 dB` headroom gain -> `44.1 kHz` audio.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from ..io import PinnedBulkLoader

ZONOS3_SAMPLE_RATE = 44100
ZONOS3_INTERNAL_SAMPLE_RATE = 44160
ZONOS3_FRAME_RATE = 15
ZONOS3_SAMPLES_PER_FRAME = ZONOS3_SAMPLE_RATE // ZONOS3_FRAME_RATE  # 2940
ZONOS3_INTERNAL_FRAME_SAMPLES = ZONOS3_INTERNAL_SAMPLE_RATE // ZONOS3_FRAME_RATE  # 2944


# ---------------------------------------------------------------------------
# Polyphase Hann-Windowed Sinc Resampler & Interleaved RoPE Helpers
# ---------------------------------------------------------------------------


def build_sinc_resample_kernel(
    orig_freq: int,
    new_freq: int,
    *,
    lowpass_filter_width: int = 16,
    rolloff: float = 0.99,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, int, int, int]:
    """Build exact polyphase Hann-windowed sinc kernel (`float64` grid -> `float32` `[new, 1, 2*width + orig]`)."""
    g = math.gcd(int(orig_freq), int(new_freq))
    orig = int(orig_freq) // g
    new = int(new_freq) // g
    if orig == new:
        eye = torch.ones((1, 1, 1), dtype=torch.float32, device=device)
        return eye, 1, 1, 0

    base_freq = min(orig, new) * float(rolloff)
    width = int(math.ceil(float(lowpass_filter_width) * orig / base_freq))
    idx = torch.arange(-width, width + orig, dtype=torch.float64, device=device)
    t_base = -torch.arange(0, new, dtype=torch.float64, device=device)[:, None] / float(new)
    t = (t_base + idx[None, :] / float(orig)) * (base_freq / float(orig))
    t = t.clamp(min=-float(lowpass_filter_width), max=float(lowpass_filter_width))

    window = torch.cos(t * (math.pi / float(lowpass_filter_width) / 2.0)) ** 2
    t_pi = t * math.pi
    sinc = torch.where(t == 0.0, torch.ones_like(t), torch.sin(t_pi) / t_pi)
    kernel = (sinc * window * (base_freq / float(orig))).to(torch.float32).unsqueeze(1).contiguous()
    return kernel, orig, new, width


def polyphase_sinc_resample_1d(
    samples: torch.Tensor,
    kernel: torch.Tensor,
    *,
    orig: int,
    new: int,
    width: int,
) -> torch.Tensor:
    """Apply `build_sinc_resample_kernel` output to a 1D `float32` tensor `[L]`."""
    n = int(samples.numel())
    if n == 0 or orig == new:
        return samples
    target_len = int(math.ceil(n * new / float(orig)))
    padded = F.pad(samples.reshape(1, 1, n).float(), (width, width + orig))
    out = F.conv1d(padded, kernel, stride=orig)  # [1, new, blocks]
    return out.transpose(1, 2).reshape(-1)[:target_len]


def build_interleaved_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    *,
    theta: float = 10000.0,
    device: torch.device,
    use_f64_grid: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(cos, sin)` of shape `[seq_len, head_dim // 2]` in `float32`."""
    half = head_dim // 2
    if use_f64_grid:
        inv_freq = torch.exp(
            torch.arange(half, dtype=torch.float64, device=device) * (-math.log(float(theta)) * 2.0 / float(head_dim))
        )
        angles = (torch.arange(seq_len, dtype=torch.float64, device=device)[:, None] * inv_freq[None, :]).to(
            torch.float32
        )
    else:
        inv_freq = 1.0 / (
            float(theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / float(head_dim))
        )
        pos = torch.arange(seq_len, dtype=torch.float32, device=device)
        angles = torch.outer(pos, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def apply_interleaved_rope_f32(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Apply adjacent-pair interleaved RoPE in `float32` to `[..., T, H, D]` or `[T, H, D]`."""
    target_dt = out_dtype if out_dtype is not None else x.dtype
    xf = x.float()
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    # Broadcast cos/sin `[T, D//2]` across batch & head axes
    c = cos.unsqueeze(-2) if x.ndim == 3 else cos.unsqueeze(0).unsqueeze(-2)
    s = sin.unsqueeze(-2) if x.ndim == 3 else sin.unsqueeze(0).unsqueeze(-2)
    o0 = x0 * c - x1 * s
    o1 = x0 * s + x1 * c
    return torch.stack((o0, o1), dim=-1).flatten(-2).to(target_dt)


# ---------------------------------------------------------------------------
# 1. `Zonos3WaveEncoder` (`wave_encoder.safetensors`)
# ---------------------------------------------------------------------------


@dataclass
class _WaveLayerWeights:
    norm1_w: torch.Tensor
    norm1_b: torch.Tensor
    qkv_w: torch.Tensor
    attn_out_w: torch.Tensor
    attn_scale: torch.Tensor
    norm2_w: torch.Tensor
    norm2_b: torch.Tensor
    ffn0_w: torch.Tensor
    ffn3_w: torch.Tensor
    ffn_scale: torch.Tensor


@dataclass
class _WaveStageWeights:
    prefix: str
    heads: int
    context: int
    merge_after: int
    input_proj_w: torch.Tensor | None
    layers: list[_WaveLayerWeights]
    output_proj_w: torch.Tensor


_DEFAULT_WAVE_LAYOUT: dict[str, Any] = {
    "sample_rate": ZONOS3_SAMPLE_RATE,
    "internal_sample_rate": ZONOS3_INTERNAL_SAMPLE_RATE,
    "frame_samples": ZONOS3_SAMPLES_PER_FRAME,
    "internal_frame_samples": ZONOS3_INTERNAL_FRAME_SAMPLES,
    "patch_samples": 92,
    "lookahead": 4,
    "resample": {"lowpass_filter_width": 16, "rolloff": 0.99},
    "stages": [
        {"prefix": "encoder.0.stage", "heads": 8, "context": 480, "rate": 480, "merge_after": 2},
        {"prefix": "encoder.4", "heads": 12, "context": 480, "rate": 240, "merge_after": 2},
        {"prefix": "encoder.6", "heads": 12, "context": 480, "rate": 120, "merge_after": 2},
        {"prefix": "encoder.8", "heads": 12, "context": 480, "rate": 60, "merge_after": 2},
        {"prefix": "encoder.10", "heads": 12, "context": 300, "rate": 30, "merge_after": 2},
        {"prefix": "encoder.12", "heads": 20, "context": 150, "rate": 15, "merge_after": 1},
    ],
}


class Zonos3WaveEncoder:
    """Pure-PyTorch `WaveEncoder` (`44.1 kHz` mono waveform -> `[F, 1024]` `float32` 15 Hz latents)."""

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        sample_rate: int,
        internal_sample_rate: int,
        frame_samples: int,
        internal_frame_samples: int,
        patch_samples: int,
        lookahead: int,
        resample_kernel: torch.Tensor,
        resample_orig: int,
        resample_new: int,
        resample_width: int,
        stages: list[_WaveStageWeights],
        latent_dim: int,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.sample_rate = int(sample_rate)
        self.internal_sample_rate = int(internal_sample_rate)
        self.frame_samples = int(frame_samples)
        self.internal_frame_samples = int(internal_frame_samples)
        self.patch_samples = int(patch_samples)
        self.lookahead = int(lookahead)
        self.resample_kernel = resample_kernel
        self.resample_orig = int(resample_orig)
        self.resample_new = int(resample_new)
        self.resample_width = int(resample_width)
        self.stages = stages
        self.latent_dim = int(latent_dim)

    def weight_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [(self, "resample_kernel")]
        for st in self.stages:
            if st.input_proj_w is not None:
                refs.append((st, "input_proj_w"))
            refs.append((st, "output_proj_w"))
            for lw in st.layers:
                refs.extend(
                    (lw, attr)
                    for attr in (
                        "norm1_w",
                        "norm1_b",
                        "qkv_w",
                        "attn_out_w",
                        "attn_scale",
                        "norm2_w",
                        "norm2_b",
                        "ffn0_w",
                        "ffn3_w",
                        "ffn_scale",
                    )
                )
        return refs

    @classmethod
    def load(
        cls,
        st_path: str | Path,
        *,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        bulk: PinnedBulkLoader | None = None,
    ) -> "Zonos3WaveEncoder":
        path = Path(st_path).resolve()
        dev = torch.device(device)
        own_bulk = bulk is None
        loader = bulk if bulk is not None else PinnedBulkLoader(dev, slots=8, readers=4)
        try:
            _, header, meta = loader.read_header(path)
            raw_layout = meta.get("layout")
            layout = json.loads(raw_layout) if raw_layout else dict(_DEFAULT_WAVE_LAYOUT)
            all_keys = [k for k in header if k != "__metadata__"]
            raw, _ = loader.load_tensors_to_device(
                path,
                all_keys,
                dtype_for=lambda name, src_dt: (
                    torch.float32
                    if (".norm" in name or name.endswith("_scale"))
                    else (dtype if src_dt.is_floating_point else src_dt)
                ),
            )
        finally:
            if own_bulk:
                loader.close()

        sr = int(layout.get("sample_rate", ZONOS3_SAMPLE_RATE))
        isr = int(layout.get("internal_sample_rate", ZONOS3_INTERNAL_SAMPLE_RATE))
        fs = int(layout.get("frame_samples", ZONOS3_SAMPLES_PER_FRAME))
        ifs = int(layout.get("internal_frame_samples", ZONOS3_INTERNAL_FRAME_SAMPLES))
        ps = int(layout.get("patch_samples", 92))
        lookahead = int(layout.get("lookahead", 4))
        rcfg = layout.get("resample") or {}
        rkern, r_orig, r_new, r_width = build_sinc_resample_kernel(
            sr,
            isr,
            lowpass_filter_width=int(rcfg.get("lowpass_filter_width", 16)),
            rolloff=float(rcfg.get("rolloff", 0.99)),
            device=dev,
        )

        stages: list[_WaveStageWeights] = []
        for st_spec in layout["stages"]:
            pfx = str(st_spec["prefix"])
            in_w = raw.pop(f"{pfx}.input_proj.weight", None)
            out_w = raw.pop(f"{pfx}.output_proj.weight")
            layer_idx = 0
            layers: list[_WaveLayerWeights] = []
            while f"{pfx}.layers.{layer_idx}.qkv.weight" in raw:
                lp = f"{pfx}.layers.{layer_idx}"
                layers.append(
                    _WaveLayerWeights(
                        norm1_w=raw.pop(f"{lp}.norm1.weight"),
                        norm1_b=raw.pop(f"{lp}.norm1.bias"),
                        qkv_w=raw.pop(f"{lp}.qkv.weight"),
                        attn_out_w=raw.pop(f"{lp}.attention_out.weight"),
                        attn_scale=raw.pop(f"{lp}.attention_scale"),
                        norm2_w=raw.pop(f"{lp}.norm2.weight"),
                        norm2_b=raw.pop(f"{lp}.norm2.bias"),
                        ffn0_w=raw.pop(f"{lp}.ffn.0.weight"),
                        ffn3_w=raw.pop(f"{lp}.ffn.3.weight"),
                        ffn_scale=raw.pop(f"{lp}.ffn_scale"),
                    )
                )
                layer_idx += 1
            stages.append(
                _WaveStageWeights(
                    prefix=pfx,
                    heads=int(st_spec["heads"]),
                    context=int(st_spec["context"]),
                    merge_after=int(st_spec.get("merge_after", 1)),
                    input_proj_w=in_w,
                    layers=layers,
                    output_proj_w=out_w,
                )
            )

        last_st = stages[-1]
        latent_dim = int(last_st.output_proj_w.shape[0]) * int(last_st.merge_after)
        return cls(
            device=dev,
            dtype=dtype,
            sample_rate=sr,
            internal_sample_rate=isr,
            frame_samples=fs,
            internal_frame_samples=ifs,
            patch_samples=ps,
            lookahead=lookahead,
            resample_kernel=rkern,
            resample_orig=r_orig,
            resample_new=r_new,
            resample_width=r_width,
            stages=stages,
            latent_dim=latent_dim,
        )

    @torch.inference_mode()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """Encode 1D `44.1 kHz` float32 `waveform` `[S]` -> `[F, latent_dim]` `float32`."""
        samples = waveform.to(device=self.device, dtype=torch.float32).reshape(-1)
        s_len = int(samples.numel())
        n_frames = (s_len + self.frame_samples - 1) // self.frame_samples
        if n_frames == 0:
            return torch.zeros((0, self.latent_dim), dtype=torch.float32, device=self.device)

        padded = torch.zeros(((n_frames + 3) * self.frame_samples,), dtype=torch.float32, device=self.device)
        padded[self.frame_samples : self.frame_samples + s_len] = samples
        internal = polyphase_sinc_resample_1d(
            padded,
            self.resample_kernel,
            orig=self.resample_orig,
            new=self.resample_new,
            width=self.resample_width,
        )
        active = internal[self.internal_frame_samples : (n_frames + 1) * self.internal_frame_samples]
        tokens = active.reshape(-1, self.patch_samples).to(self.dtype)

        for st in self.stages:
            if st.input_proj_w is not None:
                tokens = F.linear(tokens, st.input_proj_w)
            t_len, width = tokens.shape
            head_dim = width // st.heads
            cos, sin = build_interleaved_rope_cos_sin(
                t_len, head_dim, theta=10000.0, device=self.device, use_f64_grid=True
            )
            pos = torch.arange(t_len, device=self.device)
            # Query i attends to key k iff `i - (context - 1) <= k <= i + lookahead`
            diff = pos[:, None] - pos[None, :]  # i - k
            band_allow = (diff >= -self.lookahead) & (diff <= (st.context - 1))
            attn_mask = torch.where(
                band_allow,
                torch.zeros((t_len, t_len), dtype=tokens.dtype, device=self.device),
                torch.full((t_len, t_len), float("-inf"), dtype=tokens.dtype, device=self.device),
            )

            for lw in st.layers:
                n1 = F.layer_norm(tokens.float(), (width,), lw.norm1_w, lw.norm1_b, eps=1e-5).to(self.dtype)
                q, k, v = F.linear(n1, lw.qkv_w).view(t_len, 3, st.heads, head_dim).unbind(1)
                q = apply_interleaved_rope_f32(q, cos, sin, out_dtype=self.dtype).transpose(0, 1).unsqueeze(0)
                k = apply_interleaved_rope_f32(k, cos, sin, out_dtype=self.dtype).transpose(0, 1).unsqueeze(0)
                vh = v.transpose(0, 1).unsqueeze(0)
                attn_out = F.scaled_dot_product_attention(q, k, vh, attn_mask=attn_mask, dropout_p=0.0)
                attn_flat = attn_out.squeeze(0).transpose(0, 1).reshape(t_len, width)
                proj_attn = F.linear(attn_flat, lw.attn_out_w)
                part = (tokens.float() + lw.attn_scale.float() * proj_attn.float()).to(self.dtype)

                n2 = F.layer_norm(part.float(), (width,), lw.norm2_w, lw.norm2_b, eps=1e-5).to(self.dtype)
                ffn_h = F.gelu(F.linear(n2, lw.ffn0_w))
                ffn_o = F.linear(ffn_h, lw.ffn3_w)
                tokens = (part.float() + lw.ffn_scale.float() * ffn_o.float()).to(self.dtype)

            tokens = F.linear(tokens, st.output_proj_w)
            if st.merge_after > 1:
                out_w = tokens.shape[-1]
                tokens = tokens.view(-1, st.merge_after, out_w).transpose(1, 2).reshape(-1, st.merge_after * out_w)

        return tokens.float()


# ---------------------------------------------------------------------------
# 2. `Zonos3RefComp` (`refcomp.safetensors`)
# ---------------------------------------------------------------------------


@dataclass
class _ConvNeXt1dWeights:
    dw_w: torch.Tensor
    dw_b: torch.Tensor
    norm_w: torch.Tensor
    norm_b: torch.Tensor
    pw1_w: torch.Tensor
    pw1_b: torch.Tensor
    pw2_w: torch.Tensor
    pw2_b: torch.Tensor


def _causal_convnext_1d(x_bct: torch.Tensor, w: _ConvNeXt1dWeights, *, compute_dtype: torch.dtype) -> torch.Tensor:
    """Causal ConvNeXt 1D block (`k = dw_w.shape[-1]`, left-pad `k - 1`, `LayerNorm(eps=1e-6)`, `GELU`)."""
    k = int(w.dw_w.shape[-1])
    c = int(x_bct.shape[1])
    padded = F.pad(x_bct.to(compute_dtype), (k - 1, 0))
    y = F.conv1d(padded, w.dw_w.to(compute_dtype), w.dw_b.to(compute_dtype), groups=c)
    yt = y.transpose(1, 2)  # [B, T, C]
    yn = F.layer_norm(yt.float(), (c,), w.norm_w.float(), w.norm_b.float(), eps=1e-6).to(compute_dtype)
    yh = F.gelu(F.linear(yn, w.pw1_w.to(compute_dtype), w.pw1_b.to(compute_dtype)))
    yo = F.linear(yh, w.pw2_w.to(compute_dtype), w.pw2_b.to(compute_dtype)).transpose(1, 2)
    return (x_bct.float() + yo.float()).to(x_bct.dtype)


@dataclass
class _RefcompEncLayerWeights:
    attn_norm_w: torch.Tensor
    wqkv_w: torch.Tensor
    temp: torch.Tensor
    wo_w: torch.Tensor
    ffn_norm_w: torch.Tensor
    w13_w: torch.Tensor
    w2_w: torch.Tensor


class Zonos3RefComp:
    """Pure-PyTorch `RefComp` (`[(latents_or_codes, x_s), ...]` -> `[G, dim]` LM override rows)."""

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        refcomp_x: int,
        latent_dim: int,
        out_dim: int,
        head_dim: int,
        proj_w: torch.Tensor,
        proj_b: torch.Tensor,
        in_norm_w: torch.Tensor,
        w_in_w: torch.Tensor,
        layers: list[_RefcompEncLayerWeights],
        out_norm_w: torch.Tensor,
        proj1_w: torch.Tensor,
        proj2_w: torch.Tensor,
        deq_sem_cb: torch.Tensor | None = None,
        deq_sem_out_w: torch.Tensor | None = None,
        deq_sem_out_b: torch.Tensor | None = None,
        deq_head_blocks: list[_ConvNeXt1dWeights] | None = None,
        deq_head_out_w: torch.Tensor | None = None,
        deq_head_out_b: torch.Tensor | None = None,
        deq_res_cbs: list[torch.Tensor] | None = None,
        deq_res_out_ws: list[torch.Tensor] | None = None,
        deq_res_out_bs: list[torch.Tensor] | None = None,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.refcomp_x = int(refcomp_x)
        self.latent_dim = int(latent_dim)
        self.out_dim = int(out_dim)
        self.head_dim = int(head_dim)
        self.n_heads = self.latent_dim // self.head_dim
        self.proj_w = proj_w
        self.proj_b = proj_b
        self.in_norm_w = in_norm_w
        self.w_in_w = w_in_w
        self.layers = layers
        self.out_norm_w = out_norm_w
        self.proj1_w = proj1_w
        self.proj2_w = proj2_w

        self.deq_sem_cb = deq_sem_cb
        self.deq_sem_out_w = deq_sem_out_w
        self.deq_sem_out_b = deq_sem_out_b
        self.deq_head_blocks = deq_head_blocks or []
        self.deq_head_out_w = deq_head_out_w
        self.deq_head_out_b = deq_head_out_b
        self.deq_res_cbs = deq_res_cbs or []
        self.deq_res_out_ws = deq_res_out_ws or []
        self.deq_res_out_bs = deq_res_out_bs or []

    def weight_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            (self, "proj_w"),
            (self, "proj_b"),
            (self, "in_norm_w"),
            (self, "w_in_w"),
            (self, "out_norm_w"),
            (self, "proj1_w"),
            (self, "proj2_w"),
        ]
        for attr in ("deq_sem_cb", "deq_sem_out_w", "deq_sem_out_b", "deq_head_out_w", "deq_head_out_b"):
            if getattr(self, attr) is not None:
                refs.append((self, attr))
        for lw in self.layers:
            refs.extend((lw, a) for a in ("attn_norm_w", "wqkv_w", "temp", "wo_w", "ffn_norm_w", "w13_w", "w2_w"))
        for blk in self.deq_head_blocks:
            refs.extend((blk, a) for a in ("dw_w", "dw_b", "norm_w", "norm_b", "pw1_w", "pw1_b", "pw2_w", "pw2_b"))
        for lst_name in ("deq_res_cbs", "deq_res_out_ws", "deq_res_out_bs"):
            lst = getattr(self, lst_name)
            for idx in range(len(lst)):
                refs.append((lst, idx))
        return refs

    @classmethod
    def load(
        cls,
        st_path: str | Path,
        *,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        head_dim: int = 128,
        bulk: PinnedBulkLoader | None = None,
    ) -> "Zonos3RefComp":
        path = Path(st_path).resolve()
        dev = torch.device(device)
        own_bulk = bulk is None
        loader = bulk if bulk is not None else PinnedBulkLoader(dev, slots=8, readers=4)
        try:
            _, header, _ = loader.read_header(path)
            all_keys = [k for k in header if k != "__metadata__"]
            raw, _ = loader.load_tensors_to_device(
                path,
                all_keys,
                dtype_for=lambda name, src_dt: (
                    torch.float32
                    if (name.startswith("deq.") or "norm" in name or name.endswith(".temp") or name == "proj.bias")
                    else (dtype if src_dt.is_floating_point else src_dt)
                ),
            )
        finally:
            if own_bulk:
                loader.close()

        proj_w = raw.pop("proj.weight")
        proj_b = raw.pop("proj.bias")
        in_norm_w = raw.pop("enc.in_norm.weight")
        w_in_w = raw.pop("enc.w_in.weight")
        out_norm_w = raw.pop("enc.out_norm.weight")
        proj1_w = raw.pop("enc.proj1.weight")
        proj2_w = raw.pop("enc.proj2.weight")

        latent_dim = int(in_norm_w.shape[0])
        out_dim = int(proj_w.shape[0])
        refcomp_x = int(proj_w.shape[1]) // latent_dim

        layers: list[_RefcompEncLayerWeights] = []
        i = 0
        while f"enc.layers.{i}.wqkv.weight" in raw:
            lp = f"enc.layers.{i}"
            layers.append(
                _RefcompEncLayerWeights(
                    attn_norm_w=raw.pop(f"{lp}.attention_norm.weight"),
                    wqkv_w=raw.pop(f"{lp}.wqkv.weight"),
                    temp=raw.pop(f"{lp}.temp"),
                    wo_w=raw.pop(f"{lp}.wo.weight"),
                    ffn_norm_w=raw.pop(f"{lp}.ffn_norm.weight"),
                    w13_w=raw.pop(f"{lp}.w13.weight"),
                    w2_w=raw.pop(f"{lp}.w2.weight"),
                )
            )
            i += 1

        # Infer head_dim dynamically when synthetic checkpoints use smaller latent_dim
        eff_head_dim = min(int(head_dim), latent_dim)
        if layers:
            n_h = int(layers[0].temp.numel())
            eff_head_dim = latent_dim // max(1, n_h)

        deq_sem_cb = raw.pop("deq.sem_codebook.weight", None)
        deq_sem_out_w = raw.pop("deq.sem_out.weight", None)
        deq_sem_out_b = raw.pop("deq.sem_out.bias", None)
        deq_head_blocks: list[_ConvNeXt1dWeights] = []
        bi = 0
        while f"deq.head.{bi}.dwconv.weight" in raw:
            bp = f"deq.head.{bi}"
            deq_head_blocks.append(
                _ConvNeXt1dWeights(
                    dw_w=raw.pop(f"{bp}.dwconv.weight"),
                    dw_b=raw.pop(f"{bp}.dwconv.bias"),
                    norm_w=raw.pop(f"{bp}.norm.weight"),
                    norm_b=raw.pop(f"{bp}.norm.bias"),
                    pw1_w=raw.pop(f"{bp}.pwconv1.weight"),
                    pw1_b=raw.pop(f"{bp}.pwconv1.bias"),
                    pw2_w=raw.pop(f"{bp}.pwconv2.weight"),
                    pw2_b=raw.pop(f"{bp}.pwconv2.bias"),
                )
            )
            bi += 1
        deq_head_out_w = raw.pop("deq.head_out.weight", None)
        deq_head_out_b = raw.pop("deq.head_out.bias", None)
        deq_res_cbs: list[torch.Tensor] = []
        deq_res_out_ws: list[torch.Tensor] = []
        deq_res_out_bs: list[torch.Tensor] = []
        ri = 0
        while f"deq.res_codebooks.{ri}.weight" in raw:
            deq_res_cbs.append(raw.pop(f"deq.res_codebooks.{ri}.weight"))
            deq_res_out_ws.append(raw.pop(f"deq.res_out.{ri}.weight"))
            deq_res_out_bs.append(raw.pop(f"deq.res_out.{ri}.bias"))
            ri += 1

        return cls(
            device=dev,
            dtype=dtype,
            refcomp_x=refcomp_x,
            latent_dim=latent_dim,
            out_dim=out_dim,
            head_dim=eff_head_dim,
            proj_w=proj_w,
            proj_b=proj_b,
            in_norm_w=in_norm_w,
            w_in_w=w_in_w,
            layers=layers,
            out_norm_w=out_norm_w,
            proj1_w=proj1_w,
            proj2_w=proj2_w,
            deq_sem_cb=deq_sem_cb,
            deq_sem_out_w=deq_sem_out_w,
            deq_sem_out_b=deq_sem_out_b,
            deq_head_blocks=deq_head_blocks,
            deq_head_out_w=deq_head_out_w,
            deq_head_out_b=deq_head_out_b,
            deq_res_cbs=deq_res_cbs,
            deq_res_out_ws=deq_res_out_ws,
            deq_res_out_bs=deq_res_out_bs,
        )

    def _dequantize_code_segment(self, codes_f_cb: torch.Tensor) -> torch.Tensor:
        """Dequantize `[F, 10]` integer codes -> `[F, latent_dim]` `float32`."""
        if self.deq_sem_cb is None or self.deq_sem_out_w is None or self.deq_head_out_w is None:
            raise RuntimeError("RefComp checkpoint does not include deq.* codebooks.")
        c = codes_f_cb.to(device=self.device, dtype=torch.long).clamp(min=0, max=self.deq_sem_cb.shape[0] - 1)
        sem_emb = F.embedding(c[:, 0], self.deq_sem_cb)  # [F, 8]
        sem = F.linear(sem_emb, self.deq_sem_out_w, self.deq_sem_out_b).transpose(0, 1).unsqueeze(0)  # [1, 768, F]
        for blk in self.deq_head_blocks:
            sem = _causal_convnext_1d(sem, blk, compute_dtype=torch.float32)
        lat = F.linear(sem.squeeze(0).transpose(0, 1), self.deq_head_out_w, self.deq_head_out_b)  # [F, 1024]
        for r_idx, (cb_w, out_w, out_b) in enumerate(zip(self.deq_res_cbs, self.deq_res_out_ws, self.deq_res_out_bs)):
            if r_idx + 1 < c.shape[1]:
                r_emb = F.embedding(c[:, r_idx + 1], cb_w)
                lat = lat + F.linear(r_emb, out_w, out_b)
        return lat

    @staticmethod
    def _rms_norm(x: torch.Tensor, weight: torch.Tensor | None, *, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        if weight is not None:
            y = y * weight.float()
        return y.to(out_dtype)

    def _group_frames(self, frames: torch.Tensor, frame_index: torch.Tensor) -> torch.Tensor:
        """Gather `[G, refcomp_x, latent_dim]` with `-1` zero-filled -> `[G, refcomp_x * latent_dim]`."""
        valid = frame_index >= 0
        safe_idx = frame_index.clamp(min=0)
        gathered = frames.index_select(0, safe_idx.reshape(-1)).view(
            frame_index.shape[0], self.refcomp_x, self.latent_dim
        )
        zeroed = torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered))
        return zeroed.reshape(frame_index.shape[0], self.refcomp_x * self.latent_dim)

    @torch.inference_mode()
    def encode_segments(self, segments: list[tuple[torch.Tensor, int]]) -> torch.Tensor:
        """Map `[(latents_or_codes [F_s, ...], x_s), ...]` -> `[G, out_dim]` in `self.dtype`."""
        non_empty = [(seg, int(x_s)) for seg, x_s in segments if int(seg.shape[0]) > 0]
        if not non_empty:
            return torch.zeros((0, self.out_dim), dtype=self.dtype, device=self.device)

        z_parts: list[torch.Tensor] = []
        fi_rows: list[list[int]] = []
        seg_bounds: list[tuple[int, int]] = []
        offset = 0
        for seg, x_s in non_empty:
            if seg.dtype.is_floating_point:
                z_seg = seg.to(device=self.device, dtype=self.dtype)
            else:
                z_seg = self._dequantize_code_segment(seg).to(self.dtype)
            n_f = int(z_seg.shape[0])
            z_parts.append(z_seg)
            seg_bounds.append((offset, offset + n_f))
            n_groups = (n_f + x_s - 1) // x_s
            for r in range(n_groups):
                row_idx: list[int] = []
                for j in range(self.refcomp_x):
                    local = r * x_s + j
                    row_idx.append((offset + local) if (j < x_s and local < n_f) else -1)
                fi_rows.append(row_idx)
            offset += n_f

        z = torch.cat(z_parts, dim=0)  # [F_total, latent_dim]
        fi = torch.tensor(fi_rows, dtype=torch.long, device=self.device)  # [G, refcomp_x]

        # 1. Linear shortcut (with bias)
        shortcut = F.linear(self._group_frames(z, fi), self.proj_w, self.proj_b.to(self.dtype))

        # 2. Segment-local RoPE & block-diagonal bidirectional mask
        max_seg = max(b - a for a, b in seg_bounds)
        base_cos, base_sin = build_interleaved_rope_cos_sin(max_seg, self.head_dim, theta=10000.0, device=self.device)
        seg_cos = torch.cat([base_cos[: b - a] for a, b in seg_bounds], dim=0)
        seg_sin = torch.cat([base_sin[: b - a] for a, b in seg_bounds], dim=0)

        f_total = int(z.shape[0])
        seg_ids = torch.empty((f_total,), dtype=torch.long, device=self.device)
        for s_id, (a, b) in enumerate(seg_bounds):
            seg_ids[a:b] = s_id
        bi_mask = torch.where(
            seg_ids[:, None] == seg_ids[None, :],
            torch.zeros((f_total, f_total), dtype=self.dtype, device=self.device),
            torch.full((f_total, f_total), float("-inf"), dtype=self.dtype, device=self.device),
        )

        # 3. 16-layer bidirectional `RefcompEncoder`
        h = F.linear(self._rms_norm(z, self.in_norm_w, eps=1e-5, out_dtype=self.dtype), self.w_in_w)
        for lw in self.layers:
            a_in = self._rms_norm(h, lw.attn_norm_w, eps=1e-5, out_dtype=self.dtype)
            q, k, v = F.linear(a_in, lw.wqkv_w).view(f_total, 3 * self.n_heads, self.head_dim).split(
                self.n_heads, dim=1
            )
            qf = q.float()
            kf = k.float()
            q_norm = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * lw.temp.float().abs().view(
                1, self.n_heads, 1
            )
            k_norm = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            qr = apply_interleaved_rope_f32(q_norm, seg_cos, seg_sin, out_dtype=self.dtype).transpose(0, 1).unsqueeze(0)
            kr = apply_interleaved_rope_f32(k_norm, seg_cos, seg_sin, out_dtype=self.dtype).transpose(0, 1).unsqueeze(0)
            vr = v.transpose(0, 1).unsqueeze(0)
            attn_o = F.scaled_dot_product_attention(qr, kr, vr, attn_mask=bi_mask, dropout_p=0.0)
            o_flat = attn_o.squeeze(0).transpose(0, 1).reshape(f_total, self.latent_dim)
            h = (h.float() + F.linear(o_flat, lw.wo_w).float()).to(self.dtype)

            f_in = self._rms_norm(h, lw.ffn_norm_w, eps=1e-5, out_dtype=self.dtype)
            # RefcompEncoder w13 is CHUNKED halves (`ag, g = chunk(2, dim=-1)`), NOT interleaved!
            ag, g = F.linear(f_in, lw.w13_w).float().chunk(2, dim=-1)
            act = (ag * F.silu(g)).to(self.dtype)
            h = (h.float() + F.linear(act, lw.w2_w).float()).to(self.dtype)

        h = self._rms_norm(h, self.out_norm_w, eps=1e-5, out_dtype=self.dtype)
        enc_out = F.linear(F.gelu(F.linear(self._group_frames(h, fi), self.proj1_w)), self.proj2_w)
        return (shortcut.float() + enc_out.float()).to(self.dtype)


# ---------------------------------------------------------------------------
# 3. `Zonos3CodecDecoder` (`codec_decoder.safetensors`)
# ---------------------------------------------------------------------------


@dataclass
class _ProjTransformerLayerWeights:
    norm1_w: torch.Tensor
    norm1_b: torch.Tensor
    qkv_w: torch.Tensor
    attn_out_w: torch.Tensor
    attn_scale: torch.Tensor
    norm2_w: torch.Tensor
    norm2_b: torch.Tensor
    ffn_in_w: torch.Tensor
    ffn_out_w: torch.Tensor
    ffn_scale: torch.Tensor


@dataclass
class _ProjTransformerStageWeights:
    context: int
    heads: int
    head_dim: int
    input_proj_w: torch.Tensor
    layers: list[_ProjTransformerLayerWeights]
    output_proj_w: torch.Tensor | None


_DEFAULT_DECODER_STAGE_CONTEXTS = (150, 300, 480, 480, 480)


class Zonos3CodecDecoder:
    """Pure-PyTorch ZAC-1 `Zonos3CodecDecoder` (`[B, 10, T]` codes @ `15 Hz` -> `[B, T * 2940]` @ `44.1 kHz`)."""

    def __init__(
        self,
        *,
        device: torch.device,
        dtype: torch.dtype,
        sem_cb: torch.Tensor,
        sem_out_w: torch.Tensor,
        sem_out_b: torch.Tensor,
        sem_head_blocks: list[_ConvNeXt1dWeights],
        sem_head_4_w: torch.Tensor,
        sem_head_4_b: torch.Tensor,
        res_cbs: list[torch.Tensor],
        res_out_ws: list[torch.Tensor],
        res_out_bs: list[torch.Tensor],
        stages: list[_ProjTransformerStageWeights],
        head_blocks: list[_ConvNeXt1dWeights],
        head_norm_w: torch.Tensor,
        head_norm_b: torch.Tensor,
        head_out_ws: list[torch.Tensor],
        head_out_bs: list[torch.Tensor],
        fft_sizes: list[int],
        hop_length: int,
        mixer_w: torch.Tensor,
        to_external_kernel: torch.Tensor,
        in_hop: int,
        out_hop: int,
        samples_per_frame: int,
        headroom_gain: float,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.sem_cb = sem_cb
        self.sem_out_w = sem_out_w
        self.sem_out_b = sem_out_b
        self.sem_head_blocks = sem_head_blocks
        self.sem_head_4_w = sem_head_4_w
        self.sem_head_4_b = sem_head_4_b
        self.res_cbs = res_cbs
        self.res_out_ws = res_out_ws
        self.res_out_bs = res_out_bs
        self.stages = stages
        self.head_blocks = head_blocks
        self.head_norm_w = head_norm_w
        self.head_norm_b = head_norm_b
        self.head_out_ws = head_out_ws
        self.head_out_bs = head_out_bs
        self.fft_sizes = fft_sizes
        self.hop_length = int(hop_length)
        self.mixer_w = mixer_w
        self.to_external_kernel = to_external_kernel
        self.in_hop = int(in_hop)
        self.out_hop = int(out_hop)
        self.samples_per_frame = int(samples_per_frame)
        self.headroom_gain = float(headroom_gain)
        self.sample_rate = ZONOS3_SAMPLE_RATE

    def weight_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            (self, "sem_cb"),
            (self, "sem_out_w"),
            (self, "sem_out_b"),
            (self, "sem_head_4_w"),
            (self, "sem_head_4_b"),
            (self, "head_norm_w"),
            (self, "head_norm_b"),
            (self, "mixer_w"),
            (self, "to_external_kernel"),
        ]
        for blk in (*self.sem_head_blocks, *self.head_blocks):
            refs.extend((blk, a) for a in ("dw_w", "dw_b", "norm_w", "norm_b", "pw1_w", "pw1_b", "pw2_w", "pw2_b"))
        for lst_name in ("res_cbs", "res_out_ws", "res_out_bs", "head_out_ws", "head_out_bs"):
            lst = getattr(self, lst_name)
            for idx in range(len(lst)):
                refs.append((lst, idx))
        for st in self.stages:
            refs.append((st, "input_proj_w"))
            if st.output_proj_w is not None:
                refs.append((st, "output_proj_w"))
            for lw in st.layers:
                refs.extend(
                    (lw, a)
                    for a in (
                        "norm1_w",
                        "norm1_b",
                        "qkv_w",
                        "attn_out_w",
                        "attn_scale",
                        "norm2_w",
                        "norm2_b",
                        "ffn_in_w",
                        "ffn_out_w",
                        "ffn_scale",
                    )
                )
        return refs

    @classmethod
    def load(
        cls,
        st_path: str | Path,
        *,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        headroom_db: float | None = None,
        head_dim: int = 64,
        bulk: PinnedBulkLoader | None = None,
    ) -> "Zonos3CodecDecoder":
        path = Path(st_path).resolve()
        dev = torch.device(device)
        own_bulk = bulk is None
        loader = bulk if bulk is not None else PinnedBulkLoader(dev, slots=8, readers=4)
        try:
            _, header, meta = loader.read_header(path)
            # Skip encoder-only `in_proj.*` VQ weights if present
            keep_keys = [
                k
                for k in header
                if k != "__metadata__"
                and not (k.startswith("quantizer.") and (".in_proj." in k))
            ]
            raw, _ = loader.load_tensors_to_device(
                path,
                keep_keys,
                dtype_for=lambda name, src_dt: (
                    torch.float32
                    if (
                        name.startswith("quantizer.")
                        or name.startswith("head.norm.")
                        or name.startswith("head.outs.")
                        or name.startswith("head.mixer.")
                        or name == "to_external_kernel"
                    )
                    else (dtype if src_dt.is_floating_point else src_dt)
                ),
            )
        finally:
            if own_bulk:
                loader.close()

        eff_headroom_db = (
            float(headroom_db)
            if headroom_db is not None
            else float(meta.get("headroom_db", "3.0"))
        )
        headroom_gain = 10.0 ** (-eff_headroom_db / 20.0)

        sem_cb = raw.pop("quantizer.semantic_quantizer.codebook.weight")
        sem_out_w = raw.pop("quantizer.semantic_quantizer.out_proj.weight")
        sem_out_b = raw.pop("quantizer.semantic_quantizer.out_proj.bias")
        sem_head_blocks: list[_ConvNeXt1dWeights] = []
        bi = 0
        while f"quantizer.semantic_head.{bi}.dwconv.weight" in raw:
            bp = f"quantizer.semantic_head.{bi}"
            sem_head_blocks.append(
                _ConvNeXt1dWeights(
                    dw_w=raw.pop(f"{bp}.dwconv.weight"),
                    dw_b=raw.pop(f"{bp}.dwconv.bias"),
                    norm_w=raw.pop(f"{bp}.norm.weight"),
                    norm_b=raw.pop(f"{bp}.norm.bias"),
                    pw1_w=raw.pop(f"{bp}.pwconv1.weight"),
                    pw1_b=raw.pop(f"{bp}.pwconv1.bias"),
                    pw2_w=raw.pop(f"{bp}.pwconv2.weight"),
                    pw2_b=raw.pop(f"{bp}.pwconv2.bias"),
                )
            )
            bi += 1
        sem_head_4_w = raw.pop(f"quantizer.semantic_head.{bi}.weight")
        sem_head_4_b = raw.pop(f"quantizer.semantic_head.{bi}.bias")

        res_cbs: list[torch.Tensor] = []
        res_out_ws: list[torch.Tensor] = []
        res_out_bs: list[torch.Tensor] = []
        ri = 0
        while f"quantizer.residual_quantizers.{ri}.codebook.weight" in raw:
            rp = f"quantizer.residual_quantizers.{ri}"
            res_cbs.append(raw.pop(f"{rp}.codebook.weight"))
            res_out_ws.append(raw.pop(f"{rp}.out_proj.weight"))
            res_out_bs.append(raw.pop(f"{rp}.out_proj.bias"))
            ri += 1

        raw_ctxs = json.loads(meta["stage_contexts"]) if "stage_contexts" in meta else None
        stages: list[_ProjTransformerStageWeights] = []
        si = 0
        while f"transformer_stages.{si}.input_proj.weight" in raw:
            sp = f"transformer_stages.{si}"
            in_w = raw.pop(f"{sp}.input_proj.weight")
            out_w = raw.pop(f"{sp}.output_proj.weight", None)
            s_dim = int(in_w.shape[0])
            eff_hd = min(int(head_dim), s_dim)
            if "head_dim" in meta:
                eff_hd = int(meta["head_dim"])
            s_heads = max(1, s_dim // eff_hd)
            ctx = (
                int(raw_ctxs[si])
                if raw_ctxs and si < len(raw_ctxs)
                else int(_DEFAULT_DECODER_STAGE_CONTEXTS[min(si, len(_DEFAULT_DECODER_STAGE_CONTEXTS) - 1)])
            )
            layers: list[_ProjTransformerLayerWeights] = []
            li = 0
            while f"{sp}.layers.{li}.qkv.weight" in raw:
                lp = f"{sp}.layers.{li}"
                layers.append(
                    _ProjTransformerLayerWeights(
                        norm1_w=raw.pop(f"{lp}.norm1.weight"),
                        norm1_b=raw.pop(f"{lp}.norm1.bias"),
                        qkv_w=raw.pop(f"{lp}.qkv.weight"),
                        attn_out_w=raw.pop(f"{lp}.attention_out.weight"),
                        attn_scale=raw.pop(f"{lp}.attention_scale"),
                        norm2_w=raw.pop(f"{lp}.norm2.weight"),
                        norm2_b=raw.pop(f"{lp}.norm2.bias"),
                        ffn_in_w=raw.pop(f"{lp}.ffn_input.weight"),
                        ffn_out_w=raw.pop(f"{lp}.ffn_output.weight"),
                        ffn_scale=raw.pop(f"{lp}.ffn_scale"),
                    )
                )
                li += 1
            stages.append(
                _ProjTransformerStageWeights(
                    context=ctx,
                    heads=s_heads,
                    head_dim=eff_hd,
                    input_proj_w=in_w,
                    layers=layers,
                    output_proj_w=out_w,
                )
            )
            si += 1

        head_blocks: list[_ConvNeXt1dWeights] = []
        hi = 0
        while f"head.blocks.{hi}.dwconv.weight" in raw:
            hp = f"head.blocks.{hi}"
            head_blocks.append(
                _ConvNeXt1dWeights(
                    dw_w=raw.pop(f"{hp}.dwconv.weight"),
                    dw_b=raw.pop(f"{hp}.dwconv.bias"),
                    norm_w=raw.pop(f"{hp}.norm.weight"),
                    norm_b=raw.pop(f"{hp}.norm.bias"),
                    pw1_w=raw.pop(f"{hp}.pwconv1.weight"),
                    pw1_b=raw.pop(f"{hp}.pwconv1.bias"),
                    pw2_w=raw.pop(f"{hp}.pwconv2.weight"),
                    pw2_b=raw.pop(f"{hp}.pwconv2.bias"),
                )
            )
            hi += 1

        head_norm_w = raw.pop("head.norm.weight")
        head_norm_b = raw.pop("head.norm.bias")
        head_out_ws: list[torch.Tensor] = []
        head_out_bs: list[torch.Tensor] = []
        fft_sizes: list[int] = []
        mi = 0
        while f"head.outs.{mi}.weight" in raw:
            ow = raw.pop(f"head.outs.{mi}.weight")
            ob = raw.pop(f"head.outs.{mi}.bias")
            head_out_ws.append(ow)
            head_out_bs.append(ob)
            fft_sizes.append((int(ow.shape[0]) // 2 - 1) * 2)
            mi += 1

        hop_length = int(meta.get("hop_length") or (fft_sizes[0] // 4))
        mixer_w = raw.pop("head.mixer.weight")
        to_ext = raw.pop("to_external_kernel")
        out_hop = int(to_ext.shape[0])
        k_len = int(to_ext.shape[2])
        if "in_hop" in meta:
            in_hop = int(meta["in_hop"])
        elif (k_len - fft_sizes[0]) >= 0 and (k_len - fft_sizes[0]) % 2 == 0:
            in_hop = int(fft_sizes[0])
        elif (k_len - (out_hop + 1)) >= 0 and (k_len - (out_hop + 1)) % 2 == 0:
            in_hop = out_hop + 1
        else:
            in_hop = out_hop

        upsample_factor = 1 << max(0, len(stages) - 1)
        internal_per_frame = upsample_factor * hop_length
        samples_per_frame = int(meta.get("samples_per_frame") or ((internal_per_frame * out_hop) // in_hop))

        return cls(
            device=dev,
            dtype=dtype,
            sem_cb=sem_cb,
            sem_out_w=sem_out_w,
            sem_out_b=sem_out_b,
            sem_head_blocks=sem_head_blocks,
            sem_head_4_w=sem_head_4_w,
            sem_head_4_b=sem_head_4_b,
            res_cbs=res_cbs,
            res_out_ws=res_out_ws,
            res_out_bs=res_out_bs,
            stages=stages,
            head_blocks=head_blocks,
            head_norm_w=head_norm_w,
            head_norm_b=head_norm_b,
            head_out_ws=head_out_ws,
            head_out_bs=head_out_bs,
            fft_sizes=fft_sizes,
            hop_length=hop_length,
            mixer_w=mixer_w,
            to_external_kernel=to_ext,
            in_hop=in_hop,
            out_hop=out_hop,
            samples_per_frame=samples_per_frame,
            headroom_gain=headroom_gain,
        )

    @staticmethod
    def patch_up(hidden_bct: torch.Tensor, factor: int = 2) -> torch.Tensor:
        """Exact `patch_up(hidden, 2)`: `[B, C, T]` -> `[B, C // 2, T * 2]`."""
        b, c, t = hidden_bct.shape
        return hidden_bct.reshape(b, c // factor, factor, t).permute(0, 1, 3, 2).reshape(b, c // factor, t * factor)

    @torch.inference_mode()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Decode `codes` `[B, 10, T]` (`int64` in `0..4095`) -> `[B, T * samples_per_frame]` `float32`."""
        if codes.ndim == 2:
            codes = codes.unsqueeze(0)
        b, n_cb, t_frames = codes.shape
        if t_frames == 0:
            return torch.zeros((b, 0), dtype=torch.float32, device=self.device)

        c = codes.to(device=self.device, dtype=torch.long).clamp(min=0, max=self.sem_cb.shape[0] - 1)

        # 1. `SemanticResidualQuantizer.decode` (`fp32` -> `[B, 1024, T]`)
        sem_emb = F.embedding(c[:, 0], self.sem_cb).transpose(1, 2)  # [B, 8, T]
        sem = F.conv1d(sem_emb, self.sem_out_w, self.sem_out_b)  # [B, 768, T]
        for blk in self.sem_head_blocks:
            sem = _causal_convnext_1d(sem, blk, compute_dtype=torch.float32)
        latent = F.conv1d(sem, self.sem_head_4_w, self.sem_head_4_b)  # [B, 1024, T]
        for r_idx, (cb_w, out_w, out_b) in enumerate(zip(self.res_cbs, self.res_out_ws, self.res_out_bs)):
            if r_idx + 1 < n_cb:
                r_emb = F.embedding(c[:, r_idx + 1], cb_w).transpose(1, 2)
                latent = latent + F.conv1d(r_emb, out_w, out_b)

        # 2. 5 Causal Local-Window `ProjectedTransformer` Stages (`self.dtype`)
        hidden = latent.to(self.dtype)  # [B, C, T_s]
        for s_idx, st in enumerate(self.stages):
            if s_idx > 0:
                hidden = self.patch_up(hidden, 2)
            x = F.linear(hidden.transpose(1, 2), st.input_proj_w)  # [B, L, D]
            _, l_len, d_dim = x.shape
            cos, sin = build_interleaved_rope_cos_sin(l_len, st.head_dim, theta=10000.0, device=self.device)
            pos = torch.arange(l_len, device=self.device)
            diff = pos[:, None] - pos[None, :]  # q_pos - k_pos
            win_allow = (diff >= 0) & (diff < st.context)
            attn_mask = torch.where(
                win_allow,
                torch.zeros((l_len, l_len), dtype=self.dtype, device=self.device),
                torch.full((l_len, l_len), float("-inf"), dtype=self.dtype, device=self.device),
            )
            for lw in st.layers:
                n1 = F.layer_norm(x.float(), (d_dim,), lw.norm1_w.float(), lw.norm1_b.float(), eps=1e-5).to(self.dtype)
                q, k, v = F.linear(n1, lw.qkv_w).view(b, l_len, 3, st.heads, st.head_dim).unbind(2)
                q = apply_interleaved_rope_f32(q, cos, sin, out_dtype=self.dtype).transpose(1, 2)
                k = apply_interleaved_rope_f32(k, cos, sin, out_dtype=self.dtype).transpose(1, 2)
                vh = v.transpose(1, 2)
                ao = F.scaled_dot_product_attention(q, k, vh, attn_mask=attn_mask, dropout_p=0.0)
                ao_flat = ao.transpose(1, 2).reshape(b, l_len, d_dim)
                x = (x.float() + lw.attn_scale.float() * F.linear(ao_flat, lw.attn_out_w).float()).to(self.dtype)

                n2 = F.layer_norm(x.float(), (d_dim,), lw.norm2_w.float(), lw.norm2_b.float(), eps=1e-5).to(self.dtype)
                ffn_o = F.linear(F.gelu(F.linear(n2, lw.ffn_in_w)), lw.ffn_out_w)
                x = (x.float() + lw.ffn_scale.float() * ffn_o.float()).to(self.dtype)

            if st.output_proj_w is not None:
                x = F.linear(x, st.output_proj_w)
            hidden = x.transpose(1, 2)

        # 3. `IstftHead` (`[B, 768, 16T]` -> `[B, 2944*T]`)
        h_conv = hidden
        for blk in self.head_blocks:
            h_conv = _causal_convnext_1d(h_conv, blk, compute_dtype=self.dtype)
        frame_states = h_conv.transpose(1, 2).float()  # [B, L_head, 768]
        l_head = int(frame_states.shape[1])
        normed = F.layer_norm(frame_states, (frame_states.shape[-1],), self.head_norm_w, self.head_norm_b, eps=1e-6)

        internal_len = l_head * self.hop_length
        branches: list[torch.Tensor] = []
        for fft_sz, out_w, out_b in zip(self.fft_sizes, self.head_out_ws, self.head_out_bs):
            log_mag, phase = F.linear(normed, out_w, out_b).transpose(1, 2).chunk(2, dim=1)
            mag = torch.exp(log_mag).clamp(max=100.0)
            spec = torch.polar(mag, phase)
            win = torch.hann_window(fft_sz, periodic=True, dtype=torch.float32, device=self.device)
            wav_m = torch.istft(
                spec,
                n_fft=fft_sz,
                hop_length=self.hop_length,
                win_length=fft_sz,
                window=win,
                center=True,
                length=internal_len,
            )
            branches.append(wav_m)

        stacked = torch.stack(branches, dim=1)  # [B, 2, internal_len]
        mix_pad = int(self.mixer_w.shape[-1]) // 2
        internal_wav = F.conv1d(stacked, self.mixer_w, padding=mix_pad)[:, 0]  # [B, internal_len]

        # 4. Polyphase Resample (`44160 -> 44100 Hz`) & Headroom Gain (`-3.0 dB`)
        half_w = (int(self.to_external_kernel.shape[-1]) - self.in_hop) // 2
        padded = F.pad(internal_wav.unsqueeze(1), (half_w, half_w + self.in_hop))
        ext_blocks = F.conv1d(padded, self.to_external_kernel, stride=self.in_hop)  # [B, out_hop, blocks]
        ext_wav = ext_blocks.transpose(1, 2).reshape(b, -1)[:, : t_frames * self.samples_per_frame]
        return ext_wav * self.headroom_gain


__all__ = [
    "ZONOS3_FRAME_RATE",
    "ZONOS3_INTERNAL_FRAME_SAMPLES",
    "ZONOS3_INTERNAL_SAMPLE_RATE",
    "ZONOS3_SAMPLES_PER_FRAME",
    "ZONOS3_SAMPLE_RATE",
    "Zonos3CodecDecoder",
    "Zonos3RefComp",
    "Zonos3WaveEncoder",
    "apply_interleaved_rope_f32",
    "build_interleaved_rope_cos_sin",
    "build_sinc_resample_kernel",
    "polyphase_sinc_resample_1d",
]
