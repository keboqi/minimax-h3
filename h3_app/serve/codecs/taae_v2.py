"""Zero-`stable_audio_tools` FP32 `taae_v2` (`SAMEDecoder` + `SoftNormBottleneck` + `PatchedPretransform`) Codec (`h3_app.serve.codecs.taae_v2`).

Implements `stabilityai/stable-audio-3-medium`'s exact FP32 autoencoder pretransform decoder:
- `SoftNormBottleneck.decode` (`z * running_std + randn_like(z) * running_std * 1e-3`).
- `SAMEDecoder` (`16x` token upsampling `sub_chunk_size = 17` with `mask_noise = 0.1`, 12 sliding-window
  `[-17, +17]` differential transformer blocks with `DynamicTanh` norms, partial 32-dim RoPE, and GLU
  using `SiLU` on blocks `0..4` and `sin(pi * gate)` on blocks `5..11`).
- Folded weight-norm `1x1` `mapping` conv (`1536 -> 512`) + `PatchedPretransform(channels=2, patch_size=256)`
  (`4096x` upsampling at `44,100 Hz` stereo).
- Chunked stitching (`chunk_size = 128`, `overlap = 32`, trimming `65,536` inner overlap samples).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F

STABLE_AUDIO3_SAMPLE_RATE = 44100
STABLE_AUDIO3_DOWNSAMPLE_RATIO = 4096


def dynamic_tanh(x: torch.Tensor, alpha: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    return gamma * torch.tanh(alpha * x) + beta


def apply_partial_32_rope(x: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Apply GPT-J / NeoX half-split partial 32-dim RoPE to `x [B, H, N, 64]` in FP32."""
    seq_len = int(x.shape[2])
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq.float())  # [N, 16]
    emb = torch.cat((freqs, freqs), dim=-1)  # [N, 32]
    cos = emb.cos().view(1, 1, seq_len, 32)
    sin = emb.sin().view(1, 1, seq_len, 32)

    xf = x.float()
    rot = xf[..., :32]
    unrot = xf[..., 32:]
    rot_half = torch.cat((-rot[..., 16:], rot[..., :16]), dim=-1)
    rotated = rot * cos + rot_half * sin
    return torch.cat((rotated, unrot), dim=-1).to(x.dtype)


def _band_sdpa_window(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    w_left: int = 17,
    w_right: int = 17,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Chunked halo SDPA over symmetric local band `[-w_left, +w_right]` (`[B, H, N, D]`)."""
    seq_len = int(q.shape[2])
    if seq_len <= chunk_size:
        idx = torch.arange(seq_len, device=q.device)
        diff = idx.unsqueeze(0) - idx.unsqueeze(1)  # k_idx - q_idx
        mask = (diff >= -w_left) & (diff <= w_right)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    outputs: list[torch.Tensor] = []
    for q0 in range(0, seq_len, chunk_size):
        q1 = min(seq_len, q0 + chunk_size)
        k0 = max(0, q0 - w_left)
        k1 = min(seq_len, q1 + w_right)
        q_idx = torch.arange(q0, q1, device=q.device).unsqueeze(1)
        k_idx = torch.arange(k0, k1, device=q.device).unsqueeze(0)
        diff = k_idx - q_idx
        mask = (diff >= -w_left) & (diff <= w_right)
        outputs.append(
            F.scaled_dot_product_attention(
                q[:, :, q0:q1, :],
                k[:, :, k0:k1, :],
                v[:, :, k0:k1, :],
                attn_mask=mask,
            )
        )
    return torch.cat(outputs, dim=2)


@dataclass
class _SAMETransformerBlock:
    inv_freq: torch.Tensor
    pre_alpha: torch.Tensor
    pre_gamma: torch.Tensor
    pre_beta: torch.Tensor
    to_qkv_w: torch.Tensor
    q_alpha: torch.Tensor
    q_gamma: torch.Tensor
    q_beta: torch.Tensor
    k_alpha: torch.Tensor
    k_gamma: torch.Tensor
    k_beta: torch.Tensor
    to_out_w: torch.Tensor
    ff_alpha: torch.Tensor
    ff_gamma: torch.Tensor
    ff_beta: torch.Tensor
    ff0_w: torch.Tensor
    ff0_b: torch.Tensor
    ff2_w: torch.Tensor
    ff2_b: torch.Tensor
    sinusoidal: bool


class StableAudio3PretransformDecoder:
    """Exact FP32 `SoftNormBottleneck` + `SAMEDecoder` (`taae_v2`) + `PatchedPretransform` stereo 44.1 kHz decoder."""

    def __init__(
        self,
        *,
        device: torch.device,
        running_std: torch.Tensor,
        in_linear_w: torch.Tensor,
        in_linear_b: torch.Tensor,
        new_tokens: torch.Tensor,
        blocks: list[_SAMETransformerBlock],
        mapping_w: torch.Tensor,
        mapping_b: torch.Tensor,
        stride: int = 16,
        patch_size: int = 256,
        audio_channels: int = 2,
        head_dim: int = 64,
        mask_noise: float = 0.1,
        window_latents: tuple[int, int] = (1, 1),
        noise_regularize: bool = True,
    ) -> None:
        self.device = device
        self.running_std = running_std
        self.in_linear_w = in_linear_w
        self.in_linear_b = in_linear_b
        self.new_tokens = new_tokens
        self.blocks = blocks
        self.mapping_w = mapping_w
        self.mapping_b = mapping_b

        self.stride = int(stride)
        self.patch_size = int(patch_size)
        self.audio_channels = int(audio_channels)
        self.downsample_ratio = self.stride * self.patch_size
        self.head_dim = int(head_dim)
        self.mask_noise = float(mask_noise)
        self.sub_chunk_size = 1 + self.stride
        self.w_left = int(window_latents[0]) * self.sub_chunk_size
        self.w_right = int(window_latents[1]) * self.sub_chunk_size
        self.noise_regularize = bool(noise_regularize)

    def weight_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            (self, "running_std"),
            (self, "in_linear_w"),
            (self, "in_linear_b"),
            (self, "new_tokens"),
            (self, "mapping_w"),
            (self, "mapping_b"),
        ]
        for blk in self.blocks:
            refs.extend(
                (blk, a)
                for a in (
                    "inv_freq",
                    "pre_alpha",
                    "pre_gamma",
                    "pre_beta",
                    "to_qkv_w",
                    "q_alpha",
                    "q_gamma",
                    "q_beta",
                    "k_alpha",
                    "k_gamma",
                    "k_beta",
                    "to_out_w",
                    "ff_alpha",
                    "ff_gamma",
                    "ff_beta",
                    "ff0_w",
                    "ff0_b",
                    "ff2_w",
                    "ff2_b",
                )
            )
        return refs

    @classmethod
    def from_raw_tensors(
        cls,
        raw: dict[str, torch.Tensor],
        model_config: dict[str, Any],
        *,
        device: torch.device,
    ) -> "StableAudio3PretransformDecoder":
        pt_cfg = ((model_config.get("model") or {}).get("pretransform") or {}).get("config") or {}
        dec_cfg = (pt_cfg.get("decoder") or {}).get("config") or {}
        bot_cfg = (pt_cfg.get("bottleneck") or {}).get("config") or {}
        patch_cfg = (pt_cfg.get("pretransform") or {}).get("config") or {}

        stride = int((dec_cfg.get("strides") or [16])[0])
        depth = int((dec_cfg.get("transformer_depths") or [12])[0])
        sin_blocks = int((dec_cfg.get("sinusoidal_blocks") or [8])[0])
        head_dim = int(dec_cfg.get("dim_heads", 64))
        mask_noise = float(dec_cfg.get("mask_noise", 0.1))
        sw = dec_cfg.get("sliding_window") or [1, 1]
        noise_reg = bool(bot_cfg.get("noise_regularize", True))
        patch_size = int(patch_cfg.get("patch_size", 256))
        channels = int(patch_cfg.get("channels", pt_cfg.get("io_channels", 2)))

        running_std = raw.pop("pretransform.model.bottleneck.running_std").float().contiguous()
        # Drop unused bottleneck encode tensors if loaded
        for unused_k in (
            "pretransform.model.bottleneck.scaling_factor",
            "pretransform.model.bottleneck.bias",
            "pretransform.model.bottleneck.noise_scaling_factor",
        ):
            raw.pop(unused_k, None)

        in_linear_w = raw.pop("pretransform.model.decoder.layers.1.weight").float().contiguous()
        in_linear_b = raw.pop("pretransform.model.decoder.layers.1.bias").float().contiguous()
        new_tokens = raw.pop("pretransform.model.decoder.layers.3.new_tokens").float().contiguous()
        map_b = raw.pop("pretransform.model.decoder.layers.3.mapping.bias").float().contiguous()
        if "pretransform.model.decoder.layers.3.mapping.weight" in raw:
            map_w = raw.pop("pretransform.model.decoder.layers.3.mapping.weight").float().contiguous()
        else:
            wg = raw.pop("pretransform.model.decoder.layers.3.mapping.weight_g").float()
            wv = raw.pop("pretransform.model.decoder.layers.3.mapping.weight_v").float()
            map_w = (wg * (wv / wv.norm(dim=(1, 2), keepdim=True).clamp(min=1e-12))).contiguous()

        blocks: list[_SAMETransformerBlock] = []
        for j in range(depth):
            p = f"pretransform.model.decoder.layers.3.transformers.{j}"
            blocks.append(
                _SAMETransformerBlock(
                    inv_freq=raw.pop(f"{p}.rope.inv_freq").float().contiguous(),
                    pre_alpha=raw.pop(f"{p}.pre_norm.alpha").float().contiguous(),
                    pre_gamma=raw.pop(f"{p}.pre_norm.gamma").float().contiguous(),
                    pre_beta=raw.pop(f"{p}.pre_norm.beta").float().contiguous(),
                    to_qkv_w=raw.pop(f"{p}.self_attn.to_qkv.weight").float().contiguous(),
                    q_alpha=raw.pop(f"{p}.self_attn.q_norm.alpha").float().contiguous(),
                    q_gamma=raw.pop(f"{p}.self_attn.q_norm.gamma").float().contiguous(),
                    q_beta=raw.pop(f"{p}.self_attn.q_norm.beta").float().contiguous(),
                    k_alpha=raw.pop(f"{p}.self_attn.k_norm.alpha").float().contiguous(),
                    k_gamma=raw.pop(f"{p}.self_attn.k_norm.gamma").float().contiguous(),
                    k_beta=raw.pop(f"{p}.self_attn.k_norm.beta").float().contiguous(),
                    to_out_w=raw.pop(f"{p}.self_attn.to_out.weight").float().contiguous(),
                    ff_alpha=raw.pop(f"{p}.ff_norm.alpha").float().contiguous(),
                    ff_gamma=raw.pop(f"{p}.ff_norm.gamma").float().contiguous(),
                    ff_beta=raw.pop(f"{p}.ff_norm.beta").float().contiguous(),
                    ff0_w=raw.pop(f"{p}.ff.ff.0.proj.weight").float().contiguous(),
                    ff0_b=raw.pop(f"{p}.ff.ff.0.proj.bias").float().contiguous(),
                    ff2_w=raw.pop(f"{p}.ff.ff.2.weight").float().contiguous(),
                    ff2_b=raw.pop(f"{p}.ff.ff.2.bias").float().contiguous(),
                    # Upstream `autoencoders.py`: `sinusoidal = ((depth - j) < sin_blocks)`
                    sinusoidal=((depth - j) < sin_blocks),
                )
            )

        return cls(
            device=device,
            running_std=running_std,
            in_linear_w=in_linear_w,
            in_linear_b=in_linear_b,
            new_tokens=new_tokens,
            blocks=blocks,
            mapping_w=map_w,
            mapping_b=map_b,
            stride=stride,
            patch_size=patch_size,
            audio_channels=channels,
            head_dim=head_dim,
            mask_noise=mask_noise,
            window_latents=(int(sw[0]), int(sw[1])),
            noise_regularize=noise_reg,
        )

    @torch.inference_mode()
    def decode_chunk(self, z_chunk: torch.Tensor, *, rng: torch.Generator | None = None) -> torch.Tensor:
        """Decode `z_chunk [B, 256, L]` in exact FP32 -> `audio [B, 2, L * 4096]`."""
        z = z_chunk.float() * self.running_std
        if self.noise_regularize:
            eps = (
                torch.randn(z.shape, generator=rng, dtype=torch.float32, device="cpu").to(z.device)
                if rng is not None
                else torch.randn_like(z)
            )
            z = z + eps * self.running_std * 1e-3

        bsz, _lat_dim, length = z.shape
        x = F.linear(z.transpose(1, 2), self.in_linear_w, self.in_linear_b)  # [B, L, D]
        dim = int(x.shape[-1])
        num_heads = dim // self.head_dim

        x_seg = x.reshape(bsz * length, 1, dim)
        nt = self.new_tokens.expand(bsz * length, self.stride, dim)
        if self.mask_noise > 0.0:
            nt_noise = (
                torch.randn(nt.shape, generator=rng, dtype=torch.float32, device="cpu").to(z.device)
                if rng is not None
                else torch.randn_like(nt)
            )
            nt = nt + nt_noise * self.mask_noise
        packed_len = self.sub_chunk_size * length
        x_packed = torch.cat((x_seg, nt), dim=1).reshape(bsz, packed_len, dim)

        for blk in self.blocks:
            u = dynamic_tanh(x_packed, blk.pre_alpha, blk.pre_gamma, blk.pre_beta)
            q, k, v, q_diff, k_diff = F.linear(u, blk.to_qkv_w).chunk(5, dim=-1)
            q = q.view(bsz, packed_len, num_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, packed_len, num_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, packed_len, num_heads, self.head_dim).transpose(1, 2)
            q_diff = q_diff.view(bsz, packed_len, num_heads, self.head_dim).transpose(1, 2)
            k_diff = k_diff.view(bsz, packed_len, num_heads, self.head_dim).transpose(1, 2)

            q = apply_partial_32_rope(dynamic_tanh(q, blk.q_alpha, blk.q_gamma, blk.q_beta), blk.inv_freq)
            q_diff = apply_partial_32_rope(dynamic_tanh(q_diff, blk.q_alpha, blk.q_gamma, blk.q_beta), blk.inv_freq)
            k = apply_partial_32_rope(dynamic_tanh(k, blk.k_alpha, blk.k_gamma, blk.k_beta), blk.inv_freq)
            k_diff = apply_partial_32_rope(dynamic_tanh(k_diff, blk.k_alpha, blk.k_gamma, blk.k_beta), blk.inv_freq)

            a_main = _band_sdpa_window(q, k, v, w_left=self.w_left, w_right=self.w_right)
            a_diff = _band_sdpa_window(q_diff, k_diff, v, w_left=self.w_left, w_right=self.w_right)
            a_out = (a_main - a_diff).transpose(1, 2).reshape(bsz, packed_len, dim)
            x_packed = x_packed + F.linear(a_out, blk.to_out_w)

            uf = dynamic_tanh(x_packed, blk.ff_alpha, blk.ff_gamma, blk.ff_beta)
            u_lin, u_gate = F.linear(uf, blk.ff0_w, blk.ff0_b).chunk(2, dim=-1)
            gate_act = torch.sin(3.14159265359 * u_gate) if blk.sinusoidal else F.silu(u_gate)
            x_packed = x_packed + F.linear(u_lin * gate_act, blk.ff2_w, blk.ff2_b)

        upsampled = x_packed.reshape(bsz * length, self.sub_chunk_size, dim)[:, -self.stride :, :]
        upsampled = upsampled.reshape(bsz, self.stride * length, dim).transpose(1, 2).contiguous()  # [B, D, 16L]
        patches = F.conv1d(upsampled, self.mapping_w, self.mapping_b)  # [B, 512, 16L]
        return (
            patches.reshape(bsz, self.audio_channels, self.patch_size, self.stride * length)
            .permute(0, 1, 3, 2)
            .reshape(bsz, self.audio_channels, self.downsample_ratio * length)
        )

    @torch.inference_mode()
    def decode(
        self,
        sampled_latents: torch.Tensor,
        *,
        chunk_size: int = 128,
        overlap: int = 32,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Chunked FP32 decode `[B, 256, T_lat] -> [B, 2, T_lat * 4096]` matching `AutoencoderPretransform`."""
        z = sampled_latents.float()
        bsz, _c, t_lat = z.shape
        ratio = self.downsample_ratio
        if t_lat < chunk_size:
            return self.decode_chunk(z, rng=rng)

        hop = chunk_size - overlap
        chunk_starts = list(range(0, t_lat - chunk_size + 1, hop))
        if chunk_starts[-1] != t_lat - chunk_size:
            chunk_starts.append(t_lat - chunk_size)

        chunk_samples = chunk_size * ratio
        half_overlap_samples = (overlap // 2) * ratio
        output = torch.empty((bsz, self.audio_channels, t_lat * ratio), dtype=torch.float32, device=z.device)

        num_chunks = len(chunk_starts)
        for idx, start in enumerate(chunk_starts):
            dec = self.decode_chunk(z[:, :, start : start + chunk_size], rng=rng)
            is_first = idx == 0
            is_last = idx == (num_chunks - 1)
            out_start = (t_lat * ratio - chunk_samples) if is_last else (start * ratio)
            left = 0 if is_first else half_overlap_samples
            right = chunk_samples if is_last else (chunk_samples - half_overlap_samples)
            output[:, :, out_start + left : out_start + right].copy_(dec[:, :, left:right])
        return output


__all__ = [
    "STABLE_AUDIO3_DOWNSAMPLE_RATIO",
    "STABLE_AUDIO3_SAMPLE_RATE",
    "StableAudio3PretransformDecoder",
    "apply_partial_32_rope",
    "dynamic_tanh",
]
