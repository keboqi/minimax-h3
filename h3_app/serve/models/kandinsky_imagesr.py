"""Unified `h3-serve` runner for Kandinsky ImageSR 2.0 (4B & Flash 2B DiT + FLUX.1 VAE).

Keeps the pure-PyTorch Kandinsky ImageSR 2.0 4B (full self-attention, tiled) or Flash 2B
(31×31 sliding neighborhood attention, full-frame) DiT (INT8 ConvRot, W4A8 ConvRot, or BF16)
and FLUX.1 AutoencoderKL resident in the shared `h3-serve` CUDA context with:
- `PinnedBulkLoader` DMA safetensors streaming
- `DiffusionCohortScheduler` adaptive micro-batching by `(padded_h, padded_w, sigma)`
- Parallel CPU image decoding & PNG encoding
- `<0.25s` pinned-RAM `/sleep` & `/wake_up` (preserving INT8/W4A8 weights and FP32 scales)
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import io
import json
import math
from pathlib import Path
import threading
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F

from h3_app.imaging.kandinsky_imagesr import (
    BAKED_TIMESTEPS,
    DEFAULT_PRECISION,
    compute_sigma,
    is_4b_variant,
    normalize_precision,
    variant_footprint_mib,
    variant_requires_comfy_kitchen,
)
from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.models._common import (
    offload_module_to_pinned_cpu as _offload_module_to_pinned_cpu,
    restore_module_to_device as _restore_module_to_device,
)
from h3_app.serve.sched.cohort import DiffusionCohortScheduler

DEFAULT_KANDINSKY_IMAGESR_MODEL_ID = "kandinskylab/Kandinsky-ImageSR-2.0-Flash"
DEFAULT_KANDINSKY_IMAGESR_4B_MODEL_ID = "kandinskylab/Kandinsky-ImageSR-2.0"
FLUX_SCALE_FACTOR = 0.3611
VAE_TILE_SIZE = 1024
VAE_TILE_OVERLAP = 128
IMAGE_TILE_SIZE_4B = 1024
IMAGE_TILE_OVERLAP_4B = 256


def _tile_starts(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, stride))
    last = length - tile
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def _feather_mask(
    h: int, w: int, *, fade_top: bool, fade_bottom: bool, fade_left: bool, fade_right: bool,
    overlap: int, device: torch.device,
) -> torch.Tensor:
    wy = torch.ones(h, device=device, dtype=torch.float32)
    wx = torch.ones(w, device=device, dtype=torch.float32)
    ov_y = min(overlap, h // 2)
    ov_x = min(overlap, w // 2)
    if ov_y > 0:
        ramp = torch.linspace(0.0, 1.0, ov_y + 2, device=device)[1:-1]
        if fade_top:
            wy[:ov_y] = ramp
        if fade_bottom:
            wy[-ov_y:] = ramp.flip(0)
    if ov_x > 0:
        ramp = torch.linspace(0.0, 1.0, ov_x + 2, device=device)[1:-1]
        if fade_left:
            wx[:ov_x] = ramp
        if fade_right:
            wx[-ov_x:] = ramp.flip(0)
    return (wy[:, None] * wx[None, :]).unsqueeze(0).unsqueeze(0)


def build_kandinsky_models():
    """Define pure-PyTorch FLUX.1 VAE and Kandinsky ImageSR 2.0 (Flash 2B & 4B) DiTs."""

    # --- FLUX.1 AutoencoderKL (exact ae.safetensors key layout) ---

    class _ResnetBlock(nn.Module):
        def __init__(self, in_channels: int, out_channels: int):
            super().__init__()
            self.in_channels = in_channels
            self.out_channels = out_channels
            self.norm1 = nn.GroupNorm(32, in_channels, eps=1e-6, affine=True)
            self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=1, padding=1)
            self.norm2 = nn.GroupNorm(32, out_channels, eps=1e-6, affine=True)
            self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1)
            self.nin_shortcut = (
                nn.Conv2d(in_channels, out_channels, 1, stride=1, padding=0)
                if in_channels != out_channels
                else None
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.conv1(F.silu(self.norm1(x)))
            h = self.conv2(F.silu(self.norm2(h)))
            if self.nin_shortcut is not None:
                x = self.nin_shortcut(x)
            return x + h

    class _AttnBlock(nn.Module):
        def __init__(self, in_channels: int):
            super().__init__()
            self.norm = nn.GroupNorm(32, in_channels, eps=1e-6, affine=True)
            self.q = nn.Conv2d(in_channels, in_channels, 1)
            self.k = nn.Conv2d(in_channels, in_channels, 1)
            self.v = nn.Conv2d(in_channels, in_channels, 1)
            self.proj_out = nn.Conv2d(in_channels, in_channels, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.norm(x)
            b, c, hh, ww = h.shape
            q = self.q(h).reshape(b, 1, c, hh * ww).transpose(2, 3)
            k = self.k(h).reshape(b, 1, c, hh * ww).transpose(2, 3)
            v = self.v(h).reshape(b, 1, c, hh * ww).transpose(2, 3)
            out = F.scaled_dot_product_attention(q, k, v)
            out = out.transpose(2, 3).reshape(b, c, hh, ww)
            return x + self.proj_out(out)

    class _Downsample(nn.Module):
        def __init__(self, in_channels: int):
            super().__init__()
            self.conv = nn.Conv2d(in_channels, in_channels, 3, stride=2, padding=0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(F.pad(x, (0, 1, 0, 1), mode="constant", value=0))

    class _Upsample(nn.Module):
        def __init__(self, in_channels: int):
            super().__init__()
            self.conv = nn.Conv2d(in_channels, in_channels, 3, stride=1, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))

    class _Encoder(nn.Module):
        def __init__(self, ch: int = 128, ch_mult: tuple[int, ...] = (1, 2, 4, 4), num_res_blocks: int = 2, z_channels: int = 16):
            super().__init__()
            self.conv_in = nn.Conv2d(3, ch, 3, stride=1, padding=1)
            in_ch_mult = (1,) + ch_mult
            self.down = nn.ModuleList()
            block_in = ch
            for i_level in range(len(ch_mult)):
                block = nn.ModuleList()
                block_in = ch * in_ch_mult[i_level]
                block_out = ch * ch_mult[i_level]
                for _ in range(num_res_blocks):
                    block.append(_ResnetBlock(block_in, block_out))
                    block_in = block_out
                down = nn.Module()
                down.block = block
                if i_level != len(ch_mult) - 1:
                    down.downsample = _Downsample(block_in)
                self.down.append(down)
            self.mid = nn.Module()
            self.mid.block_1 = _ResnetBlock(block_in, block_in)
            self.mid.attn_1 = _AttnBlock(block_in)
            self.mid.block_2 = _ResnetBlock(block_in, block_in)
            self.norm_out = nn.GroupNorm(32, block_in, eps=1e-6, affine=True)
            self.conv_out = nn.Conv2d(block_in, 2 * z_channels, 3, stride=1, padding=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.conv_in(x)
            for down in self.down:
                for block in down.block:
                    h = block(h)
                if hasattr(down, "downsample"):
                    h = down.downsample(h)
            h = self.mid.block_1(h)
            h = self.mid.attn_1(h)
            h = self.mid.block_2(h)
            return self.conv_out(F.silu(self.norm_out(h)))

    class _Decoder(nn.Module):
        def __init__(self, ch: int = 128, ch_mult: tuple[int, ...] = (1, 2, 4, 4), num_res_blocks: int = 2, z_channels: int = 16):
            super().__init__()
            block_in = ch * ch_mult[-1]
            self.conv_in = nn.Conv2d(z_channels, block_in, 3, stride=1, padding=1)
            self.mid = nn.Module()
            self.mid.block_1 = _ResnetBlock(block_in, block_in)
            self.mid.attn_1 = _AttnBlock(block_in)
            self.mid.block_2 = _ResnetBlock(block_in, block_in)
            self.up = nn.ModuleList()
            for i_level in reversed(range(len(ch_mult))):
                block = nn.ModuleList()
                block_out = ch * ch_mult[i_level]
                for _ in range(num_res_blocks + 1):
                    block.append(_ResnetBlock(block_in, block_out))
                    block_in = block_out
                up = nn.Module()
                up.block = block
                if i_level != 0:
                    up.upsample = _Upsample(block_in)
                self.up.insert(0, up)
            self.norm_out = nn.GroupNorm(32, block_in, eps=1e-6, affine=True)
            self.conv_out = nn.Conv2d(block_in, 3, 3, stride=1, padding=1)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            h = self.conv_in(z)
            h = self.mid.block_1(h)
            h = self.mid.attn_1(h)
            h = self.mid.block_2(h)
            for i_level in reversed(range(len(self.up))):
                up = self.up[i_level]
                for block in up.block:
                    h = block(h)
                if hasattr(up, "upsample"):
                    h = up.upsample(h)
            return self.conv_out(F.silu(self.norm_out(h)))

    class FluxAutoencoderKL(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = _Encoder()
            self.decoder = _Decoder()

        def encode_tile(self, x: torch.Tensor) -> torch.Tensor:
            moments = self.encoder(x)
            mean, _logvar = torch.chunk(moments, 2, dim=1)
            return mean

        def decode_tile(self, z: torch.Tensor) -> torch.Tensor:
            return self.decoder(z)

        def encode_tiled(self, x: torch.Tensor, tile_size: int = VAE_TILE_SIZE, overlap: int = VAE_TILE_OVERLAP) -> torch.Tensor:
            _, _, h, w = x.shape
            if h <= tile_size and w <= tile_size:
                return self.encode_tile(x)
            lh, lw = h // 8, w // 8
            out = torch.zeros((x.shape[0], 16, lh, lw), device=x.device, dtype=torch.float32)
            weights = torch.zeros((1, 1, lh, lw), device=x.device, dtype=torch.float32)
            stride = max(64, tile_size - overlap)
            ys = _tile_starts(h, tile_size, stride)
            xs = _tile_starts(w, tile_size, stride)
            for y0 in ys:
                y1 = min(h, y0 + tile_size)
                for x0 in xs:
                    x1 = min(w, x0 + tile_size)
                    lat = self.encode_tile(x[:, :, y0:y1, x0:x1]).float()
                    ly0, ly1, lx0, lx1 = y0 // 8, y1 // 8, x0 // 8, x1 // 8
                    blend = _feather_mask(
                        ly1 - ly0, lx1 - lx0,
                        fade_top=y0 > 0, fade_bottom=y1 < h,
                        fade_left=x0 > 0, fade_right=x1 < w,
                        overlap=max(4, overlap // 8), device=x.device,
                    )
                    out[:, :, ly0:ly1, lx0:lx1] += lat * blend
                    weights[:, :, ly0:ly1, lx0:lx1] += blend
            return (out / weights.clamp_min(1e-6)).to(x.dtype)

        def decode_tiled(self, z: torch.Tensor, tile_size: int = VAE_TILE_SIZE, overlap: int = VAE_TILE_OVERLAP) -> torch.Tensor:
            _, _, lh, lw = z.shape
            h, w = lh * 8, lw * 8
            ltile = max(16, tile_size // 8)
            lover = max(4, overlap // 8)
            if lh <= ltile and lw <= ltile:
                return self.decode_tile(z)
            out = torch.zeros((z.shape[0], 3, h, w), device=z.device, dtype=torch.float32)
            weights = torch.zeros((1, 1, h, w), device=z.device, dtype=torch.float32)
            lstride = max(8, ltile - lover)
            lys = _tile_starts(lh, ltile, lstride)
            lxs = _tile_starts(lw, ltile, lstride)
            for ly0 in lys:
                ly1 = min(lh, ly0 + ltile)
                for lx0 in lxs:
                    lx1 = min(lw, lx0 + ltile)
                    img = self.decode_tile(z[:, :, ly0:ly1, lx0:lx1]).float()
                    y0, y1, x0, x1 = ly0 * 8, ly1 * 8, lx0 * 8, lx1 * 8
                    blend = _feather_mask(
                        y1 - y0, x1 - x0,
                        fade_top=ly0 > 0, fade_bottom=ly1 < lh,
                        fade_left=lx0 > 0, fade_right=lx1 < lw,
                        overlap=overlap, device=z.device,
                    )
                    out[:, :, y0:y1, x0:x1] += img * blend
                    weights[:, :, y0:y1, x0:x1] += blend
            return (out / weights.clamp_min(1e-6)).to(z.dtype)

    # --- Kandinsky ImageSR 2.0 DiT (Flash 2B & Full 4B) ---

    def _rope(pos: torch.Tensor, dim: int, theta: float) -> torch.Tensor:
        scale = torch.linspace(0, (dim - 2) / dim, steps=dim // 2, dtype=torch.float64, device=pos.device)
        omega = 1.0 / (theta ** scale)
        out = torch.einsum("...n,d->...nd", pos.to(dtype=torch.float64), omega)
        out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
        out = out.reshape(*out.shape[:-1], 2, 2)
        return out.to(dtype=torch.float32)

    def _embed_nd(ids: torch.Tensor, axes_dims: tuple[int, int, int], theta: float = 10000.0) -> torch.Tensor:
        emb = torch.cat([_rope(ids[..., i], axes_dims[i], theta) for i in range(len(axes_dims))], dim=-3)
        return emb.unsqueeze(1)

    def _apply_rope1(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        x_ = x.to(dtype=freqs_cis.dtype).reshape(*x.shape[:-1], -1, 1, 2)
        x_out = freqs_cis[..., 0] * x_[..., 0] + freqs_cis[..., 1] * x_[..., 1]
        return x_out.reshape(*x.shape).type_as(x)

    def _flash_neighborhood_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int) -> torch.Tensor:
        bs, h, w, heads, d = q.shape
        out = torch.empty_like(q)

        def _span(i: int, n: int):
            end = min(i + 16, n)
            a = (torch.arange(i, end, device=q.device) - window // 2).clamp(0, n - window)
            left = max(0, min(i - window // 2, n - window))
            right = max(window, min(end + window // 2, n))
            delta = torch.arange(left, right, device=q.device)[None, :] - a[:, None]
            return slice(i, end), slice(left, right), (delta >= 0) & (delta < window)

        def _flat(t: torch.Tensor) -> torch.Tensor:
            return t.flatten(1, 2).transpose(1, 2)

        for i in range(0, h, 16):
            rows, kr, mr = _span(i, h)
            for j in range(0, w, 16):
                cols, kc, mc = _span(j, w)
                mask = (mr[:, None, :, None] & mc[None, :, None, :]).reshape(mr.size(0) * mc.size(0), -1)
                y = F.scaled_dot_product_attention(
                    _flat(q[:, rows, cols]), _flat(k[:, kr, kc]), _flat(v[:, kr, kc]), attn_mask=mask,
                )
                out[:, rows, cols] = y.transpose(1, 2).reshape(bs, mr.size(0), mc.size(0), heads, d)
        return out

    def _flash_neighborhood_attention(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, spatial_hw: tuple[int, int]
    ) -> torch.Tensor:
        h, w = spatial_hw
        q2, k2, v2 = (t.unflatten(1, (h, w)) for t in (q, k, v))
        window = min(31, h, w)
        window -= 1 - (window % 2)
        if q2.is_cuda and window == 31:
            try:
                from natten.functional import na2d
                return na2d(q2, k2, v2.contiguous(), kernel_size=(window, window), dilation=1).flatten(1, 2)
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception:
                pass
        return _flash_neighborhood_sdpa(q2, k2, v2, window).flatten(1, 2)

    class _VisualEmbeddings(nn.Module):
        def __init__(self, visual_dim: int, model_dim: int, patch_size: tuple[int, int, int]):
            super().__init__()
            self.patch_size = patch_size
            self.in_layer = nn.Linear(visual_dim, model_dim, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x.movedim(1, -1)
            b, t, h, w, c = x.shape
            pt, ph, pw = self.patch_size
            x = x.view(b, t // pt, pt, h // ph, ph, w // pw, pw, c).permute(0, 1, 3, 5, 2, 4, 6, 7).flatten(4, 7)
            return self.in_layer(x)

    class _Modulation(nn.Module):
        def __init__(self, time_dim: int, model_dim: int, num_params: int):
            super().__init__()
            self.activation = nn.SiLU()
            self.out_layer = nn.Linear(time_dim, num_params * model_dim, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.out_layer(self.activation(x))

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.rms_norm(x, (x.shape[-1],), self.weight, eps=torch.finfo(torch.float32).eps)

    class _FlashSelfAttention(nn.Module):
        def __init__(self, model_dim: int, head_dim: int, num_heads: int):
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = head_dim
            inner_dim = num_heads * head_dim
            self.qkv = nn.Linear(model_dim, 3 * inner_dim, bias=True)
            self.query_norm = _RMSNorm(head_dim)
            self.key_norm = _RMSNorm(head_dim)
            self.out_layer = nn.Linear(inner_dim, model_dim, bias=True)

        def forward(self, x: torch.Tensor, freqs: torch.Tensor, spatial_hw: tuple[int, int]) -> torch.Tensor:
            q_raw, k_raw, v_raw = self.qkv(x).chunk(3, dim=-1)
            q = _apply_rope1(self.query_norm(q_raw.view(*x.shape[:-1], self.num_heads, self.head_dim)), freqs)
            k = _apply_rope1(self.key_norm(k_raw.view(*x.shape[:-1], self.num_heads, self.head_dim)), freqs)
            v = v_raw.view(*x.shape[:-1], self.num_heads, self.head_dim)
            out = _flash_neighborhood_attention(q, k, v, spatial_hw).flatten(2)
            return self.out_layer(out)

    class _FeedForward(nn.Module):
        def __init__(self, dim: int, ff_dim: int):
            super().__init__()
            self.in_layer = nn.Linear(dim, ff_dim, bias=False)
            self.activation = nn.GELU()
            self.out_layer = nn.Linear(ff_dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.out_layer(self.activation(self.in_layer(x)))

    class _FlashDecoderBlock(nn.Module):
        def __init__(self, model_dim: int, ff_dim: int, head_dim: int, num_heads: int, num_baked: int):
            super().__init__()
            self.visual_modulation_table = nn.Parameter(torch.empty(num_baked, 6 * model_dim))
            self.xattn_bias_table = nn.Parameter(torch.empty(num_baked, model_dim))
            self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
            self.self_attention = _FlashSelfAttention(model_dim, head_dim, num_heads)
            self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
            self.feed_forward = _FeedForward(model_dim, ff_dim)

        def forward(
            self,
            visual_embed: torch.Tensor,
            block_time: torch.Tensor,
            freqs: torch.Tensor,
            spatial_hw: tuple[int, int],
        ) -> torch.Tensor:
            params = (block_time @ self.visual_modulation_table.to(block_time.dtype)).to(visual_embed.dtype).chunk(2, dim=-1)
            shift, scale, gate = (t.unsqueeze(1) for t in torch.chunk(params[0], 3, dim=-1))
            visual_out = torch.addcmul(shift, self.self_attention_norm(visual_embed), scale + 1.0)
            visual_out = self.self_attention(visual_out, freqs, spatial_hw)
            visual_embed = torch.addcmul(visual_embed, gate, visual_out)

            visual_embed = visual_embed + (
                block_time @ self.xattn_bias_table.to(block_time.dtype)
            ).to(visual_embed.dtype).unsqueeze(1)

            shift, scale, gate = (t.unsqueeze(1) for t in torch.chunk(params[1], 3, dim=-1))
            visual_out = torch.addcmul(shift, self.feed_forward_norm(visual_embed), scale + 1.0)
            visual_out = self.feed_forward(visual_out)
            return torch.addcmul(visual_embed, gate, visual_out)

    class _OutLayer(nn.Module):
        def __init__(self, model_dim: int, time_dim: int, visual_dim: int, patch_size: tuple[int, int, int]):
            super().__init__()
            self.patch_size = patch_size
            self.modulation = _Modulation(time_dim, model_dim, 2)
            self.norm = nn.LayerNorm(model_dim, elementwise_affine=False)
            self.out_layer = nn.Linear(model_dim, math.prod(patch_size) * visual_dim, bias=True)

        def forward(self, visual_embed: torch.Tensor, time_embed: torch.Tensor) -> torch.Tensor:
            b, t, h, w, _ = visual_embed.shape
            shift, scale = torch.chunk(self.modulation(time_embed), 2, dim=-1)
            scale = scale[:, None, None, None, :]
            shift = shift[:, None, None, None, :]
            visual_embed = torch.addcmul(shift, self.norm(visual_embed), scale + 1.0)
            x = self.out_layer(visual_embed)
            pt, ph, pw = self.patch_size
            out_dim = x.shape[-1] // (pt * ph * pw)
            x = x.view(b, t, h, w, out_dim, pt, ph, pw)
            return x.permute(0, 4, 1, 5, 2, 6, 3, 7).flatten(2, 3).flatten(3, 4).flatten(4, 5)

    class KandinskyImageSRFlashModel(nn.Module):
        def __init__(self, flash_layout: tuple[tuple[int, int], ...], model_dim: int = 2560, time_dim: int = 512):
            super().__init__()
            self.patch_size = (1, 2, 2)
            self.axes_dims = (32, 48, 48)
            self.head_dim = 128
            self.baked_timesteps = BAKED_TIMESTEPS
            num_baked = len(BAKED_TIMESTEPS)
            self.time_embed_table = nn.Parameter(torch.empty(num_baked, time_dim))
            self.visual_embeddings = _VisualEmbeddings(16 * 4, model_dim, self.patch_size)
            self.visual_transformer_blocks = nn.ModuleList([
                _FlashDecoderBlock(model_dim, blk_ff, self.head_dim, blk_heads, num_baked)
                for blk_heads, blk_ff in flash_layout
            ])
            self.bridge = nn.Linear(model_dim, model_dim, bias=False)
            self.bridge_bias = nn.Parameter(torch.empty(model_dim))
            self.out_layer = _OutLayer(model_dim, time_dim, 16, self.patch_size)

        def _rope_encode_3d(self, t: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
            pt, ph, pw = self.patch_size
            t_len = (t + pt // 2) // pt
            h_len = (h + ph // 2) // ph
            w_len = (w + pw // 2) // pw
            img_ids = torch.zeros((t_len, h_len, w_len, 3), device=device, dtype=dtype)
            img_ids[:, :, :, 0] += torch.linspace(0, t_len - 1, steps=t_len, device=device, dtype=dtype).reshape(-1, 1, 1)
            img_ids[:, :, :, 1] += torch.linspace(0, h_len - 1, steps=h_len, device=device, dtype=dtype).reshape(1, -1, 1)
            img_ids[:, :, :, 2] += torch.linspace(0, w_len - 1, steps=w_len, device=device, dtype=dtype).reshape(1, 1, -1)
            return _embed_nd(img_ids.reshape(1, -1, 3), self.axes_dims, theta=10000.0).movedim(1, 2)

        def _baked_timestep_weights(self, timestep: torch.Tensor) -> torch.Tensor:
            grid = torch.tensor(self.baked_timesteps, device=timestep.device, dtype=torch.float32)
            t = (timestep.float() / 1000.0).clamp(self.baked_timesteps[0], self.baked_timesteps[-1])
            hi = torch.searchsorted(grid, t).clamp(1, grid.shape[0] - 1)
            lo = hi - 1
            w = ((t - grid[lo]) / (grid[hi] - grid[lo])).unsqueeze(1)
            weights = torch.zeros(t.shape[0], grid.shape[0], device=t.device, dtype=torch.float32)
            return weights.scatter_(1, lo.unsqueeze(1), 1.0 - w).scatter_(1, hi.unsqueeze(1), w)

        def forward(self, x: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
            if x.ndim == 4:
                x = x.unsqueeze(2)
            _b, _c, t_orig, h_orig, w_orig = x.shape
            pad_h = (2 - (h_orig % 2)) % 2
            pad_w = (2 - (w_orig % 2)) % 2
            if pad_h or pad_w:
                x = F.pad(x.squeeze(2), (0, pad_w, 0, pad_h), mode="replicate").unsqueeze(2)
            if x.shape[3] < 62 or x.shape[4] < 62:
                extra_h = max(0, 62 - x.shape[3])
                extra_w = max(0, 62 - x.shape[4])
                x = F.pad(x.squeeze(2), (0, extra_w, 0, extra_h), mode="replicate").unsqueeze(2)

            freqs = self._rope_encode_3d(x.shape[2], x.shape[3], x.shape[4], device=x.device, dtype=x.dtype)
            block_time = self._baked_timestep_weights(timestep)
            time_embed = (block_time @ self.time_embed_table.to(block_time.dtype)).to(x.dtype)

            visual_embed = self.visual_embeddings(x)
            visual_shape = visual_embed.shape[:-1]
            spatial_hw = (visual_shape[2], visual_shape[3])
            visual_embed = visual_embed.flatten(1, -2)

            for idx, block in enumerate(self.visual_transformer_blocks):
                if idx == 35:
                    visual_embed = visual_embed + self.bridge(visual_embed) + self.bridge_bias.to(visual_embed.dtype)
                visual_embed = block(visual_embed, block_time, freqs, spatial_hw)

            visual_embed = visual_embed.reshape(*visual_shape, -1)
            out = self.out_layer(visual_embed, time_embed)
            return out[:, :, :t_orig, :h_orig, :w_orig].squeeze(2)

    class _FullSelfAttention(nn.Module):
        def __init__(self, model_dim: int, head_dim: int):
            super().__init__()
            assert model_dim % head_dim == 0
            self.num_heads = model_dim // head_dim
            self.head_dim = head_dim
            self.to_query = nn.Linear(model_dim, model_dim, bias=True)
            self.to_key = nn.Linear(model_dim, model_dim, bias=True)
            self.to_value = nn.Linear(model_dim, model_dim, bias=True)
            self.query_norm = _RMSNorm(head_dim)
            self.key_norm = _RMSNorm(head_dim)
            self.out_layer = nn.Linear(model_dim, model_dim, bias=True)

        def forward(self, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
            q = _apply_rope1(
                self.query_norm(self.to_query(x).view(*x.shape[:-1], self.num_heads, self.head_dim)),
                freqs,
            )
            k = _apply_rope1(
                self.key_norm(self.to_key(x).view(*x.shape[:-1], self.num_heads, self.head_dim)),
                freqs,
            )
            v = self.to_value(x).view(*x.shape[:-1], self.num_heads, self.head_dim)
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            ).transpose(1, 2).flatten(2)
            return self.out_layer(out)

    class _FullDecoderBlock(nn.Module):
        def __init__(self, model_dim: int, ff_dim: int, head_dim: int, num_baked: int):
            super().__init__()
            self.visual_modulation_table = nn.Parameter(torch.empty(num_baked, 6 * model_dim))
            self.xattn_bias_table = nn.Parameter(torch.empty(num_baked, model_dim))
            self.self_attention_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
            self.self_attention = _FullSelfAttention(model_dim, head_dim)
            self.feed_forward_norm = nn.LayerNorm(model_dim, elementwise_affine=False)
            self.feed_forward = _FeedForward(model_dim, ff_dim)

        def forward(
            self,
            visual_embed: torch.Tensor,
            block_time: torch.Tensor,
            freqs: torch.Tensor,
        ) -> torch.Tensor:
            params = (block_time @ self.visual_modulation_table.to(block_time.dtype)).to(visual_embed.dtype).chunk(2, dim=-1)
            shift, scale, gate = (t.unsqueeze(1) for t in torch.chunk(params[0], 3, dim=-1))
            visual_out = torch.addcmul(shift, self.self_attention_norm(visual_embed), scale + 1.0)
            visual_out = self.self_attention(visual_out, freqs)
            visual_embed = torch.addcmul(visual_embed, gate, visual_out)

            visual_embed = visual_embed + (
                block_time @ self.xattn_bias_table.to(block_time.dtype)
            ).to(visual_embed.dtype).unsqueeze(1)

            shift, scale, gate = (t.unsqueeze(1) for t in torch.chunk(params[1], 3, dim=-1))
            visual_out = torch.addcmul(shift, self.feed_forward_norm(visual_embed), scale + 1.0)
            visual_out = self.feed_forward(visual_out)
            return torch.addcmul(visual_embed, gate, visual_out)

    class KandinskyImageSR4BModel(nn.Module):
        """Pure-PyTorch Kandinsky ImageSR 2.0 (4B) DiT with full self-attention and baked timesteps."""

        def __init__(
            self,
            num_visual_blocks: int,
            *,
            model_dim: int = 2560,
            ff_dim: int = 10240,
            time_dim: int = 512,
        ):
            super().__init__()
            self.patch_size = (1, 2, 2)
            self.axes_dims = (32, 48, 48)
            self.head_dim = 128
            self.baked_timesteps = BAKED_TIMESTEPS
            num_baked = len(BAKED_TIMESTEPS)
            self.time_embed_table = nn.Parameter(torch.empty(num_baked, time_dim))
            self.visual_embeddings = _VisualEmbeddings(16 * 4, model_dim, self.patch_size)
            self.visual_transformer_blocks = nn.ModuleList([
                _FullDecoderBlock(model_dim, ff_dim, self.head_dim, num_baked)
                for _ in range(num_visual_blocks)
            ])
            self.out_layer = _OutLayer(model_dim, time_dim, 16, self.patch_size)

        def _rope_encode_3d(self, t: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
            pt, ph, pw = self.patch_size
            t_len = (t + pt // 2) // pt
            h_len = (h + ph // 2) // ph
            w_len = (w + pw // 2) // pw
            img_ids = torch.zeros((t_len, h_len, w_len, 3), device=device, dtype=dtype)
            img_ids[:, :, :, 0] += torch.linspace(0, t_len - 1, steps=t_len, device=device, dtype=dtype).reshape(-1, 1, 1)
            img_ids[:, :, :, 1] += torch.linspace(0, h_len - 1, steps=h_len, device=device, dtype=dtype).reshape(1, -1, 1)
            img_ids[:, :, :, 2] += torch.linspace(0, w_len - 1, steps=w_len, device=device, dtype=dtype).reshape(1, 1, -1)
            return _embed_nd(img_ids.reshape(1, -1, 3), self.axes_dims, theta=10000.0).movedim(1, 2)

        def _baked_timestep_weights(self, timestep: torch.Tensor) -> torch.Tensor:
            grid = torch.tensor(self.baked_timesteps, device=timestep.device, dtype=torch.float32)
            t = (timestep.float() / 1000.0).clamp(self.baked_timesteps[0], self.baked_timesteps[-1])
            hi = torch.searchsorted(grid, t).clamp(1, grid.shape[0] - 1)
            lo = hi - 1
            w = ((t - grid[lo]) / (grid[hi] - grid[lo])).unsqueeze(1)
            weights = torch.zeros(t.shape[0], grid.shape[0], device=t.device, dtype=torch.float32)
            return weights.scatter_(1, lo.unsqueeze(1), 1.0 - w).scatter_(1, hi.unsqueeze(1), w)

        def forward(self, x: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
            if x.ndim == 4:
                x = x.unsqueeze(2)
            _b, _c, t_orig, h_orig, w_orig = x.shape
            pad_h = (2 - (h_orig % 2)) % 2
            pad_w = (2 - (w_orig % 2)) % 2
            if pad_h or pad_w:
                x = F.pad(x.squeeze(2), (0, pad_w, 0, pad_h), mode="replicate").unsqueeze(2)

            freqs = self._rope_encode_3d(t_orig, h_orig, w_orig, device=x.device, dtype=x.dtype)
            block_time = self._baked_timestep_weights(timestep)
            time_embed = (block_time @ self.time_embed_table.to(block_time.dtype)).to(x.dtype)

            visual_embed = self.visual_embeddings(x)
            visual_shape = visual_embed.shape[:-1]
            visual_embed = visual_embed.flatten(1, -2)

            for block in self.visual_transformer_blocks:
                visual_embed = block(visual_embed, block_time, freqs)

            visual_embed = visual_embed.reshape(*visual_shape, -1)
            out = self.out_layer(visual_embed, time_embed)
            return out[:, :, :t_orig, :h_orig, :w_orig].squeeze(2)

    class _ConvRotInt8Linear(nn.Module):
        def __init__(
            self,
            out_features: int,
            in_features: int,
            *,
            has_bias: bool = False,
            convrot: bool = True,
            convrot_groupsize: int = 256,
        ):
            super().__init__()
            self.convrot = bool(convrot)
            self.convrot_groupsize = int(convrot_groupsize)
            self.register_buffer("weight", torch.empty((out_features, in_features), dtype=torch.int8))
            self.register_buffer("weight_scale", torch.empty((out_features, 1), dtype=torch.float32))
            if has_bias:
                self.bias = nn.Parameter(torch.empty((out_features,), dtype=torch.bfloat16))
            else:
                self.register_parameter("bias", None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            import comfy_kitchen as ck

            bias = self.bias.to(x.dtype) if self.bias is not None else None
            return ck.int8_linear(
                x,
                self.weight,
                self.weight_scale,
                bias=bias,
                out_dtype=x.dtype,
                convrot=self.convrot,
                convrot_groupsize=self.convrot_groupsize,
            )

    class _AsymW4A8Linear(nn.Module):
        """Comfy-kitchen W4A8 ConvRot linear wrapper (`ck.w4a8_int8_linear`) with pinned-RAM sleep/wake."""

        def __init__(
            self,
            out_features: int,
            packed_shape: tuple[int, ...],
            s_rel_shape: tuple[int, ...],
            s_rel_dtype: torch.dtype,
            s_channel_shape: tuple[int, ...],
            *,
            codebook_shape: tuple[int, ...] | None = None,
            has_bias: bool = False,
            group_size: int = 16,
            convrot_groupsize: int = 256,
        ):
            super().__init__()
            self.group_size = int(group_size)
            self.convrot_groupsize = int(convrot_groupsize)
            self.register_buffer("weight", torch.empty(packed_shape, dtype=torch.int8))
            self.register_buffer("weight_s_rel", torch.empty(s_rel_shape, dtype=s_rel_dtype))
            self.register_buffer("weight_s_channel", torch.empty(s_channel_shape, dtype=torch.float32))
            if codebook_shape is not None:
                self.register_buffer("weight_codebook", torch.empty(codebook_shape, dtype=torch.float32))
            else:
                self.register_buffer("weight_codebook", None)
            if has_bias:
                self.bias = nn.Parameter(torch.empty((out_features,), dtype=torch.bfloat16))
            else:
                self.register_parameter("bias", None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            import comfy_kitchen as ck

            bias = self.bias.to(x.dtype) if self.bias is not None else None
            return ck.w4a8_int8_linear(
                x,
                self.weight,
                self.weight_s_rel,
                self.weight_s_channel,
                codebook=self.weight_codebook,
                bias=bias,
                group_size=self.group_size,
                convrot_groupsize=self.convrot_groupsize,
                out_dtype=x.dtype,
            )

    def _prepare_quantized_state_dict(model: nn.Module, state_dict: dict) -> dict:
        """Replace quantized nn.Linear modules with ConvRot INT8 or W4A8 wrappers and strip comfy_quant tags."""
        quant_prefixes: dict[str, dict] = {}
        cleaned: dict = {}
        for key, value in state_dict.items():
            if key.endswith(".comfy_quant"):
                prefix = key[: -len(".comfy_quant")]
                try:
                    meta = json.loads(bytes(value.cpu().tolist()).decode("utf-8"))
                except Exception:
                    meta = {"convrot": True, "convrot_groupsize": 256}
                quant_prefixes[prefix] = meta
            else:
                cleaned[key] = value
        for prefix, meta in quant_prefixes.items():
            weight = cleaned.get(f"{prefix}.weight")
            if weight is None or weight.dtype != torch.int8:
                continue
            parts = prefix.split(".")
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            orig_mod = getattr(parent, parts[-1], None)
            fmt = str(meta.get("format") or "").lower()
            has_bias = f"{prefix}.bias" in cleaned
            s_rel = cleaned.get(f"{prefix}.weight_s_rel")
            s_channel = cleaned.get(f"{prefix}.weight_s_channel")
            if fmt in ("asym_w4a8_int8", "w6a8_int8", "w5a8_int8", "w3a8_int8") or (
                s_rel is not None and s_channel is not None
            ):
                out_features = int(orig_mod.out_features) if isinstance(orig_mod, nn.Linear) else int(weight.shape[0])
                codebook = cleaned.get(f"{prefix}.weight_codebook")
                setattr(
                    parent,
                    parts[-1],
                    _AsymW4A8Linear(
                        out_features,
                        tuple(weight.shape),
                        tuple(s_rel.shape) if s_rel is not None else (out_features, 1),
                        s_rel.dtype if s_rel is not None else torch.float8_e4m3fn,
                        tuple(s_channel.shape) if s_channel is not None else (out_features,),
                        codebook_shape=tuple(codebook.shape) if codebook is not None else None,
                        has_bias=has_bias,
                        group_size=int(meta.get("group_size", 16)),
                        convrot_groupsize=int(meta.get("convrot_groupsize", 256)),
                    ),
                )
            else:
                out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
                setattr(
                    parent,
                    parts[-1],
                    _ConvRotInt8Linear(
                        out_features,
                        in_features,
                        has_bias=has_bias,
                        convrot=bool(meta.get("convrot", True)),
                        convrot_groupsize=int(meta.get("convrot_groupsize", 256)),
                    ),
                )
        return cleaned

    return FluxAutoencoderKL, KandinskyImageSRFlashModel, KandinskyImageSR4BModel, _prepare_quantized_state_dict


def build_models():
    """Backwards-compatible 3-tuple accessor (FluxAutoencoderKL, KandinskyImageSRFlashModel, prepare_quant)."""
    vae_cls, flash_cls, _full_cls, prepare_quant = build_kandinsky_models()
    return vae_cls, flash_cls, prepare_quant


def wavelet_color_transfer(target: torch.Tensor, reference: torch.Tensor, levels: int = 5) -> torch.Tensor:
    """Wavelet low-frequency color transfer matching ComfyUI's ColorTransfer(method='wavelet')."""
    if reference.shape[-2:] != target.shape[-2:]:
        reference = F.interpolate(reference, size=target.shape[-2:], mode="bicubic", align_corners=False).clamp(0.0, 1.0)

    k1d = torch.tensor([1.0, 2.0, 1.0], device=target.device, dtype=torch.float32) / 4.0
    k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 3, 3).repeat(3, 1, 1, 1)

    def _decompose(img: torch.Tensor):
        high = torch.zeros_like(img)
        cur = img
        for level in range(levels):
            dilation = 2 ** level
            if dilation >= min(img.shape[-2], img.shape[-1]):
                break
            padded = F.pad(cur, (dilation, dilation, dilation, dilation), mode="reflect")
            low = F.conv2d(padded, k2d, dilation=dilation, groups=3)
            high = high + (cur - low)
            cur = low
        return high, cur

    high_t, _low_t = _decompose(target)
    _high_r, low_r = _decompose(reference)
    return (high_t + low_r).clamp(0.0, 1.0)


def infer_flash_layout(state_dict: dict) -> tuple[tuple[int, int], ...]:
    count = 0
    while f"visual_transformer_blocks.{count}.self_attention.qkv.bias" in state_dict:
        count += 1
    if count == 0:
        raise RuntimeError("Checkpoint is missing Kandinsky ImageSR Flash fused qkv weights.")
    return tuple(
        (
            int(state_dict[f"visual_transformer_blocks.{i}.self_attention.qkv.bias"].shape[0]) // (3 * 128),
            int(state_dict[f"visual_transformer_blocks.{i}.feed_forward.in_layer.weight"].shape[0]),
        )
        for i in range(count)
    )


def infer_4b_layout(state_dict: dict) -> tuple[int, int, int]:
    """Return `(num_blocks, model_dim, ff_dim)` for a Kandinsky ImageSR 2.0 (4B) checkpoint."""
    count = 0
    while f"visual_transformer_blocks.{count}.self_attention.to_query.bias" in state_dict:
        count += 1
    if count == 0:
        raise RuntimeError("Checkpoint is missing Kandinsky ImageSR 4B self_attention.to_query weights.")
    model_dim = int(state_dict["visual_embeddings.in_layer.bias"].shape[0])
    ff_dim = int(state_dict["visual_transformer_blocks.0.feed_forward.in_layer.weight"].shape[0])
    return count, model_dim, ff_dim


def _load_pil_rgb(source: Path | bytes) -> Image.Image:
    if isinstance(source, Path):
        with Image.open(source) as raw:
            return ImageOps.exif_transpose(raw).convert("RGB")
    with Image.open(io.BytesIO(source)) as raw:
        return ImageOps.exif_transpose(raw).convert("RGB")


def _encode_png_b64(rgb_u8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb_u8, mode="RGB").save(buf, format="PNG", compress_level=4)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _map_parallel(items: list[Any], fn: Callable[[Any], Any], *, min_parallel: int = 2) -> list[Any]:
    if len(items) < min_parallel:
        return [fn(x) for x in items]
    workers = min(8, len(items))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


@dataclass(eq=False)
class _UpscaleTask:
    ref_np: np.ndarray  # [H, W, 3] float32 in [0, 1]
    target_w: int
    target_h: int
    pad_w: int
    pad_h: int
    sigma: float


class KandinskyImageSRRunner:
    """Resident `h3-serve` runner for Kandinsky ImageSR 2.0 (4B & Flash 2B DiT + FLUX.1 VAE)."""

    model_id: str = DEFAULT_KANDINSKY_IMAGESR_MODEL_ID

    def __init__(
        self,
        dit: torch.nn.Module,
        vae: torch.nn.Module,
        *,
        precision: str = DEFAULT_PRECISION,
        is_4b: bool | None = None,
        model_id: str = DEFAULT_KANDINSKY_IMAGESR_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        max_batch_size: int = 4,
    ) -> None:
        self.dit = dit
        self.vae = vae
        self.precision = normalize_precision(precision)
        self.is_4b = is_4b_variant(self.precision) if is_4b is None else bool(is_4b)
        self.model_id = model_id
        self.device = torch.device(device)
        if dtype is not None:
            self.dtype = dtype
        elif self.device.type == "cuda":
            self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.dtype = torch.float32
        self.max_batch_size = max(1, int(max_batch_size))

        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sleeping = False
        self._active_requests = 0
        self._processed_images = 0

        self._scheduler: DiffusionCohortScheduler[_UpscaleTask, np.ndarray] = DiffusionCohortScheduler(
            name="kandinsky_imagesr",
            plan_fn=self._plan_task,
            infer_fn=self._infer_cohort,
            coalesce_window_s=0.003,
            max_pending=64,
        )

    @property
    def is_sleeping(self) -> bool:
        with self._state_lock:
            return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return self._active_requests

    def footprint_mib(self) -> float:
        return variant_footprint_mib(self.precision)

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "precision": self.precision,
                "variant": "4b" if self.is_4b else "flash_2b",
                "active_requests": int(self._active_requests),
                "processed_images": int(self._processed_images),
                "queued_items": int(self._scheduler.queued_count()),
            }

    def sleep(self) -> None:
        with self._lock:
            with self._state_lock:
                if self._sleeping:
                    return
                if self._active_requests > 0:
                    raise RuntimeError(f"Cannot sleep {self.model_id!r} while requests are active")
            _offload_module_to_pinned_cpu(self.dit, self.device)
            _offload_module_to_pinned_cpu(self.vae, self.device)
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
            _restore_module_to_device(self.dit, self.device)
            _restore_module_to_device(self.vae, self.device)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            with self._state_lock:
                self._sleeping = False

    def stop(self) -> None:
        self._scheduler.stop()
        with self._lock:
            self.dit = None  # type: ignore[assignment]
            self.vae = None  # type: ignore[assignment]
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    @classmethod
    def load(
        cls,
        model_path: str | Path,
        *,
        vae_path: str | Path | None = None,
        precision: str = DEFAULT_PRECISION,
        model_id: str = DEFAULT_KANDINSKY_IMAGESR_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        max_batch_size: int = 4,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "KandinskyImageSRRunner":
        prec = normalize_precision(precision)
        dev = torch.device(device)
        if dtype is not None:
            act_dtype = dtype
        elif dev.type == "cuda":
            act_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            act_dtype = torch.float32

        src = Path(model_path).resolve()
        if src.is_dir():
            dit_candidates = [
                p for p in sorted(src.glob("*.safetensors"))
                if "ae" != p.stem.lower() and "vae" not in p.name.lower()
            ]
            if not dit_candidates:
                raise FileNotFoundError(f"No Kandinsky ImageSR DiT safetensors found in {src}")
            dit_file = dit_candidates[0]
            if vae_path is not None:
                vae_file = Path(vae_path).resolve()
            elif (src / "ae.safetensors").is_file():
                vae_file = src / "ae.safetensors"
            elif (src.parent / "vae" / "ae.safetensors").is_file():
                vae_file = src.parent / "vae" / "ae.safetensors"
            else:
                raise FileNotFoundError(f"Could not locate FLUX.1 VAE ae.safetensors for {src}")
        else:
            dit_file = src
            if vae_path is not None:
                vae_file = Path(vae_path).resolve()
            elif (src.parent / "ae.safetensors").is_file():
                vae_file = src.parent / "ae.safetensors"
            elif (src.parent.parent / "vae" / "ae.safetensors").is_file():
                vae_file = src.parent.parent / "vae" / "ae.safetensors"
            else:
                raise FileNotFoundError(f"Could not locate FLUX.1 VAE ae.safetensors beside {src}")

        if not vae_file.is_file():
            raise FileNotFoundError(f"Missing FLUX.1 VAE checkpoint: {vae_file}")

        if variant_requires_comfy_kitchen(prec):
            try:
                import comfy_kitchen as _ck  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    f"Kandinsky ImageSR 2.0 ({prec}) ConvRot requires comfy-kitchen in the h3-serve environment."
                ) from exc

        FluxAutoencoderKL, KandinskyImageSRFlashModel, KandinskyImageSR4BModel, prepare_quant = build_kandinsky_models()

        stamp(f"DMA-streaming Kandinsky ImageSR 2.0 ({prec}) + FLUX.1 VAE")
        with PinnedBulkLoader(dev) as bulk:
            _, vae_hdr, _ = bulk.read_header(vae_file)
            vae_sd, _ = bulk.load_tensors_to_device(vae_file, list(vae_hdr.keys()))
            _, dit_hdr, _ = bulk.read_header(dit_file)
            dit_sd, _ = bulk.load_tensors_to_device(dit_file, list(dit_hdr.keys()))

        vae = FluxAutoencoderKL()
        vae.load_state_dict(vae_sd, strict=True, assign=True)
        vae.eval().to(device=dev, dtype=act_dtype)
        del vae_sd

        if "visual_transformer_blocks.0.self_attention.qkv.bias" in dit_sd:
            layout = infer_flash_layout(dit_sd)
            model_dim = int(dit_sd["visual_embeddings.in_layer.bias"].shape[0])
            dit: nn.Module = KandinskyImageSRFlashModel(layout, model_dim=model_dim)
            detected_4b = False
        elif "visual_transformer_blocks.0.self_attention.to_query.bias" in dit_sd:
            num_blocks, model_dim, ff_dim = infer_4b_layout(dit_sd)
            dit = KandinskyImageSR4BModel(num_blocks, model_dim=model_dim, ff_dim=ff_dim)
            detected_4b = True
        else:
            raise RuntimeError(
                f"Unrecognized Kandinsky ImageSR 2.0 checkpoint layout in {dit_file.name}"
            )
        dit_sd = prepare_quant(dit, dit_sd)
        dit.load_state_dict(dit_sd, strict=True, assign=True)
        dit.eval()
        for _name, param in dit.named_parameters():
            if param.dtype.is_floating_point:
                param.data = param.data.to(device=dev, dtype=act_dtype)
            else:
                param.data = param.data.to(device=dev)
        for _name, buf in dit.named_buffers():
            buf.data = buf.data.to(device=dev)
        del dit_sd

        return cls(
            dit,
            vae,
            precision=prec,
            is_4b=detected_4b,
            model_id=model_id,
            device=dev,
            dtype=act_dtype,
            max_batch_size=max_batch_size,
        )

    def _plan_task(self, task: _UpscaleTask) -> tuple[Any, int, float]:
        padded_h = task.target_h + task.pad_h
        padded_w = task.target_w + task.pad_w
        pixels = padded_h * padded_w
        if self.is_4b and (task.target_h > IMAGE_TILE_SIZE_4B or task.target_w > IMAGE_TILE_SIZE_4B):
            limit = 1
        else:
            limit = 1 if pixels >= (1536 * 1536) else self.max_batch_size
        group_key = (padded_h, padded_w, round(task.sigma, 6))
        return group_key, limit, float(pixels)

    def _run_4b_tiled_single(self, ref_t: torch.Tensor, sigma: float) -> torch.Tensor:
        """Tile a >1024px image into overlapping 1024×1024 tiles with 256px feathered merge (matching ComfyUI 4B)."""
        _, _, h, w = ref_t.shape
        tile_sz = IMAGE_TILE_SIZE_4B
        overlap = IMAGE_TILE_OVERLAP_4B
        stride = max(64, tile_sz - overlap)
        ys = _tile_starts(h, tile_sz, stride)
        xs = _tile_starts(w, tile_sz, stride)

        out = torch.zeros((1, 3, h, w), device=self.device, dtype=torch.float32)
        weights = torch.zeros((1, 1, h, w), device=self.device, dtype=torch.float32)

        # Group tiles by padded (ph, pw) so equal-sized tiles run in micro-batches.
        grouped: dict[tuple[int, int], list[tuple[int, int, int, int, torch.Tensor]]] = {}
        for y0 in ys:
            y1 = min(h, y0 + tile_sz)
            for x0 in xs:
                x1 = min(w, x0 + tile_sz)
                tile = ref_t[:, :, y0:y1, x0:x1]
                th, tw = y1 - y0, x1 - x0
                pw = (8 - (tw % 8)) % 8
                ph = (8 - (th % 8)) % 8
                if pw or ph:
                    tile = F.pad(tile, (0, pw, 0, ph), mode="reflect")
                grouped.setdefault((th + ph, tw + pw), []).append((y0, y1, x0, x1, tile))

        tile_batch_limit = max(1, min(self.max_batch_size, 2))
        for _shape, entries in grouped.items():
            for i in range(0, len(entries), tile_batch_limit):
                chunk = entries[i : i + tile_batch_limit]
                enc_batch = torch.cat([(e[4] * 2.0 - 1.0).to(dtype=self.dtype) for e in chunk], dim=0)
                latent = self.vae.encode_tile(enc_batch)
                x = (latent * FLUX_SCALE_FACTOR).to(dtype=self.dtype)
                t_tensor = torch.full((len(chunk),), sigma * 1000.0, device=self.device, dtype=torch.float32)
                vel = self.dit(x, t_tensor)
                denoised = (x - sigma * vel).to(dtype=self.dtype)
                decoded = self.vae.decode_tile((denoised / FLUX_SCALE_FACTOR).to(dtype=self.dtype))
                decoded_01 = ((decoded.float() + 1.0) * 0.5).clamp(0.0, 1.0)
                for idx, (y0, y1, x0, x1, _t) in enumerate(chunk):
                    th, tw = y1 - y0, x1 - x0
                    blend = _feather_mask(
                        th, tw,
                        fade_top=y0 > 0, fade_bottom=y1 < h,
                        fade_left=x0 > 0, fade_right=x1 < w,
                        overlap=overlap, device=self.device,
                    )
                    out[:, :, y0:y1, x0:x1] += decoded_01[idx : idx + 1, :, :th, :tw] * blend
                    weights[:, :, y0:y1, x0:x1] += blend
        return (out / weights.clamp_min(1e-6)).clamp(0.0, 1.0)

    @torch.inference_mode()
    def _infer_cohort(self, tasks: list[_UpscaleTask]) -> list[np.ndarray]:
        with self._lock:
            if self._sleeping:
                raise RuntimeError(f"{self.model_id!r} is sleeping; wake_up() before inference")
            sigma = float(tasks[0].sigma)
            if self.is_4b and any(
                tk.target_h > IMAGE_TILE_SIZE_4B or tk.target_w > IMAGE_TILE_SIZE_4B for tk in tasks
            ):
                results: list[np.ndarray] = []
                for tk in tasks:
                    ref_t = (
                        torch.from_numpy(np.ascontiguousarray(tk.ref_np))
                        .permute(2, 0, 1)
                        .unsqueeze(0)
                        .to(device=self.device, dtype=torch.float32)
                    )
                    merged = self._run_4b_tiled_single(ref_t, float(tk.sigma))
                    colored = wavelet_color_transfer(merged, ref_t)
                    out_np = colored[0].permute(1, 2, 0).mul(255.0).round().clamp(0, 255).byte().cpu().numpy()
                    results.append(out_np)
                with self._state_lock:
                    self._processed_images += len(tasks)
                return results

            ref_list: list[torch.Tensor] = []
            enc_list: list[torch.Tensor] = []
            for tk in tasks:
                ref_t = (
                    torch.from_numpy(np.ascontiguousarray(tk.ref_np))
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(device=self.device, dtype=torch.float32)
                )
                ref_list.append(ref_t)
                if tk.pad_w or tk.pad_h:
                    enc_in = F.pad(ref_t, (0, tk.pad_w, 0, tk.pad_h), mode="reflect")
                else:
                    enc_in = ref_t
                enc_list.append((enc_in * 2.0 - 1.0).to(dtype=self.dtype))

            enc_batch = torch.cat(enc_list, dim=0)
            latent = self.vae.encode_tiled(enc_batch)
            x = (latent * FLUX_SCALE_FACTOR).to(dtype=self.dtype)
            t_tensor = torch.full((len(tasks),), sigma * 1000.0, device=self.device, dtype=torch.float32)
            vel = self.dit(x, t_tensor)
            denoised = (x - sigma * vel).to(dtype=self.dtype)
            decoded = self.vae.decode_tiled((denoised / FLUX_SCALE_FACTOR).to(dtype=self.dtype))
            out_batch = ((decoded.float() + 1.0) * 0.5).clamp(0.0, 1.0)

            results = []
            for idx, tk in enumerate(tasks):
                out_t = out_batch[idx : idx + 1, :, : tk.target_h, : tk.target_w]
                colored = wavelet_color_transfer(out_t, ref_list[idx])
                out_np = colored[0].permute(1, 2, 0).mul(255.0).round().clamp(0, 255).byte().cpu().numpy()
                results.append(out_np)

            with self._state_lock:
                self._processed_images += len(tasks)
            return results

    def upscale_images_http(
        self,
        *,
        image_sources: list[Path | bytes],
        scales: list[float] | None = None,
        creativities: list[float] | None = None,
        scale: float = 2.0,
        creativity: float = 4.0,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        if not image_sources:
            return {"images": []}
        eff_scales = scales if (scales and len(scales) == len(image_sources)) else [float(scale)] * len(image_sources)
        eff_creats = (
            creativities
            if (creativities and len(creativities) == len(image_sources))
            else [float(creativity)] * len(image_sources)
        )

        def _prep_one(item: tuple[Path | bytes, float, float]) -> _UpscaleTask:
            src, sc, cr = item
            img = _load_pil_rgb(src)
            orig_w, orig_h = img.size
            target_w = max(8, int(round(orig_w * float(sc))))
            target_h = max(8, int(round(orig_h * float(sc))))
            scaled = img.resize((target_w, target_h), Image.Resampling.BICUBIC)
            pad_w = (8 - (target_w % 8)) % 8
            pad_h = (8 - (target_h % 8)) % 8
            ref_np = np.asarray(scaled, dtype=np.float32) / 255.0
            return _UpscaleTask(
                ref_np=ref_np,
                target_w=target_w,
                target_h=target_h,
                pad_w=pad_w,
                pad_h=pad_h,
                sigma=compute_sigma(sc, cr),
            )

        tasks = _map_parallel(list(zip(image_sources, eff_scales, eff_creats)), _prep_one)

        with self._state_lock:
            self._active_requests += 1
        try:
            out_arrays, _errors = self._scheduler.submit_many(tasks, cancel_event=cancel_event)
        finally:
            with self._state_lock:
                self._active_requests = max(0, self._active_requests - 1)

        def _enc_one(pair: tuple[np.ndarray | None, _UpscaleTask]) -> dict[str, Any]:
            arr, tk = pair
            if arr is None:
                raise RuntimeError("Kandinsky ImageSR produced no output")
            return {
                "png_base64": _encode_png_b64(arr),
                "width": int(tk.target_w),
                "height": int(tk.target_h),
            }

        return {"images": _map_parallel(list(zip(out_arrays, tasks)), _enc_one)}


__all__ = [
    "DEFAULT_KANDINSKY_IMAGESR_4B_MODEL_ID",
    "DEFAULT_KANDINSKY_IMAGESR_MODEL_ID",
    "FLUX_SCALE_FACTOR",
    "IMAGE_TILE_OVERLAP_4B",
    "IMAGE_TILE_SIZE_4B",
    "KandinskyImageSRRunner",
    "VAE_TILE_OVERLAP",
    "VAE_TILE_SIZE",
    "build_kandinsky_models",
    "build_models",
    "infer_4b_layout",
    "infer_flash_layout",
    "wavelet_color_transfer",
]
