"""Standalone resident PyTorch worker for Kandinsky ImageSR 2.0 Flash (2B).

Runs in the isolated CUDA environment (``h3/audio-tools-venv``) without ComfyUI.
Loads the official BF16 Flash 2B DiT (``kandinsky_imagesr_2.0_flash_bf16.safetensors``)
and FLUX.1 VAE (``ae.safetensors``) from the shared ``<comfy_dir>/models`` layout so
weights are shared with Studio. Peak VRAM on a 12 GB GPU is ~5.5–6.5 GB with tiled
FLUX.1 VAE encode/decode and 31×31 sliding neighborhood attention.

Requests arrive one JSON line at a time on stdin; replies go to the original stdout,
and library output goes to stderr (the log). Serving runs offline; ``download`` fetches
missing weights once beforehand.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import traceback

DIT_VARIANTS: dict[str, tuple[str, str, str, str]] = {
    "int8": (
        "kandinskylab/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot",
        "b20680de1a5f756a0fa0c4f25683c656460263e2",
        "Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors",
        "Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors",
    ),
    "bf16": (
        "kandinskylab/Kandinsky-ImageSR-2.0-Flash",
        "18fa6a871d88c80bc02c92cfe36e8d8eaf98bff6",
        "transformer/diffusion_pytorch_model.safetensors",
        "kandinsky_imagesr_2.0_flash_bf16.safetensors",
    ),
}
DEFAULT_PRECISION = "int8"

VAE_REPO = "Comfy-Org/Lumina-Image-2"
VAE_REVISION = "5b072540ef86570fecb8249c505f23d5bdeb88cd"
VAE_REMOTE_FILE = "split_files/vae/ae.safetensors"
VAE_LOCAL_NAME = "ae.safetensors"

FLUX_SCALE_FACTOR = 0.3611
VAE_TILE_SIZE = 1024
VAE_TILE_OVERLAP = 128

BAKED_TIMESTEPS: tuple[float, ...] = (
    0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1,
    0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244,
    0.27, 0.278, 0.3, 0.312, 0.346, 0.38,
)

IMAGESR_CREATIVITY: dict[int, tuple[float, ...]] = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.3),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}


def normalize_precision(precision: str | None) -> str:
    clean = str(precision or DEFAULT_PRECISION).strip().lower()
    return clean if clean in DIT_VARIANTS else DEFAULT_PRECISION


def dit_path(models_dir: Path, precision: str = DEFAULT_PRECISION) -> Path:
    _, _, _, local_name = DIT_VARIANTS[normalize_precision(precision)]
    return Path(models_dir) / "diffusion_models" / local_name


def vae_path(models_dir: Path) -> Path:
    return Path(models_dir) / "vae" / VAE_LOCAL_NAME


def weights_ready(models_dir: Path, precision: str = DEFAULT_PRECISION) -> bool:
    dit = dit_path(models_dir, precision)
    vae = vae_path(models_dir)
    return dit.is_file() and dit.stat().st_size > 1_000_000 and vae.is_file() and vae.stat().st_size > 1_000_000


def compute_sigma(scale: float, creativity: float) -> float:
    """Exact ``KandinskyImageSRScheduler`` single-step starting sigma."""
    s = min(max(float(scale), 1.0), 4.0)
    c = min(max(float(creativity), 0.0), 8.0)
    low = 1 if s < 2.0 else 2
    blend = math.log2(s / low)
    levels = [a + (b - a) * blend for a, b in zip(IMAGESR_CREATIVITY[low], IMAGESR_CREATIVITY[low * 2])]
    idx = min(int(c), len(levels) - 2)
    return float(levels[idx] + (levels[idx + 1] - levels[idx]) * (c - idx))


def download(models_dir: str, precision: str = DEFAULT_PRECISION) -> None:
    """Download Kandinsky ImageSR 2.0 Flash DiT (INT8 ConvRot or BF16) and FLUX.1 VAE into ``models_dir``."""
    import shutil
    from huggingface_hub import hf_hub_download

    prec = normalize_precision(precision)
    dit_repo, dit_rev, dit_remote, _ = DIT_VARIANTS[prec]
    root = Path(models_dir)
    targets = (
        (dit_repo, dit_rev, dit_remote, dit_path(root, prec)),
        (VAE_REPO, VAE_REVISION, VAE_REMOTE_FILE, vae_path(root)),
    )
    for repo_id, revision, filename, dest in targets:
        if dest.is_file() and dest.stat().st_size > 1_000_000:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        cached = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)
        tmp = dest.with_name(dest.name + ".part")
        try:
            shutil.copyfile(cached, tmp)
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    if not weights_ready(root, prec):
        raise RuntimeError(f"Kandinsky ImageSR 2.0 Flash ({prec}) download finished without required model files.")


def _build_models():
    """Define pure-PyTorch FLUX.1 VAE and Kandinsky ImageSR 2.0 Flash 2B DiT."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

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
            for i_level, down in enumerate(self.down):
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

    # --- Kandinsky ImageSR 2.0 Flash 2B DiT ---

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
            # Pad to even patch dimensions and minimum 62x62 latent for 31x31 Flash attention.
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

    def _prepare_quantized_state_dict(model: nn.Module, state_dict: dict) -> dict:
        """Replace quantized nn.Linear modules with _ConvRotInt8Linear and strip comfy_quant tags."""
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
            out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
            has_bias = f"{prefix}.bias" in cleaned
            parts = prefix.split(".")
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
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

    return FluxAutoencoderKL, KandinskyImageSRFlashModel, _prepare_quantized_state_dict


def _wavelet_color_transfer(target: "torch.Tensor", reference: "torch.Tensor", levels: int = 5) -> "torch.Tensor":
    """Wavelet low-frequency color transfer matching ComfyUI's ColorTransfer(method='wavelet').

    ``target`` and ``reference`` are ``[1, 3, H, W]`` float32 tensors in ``[0, 1]``.
    """
    import torch
    import torch.nn.functional as F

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


def _infer_flash_layout(state_dict: dict) -> tuple[tuple[int, int], ...]:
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


class Worker:
    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.dit = None
        self.vae = None
        self.loaded_precision: str | None = None

    @property
    def loaded(self) -> list[str]:
        if self.dit is not None and self.vae is not None and self.loaded_precision:
            return [f"kandinsky_imagesr_flash:{self.loaded_precision}"]
        return []

    def _ensure_loaded(self, precision: str = DEFAULT_PRECISION):
        prec = normalize_precision(precision)
        if self.dit is not None and self.vae is not None and self.loaded_precision == prec:
            return
        import gc
        import torch
        from safetensors.torch import load_file

        if not torch.cuda.is_available():
            raise RuntimeError("Kandinsky ImageSR 2.0 Flash requires an available CUDA GPU.")
        if prec == "int8":
            try:
                import comfy_kitchen as _ck  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    "Kandinsky ImageSR 2.0 Flash INT8 ConvRot requires comfy-kitchen in the worker environment."
                ) from exc
        dit_file = dit_path(self.models_dir, prec)
        vae_file = vae_path(self.models_dir)
        if not dit_file.is_file() or not vae_file.is_file():
            raise RuntimeError(f"Kandinsky ImageSR 2.0 Flash ({prec}) weights are not downloaded yet.")

        if self.dit is not None and self.loaded_precision != prec:
            self.dit = None
            self.loaded_precision = None
            gc.collect()
            torch.cuda.empty_cache()

        FluxAutoencoderKL, KandinskyImageSRFlashModel, prepare_quant = _build_models()
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        if self.vae is None:
            print(f"[kandinsky-flash] Loading FLUX.1 VAE from {vae_file}...", file=sys.stderr, flush=True)
            vae_sd = load_file(str(vae_file), device="cpu")
            vae = FluxAutoencoderKL()
            vae.load_state_dict(vae_sd, strict=True)
            vae.eval().to(device="cuda", dtype=dtype)
            del vae_sd
            self.vae = vae

        print(f"[kandinsky-flash] Loading Flash 2B DiT ({prec}) from {dit_file}...", file=sys.stderr, flush=True)
        dit_sd = load_file(str(dit_file), device="cpu")
        layout = _infer_flash_layout(dit_sd)
        model_dim = int(dit_sd["visual_embeddings.in_layer.bias"].shape[0])
        dit = KandinskyImageSRFlashModel(layout, model_dim=model_dim)
        dit_sd = prepare_quant(dit, dit_sd)
        dit.load_state_dict(dit_sd, strict=True, assign=True)
        dit.eval()
        # Move modules to CUDA: cast all floating-point parameters to active dtype (bf16/fp16)
        # while preserving int8 weights and float32 weight_scale buffers.
        for _name, param in dit.named_parameters():
            if param.dtype.is_floating_point:
                param.data = param.data.to(device="cuda", dtype=dtype)
            else:
                param.data = param.data.to(device="cuda")
        for _name, buf in dit.named_buffers():
            buf.data = buf.data.to(device="cuda")
        del dit_sd

        self.dit = dit
        self.loaded_precision = prec
        print(f"[kandinsky-flash] Loaded {prec} ({len(layout)} blocks, act={dtype}).", file=sys.stderr, flush=True)

    def _upscale_one(
        self, source_path: str, output_path: str, *, scale: float, creativity: float, precision: str = DEFAULT_PRECISION
    ) -> dict:
        import numpy as np
        from PIL import Image, ImageOps
        import torch

        self._ensure_loaded(precision)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        sigma = compute_sigma(scale, creativity)

        with Image.open(source_path) as raw:
            img = ImageOps.exif_transpose(raw).convert("RGB")
            orig_w, orig_h = img.size
            target_w = max(8, int(round(orig_w * float(scale))))
            target_h = max(8, int(round(orig_h * float(scale))))
            scaled = img.resize((target_w, target_h), Image.Resampling.BICUBIC)

        # Pad to multiple of 8 for FLUX.1 VAE, then crop back after decode.
        pad_w = (8 - (target_w % 8)) % 8
        pad_h = (8 - (target_h % 8)) % 8
        arr = np.asarray(scaled, dtype=np.float32) / 255.0
        ref_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device="cuda", dtype=torch.float32)
        if pad_w or pad_h:
            enc_in = torch.nn.functional.pad(ref_t, (0, pad_w, 0, pad_h), mode="reflect")
        else:
            enc_in = ref_t
        enc_in = (enc_in * 2.0 - 1.0).to(dtype=dtype)

        with torch.inference_mode():
            latent = self.vae.encode_tiled(enc_in)
            x = (latent * FLUX_SCALE_FACTOR).to(dtype=dtype)
            t_tensor = torch.tensor([sigma * 1000.0], device="cuda", dtype=torch.float32)
            vel = self.dit(x, t_tensor)
            denoised = (x - sigma * vel).to(dtype=dtype)
            decoded = self.vae.decode_tiled((denoised / FLUX_SCALE_FACTOR).to(dtype=dtype))
            out_t = ((decoded.float() + 1.0) * 0.5).clamp(0.0, 1.0)[:, :, :target_h, :target_w]
            colored = _wavelet_color_transfer(out_t, ref_t)
            out_np = (colored[0].permute(1, 2, 0).mul(255.0).round().clamp(0, 255).byte().cpu().numpy())

        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out_np, mode="RGB").save(out_file, format="PNG")
        return {"output": str(out_file), "width": target_w, "height": target_h}

    def handle(self, request: dict) -> dict:
        op = request.get("op")
        precision = normalize_precision(request.get("precision"))
        if op == "load":
            self._ensure_loaded(precision)
            return {"ok": True, "loaded": self.loaded}
        if op == "unload":
            self.dit = None
            self.vae = None
            self.loaded_precision = None
            try:
                import gc
                import torch
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            return {"ok": True, "loaded": self.loaded}
        if op == "upscale":
            scale = float(request.get("scale", 2.0))
            creativity = float(request.get("creativity", 4.0))
            items = request.get("items")
            if isinstance(items, list):
                results = []
                for item in items:
                    res = self._upscale_one(
                        str(item["source"]),
                        str(item["output"]),
                        scale=float(item.get("scale", scale)),
                        creativity=float(item.get("creativity", creativity)),
                        precision=precision,
                    )
                    results.append({"key": item.get("key", ""), **res})
                return {"ok": True, "results": results, "loaded": self.loaded}
            res = self._upscale_one(
                str(request["source"]),
                str(request["output"]),
                scale=scale,
                creativity=creativity,
                precision=precision,
            )
            return {"ok": True, **res, "loaded": self.loaded}
        raise ValueError(f"Unknown Kandinsky ImageSR Flash operation: {op}")


def serve(models_dir: str) -> None:
    protocol = sys.stdout
    sys.stdout = sys.stderr
    worker = Worker(Path(models_dir))

    def send(payload: dict) -> None:
        protocol.write(json.dumps(payload) + "\n")
        protocol.flush()

    send({"ready": True, "loaded": worker.loaded})
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        req = json.loads(line)
        req_id = req.get("id")
        try:
            reply = worker.handle(req)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            send({"id": req_id, "ok": False, "error": str(exc), "loaded": worker.loaded})
        else:
            send({"id": req_id, **reply})


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print("Usage: kandinsky_imagesr_worker.py <download|serve> <models_dir> [precision]", file=sys.stderr)
        return 2
    cmd, models_dir = argv[1], argv[2]
    if cmd == "download":
        precision = argv[3] if len(argv) > 3 else DEFAULT_PRECISION
        download(models_dir, precision)
        return 0
    if cmd == "serve":
        serve(models_dir)
        return 0
    print(f"Unknown command: {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
