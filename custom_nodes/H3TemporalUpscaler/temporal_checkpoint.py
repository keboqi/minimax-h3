"""Run the H3 temporal/spatial 3D latent resizer on ComfyUI core's optimized channels-last slabbed kernel path."""
from collections import OrderedDict
import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.storage
import comfy.utils
from comfy.ldm.minimax.latent_upscaler import (
    MiniMaxH3LatentUpscaler,
    ResBlockEmb3D,
    clip_stats,
    conv3d_cl,
    norm_silu,
    slabs,
)
from comfy.ldm.minimax.vae import LATENTS_MEAN, LATENTS_STD


_RESIZER_CACHE = OrderedDict()
_MAX_CACHED_RESIZERS = 2


def _compute_in_phase_features(t_in, device, dtype):
    idx = torch.arange(t_in, device=device)
    mod5 = idx % 5
    oh = F.one_hot(mod5, 5).float()
    is_single = (mod5 == 0).float()[:, None]
    ang = (2.0 * math.pi / 5.0) * mod5.float()[:, None]
    return torch.cat((oh, is_single, torch.sin(ang), torch.cos(ang)), dim=1).to(dtype)


def _compute_out_phase_features(source_times, target_times, device, dtype):
    src_t = torch.as_tensor(source_times, dtype=torch.float64, device=device)
    dst_t = torch.as_tensor(target_times, dtype=torch.float64, device=device).clamp(src_t[0], src_t[-1])
    hi = torch.searchsorted(src_t, dst_t, right=True).clamp(1, src_t.numel() - 1)
    lo = hi - 1
    span = (src_t[hi] - src_t[lo]).clamp_min(1e-6)
    frac = ((dst_t - src_t[lo]) / span).float()[:, None]
    span_norm = (span / 4.0).float()[:, None]

    t_out = dst_t.numel()
    out_idx = torch.arange(t_out, device=device)
    out_oh = F.one_hot(out_idx % 5, 5).float()
    lo_oh = F.one_hot(lo % 5, 5).float()

    block_pos = torch.remainder(dst_t, 17.0).float()[:, None]
    harmonics = []
    for k in (1.0, 2.0, 4.0):
        a = (2.0 * math.pi * k / 17.0) * block_pos
        harmonics.extend((torch.sin(a), torch.cos(a)))
    sub4 = torch.remainder(block_pos - 1.0, 4.0) / 4.0
    sub4_ang = 2.0 * math.pi * sub4
    feats = torch.cat((out_oh, lo_oh, frac, span_norm, *harmonics, sub4, torch.sin(sub4_ang), torch.cos(sub4_ang)), dim=1)
    return feats.to(dtype)


def _strip_prefix(sd):
    for key in ("state_dict", "model", "upscaler"):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
            break
    for prefix in ("model.", "upscaler.", "module."):
        if any(k.startswith(prefix) for k in sd):
            sd = {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in sd.items()}
    return sd


def _resample_temporal(features, source_times, target_times):
    device = features.device
    src_t = torch.as_tensor(source_times, dtype=torch.float64)
    dst_t = torch.as_tensor(target_times, dtype=torch.float64).clamp(src_t[0], src_t[-1])
    hi = torch.searchsorted(src_t, dst_t, right=True).clamp(1, src_t.numel() - 1)
    lo = hi - 1
    fraction = ((dst_t - src_t[lo]) / (src_t[hi] - src_t[lo])).to(device=device, dtype=features.dtype)
    lo_dev = lo.to(device)
    hi_dev = hi.to(device)
    n, c, _, h, w = features.shape
    out_t = dst_t.numel()
    out = torch.empty((n, c, out_t, h, w), dtype=features.dtype, device=device, memory_format=torch.channels_last_3d)
    for t0, t1, _, _ in slabs(out_t, 0):
        w_slab = fraction[t0:t1].view(1, 1, -1, 1, 1)
        out[:, :, t0:t1] = features.index_select(2, lo_dev[t0:t1]).lerp_(
            features.index_select(2, hi_dev[t0:t1]), w_slab
        )
    return out


def _resize_spatial(features, target_hw):
    n, c, t, _, _ = features.shape
    out = torch.empty(
        (n, c, t, target_hw[0], target_hw[1]),
        dtype=features.dtype,
        device=features.device,
        memory_format=torch.channels_last_3d,
    )
    for t0, t1, _, _ in slabs(t, 0):
        out[:, :, t0:t1] = F.interpolate(
            features[:, :, t0:t1],
            size=(t1 - t0, target_hw[0], target_hw[1]),
            mode="trilinear",
            align_corners=False,
        )
    return out


class DeGhostTemporalBridge(nn.Module):
    """Zero-initialized multi-dilation residual temporal de-ghosting block placed after _resample_temporal."""

    def __init__(self, channels=512, mid_ch=128, emb_dim=64, dtype=None, device=None, operations=None):
        super().__init__()
        ops = operations or nn
        self.norm = ops.GroupNorm(32, channels, eps=1e-6, dtype=dtype, device=device)
        self.in_proj = ops.Conv3d(channels, mid_ch, 1, dtype=dtype, device=device)
        self.dw_d1 = ops.Conv3d(
            mid_ch, mid_ch, (5, 3, 3), padding=(2, 1, 1), dilation=(1, 1, 1), groups=mid_ch, dtype=dtype, device=device
        )
        self.dw_d2 = ops.Conv3d(
            mid_ch, mid_ch, (5, 3, 3), padding=(4, 1, 1), dilation=(2, 1, 1), groups=mid_ch, dtype=dtype, device=device
        )
        self.fuse = ops.Conv3d(mid_ch * 2, mid_ch, 1, dtype=dtype, device=device)
        self.emb_proj = ops.Linear(emb_dim, mid_ch * 2, dtype=dtype, device=device)
        self.out_proj = ops.Conv3d(mid_ch, channels, 1, dtype=dtype, device=device)

    def forward(self, x, out_emb):
        h = self.in_proj(F.silu(self.norm(x)))
        d1 = self.dw_d1(h)
        d2 = self.dw_d2(h)
        f = self.fuse(torch.cat((d1, d2), dim=1))
        emb_out = self.emb_proj(F.silu(out_emb))
        if emb_out.shape[0] == 1:
            scale, shift = emb_out.view(1, -1, 1, 1, 1).chunk(2, dim=1)
        else:
            scale, shift = emb_out.transpose(0, 1).contiguous().view(1, -1, emb_out.shape[0], 1, 1).chunk(2, dim=1)
        f = F.silu(f * (1.0 + scale.to(f.dtype)) + shift.to(f.dtype))
        return x + self.out_proj(f)


class MiniMaxH3TemporalLatentUpscaler(MiniMaxH3LatentUpscaler):
    """Core MiniMaxH3LatentUpscaler extended with the optional temporal scale embedding (`t_embed`)."""

    def __init__(self, in_channels=24, channels=512, in_blocks=12, out_blocks=12, temporal_kernel=5,
                 has_temporal=True, has_phase=False, has_deghost=False, native_4x=False, max_t_embed=2.0,
                 dtype=None, device=None, operations=None):
        super().__init__(
            in_channels=in_channels,
            channels=channels,
            in_blocks=in_blocks,
            out_blocks=out_blocks,
            temporal_kernel=temporal_kernel,
            dtype=dtype,
            device=device,
            operations=operations,
        )
        self.has_temporal = has_temporal
        self.has_phase = has_phase
        self.has_deghost = bool(has_deghost)
        self.native_4x = bool(native_4x)
        self.max_t_embed = float(max_t_embed)
        if has_temporal:
            self.t_embed = nn.Sequential(
                operations.Linear(1, 64, dtype=dtype, device=device),
                nn.SiLU(),
                operations.Linear(64, 64, dtype=dtype, device=device),
            )
        else:
            self.t_embed = None
        if has_phase:
            self.in_phase_mlp = nn.Sequential(
                operations.Linear(8, 64, dtype=dtype, device=device),
                nn.SiLU(),
                operations.Linear(64, 64, dtype=dtype, device=device),
            )
            self.out_phase_mlp = nn.Sequential(
                operations.Linear(21, 128, dtype=dtype, device=device),
                nn.SiLU(),
                operations.Linear(128, 64, dtype=dtype, device=device),
            )
        else:
            self.in_phase_mlp = None
            self.out_phase_mlp = None
        if has_deghost:
            self.deghost_bridge = DeGhostTemporalBridge(
                channels=channels, mid_ch=128, emb_dim=64, dtype=dtype, device=device, operations=operations
            )
        else:
            self.deghost_bridge = None

    @staticmethod
    def _run_resblock_per_token(block, x, emb):
        emb_out = block.emb_layers(emb)
        scale, shift = emb_out.transpose(0, 1).contiguous().view(1, -1, emb_out.shape[0], 1, 1).chunk(2, dim=1)
        h = torch.empty_like(x)
        stats = clip_stats(x, block.in_layers[0])
        for t0, t1, a, b in slabs(x.shape[2], 1):
            h[:, :, t0:t1] = conv3d_cl(block.in_layers[2], norm_silu(x[:, :, a:b], block.in_layers[0], stats))[:, :, t0 - a:t1 - a]

        norm = block.out_norm
        g = norm.num_groups
        n, c, t, hh, ww = h.shape
        out_stats = clip_stats(h, norm)
        mean = out_stats[:, :, 0].float().view(n, g, 1, 1, 1, 1)
        rstd = out_stats[:, :, 1].float().view(n, g, 1, 1, 1, 1)
        weight, bias, offload_stream = comfy.ops.cast_bias_weight(norm, h, offloadable=True)
        try:
            w_v = weight.float().view(1, c, 1, 1, 1)
            b_v = bias.float().view(1, c, 1, 1, 1)
            for t0, t1, a, b in slabs(t, 1):
                slab = h[:, :, a:b].float().view(n, g, c // g, b - a, hh, ww)
                normed = ((slab - mean) * rstd).view(n, c, b - a, hh, ww) * w_v + b_v
                mod = F.silu(normed * (1.0 + scale[:, :, a:b].float()) + shift[:, :, a:b].float()).to(h.dtype)
                mod = mod.contiguous(memory_format=torch.channels_last_3d)
                x[:, :, t0:t1] += conv3d_cl(block.out_layers[2], mod)[:, :, t0 - a:t1 - a]
        finally:
            comfy.ops.uncast_bias_weight(norm, weight, bias, offload_stream)
        return x

    def _run_blocks_with_emb(self, blocks, x, emb):
        if emb.shape[0] == 1:
            return self.run_blocks(blocks, x, emb)
        for block in blocks:
            x = self._run_resblock_per_token(block, x, emb) if isinstance(block, ResBlockEmb3D) else block(x)
        return x

    def memory_required(self, shape, size):
        n, _, t_in, h_in, w_in = shape
        t_out, h_out, w_out = size
        t_max = max(t_in, t_out)
        hw_max = max(h_in * w_in, h_out * w_out)
        return n * self.conv_in.out_channels * (2 * t_max + 96) * hw_max * self.dtype.itemsize

    def forward_temporal(self, x, target_hw=None, spatial_scale=1.0, ratio=1.0,
                         needs_temporal=False, source_times=None, target_times=None,
                         uniform_first=False, uniform_times=None, target_source_times=None,
                         t_embed_max=None):
        if target_hw is not None:
            eff_spatial_scale = (target_hw[0] / x.shape[3] + target_hw[1] / x.shape[4]) / 2.0
        else:
            eff_spatial_scale = float(spatial_scale)

        mean = torch.tensor(LATENTS_MEAN, device=x.device, dtype=x.dtype).view(1, -1, 1, 1, 1)
        std = torch.tensor(LATENTS_STD, device=x.device, dtype=x.dtype).view(1, -1, 1, 1, 1)
        # Trained on VAE latents normalized a second time with the same stats.
        x = (x - mean) / std

        spatial = self.embed(torch.full((1, 1), eff_spatial_scale - 1.0, device=x.device, dtype=x.dtype))
        if self.t_embed is not None:
            cap = self.max_t_embed if t_embed_max is None else float(t_embed_max)
            embed_value = min(float(ratio) - 1.0, cap)
            temporal = self.t_embed(torch.full((1, 1), embed_value, device=x.device, dtype=x.dtype))
            emb = spatial + temporal
        else:
            emb = spatial

        if self.in_phase_mlp is not None and needs_temporal and source_times is not None and target_times is not None:
            in_emb = emb + self.in_phase_mlp(_compute_in_phase_features(x.shape[2], x.device, x.dtype))
            out_emb = emb + self.out_phase_mlp(_compute_out_phase_features(source_times, target_times, x.device, x.dtype))
        else:
            in_emb = emb
            out_emb = emb

        x = self.conv_in(x).contiguous(memory_format=torch.channels_last_3d)
        x = self._run_blocks_with_emb(self.in_blocks, x, in_emb)
        if needs_temporal:
            x = _resample_temporal(x, source_times, target_times)
            if self.deghost_bridge is not None:
                x = self.deghost_bridge(x, out_emb).contiguous(memory_format=torch.channels_last_3d)
        if target_hw is not None and tuple(x.shape[3:]) != target_hw:
            x = _resize_spatial(x, target_hw)
        x = self._run_blocks_with_emb(self.out_blocks, x, out_emb)

        out = torch.empty((x.shape[0], self.conv_out.out_channels) + tuple(x.shape[2:]), device=x.device, dtype=x.dtype)
        stats = clip_stats(x, self.norm_out)
        for t0, t1, a, b in slabs(x.shape[2], 1):
            out[:, :, t0:t1] = conv3d_cl(
                self.conv_out, norm_silu(x[:, :, a:b], self.norm_out, stats)
            )[:, :, t0 - a:t1 - a]
        del x
        if uniform_first:
            out = _resample_temporal(out, uniform_times, target_source_times).contiguous()
        return torch.addcmul(mean, out, std)


class _TaoMateSpatialResidual(nn.Module):
    """Depthwise-separable 2D spatial residual block used by TaoMate-RefVSR-upsampler."""

    def __init__(self, width, operations):
        super().__init__()
        self.depthwise = operations.Conv3d(
            width, width, (1, 3, 3), padding=(0, 1, 1), groups=width
        )
        self.pointwise = operations.Conv3d(width, width, 1)

    def forward(self, x):
        hw = max(1, int(x.shape[3]) * int(x.shape[4]))
        chunk_t = max(2, min(16, 65536 // hw))
        for part in x.split(chunk_t, dim=2):
            part.add_(self.pointwise(F.silu(self.depthwise(part.contiguous()))))
        return x


def _taomate_conv3d(layer, x):
    """Run 3D convolution with area-aware temporal halo tiling to bound VRAM up to 4x spatial."""
    frames = x.shape[2]
    hw = max(1, int(x.shape[3]) * int(x.shape[4]))
    tile_t = max(4, min(24, 98304 // hw))
    if frames <= max(tile_t, 24) and frames * hw <= 196608:
        return layer(x)
    out = None
    for start in range(0, frames, tile_t):
        stop = min(start + tile_t, frames)
        first = max(0, start - 1)
        tile = layer(x[:, :, first:stop + 1].contiguous())
        if out is None:
            out = tile.new_empty(x.shape[0], layer.out_channels, *x.shape[2:])
        out[:, :, start:stop].copy_(tile[:, :, start - first:stop - first])
        del tile
    return out


class TaoMateSpatialLatentUpscaler(MiniMaxH3LatentUpscaler):
    """Native loader/runner for TaoMate-RefVSR-upsampler.safetensors (512-ch + spatial_residual).

    Supports both ComfyUI's native MiniMaxH3LatentUpscaleWithModel (.forward) and
    MiniMaxH3TemporalUpscaler (.forward_temporal).
    """

    def __init__(self, in_channels=24, channels=512, in_blocks=12, out_blocks=12,
                 temporal_kernel=5, dtype=torch.float32, operations=comfy.ops.disable_weight_init):
        super().__init__(
            in_channels=in_channels,
            channels=channels,
            in_blocks=in_blocks,
            out_blocks=out_blocks,
            temporal_kernel=temporal_kernel,
            dtype=dtype,
            operations=operations,
        )
        self.spatial_residual = _TaoMateSpatialResidual(channels, operations)
        self.has_temporal = False
        self.has_phase = False
        self.has_deghost = False
        self.native_4x = False
        self.max_t_embed = 1.0

    def memory_required(self, shape, size):
        pixels = max(math.prod(shape[2:]), math.prod(size))
        return shape[0] * self.conv_in.out_channels * pixels * 16 + 512 * 1024 * 1024

    def _run_taomate_blocks(self, blocks, x, emb):
        for block in blocks:
            if hasattr(block, "dwconv"):
                h = F.silu(block.norm(x.float()), inplace=True)
                x.add_(block.pwconv(block.dwconv(h)))
            else:
                h = F.silu(block.in_layers[0](x.float()), inplace=True)
                h = _taomate_conv3d(block.in_layers[2], h)
                scale, shift = block.emb_layers(emb)[:, :, None, None, None].chunk(2, 1)
                h = block.out_norm(h.float()).mul_(1 + scale).add_(shift)
                x.add_(_taomate_conv3d(block.out_layers[2], F.silu(h, inplace=True)))
            del h
        return x

    @torch.inference_mode()
    def forward(self, x, size):
        if x.ndim != 5 or x.shape[1] != 24:
            raise ValueError("TaoMate-RefVSR upsampler expects a MiniMax H3 video latent [B,24,T,H,W].")
        if tuple(x.shape[2:]) == tuple(size):
            return x
        scale = math.sqrt(math.prod(size[-2:]) / math.prod(x.shape[-2:]))
        x_f = x.float()
        mean = x_f.new_tensor(LATENTS_MEAN).view(1, -1, 1, 1, 1)
        std = x_f.new_tensor(LATENTS_STD).view(1, -1, 1, 1, 1)
        x_f = (x_f - mean) / std
        use_bf16 = x_f.is_cuda and torch.cuda.is_bf16_supported()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            emb = self.embed(x_f.new_tensor([[scale - 1.0]])).expand(x_f.shape[0], -1)
            h = self._run_taomate_blocks(self.in_blocks, _taomate_conv3d(self.conv_in, x_f), emb)
            h = F.interpolate(h, size=size, mode="trilinear", align_corners=False)
            h = self._run_taomate_blocks(self.out_blocks, self.spatial_residual(h), emb)
            out = _taomate_conv3d(self.conv_out, F.silu(self.norm_out(h.float()), inplace=True))
        return out.float() * std + mean

    @torch.inference_mode()
    def forward_temporal(
        self,
        x,
        *,
        target_hw=None,
        spatial_scale=1.0,
        ratio=1.0,
        needs_temporal=False,
        source_times=None,
        target_times=None,
        uniform_first=False,
        uniform_times=None,
        target_source_times=None,
        t_embed_max=None,
    ):
        out_h, out_w = target_hw if target_hw is not None else (int(x.shape[3]), int(x.shape[4]))
        out_t = len(target_times) if (needs_temporal and target_times is not None) else int(x.shape[2])
        return self.forward(x, (out_t, out_h, out_w))


def load_resizer(checkpoint_path, device=None):
    path_str = str(Path(checkpoint_path).resolve())
    mtime = os.path.getmtime(path_str)
    cache_key = (path_str, mtime)
    cached = _RESIZER_CACHE.get(cache_key)
    if cached is not None:
        _RESIZER_CACHE.move_to_end(cache_key)
        return cached

    sd = _strip_prefix(comfy.utils.load_torch_file(path_str, safe_load=True))
    fast_disk = comfy.storage.state_dict_fast_disk(sd)
    dtype = sd["conv_in.weight"].dtype
    is_taomate = "spatial_residual.depthwise.weight" in sd
    has_temporal = "t_embed.0.weight" in sd
    has_phase = "in_phase_mlp.0.weight" in sd and "out_phase_mlp.0.weight" in sd
    has_deghost = "deghost_bridge.out_proj.weight" in sd
    meta = {}
    if path_str.lower().endswith(".safetensors"):
        from safetensors import safe_open
        with safe_open(path_str, framework="pt", device="cpu") as sf:
            meta = sf.metadata() or {}
    native_4x = str(meta.get("native_4x", "")).strip().lower() in ("1", "true", "yes")
    max_t_embed = float(meta.get("max_t_embed", "3.0" if native_4x else "2.0"))
    if is_taomate:
        model = TaoMateSpatialLatentUpscaler(
            in_channels=sd["conv_in.weight"].shape[1],
            channels=sd["conv_in.weight"].shape[0],
            in_blocks=len({k.split(".")[1] for k in sd if k.startswith("in_blocks.") and ".in_layers." in k}),
            out_blocks=len({k.split(".")[1] for k in sd if k.startswith("out_blocks.") and ".in_layers." in k}),
            temporal_kernel=sd["in_blocks.1.dwconv.weight"].shape[2],
            dtype=dtype,
            operations=comfy.ops.disable_weight_init,
        )
    else:
        model = MiniMaxH3TemporalLatentUpscaler(
            in_channels=sd["conv_in.weight"].shape[1],
            channels=sd["conv_in.weight"].shape[0],
            in_blocks=len({k.split(".")[1] for k in sd if k.startswith("in_blocks.") and ".in_layers." in k}),
            out_blocks=len({k.split(".")[1] for k in sd if k.startswith("out_blocks.") and ".in_layers." in k}),
            temporal_kernel=sd["in_blocks.1.dwconv.weight"].shape[2],
            has_temporal=has_temporal,
            has_phase=has_phase,
            has_deghost=has_deghost,
            native_4x=native_4x,
            max_t_embed=max_t_embed,
            dtype=dtype,
            operations=comfy.ops.disable_weight_init,
        )
    model.requires_grad_(False).eval()
    comfy.model_management.archive_model_dtypes(model)
    load_device = device if device is not None else comfy.model_management.get_torch_device()
    patcher = comfy.model_patcher.CoreModelPatcher(
        model,
        load_device=load_device,
        offload_device=comfy.model_management.unet_offload_device(),
        fast_disk=fast_disk,
    )
    model.load_state_dict(sd, assign=patcher.is_dynamic(), strict=True)
    del sd

    result = (patcher, None, dtype)
    _RESIZER_CACHE[cache_key] = result
    while len(_RESIZER_CACHE) > _MAX_CACHED_RESIZERS:
        _RESIZER_CACHE.popitem(last=False)
    return result


@torch.no_grad()
def expand_video(video, target_tokens, ratio, checkpoint_path, device, motion=None,
                 target_source_times=None, uniform_first=False,
                 spatial_scale=1.0, target_hw=None, loaded=None, t_embed_max=None):
    if motion is None:
        from . import timeline as motion
    if loaded is None:
        patcher, _, dtype = load_resizer(checkpoint_path, device)
    else:
        patcher, _, dtype = loaded

    source_times = motion._token_centers(video.shape[2])
    needs_temporal = (
        uniform_first
        or target_source_times is not None
        or float(ratio) != 1.0
        or video.shape[2] != target_tokens
    )
    uniform_times = None
    if uniform_first:
        frames = motion._token_frame_spans(video.shape[2])[-1][1] + 1
        _, _, _, uniform_tokens, _ = motion.temporal_insert_map([ratio] * frames)
        uniform_times = [center / ratio for center in motion._token_centers(uniform_tokens)]
        target_times = uniform_times
    elif target_source_times is None:
        target_times = [center / ratio for center in motion._token_centers(target_tokens)]
    else:
        target_times = target_source_times

    out_t = len(target_times) if needs_temporal else video.shape[2]
    out_hw = target_hw if target_hw is not None else (video.shape[3], video.shape[4])

    # OOM protection for long clips (e.g. 10s+ with heavy 4x temporal expansion and/or 2x spatial):
    # process in phase-aligned (multiple-of-5) overlapping chunks so 3D conv activations never exceed VRAM.
    # Also chunk smaller clips if the full pass would exceed currently free VRAM and evict the loaded H3 UNET.
    load_dev = patcher.load_device
    full_mem_req = patcher.model.memory_required(video.shape, (out_t, out_hw[0], out_hw[1]))
    model_bytes = getattr(patcher, "size", 0) or (256 * 1024 * 1024)
    would_evict_unet = (
        load_dev.type == "cuda"
        and out_t > 20
        and comfy.model_management.get_free_memory(load_dev) < (int(full_mem_req) + int(model_bytes) + 256 * 1024 * 1024)
    )
    if (
        not uniform_first
        and (
            (out_t > 40 and out_t * out_hw[0] * out_hw[1] > 110_000)
            or would_evict_unet
        )
    ):
        eff_targets = list(target_times) if needs_temporal else list(source_times)
        t_in = int(video.shape[2])
        chunk_core = 15 if would_evict_unet and out_t * out_hw[0] * out_hw[1] <= 110_000 else 30  # exact multiple of 5
        halo = 5         # exact multiple of 5 (1 H3 block)
        out_buf = torch.empty(
            (video.shape[0], video.shape[1], out_t, out_hw[0], out_hw[1]),
            dtype=video.dtype,
            device=video.device,
        )
        for c0 in range(0, out_t, chunk_core):
            c1 = min(out_t, c0 + chunk_core)
            w0 = max(0, c0 - halo)
            w1 = min(out_t, c1 + halo)
            sub_targets = eff_targets[w0:w1]
            if needs_temporal:
                t_lo = float(sub_targets[0]) - 6.0
                t_hi = float(sub_targets[-1]) + 6.0
                s0 = 0
                while s0 + 5 < t_in and source_times[s0 + 5] <= t_lo:
                    s0 += 5
                s1 = t_in
                while s1 - 1 > s0 + 2 and source_times[s1 - 2] >= t_hi:
                    s1 -= 1
                if s1 - s0 < 2:
                    s0 = max(0, (s0 // 5) * 5)
                    s1 = min(t_in, max(s0 + 2, s1))
            else:
                # Spatial-only 1-to-1 chunking: source indices must match output window [w0:w1]
                # exactly so keep_start = c0 - w0 never shifts frames across chunk boundaries.
                s0, s1 = w0, w1
            sub_src = source_times[s0:s1]
            sub_vid = video[:, :, s0:s1]
            sub_out = _expand_video_single(
                sub_vid,
                patcher=patcher,
                dtype=dtype,
                target_hw=target_hw,
                spatial_scale=spatial_scale,
                ratio=ratio,
                needs_temporal=needs_temporal,
                source_times=sub_src,
                target_times=sub_targets,
                uniform_first=False,
                uniform_times=None,
                target_source_times=None,
                t_embed_max=t_embed_max,
            )
            if int(sub_out.shape[2]) != (w1 - w0):
                raise RuntimeError(
                    f"Chunked expand_video produced {sub_out.shape[2]} tokens for window [{w0}:{w1}]."
                )
            keep_start = c0 - w0
            keep_end = keep_start + (c1 - c0)
            out_buf[:, :, c0:c1] = sub_out[:, :, keep_start:keep_end]
            del sub_out
        return out_buf

    return _expand_video_single(
        video,
        patcher=patcher,
        dtype=dtype,
        target_hw=target_hw,
        spatial_scale=spatial_scale,
        ratio=ratio,
        needs_temporal=needs_temporal,
        source_times=source_times,
        target_times=target_times,
        uniform_first=uniform_first,
        uniform_times=uniform_times,
        target_source_times=target_source_times,
        t_embed_max=t_embed_max,
    )


@torch.no_grad()
def _expand_video_single(
    video,
    *,
    patcher,
    dtype,
    target_hw,
    spatial_scale,
    ratio,
    needs_temporal,
    source_times,
    target_times,
    uniform_first,
    uniform_times,
    target_source_times,
    t_embed_max,
):
    out_t = len(target_times) if needs_temporal else video.shape[2]
    out_hw = target_hw if target_hw is not None else (video.shape[3], video.shape[4])
    mem_req = patcher.model.memory_required(video.shape, (out_t, out_hw[0], out_hw[1]))
    load_dev = patcher.load_device
    # Fast zero-evict path: if the tiny (~136 MB) resizer + activations fit in currently free VRAM,
    # run it directly and immediately move it back to CPU without calling load_models_gpu (which
    # would otherwise evict a 21 GB MiniMax H3 diffusion model and add an 18-35s Pass-2 reload).
    model_bytes = getattr(patcher, "size", 0) or (256 * 1024 * 1024)
    needed_bytes = int(mem_req) + int(model_bytes) + 256 * 1024 * 1024
    if load_dev.type == "cuda" and comfy.model_management.get_free_memory(load_dev) >= needed_bytes:
        try:
            patcher.model.to(load_dev)
            x = video.to(device=load_dev, dtype=dtype)
            out = patcher.model.forward_temporal(
                x,
                target_hw=target_hw,
                spatial_scale=spatial_scale,
                ratio=ratio,
                needs_temporal=needs_temporal,
                source_times=source_times,
                target_times=target_times,
                uniform_first=uniform_first,
                uniform_times=uniform_times,
                target_source_times=target_source_times,
                t_embed_max=t_embed_max,
            )
            result = out.to(video)
            del x, out
            patcher.model.to(patcher.offload_device)
            torch.cuda.empty_cache()
            return result
        except torch.OutOfMemoryError:
            patcher.model.to(patcher.offload_device)
            torch.cuda.empty_cache()
    comfy.model_management.load_models_gpu([patcher], memory_required=mem_req)

    x = video.to(device=patcher.load_device, dtype=dtype)
    out = patcher.model.forward_temporal(
        x,
        target_hw=target_hw,
        spatial_scale=spatial_scale,
        ratio=ratio,
        needs_temporal=needs_temporal,
        source_times=source_times,
        target_times=target_times,
        uniform_first=uniform_first,
        uniform_times=uniform_times,
        target_source_times=target_source_times,
        t_embed_max=t_embed_max,
    )
    result = out.to(video)
    del x, out
    comfy.model_management.unload_model_and_clones(patcher)
    comfy.model_management.soft_empty_cache()
    return result
