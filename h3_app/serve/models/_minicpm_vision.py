"""Native pure-PyTorch Vision tower & Canvas 3D M-RoPE for MiniCPM-o 5.5 (`h3_app.serve.models._minicpm_vision`).

Zero ``transformers`` / ``timm`` / ``einops`` dependencies:
- :class:`MiniCPMImagePreprocessor`: exact Pillow/NumPy implementation of MiniCPM-o 5.5
  aspect-ratio-preserving resize, HD grid slicing (`scale_resolution=448`, `patch_size=14`,
  `size_divisor=56` for 16x downsample), normalization `(x/255 - 0.5)/0.5`, and patch strip
  reshaping `(3, 14, N*14)`.
- :class:`MiniCPMVisionTower`: 27-layer SigLIP/NaViT-style ViT (`hidden_size=1152`,
  16 heads, `intermediate_size=4304`, `gelu_pytorch_tanh`, bucketed nearest-neighbor 2D
  position embeddings) with the inline layer-6 2×2 windowed attention merger
  (`vpm.vit_merger`) and final 2×2 `DownsampleMLP` (`resampler.mlp.0`, exact `gelu`,
  `4608 -> 2048`), producing 16× downsampled visual tokens in the LLM embedding space.
- :class:`CanvasImageSpec` & :class:`CanvasStreamPositions`: exact incremental `[text, T, H, W]`
  position emitter for streaming duplex & omni sessions.
"""

from __future__ import annotations

import base64
import io
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

_RESAMPLER_RENAMES = (
    (re.compile(r"^resampler\.(mlp\.\d+)\.mlp\.0\."), r"resampler.\1.linear_1."),
    (re.compile(r"^resampler\.(mlp\.\d+)\.mlp\.2\."), r"resampler.\1.linear_2."),
)


def decode_image_input(item: Any) -> Image.Image:
    """Accept PIL Image, RGB numpy array, file path, raw bytes, or base64 / data-URL string."""
    if isinstance(item, Image.Image):
        return item.convert("RGB")
    if isinstance(item, np.ndarray):
        arr = item
        if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[2] not in (1, 3, 4):
            arr = np.transpose(arr, (1, 2, 0))
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8, copy=False)
        return Image.fromarray(arr).convert("RGB")
    if isinstance(item, (bytes, bytearray, memoryview)):
        return Image.open(io.BytesIO(bytes(item))).convert("RGB")
    if isinstance(item, Path):
        return Image.open(item).convert("RGB")
    if isinstance(item, str):
        s = item.strip()
        if s.startswith("data:"):
            _, _, payload = s.partition(",")
            return Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
        if len(s) < 512 and Path(s).is_file():
            return Image.open(s).convert("RGB")
        return Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB")
    raise TypeError(f"Unsupported image input type: {type(item)!r}")


# =============================================================================
# 1. Pure-Pillow / NumPy MiniCPM-o 5.5 Image Preprocessor
# =============================================================================


class MiniCPMImagePreprocessor:
    """Exact replica of ``MiniCPMVImageProcessor`` for MiniCPM-o 5.5 (16x / 4x)."""

    def __init__(
        self,
        *,
        patch_size: int = 14,
        scale_resolution: int = 448,
        max_slice_nums: int = 9,
        slice_mode: bool = True,
        downsample_mode: str = "16x",
        norm_mean: Sequence[float] = (0.5, 0.5, 0.5),
        norm_std: Sequence[float] = (0.5, 0.5, 0.5),
    ) -> None:
        self.patch_size = int(patch_size)
        self.scale_resolution = int(scale_resolution)
        self.max_slice_nums = int(max_slice_nums)
        self.slice_mode = bool(slice_mode)
        self.downsample_mode = str(downsample_mode or "16x")
        self.size_divisor = self.patch_size * 4
        self.mean = np.asarray(norm_mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(norm_std, dtype=np.float32).reshape(3, 1, 1)

    @staticmethod
    def ensure_divide(length: float, divisor: int) -> int:
        return max(int(round(length / divisor)) * divisor, divisor)

    def find_best_resize(
        self, original_size: tuple[int, int], scale_resolution: int, allow_upscale: bool = False
    ) -> tuple[int, int]:
        width, height = original_size
        if (width * height > scale_resolution * scale_resolution) or allow_upscale:
            r = width / max(height, 1)
            height = max(1, int(scale_resolution / math.sqrt(r)))
            width = max(1, int(height * r))
        best_width = self.ensure_divide(width, self.size_divisor)
        best_height = self.ensure_divide(height, self.size_divisor)
        return best_width, best_height

    def get_sliced_grid(
        self, image_size: tuple[int, int], max_slice_nums: int, never_split: bool = False
    ) -> list[int] | None:
        original_width, original_height = image_size
        log_ratio = math.log(max(original_width, 1) / max(original_height, 1))
        ratio = (original_width * original_height) / float(self.scale_resolution * self.scale_resolution)
        multiple = min(math.ceil(ratio), max_slice_nums)
        if multiple <= 1 or never_split:
            return None
        candidates: list[list[int]] = []
        for n in (multiple - 1, multiple, multiple + 1):
            if n <= 1 or n > max_slice_nums:
                continue
            for m in range(1, n + 1):
                if n % m == 0:
                    candidates.append([m, n // m])
        best_grid = [1, 1]
        min_err = float("inf")
        for grid in candidates:
            err = abs(log_ratio - math.log(grid[0] / grid[1]))
            if err < min_err:
                best_grid = grid
                min_err = err
        return best_grid

    def get_refine_size(
        self, original_size: tuple[int, int], grid: list[int], scale_resolution: int, allow_upscale: bool = True
    ) -> tuple[int, int]:
        width, height = original_size
        gx, gy = grid
        refine_w = self.ensure_divide(width, gx)
        refine_h = self.ensure_divide(height, gy)
        best_gw, best_gh = self.find_best_resize((refine_w / gx, refine_h / gy), scale_resolution, allow_upscale=allow_upscale)
        return best_gw * gx, best_gh * gy

    @staticmethod
    def _split_to_patches(image: Image.Image, grid: list[int]) -> list[list[Image.Image]]:
        width, height = image.size
        gx = int(width // grid[0])
        gy = int(height // grid[1])
        rows: list[list[Image.Image]] = []
        for y in range(0, height, gy):
            row: list[Image.Image] = []
            for x in range(0, width, gx):
                row.append(image.crop((x, y, x + gx, y + gy)))
            rows.append(row)
        return rows

    def slice_image(
        self, image: Image.Image, *, max_slice_nums: int | None = None
    ) -> tuple[list[Image.Image], tuple[int, int]]:
        """Return ``(slices_in_order, (grid_rows, grid_cols))`` where index 0 is the thumbnail."""
        max_s = self.max_slice_nums if max_slice_nums is None else max(1, int(max_slice_nums))
        img = image.convert("RGB")
        if not self.slice_mode:
            best = self.find_best_resize(img.size, self.scale_resolution, allow_upscale=True)
            return [img.resize(best, resample=Image.Resampling.BICUBIC)], (0, 0)

        best_grid = self.get_sliced_grid(img.size, max_s, never_split=(max_s <= 1))
        if best_grid is None:
            best_size = self.find_best_resize(img.size, self.scale_resolution, allow_upscale=True)
            return [img.resize(best_size, resample=Image.Resampling.BICUBIC)], (0, 0)

        best_resize = self.find_best_resize(img.size, self.scale_resolution, allow_upscale=False)
        source_img = img.resize(best_resize, resample=Image.Resampling.BICUBIC)
        refine_size = self.get_refine_size(img.size, best_grid, self.scale_resolution, allow_upscale=True)
        refine_img = img.resize(refine_size, resample=Image.Resampling.BICUBIC)
        patches = self._split_to_patches(refine_img, best_grid)
        out = [source_img]
        for r in patches:
            out.extend(r)
        # best_grid is [cols, rows] in MiniCPM convention -> return (rows, cols)
        return out, (int(best_grid[1]), int(best_grid[0]))

    def image_to_patch_strip(self, img: Image.Image) -> tuple[torch.Tensor, tuple[int, int]]:
        """Normalize ``img`` and fold into ``(3, patch_size, H_p * W_p * patch_size)`` + ``(H_p, W_p)``."""
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0  # [H, W, 3]
        chw = np.transpose(arr, (2, 0, 1))
        chw = (chw - self.mean) / self.std
        t = torch.from_numpy(np.ascontiguousarray(chw))
        p = self.patch_size
        h_p = t.shape[1] // p
        w_p = t.shape[2] // p
        # Unfold into non-overlapping p x p patches laid out left-to-right into a single strip of height p
        patches = F.unfold(t.unsqueeze(0), (p, p), stride=(p, p)).squeeze(0)  # [3*p*p, h_p*w_p]
        patches = patches.reshape(3, p, p, h_p * w_p).permute(0, 1, 3, 2).reshape(3, p, h_p * w_p * p).contiguous()
        return patches, (h_p, w_p)

    def preprocess_frame(
        self, frame: Any, *, max_slice_nums: int = 1
    ) -> tuple[list[torch.Tensor], torch.Tensor, tuple[int, int]]:
        """Preprocess one frame -> ``(pixel_strips, tgt_sizes [N, 2], (grid_rows, grid_cols))``."""
        img = decode_image_input(frame)
        slices, grid_rc = self.slice_image(img, max_slice_nums=max_slice_nums)
        strips: list[torch.Tensor] = []
        sizes: list[tuple[int, int]] = []
        for s in slices:
            strip, hw = self.image_to_patch_strip(s)
            strips.append(strip)
            sizes.append(hw)
        return strips, torch.tensor(sizes, dtype=torch.int32), grid_rc


# =============================================================================
# 2. Pure-PyTorch MiniCPMV4_7VisionModel + WindowMergeBlock + DownsampleMLP
# =============================================================================


def _get_vision_nearest_position_ids(target_sizes: torch.Tensor, num_patches_per_side: int) -> torch.Tensor:
    """Exact bucketed nearest-neighbor 2D ViT position IDs matching HF ``MiniCPMV4_7VisionEmbeddings``."""
    device = target_sizes.device
    boundaries = torch.arange(
        1.0 / num_patches_per_side, 1.0, 1.0 / num_patches_per_side, device=device, dtype=torch.float32
    )
    parts: list[torch.Tensor] = []
    for h_raw, w_raw in target_sizes.tolist():
        h = int(h_raw)
        w = int(w_raw)
        frac_h = torch.clamp(torch.arange(h, device=device, dtype=torch.float32) / float(h), max=1.0 - 1e-6)
        frac_w = torch.clamp(torch.arange(w, device=device, dtype=torch.float32) / float(w), max=1.0 - 1e-6)
        bh = torch.bucketize(frac_h, boundaries, right=True)
        bw = torch.bucketize(frac_w, boundaries, right=True)
        pid = (bh[:, None] * num_patches_per_side + bw[None, :]).reshape(-1)
        parts.append(pid)
    return torch.cat(parts, dim=0).to(torch.long)


def _window_attention_layout(
    tgt_sizes: torch.Tensor, window_kernel: tuple[int, int] = (2, 2)
) -> tuple[torch.Tensor, list[int]]:
    """Build patch permutation index grouping each image into ``(wh, ww)`` windows."""
    wh, ww = window_kernel
    device = tgt_sizes.device
    indices: list[torch.Tensor] = []
    lengths: list[int] = []
    offset = 0
    kr = torch.arange(wh, device=device)
    kc = torch.arange(ww, device=device)
    for h_raw, w_raw in tgt_sizes.tolist():
        h, w = int(h_raw), int(w_raw)
        wr = (h + wh - 1) // wh
        wc = (w + ww - 1) // ww
        pr = (torch.arange(wr, device=device) * wh)[:, None, None, None] + kr[None, None, :, None]
        pc = (torch.arange(wc, device=device) * ww)[None, :, None, None] + kc[None, None, None, :]
        valid = (pr < h) & (pc < w)
        pidx = offset + pr * w + pc
        indices.append(pidx[valid])
        win_lens = valid.sum(dim=(2, 3)).reshape(-1).tolist()
        lengths.extend(int(x) for x in win_lens)
        offset += h * w
    return torch.cat(indices, dim=0), lengths


class _VisionAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(hidden_size) // self.num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor, seg_lengths: list[int]) -> torch.Tensor:
        """``hidden_states``: ``(1, N, D)`` packed across segments in ``seg_lengths``."""
        b, n, d = hidden_states.shape
        q = self.q_proj(hidden_states).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)

        if len(seg_lengths) == 1:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        elif len(set(seg_lengths)) == 1:
            # Uniform window size (e.g. 2x2=4 tokens per window): batched single SDPA call!
            seg = seg_lengths[0]
            num_seg = len(seg_lengths)
            qb = q.reshape(b, self.num_heads, num_seg, seg, self.head_dim).permute(0, 2, 1, 3, 4).reshape(b * num_seg, self.num_heads, seg, self.head_dim)
            kb = k.reshape(b, self.num_heads, num_seg, seg, self.head_dim).permute(0, 2, 1, 3, 4).reshape(b * num_seg, self.num_heads, seg, self.head_dim)
            vb = v.reshape(b, self.num_heads, num_seg, seg, self.head_dim).permute(0, 2, 1, 3, 4).reshape(b * num_seg, self.num_heads, seg, self.head_dim)
            ob = F.scaled_dot_product_attention(qb, kb, vb, is_causal=False)
            out = ob.reshape(b, num_seg, self.num_heads, seg, self.head_dim).permute(0, 2, 1, 3, 4).reshape(b, self.num_heads, n, self.head_dim)
        else:
            qs = torch.split(q, seg_lengths, dim=2)
            ks = torch.split(k, seg_lengths, dim=2)
            vs = torch.split(v, seg_lengths, dim=2)
            out = torch.cat(
                [F.scaled_dot_product_attention(qi, ki, vi, is_causal=False) for qi, ki, vi in zip(qs, ks, vs)],
                dim=2,
            )
        out = out.transpose(1, 2).reshape(b, n, d).contiguous()
        return self.out_proj(out)


class _VisionMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class _VisionEncoderLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, num_heads: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(hidden_size, eps=eps)
        self.self_attn = _VisionAttention(hidden_size, num_heads)
        self.layer_norm2 = nn.LayerNorm(hidden_size, eps=eps)
        self.mlp = _VisionMLP(hidden_size, intermediate_size)

    def forward(self, hidden_states: torch.Tensor, seg_lengths: list[int]) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(self.layer_norm1(hidden_states), seg_lengths)
        hidden_states = hidden_states + self.mlp(self.layer_norm2(hidden_states))
        return hidden_states


class _VisionEmbeddings(nn.Module):
    def __init__(self, hidden_size: int, image_size: int, patch_size: int, num_channels: int = 3) -> None:
        super().__init__()
        self.embed_dim = int(hidden_size)
        self.image_size = int(image_size)
        self.patch_size = int(patch_size)
        self.num_patches_per_side = self.image_size // self.patch_size
        self.patch_embedding = nn.Conv2d(
            num_channels, self.embed_dim, kernel_size=self.patch_size, stride=self.patch_size, padding=0
        )
        self.position_embedding = nn.Embedding(self.num_patches_per_side**2, self.embed_dim)

    def forward(self, pixel_values: torch.Tensor, target_sizes: torch.Tensor) -> torch.Tensor:
        patch_embeds = self.patch_embedding(pixel_values)  # [1, D, 1, N]
        embeddings = patch_embeds.flatten(2).transpose(1, 2)  # [1, N, D]
        pos_ids = _get_vision_nearest_position_ids(target_sizes, self.num_patches_per_side).to(
            self.position_embedding.weight.device
        )
        return embeddings + self.position_embedding(pos_ids).unsqueeze(0)


class _ViTWindowAttentionMerger(nn.Module):
    """Inline 2×2 windowed attention + 4→1 patch merger inserted after ViT layer 6."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        window_kernel_size: tuple[int, int] = (2, 2),
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.window_kernel_size = (int(window_kernel_size[0]), int(window_kernel_size[1]))
        win_area = self.window_kernel_size[0] * self.window_kernel_size[1]
        self.layer_norm1 = nn.LayerNorm(hidden_size, eps=eps)
        self.self_attn = _VisionAttention(hidden_size, num_heads)
        self.pre_norm = nn.LayerNorm(hidden_size * win_area, eps=eps)
        self.linear_1 = nn.Linear(hidden_size * win_area, intermediate_size * win_area, bias=True)
        self.linear_2 = nn.Linear(intermediate_size * win_area, hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor, target_sizes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        wh, ww = self.window_kernel_size
        win_area = wh * ww
        win_idx, win_lens = _window_attention_layout(target_sizes, (wh, ww))
        win_idx = win_idx.to(hidden_states.device)

        residual = hidden_states[:, win_idx, :]
        normed = self.layer_norm1(hidden_states)[:, win_idx, :]
        attended = self.self_attn(normed, win_lens)
        merged_in = residual + attended  # [1, N, D] in window order

        embed_dim = merged_in.shape[-1]
        patches = merged_in.reshape(-1, win_area, embed_dim)
        flat = patches.flatten(1)
        patch_res = patches.mean(dim=1)
        out = self.linear_2(F.gelu(self.linear_1(self.pre_norm(flat)), approximate="tanh")) + patch_res
        new_sizes = torch.stack((target_sizes[:, 0] // wh, target_sizes[:, 1] // ww), dim=1)
        return out.unsqueeze(0), new_sizes


class _DownsampleMLP(nn.Module):
    def __init__(self, hidden_size: int, output_size: int, merge_kernel: tuple[int, int] = (2, 2)) -> None:
        super().__init__()
        merged = hidden_size * merge_kernel[0] * merge_kernel[1]
        self.pre_norm = nn.LayerNorm(merged, eps=1e-6)
        self.linear_1 = nn.Linear(merged, merged, bias=True)
        self.linear_2 = nn.Linear(merged, output_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.gelu(self.linear_1(self.pre_norm(x))))


class _CanvasResampler(nn.Module):
    def __init__(
        self,
        vision_hidden_size: int,
        llm_hidden_size: int,
        merge_kernel_size: tuple[int, int] = (2, 2),
        merger_times: int = 1,
    ) -> None:
        super().__init__()
        self.merge_kernel_size = (int(merge_kernel_size[0]), int(merge_kernel_size[1]))
        self.merger_times = int(merger_times)
        mlps = [_DownsampleMLP(vision_hidden_size, vision_hidden_size, self.merge_kernel_size) for _ in range(self.merger_times - 1)]
        mlps.append(_DownsampleMLP(vision_hidden_size, llm_hidden_size, self.merge_kernel_size))
        self.mlp = nn.ModuleList(mlps)

    def forward(self, hidden_states: torch.Tensor, target_sizes: torch.Tensor) -> list[torch.Tensor]:
        mh, mw = self.merge_kernel_size
        cur_sizes = [(int(h), int(w)) for h, w in target_sizes.tolist()]
        cur_hidden = hidden_states[0]
        for i in range(self.merger_times):
            merged_inputs: list[torch.Tensor] = []
            next_sizes: list[tuple[int, int]] = []
            start = 0
            dim = cur_hidden.shape[-1]
            for h, w in cur_sizes:
                if h % mh != 0 or w % mw != 0:
                    raise ValueError(f"Patch grid ({h}, {w}) not divisible by merge kernel {(mh, mw)}")
                n = h * w
                nh, nw = h // mh, w // mw
                merged_inputs.append(
                    cur_hidden[start : start + n]
                    .view(nh, mh, nw, mw, dim)
                    .permute(0, 2, 1, 3, 4)
                    .reshape(nh * nw, mh * mw * dim)
                )
                next_sizes.append((nh, nw))
                start += n
            cur_hidden = self.mlp[i](torch.cat(merged_inputs, dim=0))
            cur_sizes = next_sizes
        split_sizes = [h * w for h, w in cur_sizes]
        return list(torch.split(cur_hidden, split_sizes, dim=0))


class MiniCPMVisionTower(nn.Module):
    """Complete MiniCPM-o 5.5 Vision tower (`vpm.*` + `resampler.*`)."""

    def __init__(
        self,
        *,
        vision_hidden_size: int = 1152,
        vision_intermediate_size: int = 4304,
        vision_num_heads: int = 16,
        vision_num_layers: int = 27,
        image_size: int = 980,
        patch_size: int = 14,
        layer_norm_eps: float = 1e-6,
        insert_layer_id: int = 6,
        window_kernel_size: tuple[int, int] = (2, 2),
        downsample_mode: str = "16x",
        llm_hidden_size: int = 2048,
        merge_kernel_size: tuple[int, int] = (2, 2),
        merger_times: int = 1,
        scale_resolution: int = 448,
        max_slice_nums: int = 9,
        norm_mean: Sequence[float] = (0.5, 0.5, 0.5),
        norm_std: Sequence[float] = (0.5, 0.5, 0.5),
    ) -> None:
        super().__init__()
        self.insert_layer_id = int(insert_layer_id)
        self.downsample_mode = str(downsample_mode or "16x")
        self.patch_size = int(patch_size)
        self.preprocessor = MiniCPMImagePreprocessor(
            patch_size=patch_size,
            scale_resolution=scale_resolution,
            max_slice_nums=max_slice_nums,
            downsample_mode=self.downsample_mode,
            norm_mean=norm_mean,
            norm_std=norm_std,
        )

        # Match upstream HF checkpoint key hierarchy: vpm.* and resampler.*
        self.vpm = nn.Module()
        self.vpm.embeddings = _VisionEmbeddings(vision_hidden_size, image_size, patch_size)
        self.vpm.encoder = nn.Module()
        self.vpm.encoder.layers = nn.ModuleList(
            [
                _VisionEncoderLayer(vision_hidden_size, vision_intermediate_size, vision_num_heads, eps=layer_norm_eps)
                for _ in range(vision_num_layers)
            ]
        )
        self.vpm.post_layernorm = nn.LayerNorm(vision_hidden_size, eps=layer_norm_eps)
        self.vpm.vit_merger = _ViTWindowAttentionMerger(
            vision_hidden_size, vision_intermediate_size, vision_num_heads, window_kernel_size, eps=layer_norm_eps
        )
        self.resampler = _CanvasResampler(vision_hidden_size, llm_hidden_size, merge_kernel_size, merger_times)

    @classmethod
    def from_weights(
        cls,
        raw: dict[str, torch.Tensor],
        cfg: dict[str, Any],
        *,
        device: torch.device,
        dtype: torch.dtype,
        preprocessor_cfg: dict[str, Any] | None = None,
    ) -> "MiniCPMVisionTower":
        vcfg = dict(cfg.get("vision_config") or {})
        scfg = dict(cfg.get("slice_config") or {})
        pcfg = dict(preprocessor_cfg or {})

        n_layers = int(vcfg.get("num_hidden_layers", 27))
        if bool(cfg.get("drop_vision_last_layer", False)):
            n_layers = max(1, n_layers - 1)
        win_k = vcfg.get("window_kernel_size") or [2, 2]
        mk = cfg.get("merge_kernel_size") or [2, 2]
        tower = cls(
            vision_hidden_size=int(vcfg.get("hidden_size", 1152)),
            vision_intermediate_size=int(vcfg.get("intermediate_size", 4304)),
            vision_num_heads=int(vcfg.get("num_attention_heads", 16)),
            vision_num_layers=n_layers,
            image_size=int(vcfg.get("image_size", 980)),
            patch_size=int(vcfg.get("patch_size", 14)),
            layer_norm_eps=float(vcfg.get("layer_norm_eps", 1e-6)),
            insert_layer_id=int(cfg.get("insert_layer_id", vcfg.get("insert_layer_id", 6))),
            window_kernel_size=(int(win_k[0]), int(win_k[1])),
            downsample_mode=str(cfg.get("downsample_mode", "16x") or "16x"),
            llm_hidden_size=int(cfg.get("hidden_size", 2048)),
            merge_kernel_size=(int(mk[0]), int(mk[1])),
            merger_times=int(cfg.get("merger_times") or 1),
            scale_resolution=int(pcfg.get("scale_resolution", scfg.get("scale_resolution", 448))),
            max_slice_nums=int(pcfg.get("max_slice_nums", scfg.get("max_slice_nums", 9))),
            norm_mean=tuple(pcfg.get("norm_mean", (0.5, 0.5, 0.5))),
            norm_std=tuple(pcfg.get("norm_std", (0.5, 0.5, 0.5))),
        )

        # Pop and normalize vpm.* / vit_merger.* / resampler.* tensors from raw dict
        sd: dict[str, torch.Tensor] = {}
        for k in list(raw.keys()):
            if not (k.startswith("vpm.") or k.startswith("resampler.") or k.startswith("vit_merger.")):
                continue
            val = raw.pop(k)
            nk = k
            if nk.startswith(("vit_merger.mlp.", "vit_merger.layer_norm2.", "vpm.vit_merger.mlp.", "vpm.vit_merger.layer_norm2.")):
                continue
            if nk.startswith("vit_merger."):
                nk = "vpm." + nk
            for pat, rep in _RESAMPLER_RENAMES:
                nk = pat.sub(rep, nk)
            sd[nk] = val.to(device=device, dtype=dtype)

        tower.to(device=device, dtype=dtype)
        tower.load_state_dict(sd, strict=True)
        tower.eval()
        return tower

    @torch.inference_mode()
    def encode_strips(
        self,
        pixel_strips: Sequence[torch.Tensor],
        tgt_sizes: torch.Tensor,
        *,
        use_vit_merger: bool | None = None,
    ) -> list[torch.Tensor]:
        """Encode list of ``(3, P, N_i*P)`` strips -> list of ``(tokens_i, llm_hidden_size)`` tensors."""
        if not pixel_strips:
            return []
        dev = self.vpm.embeddings.patch_embedding.weight.device
        dt = self.vpm.embeddings.patch_embedding.weight.dtype
        all_pixels = torch.cat([s.to(device=dev, dtype=dt) for s in pixel_strips], dim=-1).unsqueeze(0)
        sizes = tgt_sizes.to(device=dev, dtype=torch.int32)
        hidden = self.vpm.embeddings(all_pixels, sizes)

        seg_lengths = [int(h * w) for h, w in sizes.tolist()]
        do_merge = (self.downsample_mode != "4x") if use_vit_merger is None else bool(use_vit_merger)
        for idx, layer in enumerate(self.vpm.encoder.layers):
            hidden = layer(hidden, seg_lengths)
            if do_merge and idx == self.insert_layer_id:
                hidden, sizes = self.vpm.vit_merger(hidden, sizes)
                seg_lengths = [int(h * w) for h, w in sizes.tolist()]
        hidden = self.vpm.post_layernorm(hidden)
        return self.resampler(hidden, sizes)

    @torch.inference_mode()
    def encode_frame(
        self, frame: Any, *, max_slice_nums: int = 1
    ) -> tuple[list[torch.Tensor], torch.Tensor, tuple[int, int]]:
        """Preprocess and encode one frame -> ``(slice_embeds, vit_tgt_sizes, (grid_rows, grid_cols))``."""
        strips, tgt_sizes, grid_rc = self.preprocessor.preprocess_frame(frame, max_slice_nums=max_slice_nums)
        embeds = self.encode_strips(strips, tgt_sizes)
        return embeds, tgt_sizes, grid_rc


# =============================================================================
# 3. Canvas 3D M-RoPE incremental streaming positions
# =============================================================================


def compute_llm_grid(n_tokens: int, vision_grid_height: int, vision_grid_width: int) -> tuple[int, int]:
    if n_tokens <= 0 or vision_grid_height <= 0 or vision_grid_width <= 0:
        return 0, 0
    vit_total = vision_grid_height * vision_grid_width
    if vit_total == n_tokens:
        return vision_grid_height, vision_grid_width
    if vit_total < n_tokens:
        return 0, 0
    factor = int(round(math.sqrt(vit_total / n_tokens)))
    if factor > 0 and vision_grid_height % factor == 0 and vision_grid_width % factor == 0:
        h, w = vision_grid_height // factor, vision_grid_width // factor
        if h * w == n_tokens:
            return h, w
    ratio = vision_grid_height / vision_grid_width
    w = max(1, int(round(math.sqrt(n_tokens / ratio))))
    h = n_tokens // w
    if h * w == n_tokens and h > 0:
        return h, w
    return 0, 0


class CanvasImageSpec:
    """Layout spec of one image group (`<image>thumb</image>[<slice>...</slice>...]` with optional row `\\n`)."""

    __slots__ = ("thumb_tokens", "thumb_grid", "rows", "cols", "slice_tokens", "slice_grid", "row_sep_len")

    def __init__(
        self,
        thumb_tokens: int,
        thumb_grid: tuple[int, int],
        rows: int = 0,
        cols: int = 0,
        slice_tokens: int = 0,
        slice_grid: tuple[int, int] = (0, 0),
        row_sep_len: int = 1,
    ) -> None:
        self.thumb_tokens = int(thumb_tokens)
        self.thumb_grid = (int(thumb_grid[0]), int(thumb_grid[1]))
        self.rows = int(rows)
        self.cols = int(cols)
        self.slice_tokens = int(slice_tokens)
        self.slice_grid = (int(slice_grid[0]), int(slice_grid[1]))
        self.row_sep_len = int(row_sep_len)

    @property
    def num_slices(self) -> int:
        return self.rows * self.cols

    @property
    def num_tokens(self) -> int:
        n = 1 + self.thumb_tokens + 1
        if self.num_slices:
            n += self.num_slices * (1 + self.slice_tokens + 1)
            n += (self.rows - 1) * self.row_sep_len
        return n


class CanvasStreamPositions:
    """Incremental forward-only Canvas M-RoPE position emitter returning ``(4, L)`` = ``[text, T, H, W]``."""

    def __init__(self, device: torch.device | str | None = None) -> None:
        self.device = device
        self.pos = 0
        self.text_pos = 0

    def reset(self) -> None:
        self.pos = 0
        self.text_pos = 0

    def text(self, length: int) -> torch.Tensor:
        out = torch.zeros(4, length, dtype=torch.long, device=self.device)
        if length <= 0:
            return out
        out[0] = torch.arange(self.text_pos, self.text_pos + length, dtype=torch.long, device=self.device)
        self.text_pos += length
        span = torch.arange(self.pos, self.pos + length, dtype=torch.long, device=self.device)
        out[1:] = span.unsqueeze(0).expand(3, -1)
        self.pos += length
        return out

    def image(self, spec: CanvasImageSpec) -> torch.Tensor:
        total = spec.num_tokens
        out = torch.zeros(4, total, dtype=torch.long, device=self.device)
        out[0] = torch.arange(self.text_pos, self.text_pos + total, dtype=torch.long, device=self.device)
        self.text_pos += total

        base = self.pos
        halo_lo = max(base - 1, 0)
        llm_th, llm_tw = spec.thumb_grid
        rows, cols = spec.rows, spec.cols
        sh, sw = spec.slice_grid
        has_slices = spec.num_slices > 0
        canvas_h = rows * sh if has_slices else max(llm_th, 1)
        canvas_w = cols * sw if has_slices else max(llm_tw, 1)

        out[1:] = base
        cur = 0
        # <image>
        out[2, cur] = halo_lo
        out[3, cur] = halo_lo
        cur += 1

        # thumbnail tokens
        n_thumb = spec.thumb_tokens
        if llm_th > 0 and llm_tw > 0 and llm_th * llm_tw == n_thumb:
            if has_slices and canvas_h > 0 and canvas_w > 0:
                hc = torch.linspace(0, canvas_h - 1, llm_th, device=self.device).round().long()
                wc = torch.linspace(0, canvas_w - 1, llm_tw, device=self.device).round().long()
            else:
                hc = torch.arange(llm_th, device=self.device, dtype=torch.long)
                wc = torch.arange(llm_tw, device=self.device, dtype=torch.long)
            out[2, cur : cur + n_thumb] = hc.view(-1, 1).expand(-1, llm_tw).reshape(-1) + base
            out[3, cur : cur + n_thumb] = wc.view(1, -1).expand(llm_th, -1).reshape(-1) + base
        else:
            fb = torch.arange(n_thumb, device=self.device, dtype=torch.long) + base
            out[1:, cur : cur + n_thumb] = fb.unsqueeze(0).expand(3, -1)
        cur += n_thumb

        # </image>
        out[2, cur] = base + canvas_h
        out[3, cur] = base + canvas_w
        cur += 1

        if has_slices:
            n_s = spec.slice_tokens
            for k in range(spec.num_slices):
                gr, gc = k // cols, k % cols
                h_off, w_off = gr * sh, gc * sw
                # <slice>
                out[2, cur] = base + h_off
                out[3, cur] = base + w_off
                cur += 1
                if sh > 0 and sw > 0 and sh * sw == n_s:
                    hi = torch.arange(sh, device=self.device, dtype=torch.long).view(-1, 1).expand(-1, sw).reshape(-1)
                    wi = torch.arange(sw, device=self.device, dtype=torch.long).view(1, -1).expand(sh, -1).reshape(-1)
                    out[2, cur : cur + n_s] = hi + h_off + base
                    out[3, cur : cur + n_s] = wi + w_off + base
                else:
                    fb = torch.arange(n_s, device=self.device, dtype=torch.long) + base
                    out[1:, cur : cur + n_s] = fb.unsqueeze(0).expand(3, -1)
                cur += n_s
                # </slice>
                out[2, cur] = base + h_off + (sh - 1 if sh > 0 else 0)
                out[3, cur] = base + w_off + (sw - 1 if sw > 0 else 0)
                cur += 1
                if gc == cols - 1 and gr < rows - 1 and spec.row_sep_len > 0:
                    out[2, cur : cur + spec.row_sep_len] = base + (gr + 1) * sh - 1
                    out[3, cur : cur + spec.row_sep_len] = base + cols * sw
                    cur += spec.row_sep_len

        self.pos = base + max(canvas_h, canvas_w) + 1
        return out


__all__ = [
    "CanvasImageSpec",
    "CanvasStreamPositions",
    "MiniCPMImagePreprocessor",
    "MiniCPMVisionTower",
    "compute_llm_grid",
    "decode_image_input",
]
