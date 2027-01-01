"""Zero-`transformers` native `h3-serve` runner for Baidu Unlimited-SVG (`h3_app.serve.models.unlimited_svg`).

Implements `baidu/Unlimited-SVG` (DeepSeek-OCR / DeepSeek-V2 MHA + MoE + DeepEncoder SAM-ViT-B + CLIP-L/14)
natively on PyTorch + `h3-serve` kernels:
- Pure-PyTorch DeepEncoder (`sam_model` + `vision_model` + `projector` + `image_newline` / `view_seperator`)
  with exact upstream checkpoint key layout and zero `transformers==4.46.3` pin.
- Native DeepSeek-V2 12-layer decoder (1 dense + 11 MoE layers, 64 routed experts top-6 + 2 shared experts)
  with exact DeepSeek-V2 interleaved-to-half RoPE, `PagedKVPool` + `paged_gqa_decode`, and batched-expert MoE.
- Direct `tokenizers.Tokenizer` loading from `tokenizer.json`.
- Live incremental SVG preview + SSE streaming progress (`POST /v1/vision/svg`).
- `<0.5s` pinned-RAM `/sleep` & `/wake_up` via `PinnedBulkLoader` / pinned CPU offload.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import io
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator, Optional, Tuple, Type

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from h3_app.serve.cuda_graphs import TokenForward, TokenGraphs
from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.kernels import (
    bf16_moe_forward,
    fused_silu_mul,
    paged_gqa_decode,
    paged_kv_write_decode,
    paged_kv_write_prefill,
    qwen3_rms_norm as rms_norm,
)
from h3_app.serve.memory import PagedKVPool
from h3_app.serve.kernels.norm_rope import can_use_triton
from h3_app.serve.kernels.paged_attn import supports_paged_decode_graph
from h3_app.serve.models._common import (
    cuda_sync,
    cuda_sync_and_empty_cache,
    load_hf_tokenizer,
    offload_module_to_pinned_cpu,
    offload_tensor_refs_to_pinned_cpu,
    restore_module_to_device,
    restore_tensor_refs_to_device,
)
from h3_app.unlimited_svg import (
    CANVAS_SIZE,
    MAX_NEW_TOKENS,
    UNLIMITED_SVG_ID,
    build_live_svg_preview,
    extract_and_validate_svg,
    flatten_alpha,
)

DEFAULT_UNLIMITED_SVG_MODEL_ID = UNLIMITED_SVG_ID
IMAGE_TOKEN_ID = 128815
DEFAULT_MAX_CONTEXT_TOKENS = 32768


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnlimitedSVGConfig:
    vocab_size: int = 129280
    hidden_size: int = 1280
    intermediate_size: int = 6848
    moe_intermediate_size: int = 896
    num_hidden_layers: int = 12
    num_attention_heads: int = 10
    num_key_value_heads: int = 10
    first_k_dense_replace: int = 1
    n_routed_experts: int = 64
    n_shared_experts: int = 2
    num_experts_per_tok: int = 6
    routed_scaling_factor: float = 1.0
    norm_topk_prob: bool = False
    scoring_func: str = "softmax"
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    bos_token_id: int = 0
    eos_token_id: int = 1
    image_token_id: int = IMAGE_TOKEN_ID
    use_mla: bool = False
    # Vision config
    sam_img_size: int = 1024
    sam_patch_size: int = 16
    sam_embed_dim: int = 768
    sam_depth: int = 12
    sam_num_heads: int = 12
    sam_out_chans: int = 256
    sam_window_size: int = 14
    sam_global_attn_indexes: tuple[int, ...] = (2, 5, 8, 11)
    clip_num_layers: int = 24
    clip_hidden_size: int = 1024
    clip_num_heads: int = 16
    clip_ffn_hidden_size: int = 4096
    clip_image_size: int = 224
    clip_patch_size: int = 14
    projector_input_dim: int = 2048

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> "UnlimitedSVGConfig":
        lang = raw.get("language_config") or raw
        vis = raw.get("vision_config") or {}
        widths = vis.get("width") or {}
        sam = widths.get("sam_vit_b") or {}
        clip = widths.get("clip-l-14-224") or {}
        proj = raw.get("projector_config") or {}
        return cls(
            vocab_size=int(lang.get("vocab_size", raw.get("vocab_size", 129280))),
            hidden_size=int(lang.get("hidden_size", raw.get("hidden_size", 1280))),
            intermediate_size=int(lang.get("intermediate_size", raw.get("intermediate_size", 6848))),
            moe_intermediate_size=int(lang.get("moe_intermediate_size", raw.get("moe_intermediate_size", 896))),
            num_hidden_layers=int(lang.get("num_hidden_layers", raw.get("num_hidden_layers", 12))),
            num_attention_heads=int(lang.get("num_attention_heads", raw.get("num_attention_heads", 10))),
            num_key_value_heads=int(lang.get("num_key_value_heads", raw.get("num_key_value_heads", 10))),
            first_k_dense_replace=int(lang.get("first_k_dense_replace", raw.get("first_k_dense_replace", 1))),
            n_routed_experts=int(lang.get("n_routed_experts", raw.get("n_routed_experts", 64))),
            n_shared_experts=int(lang.get("n_shared_experts", raw.get("n_shared_experts", 2))),
            num_experts_per_tok=int(lang.get("num_experts_per_tok", raw.get("num_experts_per_tok", 6))),
            routed_scaling_factor=float(lang.get("routed_scaling_factor", raw.get("routed_scaling_factor", 1.0))),
            norm_topk_prob=bool(lang.get("norm_topk_prob", raw.get("norm_topk_prob", False))),
            scoring_func=str(lang.get("scoring_func", raw.get("scoring_func", "softmax"))),
            max_position_embeddings=int(lang.get("max_position_embeddings", raw.get("max_position_embeddings", 32768))),
            rms_norm_eps=float(lang.get("rms_norm_eps", raw.get("rms_norm_eps", 1e-6))),
            rope_theta=float(lang.get("rope_theta", raw.get("rope_theta", 10000.0))),
            bos_token_id=int(lang.get("bos_token_id", raw.get("bos_token_id", 0))),
            eos_token_id=int(lang.get("eos_token_id", raw.get("eos_token_id", 1))),
            use_mla=bool(lang.get("use_mla", raw.get("use_mla", False))),
            sam_img_size=int(vis.get("image_size", 1024)),
            sam_embed_dim=int(sam.get("width", 768)),
            sam_depth=int(sam.get("layers", 12)),
            sam_num_heads=int(sam.get("heads", 12)),
            sam_global_attn_indexes=tuple(int(x) for x in sam.get("global_attn_indexes", (2, 5, 8, 11))),
            clip_num_layers=int(clip.get("layers", 24)),
            clip_hidden_size=int(clip.get("width", 1024)),
            clip_num_heads=int(clip.get("heads", 16)),
            clip_ffn_hidden_size=int(clip.get("ffn_hidden_size", int(clip.get("width", 1024)) * 4)),
            clip_image_size=int(clip.get("image_size", 224)),
            clip_patch_size=int(clip.get("patch_size", 14)),
            projector_input_dim=int(proj.get("input_dim", 2048)),
        )


# ---------------------------------------------------------------------------
# Pure-PyTorch DeepEncoder (SAM ViT-B + CLIP-L/14 + Linear Projector)
# Exact key layout matching `model.sam_model.*`, `model.vision_model.*`, `model.projector.*`
# ---------------------------------------------------------------------------


def _quick_gelu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(1.702 * x)


def _get_abs_pos_clip(abs_pos: torch.Tensor, tgt_size: int) -> torch.Tensor:
    dim = abs_pos.size(-1)
    abs_pos_new = abs_pos.squeeze(0)
    cls_token, old_pos_embed = abs_pos_new[:1], abs_pos_new[1:]
    src_size = int(math.sqrt(abs_pos_new.shape[0] - 1))
    tgt_grid = int(math.sqrt(tgt_size))
    dtype = abs_pos.dtype
    if src_size != tgt_grid:
        old_pos_embed = old_pos_embed.view(1, src_size, src_size, dim).permute(0, 3, 1, 2).contiguous().float()
        new_pos_embed = F.interpolate(
            old_pos_embed,
            size=(tgt_grid, tgt_grid),
            mode="bicubic",
            antialias=True,
            align_corners=False,
        ).to(dtype)
        new_pos_embed = new_pos_embed.permute(0, 2, 3, 1).reshape(tgt_grid * tgt_grid, dim)
        return torch.cat([cls_token, new_pos_embed], dim=0).view(1, tgt_grid * tgt_grid + 1, dim)
    return abs_pos


class _CLIPVisionEmbeddings(nn.Module):
    def __init__(self, hidden_size: int = 1024, image_size: int = 224, patch_size: int = 14) -> None:
        super().__init__()
        self.embed_dim = hidden_size
        self.class_embedding = nn.Parameter(torch.zeros(hidden_size))
        self.patch_embedding = nn.Conv2d(3, hidden_size, kernel_size=patch_size, stride=patch_size, bias=False)
        self.num_positions = (image_size // patch_size) ** 2 + 1
        self.position_embedding = nn.Embedding(self.num_positions, hidden_size)
        self.register_buffer("position_ids", torch.arange(self.num_positions).expand((1, -1)), persistent=False)

    def forward(self, pixel_values: torch.Tensor, patch_embeds: Optional[torch.Tensor]) -> torch.Tensor:
        bsz = pixel_values.shape[0]
        pe = patch_embeds if patch_embeds is not None else self.patch_embedding(pixel_values)
        pe = pe.flatten(2).transpose(1, 2)
        cls = self.class_embedding.expand(bsz, 1, -1)
        emb = torch.cat([cls, pe], dim=1)
        pos = _get_abs_pos_clip(self.position_embedding(self.position_ids.long()), emb.size(1))
        return emb + pos


class _CLIPFeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(_quick_gelu(self.fc1(x)))


class _CLIPAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv_proj = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        qkv = self.qkv_proj(x).view(bsz, seqlen, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.out_proj(out.permute(0, 2, 1, 3).reshape(bsz, seqlen, -1))


class _CLIPTransformerBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, ffn_hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.self_attn = _CLIPAttention(hidden_size, num_heads)
        self.mlp = _CLIPFeedForward(hidden_size, ffn_hidden_size)
        self.layer_norm1 = nn.LayerNorm(hidden_size, eps=eps)
        self.layer_norm2 = nn.LayerNorm(hidden_size, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class _CLIPTransformer(nn.Module):
    def __init__(self, num_layers: int, hidden_size: int, num_heads: int, ffn_hidden_size: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_CLIPTransformerBlock(hidden_size, num_heads, ffn_hidden_size) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _CLIPVitModel(nn.Module):
    def __init__(self, cfg: UnlimitedSVGConfig) -> None:
        super().__init__()
        self.embeddings = _CLIPVisionEmbeddings(
            hidden_size=cfg.clip_hidden_size,
            image_size=cfg.clip_image_size,
            patch_size=cfg.clip_patch_size,
        )
        self.transformer = _CLIPTransformer(
            num_layers=cfg.clip_num_layers,
            hidden_size=cfg.clip_hidden_size,
            num_heads=cfg.clip_num_heads,
            ffn_hidden_size=cfg.clip_ffn_hidden_size,
        )
        # Note exact upstream typo `pre_layrnorm` to match checkpoint keys!
        self.pre_layrnorm = nn.LayerNorm(cfg.clip_hidden_size, eps=1e-5)

    def forward(self, x: torch.Tensor, patch_embeds: torch.Tensor) -> torch.Tensor:
        return self.transformer(self.pre_layrnorm(self.embeddings(x, patch_embeds)))


class _LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class _SAMPatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 16, in_chans: int = 3, embed_dim: int = 768) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).permute(0, 2, 3, 1)


def _get_abs_pos_sam(abs_pos: torch.Tensor, tgt_size: int) -> torch.Tensor:
    src_size = abs_pos.size(1)
    if src_size != tgt_size:
        dtype = abs_pos.dtype
        out = F.interpolate(
            abs_pos.permute(0, 3, 1, 2).float(),
            size=(tgt_size, tgt_size),
            mode="bicubic",
            antialias=True,
            align_corners=False,
        ).to(dtype)
        return out.permute(0, 2, 3, 1)
    return abs_pos


def _window_partition(x: torch.Tensor, window_size: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    bsz, h, w, c = x.shape
    pad_h = (window_size - h % window_size) % window_size
    pad_w = (window_size - w % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    hp, wp = h + pad_h, w + pad_w
    windows = (
        x.view(bsz, hp // window_size, window_size, wp // window_size, window_size, c)
        .permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .view(-1, window_size, window_size, c)
    )
    return windows, (hp, wp)


def _window_unpartition(
    windows: torch.Tensor,
    window_size: int,
    pad_hw: Tuple[int, int],
    hw: Tuple[int, int],
) -> torch.Tensor:
    hp, wp = pad_hw
    h, w = hw
    bsz = windows.shape[0] // (hp * wp // window_size // window_size)
    x = (
        windows.view(bsz, hp // window_size, wp // window_size, window_size, window_size, -1)
        .permute(0, 1, 3, 2, 4, 5)
        .contiguous()
        .view(bsz, hp, wp, -1)
    )
    if hp > h or wp > w:
        x = x[:, :h, :w, :].contiguous()
    return x


def _get_rel_pos(q_size: int, k_size: int, rel_pos: torch.Tensor) -> torch.Tensor:
    max_rel_dist = int(2 * max(q_size, k_size) - 1)
    if rel_pos.shape[0] != max_rel_dist:
        dtype = rel_pos.dtype
        rel_pos_resized = F.interpolate(
            rel_pos.float().reshape(1, rel_pos.shape[0], -1).permute(0, 2, 1),
            size=max_rel_dist,
            mode="linear",
        ).to(dtype)
        rel_pos_resized = rel_pos_resized.reshape(-1, max_rel_dist).permute(1, 0)
    else:
        rel_pos_resized = rel_pos
    q_coords = torch.arange(q_size, device=rel_pos.device)[:, None] * max(k_size / q_size, 1.0)
    k_coords = torch.arange(k_size, device=rel_pos.device)[None, :] * max(q_size / k_size, 1.0)
    rel_coords = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)
    return rel_pos_resized[rel_coords.long()]


def _add_decomposed_rel_pos(
    q: torch.Tensor,
    rel_pos_h: torch.Tensor,
    rel_pos_w: torch.Tensor,
    q_size: Tuple[int, int],
    k_size: Tuple[int, int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    qh, qw = q_size
    kh, kw = k_size
    rh = _get_rel_pos(qh, kh, rel_pos_h)
    rw = _get_rel_pos(qw, kw, rel_pos_w)
    bsz, _, dim = q.shape
    r_q = q.reshape(bsz, qh, qw, dim)
    rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, rh).unsqueeze(-1).reshape(bsz, qh * qw, kh, 1)
    rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, rw).unsqueeze(-2).reshape(bsz, qh * qw, 1, kw)
    return rel_h, rel_w


class _SAMAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, input_size: Tuple[int, int]) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.rel_pos_h = nn.Parameter(torch.zeros(2 * input_size[0] - 1, head_dim))
        self.rel_pos_w = nn.Parameter(torch.zeros(2 * input_size[1] - 1, head_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, h, w, _ = x.shape
        qkv = self.qkv(x).reshape(bsz, h * w, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, bsz * self.num_heads, h * w, -1).unbind(0)
        rel_h, rel_w = _add_decomposed_rel_pos(q, self.rel_pos_h, self.rel_pos_w, (h, w), (h, w))
        q = q.view(bsz, self.num_heads, h * w, -1)
        k = k.view(bsz, self.num_heads, h * w, -1)
        v = v.view(bsz, self.num_heads, h * w, -1)
        rel_h = rel_h.view(bsz, self.num_heads, rel_h.size(1), rel_h.size(2), rel_h.size(3))
        rel_w = rel_w.view(bsz, self.num_heads, rel_w.size(1), rel_w.size(2), rel_w.size(3))
        attn_bias = (rel_h + rel_w).view(bsz, self.num_heads, rel_h.size(2), rel_h.size(3) * rel_w.size(4))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        out = out.view(bsz, self.num_heads, h, w, -1).permute(0, 2, 3, 1, 4).reshape(bsz, h, w, -1)
        return self.proj(out)


class _SAMMLPBlock(nn.Module):
    def __init__(self, embedding_dim: int, mlp_dim: int) -> None:
        super().__init__()
        self.lin1 = nn.Linear(embedding_dim, mlp_dim)
        self.lin2 = nn.Linear(mlp_dim, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(F.gelu(self.lin1(x)))


class _SAMBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, window_size: int, input_size: Tuple[int, int]) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _SAMAttention(
            dim,
            num_heads=num_heads,
            input_size=input_size if window_size == 0 else (window_size, window_size),
        )
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _SAMMLPBlock(dim, dim * 4)
        self.window_size = window_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        if self.window_size > 0:
            h, w = x.shape[1], x.shape[2]
            x, pad_hw = _window_partition(x, self.window_size)
        x = self.attn(x)
        if self.window_size > 0:
            x = _window_unpartition(x, self.window_size, pad_hw, (h, w))
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class _SAMImageEncoderViT(nn.Module):
    def __init__(self, cfg: UnlimitedSVGConfig) -> None:
        super().__init__()
        grid = cfg.sam_img_size // cfg.sam_patch_size
        self.patch_embed = _SAMPatchEmbed(cfg.sam_patch_size, 3, cfg.sam_embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, grid, grid, cfg.sam_embed_dim))
        self.blocks = nn.ModuleList(
            [
                _SAMBlock(
                    dim=cfg.sam_embed_dim,
                    num_heads=cfg.sam_num_heads,
                    window_size=0 if i in cfg.sam_global_attn_indexes else cfg.sam_window_size,
                    input_size=(grid, grid),
                )
                for i in range(cfg.sam_depth)
            ]
        )
        self.neck = nn.Sequential(
            nn.Conv2d(cfg.sam_embed_dim, cfg.sam_out_chans, kernel_size=1, bias=False),
            _LayerNorm2d(cfg.sam_out_chans),
            nn.Conv2d(cfg.sam_out_chans, cfg.sam_out_chans, kernel_size=3, padding=1, bias=False),
            _LayerNorm2d(cfg.sam_out_chans),
        )
        self.net_2 = nn.Conv2d(cfg.sam_out_chans, cfg.sam_out_chans * 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.net_3 = nn.Conv2d(cfg.sam_out_chans * 2, cfg.clip_hidden_size, kernel_size=3, stride=2, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = x + _get_abs_pos_sam(self.pos_embed, x.size(1))
        for blk in self.blocks:
            x = blk(x)
        x = self.neck(x.permute(0, 3, 1, 2))
        x2 = self.net_2(x)
        return self.net_3(x2)


class _LinearProjector(nn.Module):
    def __init__(self, input_dim: int, n_embed: int) -> None:
        super().__init__()
        self.layers = nn.Linear(input_dim, n_embed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class _DeepEncoderFrontend(nn.Module):
    """Combined SAM + CLIP + Linear projector + spatial markers (`image_newline`, `view_seperator`)."""

    def __init__(self, cfg: UnlimitedSVGConfig) -> None:
        super().__init__()
        self.sam_model = _SAMImageEncoderViT(cfg)
        self.vision_model = _CLIPVitModel(cfg)
        self.projector = _LinearProjector(cfg.projector_input_dim, cfg.hidden_size)
        self.image_newline = nn.Parameter(torch.zeros(cfg.hidden_size))
        self.view_seperator = nn.Parameter(torch.zeros(cfg.hidden_size))

    @torch.inference_mode()
    def encode_global_view(self, image_ori: torch.Tensor) -> torch.Tensor:
        """Encode `[1, 3, H, W]` global view into `[h*(w+1) + 1, hidden_size]` visual tokens."""
        feat_sam = self.sam_model(image_ori)
        feat_clip = self.vision_model(image_ori, feat_sam)
        feats = torch.cat((feat_clip[:, 1:], feat_sam.flatten(2).permute(0, 2, 1)), dim=-1)
        feats = self.projector(feats)  # [1, hw, hidden_size]
        _, hw, n_dim = feats.shape
        h = w = int(round(hw**0.5))
        feats = feats.view(h, w, n_dim)
        feats = torch.cat([feats, self.image_newline[None, None, :].expand(h, 1, n_dim)], dim=1)
        feats = feats.view(-1, n_dim)
        return torch.cat([feats, self.view_seperator[None, :]], dim=0)


# ---------------------------------------------------------------------------
# DeepSeek-V2 MHA + MoE Decoder Weights & Exact Interleaved-to-Half RoPE
# ---------------------------------------------------------------------------


def _build_deepseek_rope_cache(
    max_seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _apply_deepseek_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    use_mla: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DeepSeek-V2 RoPE (`LlamaAttention` NeoX half-split when `use_mla=False`, de-interleaved when `use_mla=True`).

    q, k: `[S, H, D]`; cos, sin: `[S, D]`.
    """
    s, hq, d = q.shape
    hk = k.shape[1]
    if use_mla:
        q = q.view(s, hq, d // 2, 2).transpose(2, 3).reshape(s, hq, d)
        k = k.view(s, hk, d // 2, 2).transpose(2, 3).reshape(s, hk, d)
    c = cos.unsqueeze(1)
    sn = sin.unsqueeze(1)
    half = d // 2
    q_rot = torch.cat((-q[..., half:], q[..., :half]), dim=-1)
    k_rot = torch.cat((-k[..., half:], k[..., :half]), dim=-1)
    return (q * c + q_rot * sn), (k * c + k_rot * sn)


@dataclass
class _DecoderLayerWeights:
    input_norm_w: torch.Tensor
    qkv_w: torch.Tensor
    o_w: torch.Tensor
    post_norm_w: torch.Tensor
    is_moe: bool
    # Dense MLP (layer 0): fused [gate; up] -> [2 * I, H]
    dense_gate_up_w: Optional[torch.Tensor] = None
    dense_down_w: Optional[torch.Tensor] = None
    # MoE (layers 1..11): fused [gate; up] per expert -> [E, 2 * I, H]
    router_w: Optional[torch.Tensor] = None  # [E, H]
    experts_gate_up_w: Optional[torch.Tensor] = None  # [E, 2 * I, H]
    experts_down_w: Optional[torch.Tensor] = None  # [E, H, I]
    shared_gate_up_w: Optional[torch.Tensor] = None  # [2 * I_s, H]
    shared_down_w: Optional[torch.Tensor] = None  # [H, I_s]


# ---------------------------------------------------------------------------
# UnlimitedSVGRunner (`ManagedModelRunner`)
# ---------------------------------------------------------------------------


class UnlimitedSVGRunner:
    """Native `h3-serve` runner for Baidu Unlimited-SVG (`POST /v1/vision/svg`)."""

    model_id: str = DEFAULT_UNLIMITED_SVG_MODEL_ID

    def __init__(
        self,
        cfg: UnlimitedSVGConfig,
        *,
        vision: _DeepEncoderFrontend,
        embed_tokens_w: torch.Tensor,
        layers: list[_DecoderLayerWeights],
        final_norm_w: torch.Tensor,
        lm_head_w: torch.Tensor,
        encode_fn: Callable[[str], list[int]],
        decode_fn: Callable[[list[int]], str],
        device: torch.device,
        dtype: torch.dtype,
        model_id: str = DEFAULT_UNLIMITED_SVG_MODEL_ID,
        capture_graphs: bool = True,
    ) -> None:
        self.cfg = cfg
        self.model_id = model_id
        self.device = device
        self.dtype = dtype
        self.capture_graphs = bool(capture_graphs) and supports_paged_decode_graph(
            device, cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads
        )
        self.vision = vision
        self.embed_tokens_w = embed_tokens_w
        self.layers = layers
        self.final_norm_w = final_norm_w
        self.lm_head_w = lm_head_w
        self.encode_fn = encode_fn
        self.decode_fn = decode_fn

        self.kv_pool = PagedKVPool(
            num_layers=cfg.num_hidden_layers,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            max_streams=1,
            max_context_tokens=cfg.max_position_embeddings,
            initial_pages=min(32, (cfg.max_position_embeddings + 63) // 64),
            device=device,
            dtype=dtype,
        )
        self._rope_cos, self._rope_sin = _build_deepseek_rope_cache(
            cfg.max_position_embeddings, cfg.head_dim, cfg.rope_theta, device, dtype
        )
        self._graphs = TokenGraphs(self.kv_pool, position_dtype=torch.long)
        self._splitk_o: torch.Tensor | None = None
        self._splitk_lse: torch.Tensor | None = None
        if device.type == "cuda":
            self._alloc_splitk_workspace()

        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sleeping = False
        self._active_requests = 0
        self._total_svgs = 0

        if self.capture_graphs:
            self._capture_decode_graph()

    def _alloc_splitk_workspace(self) -> None:
        shape = (1, self.cfg.num_attention_heads, 32)
        self._splitk_o = torch.empty((*shape, self.cfg.head_dim), dtype=torch.float32, device=self.device)
        self._splitk_lse = torch.empty(shape, dtype=torch.float32, device=self.device)

    def _graph_forward(self, size: int) -> TokenForward:
        shape = (size, self.cfg.num_attention_heads)
        mid_o = torch.empty((*shape, 32, self.cfg.head_dim), dtype=torch.float32, device=self.device)
        mid_lse = torch.empty((*shape, 32), dtype=torch.float32, device=self.device)
        attn_out = torch.empty((*shape, self.cfg.head_dim), dtype=self.dtype, device=self.device)
        return lambda *inputs: self._decode_forward(*inputs, workspace=(mid_o, mid_lse), attn_out_buf=attn_out)

    def _capture_decode_graph(self) -> None:
        if not self.capture_graphs:
            return
        self._graphs.capture_tokens((1,), self._graph_forward)

    @property
    def is_sleeping(self) -> bool:
        with self._state_lock:
            return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return self._active_requests

    def footprint_mib(self) -> float:
        # ~3.4B total params in BF16 (~6.8 GiB) + ~1.5 GiB paged KV + DeepEncoder workspace
        return 8.5 * 1024.0

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "active_requests": int(self._active_requests),
                "total_svgs": int(self._total_svgs),
                "kv_pages_allocated": int(self.kv_pool.num_pages),
                "decode_graph_captured": bool(self._graphs.captured),
            }

    def weight_refs(self) -> list[tuple[Any, str]]:
        refs: list[tuple[Any, str]] = [
            (self, "embed_tokens_w"),
            (self, "final_norm_w"),
            (self, "lm_head_w"),
        ]
        for layer in self.layers:
            refs.extend(
                [
                    (layer, "input_norm_w"),
                    (layer, "qkv_w"),
                    (layer, "o_w"),
                    (layer, "post_norm_w"),
                ]
            )
            if layer.is_moe:
                refs.extend(
                    [
                        (layer, "router_w"),
                        (layer, "experts_gate_up_w"),
                        (layer, "experts_down_w"),
                    ]
                )
                if layer.shared_gate_up_w is not None:
                    refs.extend(
                        [
                            (layer, "shared_gate_up_w"),
                            (layer, "shared_down_w"),
                        ]
                    )
            else:
                refs.extend(
                    [
                        (layer, "dense_gate_up_w"),
                        (layer, "dense_down_w"),
                    ]
                )
        return refs

    def sleep(self) -> None:
        with self._lock:
            if self._sleeping:
                return
            self._graphs.clear()
            self._splitk_o = None
            self._splitk_lse = None
            offload_module_to_pinned_cpu(self.vision, self.device)
            offload_tensor_refs_to_pinned_cpu(self.weight_refs(), self.device)
            self._rope_cos = self._rope_cos.to("cpu")
            self._rope_sin = self._rope_sin.to("cpu")
            self.kv_pool.drop_all()
            cuda_sync_and_empty_cache(self.device)
            with self._state_lock:
                self._sleeping = True

    def wake_up(self) -> None:
        with self._lock:
            if not self._sleeping:
                return
            restore_module_to_device(self.vision, self.device)
            restore_tensor_refs_to_device(self.weight_refs(), self.device)
            self._rope_cos = self._rope_cos.to(self.device, non_blocking=True)
            self._rope_sin = self._rope_sin.to(self.device, non_blocking=True)
            self.kv_pool.restore_initial(self.device)
            if self.device.type == "cuda":
                self._alloc_splitk_workspace()
            cuda_sync(self.device)
            if self.capture_graphs:
                self._capture_decode_graph()
            with self._state_lock:
                self._sleeping = False

    def stop(self) -> None:
        with self._lock:
            self._graphs.clear()
            self._splitk_o = None
            self._splitk_lse = None
            self.kv_pool.drop_all()
            cuda_sync_and_empty_cache(self.device)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        model_dir: str | Path,
        *,
        model_id: str = DEFAULT_UNLIMITED_SVG_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        capture_graphs: bool = True,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "UnlimitedSVGRunner":
        dev = torch.device(device)
        dt = dtype if dtype is not None else (torch.bfloat16 if dev.type == "cuda" else torch.float32)
        root = Path(model_dir).resolve()
        cfg_path = root / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing Unlimited-SVG config.json in {root}")
        cfg = UnlimitedSVGConfig.from_json(json.loads(cfg_path.read_text(encoding="utf-8")))
        encode_fn, decode_fn = load_hf_tokenizer(root)

        stamp(f"Loading Unlimited-SVG weights from {root.name} onto {dev}")
        with PinnedBulkLoader(dev) as bulk:
            tensors = bulk.load_all_from_dir(root)

        def _take(name: str) -> torch.Tensor:
            t = tensors.pop(name)
            return t.to(device=dev, dtype=dt) if t.is_floating_point() else t.to(device=dev)

        # Build DeepEncoder vision frontend
        vision = _DeepEncoderFrontend(cfg)
        vis_sd: dict[str, torch.Tensor] = {}
        for k in list(tensors.keys()):
            if k.startswith(("model.sam_model.", "model.vision_model.", "model.projector.")) or k in (
                "model.image_newline",
                "model.view_seperator",
            ):
                nk = k[len("model.") :]
                v = tensors.pop(k)
                vis_sd[nk] = v.to(device=dev, dtype=dt) if v.is_floating_point() else v.to(device=dev)
        vision.load_state_dict(vis_sd, strict=True, assign=True)
        vision.to(device=dev, dtype=dt).eval()

        # Build decoder layers
        embed_tokens_w = _take("model.embed_tokens.weight")
        final_norm_w = _take("model.norm.weight")
        lm_head_w = _take("lm_head.weight") if "lm_head.weight" in tensors else embed_tokens_w

        layers: list[_DecoderLayerWeights] = []
        for idx in range(cfg.num_hidden_layers):
            p = f"model.layers.{idx}"
            qkv_w = torch.cat(
                [
                    _take(f"{p}.self_attn.q_proj.weight"),
                    _take(f"{p}.self_attn.k_proj.weight"),
                    _take(f"{p}.self_attn.v_proj.weight"),
                ],
                dim=0,
            ).contiguous()
            is_moe = idx >= cfg.first_k_dense_replace and cfg.n_routed_experts > 0
            if not is_moe:
                dense_gu = torch.cat(
                    [_take(f"{p}.mlp.gate_proj.weight"), _take(f"{p}.mlp.up_proj.weight")],
                    dim=0,
                ).contiguous()
                layers.append(
                    _DecoderLayerWeights(
                        input_norm_w=_take(f"{p}.input_layernorm.weight"),
                        qkv_w=qkv_w,
                        o_w=_take(f"{p}.self_attn.o_proj.weight"),
                        post_norm_w=_take(f"{p}.post_attention_layernorm.weight"),
                        is_moe=False,
                        dense_gate_up_w=dense_gu,
                        dense_down_w=_take(f"{p}.mlp.down_proj.weight"),
                    )
                )
            else:
                router_w = _take(f"{p}.mlp.gate.weight")
                e_gate_up = torch.stack(
                    [
                        torch.cat(
                            [
                                _take(f"{p}.mlp.experts.{e}.gate_proj.weight"),
                                _take(f"{p}.mlp.experts.{e}.up_proj.weight"),
                            ],
                            dim=0,
                        )
                        for e in range(cfg.n_routed_experts)
                    ],
                    dim=0,
                ).contiguous()
                e_down = torch.stack(
                    [_take(f"{p}.mlp.experts.{e}.down_proj.weight") for e in range(cfg.n_routed_experts)],
                    dim=0,
                ).contiguous()
                sh_gu = (
                    torch.cat(
                        [
                            _take(f"{p}.mlp.shared_experts.gate_proj.weight"),
                            _take(f"{p}.mlp.shared_experts.up_proj.weight"),
                        ],
                        dim=0,
                    ).contiguous()
                    if cfg.n_shared_experts > 0
                    else None
                )
                sh_down = _take(f"{p}.mlp.shared_experts.down_proj.weight") if cfg.n_shared_experts > 0 else None
                layers.append(
                    _DecoderLayerWeights(
                        input_norm_w=_take(f"{p}.input_layernorm.weight"),
                        qkv_w=qkv_w,
                        o_w=_take(f"{p}.self_attn.o_proj.weight"),
                        post_norm_w=_take(f"{p}.post_attention_layernorm.weight"),
                        is_moe=True,
                        router_w=router_w,
                        experts_gate_up_w=e_gate_up,
                        experts_down_w=e_down,
                        shared_gate_up_w=sh_gu,
                        shared_down_w=sh_down,
                    )
                )
        tensors.clear()
        return cls(
            cfg,
            vision=vision,
            embed_tokens_w=embed_tokens_w,
            layers=layers,
            final_norm_w=final_norm_w,
            lm_head_w=lm_head_w,
            encode_fn=encode_fn,
            decode_fn=decode_fn,
            device=dev,
            dtype=dt,
            model_id=model_id,
            capture_graphs=capture_graphs,
        )

    # ------------------------------------------------------------------
    # Forward (Prefill + Single-Token Decode)
    # ------------------------------------------------------------------

    def _moe_ffn(self, x: torch.Tensor, layer: _DecoderLayerWeights) -> torch.Tensor:
        """Exact DeepSeek-V2 MoE FFN (`x: [T, H]`) with fused gate_up batched single-token decode."""
        n_tok, h_dim = x.shape
        assert layer.router_w is not None and layer.experts_gate_up_w is not None and layer.experts_down_w is not None

        logits = F.linear(x.float(), layer.router_w.float())
        scores = torch.sigmoid(logits) if self.cfg.scoring_func == "sigmoid" else torch.softmax(logits, dim=-1)
        topk_w, topk_idx = torch.topk(scores, k=self.cfg.num_experts_per_tok, dim=-1, sorted=False)
        if self.cfg.num_experts_per_tok > 1 and self.cfg.norm_topk_prob:
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
        topk_w = (topk_w * self.cfg.routed_scaling_factor).to(x.dtype)

        if n_tok == 1:
            moe_inter = int(layer.experts_gate_up_w.shape[1]) // 2
            if can_use_triton(x) and h_dim % 64 == 0 and moe_inter % 64 == 0:
                y = bf16_moe_forward(
                    x,
                    topk_idx.to(torch.int32),
                    topk_w,
                    layer.experts_gate_up_w,
                    layer.experts_down_w,
                    interleaved=False,
                    gate_first=True,
                    round_act_dtype=torch.bfloat16 if x.dtype == torch.bfloat16 else None,
                )
            else:
                idx = topk_idx[0]  # [K]
                w = topk_w[0]  # [K]
                x_exp = x.expand(idx.shape[0], h_dim).unsqueeze(1)  # [K, 1, H]
                gu = torch.bmm(x_exp, layer.experts_gate_up_w.index_select(0, idx).transpose(1, 2)).squeeze(1)
                act = fused_silu_mul(gu).unsqueeze(1)  # [K, 1, I]
                down = torch.bmm(act, layer.experts_down_w.index_select(0, idx).transpose(1, 2)).squeeze(1)  # [K, H]
                y = (down * w.unsqueeze(-1)).sum(dim=0, keepdim=True)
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
                act = fused_silu_mul(F.linear(inp, layer.experts_gate_up_w[exp_id_t]))
                out_e = F.linear(act, layer.experts_down_w[exp_id_t])
                y.index_add_(0, t_idx, out_e * sorted_w[sl].unsqueeze(-1))

        if layer.shared_gate_up_w is not None and layer.shared_down_w is not None:
            y = y + F.linear(fused_silu_mul(F.linear(x, layer.shared_gate_up_w)), layer.shared_down_w)
        return y

    @torch.inference_mode()
    def _prefill(self, embeds: torch.Tensor, slot: int) -> torch.Tensor:
        """Prefill `[S, H]` into KV slot `slot` and return last-token logits `[V]`."""
        seq_len, _ = embeds.shape
        hq = self.cfg.num_attention_heads
        hk = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim
        q_dim = hq * hd
        kv_dim = hk * hd
        self.kv_pool.require_slot_tokens(slot, seq_len)
        slot_pages = self.kv_pool.block_table[slot]
        cos = self._rope_cos[:seq_len]
        sin = self._rope_sin[:seq_len]

        h = embeds
        for li, layer in enumerate(self.layers):
            normed = rms_norm(h, layer.input_norm_w, self.cfg.rms_norm_eps)
            q_raw, k_raw, v_raw = F.linear(normed, layer.qkv_w).split((q_dim, kv_dim, kv_dim), dim=-1)
            q = q_raw.view(seq_len, hq, hd)
            k = k_raw.view(seq_len, hk, hd)
            v = v_raw.view(seq_len, hk, hd)
            q, k = _apply_deepseek_rope(q, k, cos, sin, use_mla=self.cfg.use_mla)
            paged_kv_write_prefill(self.kv_pool.k_pool[li], self.kv_pool.v_pool[li], k, v, slot_pages, 0)

            q_t = q.transpose(0, 1).unsqueeze(0)  # [1, Hq, S, D]
            k_t = k.transpose(0, 1).unsqueeze(0)
            v_t = v.transpose(0, 1).unsqueeze(0)
            attn_out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
            attn_out = attn_out.squeeze(0).transpose(0, 1).reshape(seq_len, q_dim)
            h = h + F.linear(attn_out, layer.o_w)

            normed2 = rms_norm(h, layer.post_norm_w, self.cfg.rms_norm_eps)
            if layer.is_moe:
                h = h + self._moe_ffn(normed2, layer)
            else:
                assert layer.dense_gate_up_w is not None and layer.dense_down_w is not None
                h = h + F.linear(fused_silu_mul(F.linear(normed2, layer.dense_gate_up_w)), layer.dense_down_w)

        last_h = rms_norm(h[-1:], self.final_norm_w, self.cfg.rms_norm_eps)
        return F.linear(last_h, self.lm_head_w).squeeze(0).float()

    @torch.inference_mode()
    def _decode_forward(
        self,
        token_ids: torch.Tensor,
        active_slots: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_out_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """CUDA-graphable single-token decode forward `[B]` -> `[B, V]`."""
        bsz = int(token_ids.shape[0])
        hq = self.cfg.num_attention_heads
        hk = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim
        q_dim = hq * hd
        kv_dim = hk * hd

        h = F.embedding(token_ids, self.embed_tokens_w)  # [B, H]
        pos_safe = positions.clamp(min=0)
        cos = self._rope_cos.index_select(0, pos_safe)
        sin = self._rope_sin.index_select(0, pos_safe)
        eff_ws = workspace
        if eff_ws is None and self._splitk_o is not None and self._splitk_lse is not None and bsz <= 1:
            eff_ws = (self._splitk_o[:bsz], self._splitk_lse[:bsz])

        for li, layer in enumerate(self.layers):
            normed = rms_norm(h, layer.input_norm_w, self.cfg.rms_norm_eps)
            q_raw, k_raw, v_raw = F.linear(normed, layer.qkv_w).split((q_dim, kv_dim, kv_dim), dim=-1)
            q = q_raw.view(bsz, hq, hd)
            k = k_raw.view(bsz, hk, hd)
            v = v_raw.view(bsz, hk, hd)
            q, k = _apply_deepseek_rope(q, k, cos, sin, use_mla=self.cfg.use_mla)
            paged_kv_write_decode(
                self.kv_pool.k_pool[li],
                self.kv_pool.v_pool[li],
                k,
                v,
                self.kv_pool.block_table,
                active_slots,
                positions,
            )
            attn_out = paged_gqa_decode(
                q,
                self.kv_pool.k_pool[li],
                self.kv_pool.v_pool[li],
                self.kv_pool.block_table,
                active_slots,
                seq_lens,
                workspace=eff_ws,
                out=attn_out_buf,
            ).reshape(bsz, q_dim)
            h = h + F.linear(attn_out, layer.o_w)

            normed2 = rms_norm(h, layer.post_norm_w, self.cfg.rms_norm_eps)
            if layer.is_moe:
                h = h + self._moe_ffn(normed2, layer)
            else:
                assert layer.dense_gate_up_w is not None and layer.dense_down_w is not None
                h = h + F.linear(fused_silu_mul(F.linear(normed2, layer.dense_gate_up_w)), layer.dense_down_w)

        last_h = rms_norm(h, self.final_norm_w, self.cfg.rms_norm_eps)
        return F.linear(last_h, self.lm_head_w).float()

    @torch.inference_mode()
    def _decode_step(self, token_id: int, pos: int, slot: int) -> torch.Tensor:
        """Single-token decode at position `pos`, returning logits `[V]`."""
        self.kv_pool.require_slot_tokens(slot, pos + 1)
        if self.capture_graphs and self._graphs.stale:
            self._capture_decode_graph()
        out = self._graphs.run([token_id], [slot], [pos], [pos + 1], self._decode_forward)
        return out[0]

    # ------------------------------------------------------------------
    # Image Prep & High-Level Vectorization / Streaming
    # ------------------------------------------------------------------

    def _prepare_image_tensor(self, image_bytes: bytes, *, image_size: int = CANVAS_SIZE) -> tuple[torch.Tensor, int, int]:
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(image_bytes)) as raw_image:
            transposed = ImageOps.exif_transpose(raw_image)
            src_w, src_h = transposed.size
            rgb = flatten_alpha(transposed)
            padded = ImageOps.pad(
                rgb,
                (image_size, image_size),
                method=Image.Resampling.BICUBIC,
                color=(127, 127, 127),
            )
        arr = np.asarray(padded, dtype=np.float32) / 255.0
        arr = (arr - 0.5) / 0.5
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=self.device, dtype=self.dtype)
        return tensor, src_w, src_h

    def _build_prefill_embeds(self, image_tensor: torch.Tensor, *, prompt: str = "<image> SVG:") -> torch.Tensor:
        img_feats = self.vision.encode_global_view(image_tensor)  # [N_img, H]
        n_img = int(img_feats.shape[0])
        parts = prompt.split("<image>", 1)
        prefix_ids = [self.cfg.bos_token_id] + (self.encode_fn(parts[0]) if parts[0] else [])
        suffix_ids = self.encode_fn(parts[1]) if len(parts) > 1 and parts[1] else []

        prefix_t = torch.tensor(prefix_ids, dtype=torch.long, device=self.device)
        suffix_t = torch.tensor(suffix_ids, dtype=torch.long, device=self.device)
        prefix_emb = F.embedding(prefix_t, self.embed_tokens_w)
        suffix_emb = F.embedding(suffix_t, self.embed_tokens_w) if suffix_t.numel() > 0 else img_feats[:0]
        return torch.cat([prefix_emb, img_feats.to(self.dtype), suffix_emb], dim=0)

    def _sample_next(self, logits: torch.Tensor, *, temperature: float, gen: torch.Generator | None) -> int:
        if temperature <= 0.0:
            return int(torch.argmax(logits).item())
        probs = torch.softmax(logits / float(temperature), dim=-1)
        return int(torch.multinomial(probs, num_samples=1, generator=gen).item())

    def vectorize_stream(
        self,
        image_bytes: bytes,
        *,
        temperature: float = 0.0,
        seed: int = -1,
        max_new_tokens: int = MAX_NEW_TOKENS,
        image_size: int = CANVAS_SIZE,
        prompt: str = "<image> SVG:",
        preview_path: Path | None = None,
        progress_interval: float = 0.5,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream progress/preview events and final validated SVG from `image_bytes`."""
        with self._state_lock:
            self._active_requests += 1
        try:
            with self._lock:
                if self._sleeping:
                    raise RuntimeError("UnlimitedSVGRunner is sleeping; wake_up() before inference")
                t_start = time.monotonic()
                img_tensor, src_w, src_h = self._prepare_image_tensor(image_bytes, image_size=image_size)
                embeds = self._build_prefill_embeds(img_tensor, prompt=prompt)
                prompt_len = int(embeds.shape[0])
                max_gen = min(
                    max(1, int(max_new_tokens)),
                    max(1, self.cfg.max_position_embeddings - prompt_len),
                )

                gen: torch.Generator | None = None
                if seed >= 0:
                    gen = torch.Generator(device=self.device)
                    gen.manual_seed(int(seed))

                slot = 0
                self.kv_pool.free_slot(slot)
                try:
                    logits = self._prefill(embeds, slot)
                    out_ids: list[int] = []
                    acc_text = ""
                    decoded_upto = 0
                    last_emit = 0.0
                    last_preview_len = -1

                    for step in range(max_gen):
                        if cancel_event is not None and cancel_event.is_set():
                            break
                        next_id = self._sample_next(logits, temperature=temperature, gen=gen)
                        if next_id == self.cfg.eos_token_id:
                            break
                        out_ids.append(next_id)
                        now = time.monotonic()
                        if step == 0 or (now - last_emit) >= progress_interval:
                            tail_start = max(0, decoded_upto - 6)
                            prefix_txt = self.decode_fn(out_ids[tail_start:decoded_upto]) if decoded_upto > tail_start else ""
                            window_txt = self.decode_fn(out_ids[tail_start:])
                            if window_txt.startswith(prefix_txt) and not window_txt.endswith("\ufffd"):
                                acc_text += window_txt[len(prefix_txt) :]
                                decoded_upto = len(out_ids)
                                text_so_far = acc_text
                            elif window_txt.startswith(prefix_txt):
                                text_so_far = acc_text + window_txt[len(prefix_txt) :]
                            else:
                                acc_text = self.decode_fn(out_ids)
                                decoded_upto = len(out_ids)
                                text_so_far = acc_text
                            preview_svg, shapes = build_live_svg_preview(text_so_far)
                            if preview_svg and preview_path is not None and len(preview_svg) != last_preview_len:
                                try:
                                    preview_path.parent.mkdir(parents=True, exist_ok=True)
                                    tmp = preview_path.with_name(f"{preview_path.stem}.tmp.svg")
                                    tmp.write_text(preview_svg, encoding="utf-8")
                                    tmp.replace(preview_path)
                                    last_preview_len = len(preview_svg)
                                except OSError:
                                    pass
                            elapsed = max(0.1, now - t_start)
                            yield {
                                "type": "progress",
                                "tokens": len(out_ids),
                                "shapes": shapes,
                                "tok_per_s": round(len(out_ids) / elapsed, 1),
                                "elapsed_s": round(elapsed, 2),
                            }
                            last_emit = now
                        if step + 1 < max_gen:
                            logits = self._decode_step(next_id, prompt_len + step, slot)
                finally:
                    self.kv_pool.free_slot(slot)

            raw_text = self.decode_fn(out_ids)
            stop_str = "<｜end▁of▁sentence｜>"
            if raw_text.endswith(stop_str):
                raw_text = raw_text[: -len(stop_str)]
            raw_text = raw_text.strip()
            svg, svg_w, svg_h = extract_and_validate_svg(raw_text)
            with self._state_lock:
                self._total_svgs += 1
            yield {
                "type": "done",
                "svg": svg,
                "width": svg_w or src_w,
                "height": svg_h or src_h,
                "tokens": len(out_ids),
                "bytes": len(svg.encode("utf-8")),
            }
        finally:
            with self._state_lock:
                self._active_requests = max(0, self._active_requests - 1)

    def vectorize_http(
        self,
        *,
        image_bytes: bytes,
        temperature: float = 0.0,
        seed: int = -1,
        max_new_tokens: int = MAX_NEW_TOKENS,
        image_size: int = CANVAS_SIZE,
        prompt: str = "<image> SVG:",
        preview_path: Path | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        final: dict[str, Any] | None = None
        for ev in self.vectorize_stream(
            image_bytes,
            temperature=temperature,
            seed=seed,
            max_new_tokens=max_new_tokens,
            image_size=image_size,
            prompt=prompt,
            preview_path=preview_path,
            cancel_event=cancel_event,
        ):
            if ev.get("type") == "done":
                final = ev
        if final is None:
            raise RuntimeError("UnlimitedSVGRunner did not produce a completed SVG")
        return final


__all__ = [
    "DEFAULT_UNLIMITED_SVG_MODEL_ID",
    "UnlimitedSVGConfig",
    "UnlimitedSVGRunner",
]
