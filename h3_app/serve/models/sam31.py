"""Unified `h3-serve` runner for SAM 3.1 Multiplex (`sam3.1_multiplex_fp16.safetensors`).

Pure-PyTorch implementation of ComfyUI's `SAM3_Detect` pipeline (open-vocabulary text
detection, box/point interactive segmentation, and iterative SAM mask refinement) with:
- Zero ComfyUI and zero `transformers` runtime dependency
- `PinnedBulkLoader` DMA safetensors streaming (loads only detector + interactive SAM weights)
- Shared `ViTDet` trunk caching across all text/box/point queries on the same image
- Shared interactive FPN feature caching across iterative refinement passes
- `<0.25s` pinned-RAM `/sleep` & `/wake_up`
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import gzip
import html
import io
import json
import math
import os
from pathlib import Path
import re
import threading
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F

from h3_app.serve.io import PinnedBulkLoader
from h3_app.serve.models._common import (
    offload_module_to_pinned_cpu as _offload_module_to_pinned_cpu,
    restore_module_to_device as _restore_module_to_device,
    vision_stream,
)

DEFAULT_SAM31_MODEL_ID = "Comfy-Org/sam3.1"
SAM31_IMAGE_SIZE = 1008
NO_OBJ_SCORE = -1024.0


# ---------------------------------------------------------------------------
# Pure-Python OpenAI CLIP BPE Tokenizer (49408 vocab, max_length=32)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _get_pairs(word: tuple[str, ...]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    if len(word) < 2:
        return pairs
    prev = word[0]
    for ch in word[1:]:
        pairs.add((prev, ch))
        prev = ch
    return pairs


def _resolve_clip_bpe_path(explicit: Path | None = None, model_dir: Path | None = None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    if model_dir is not None:
        candidates.extend([
            model_dir / "bpe_simple_vocab_16e6.txt.gz",
            model_dir / "merges.txt",
            model_dir.parent / "bpe_simple_vocab_16e6.txt.gz",
            model_dir.parent / "merges.txt",
        ])
        # ComfyUI install alongside models/checkpoints/sam3.1_multiplex_fp16.safetensors
        for ancestor in (model_dir.parent, model_dir.parent.parent, model_dir.parent.parent.parent):
            candidates.append(ancestor / "comfy" / "sd1_tokenizer" / "bpe_simple_vocab_16e6.txt.gz")
    # Environment-configured or repo-relative ComfyUI roots (e.g. Modal /opt/h3/ComfyUI when
    # models/ is symlinked to a separate persistent volume like /data/models).
    comfy_roots: list[Path] = []
    for env_key in ("COMFY_DIR", "H3_COMFY_DIR", "COMFYUI_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            comfy_roots.append(Path(raw))
    repo_root = Path(__file__).resolve().parents[3]
    comfy_roots.extend([
        repo_root / "ComfyUI",
        repo_root / "h3" / "ComfyUI",
    ])
    for root in comfy_roots:
        candidates.append(root / "comfy" / "sd1_tokenizer" / "bpe_simple_vocab_16e6.txt.gz")
    for pkg in ("open_clip", "clip"):
        try:
            mod = __import__(pkg)
            pkg_root = Path(getattr(mod, "__file__", "")).resolve().parent
            candidates.append(pkg_root / "bpe_simple_vocab_16e6.txt.gz")
        except Exception:
            pass
    for cand in candidates:
        if cand.is_file():
            return cand
    # Last resort: fetch OpenAI CLIP merges from HuggingFace Hub (tiny ~1.3 MB file)
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(
        repo_id="openai/clip-vit-large-patch14",
        filename="merges.txt",
    )
    return Path(downloaded)


class SimpleCLIPTokenizer:
    """Zero-dependency OpenAI CLIP BPE tokenizer matching ComfyUI `SAM3Tokenizer` (max_length=32)."""

    START_TOKEN = 49406
    END_TOKEN = 49407
    PAD_TOKEN = 0
    MAX_LENGTH = 32

    def __init__(self, bpe_path: Path | None = None, *, merges: Sequence[str] | None = None) -> None:
        self.byte_encoder = _bytes_to_unicode()
        if merges is None:
            if bpe_path is None:
                raise FileNotFoundError("CLIP BPE vocabulary path is required")
            p = Path(bpe_path)
            if p.suffix == ".gz":
                with gzip.open(p, "rt", encoding="utf-8") as fh:
                    lines = fh.read().splitlines()
            else:
                lines = p.read_text(encoding="utf-8").splitlines()
            merge_lines = lines[1 : 49152 - 256 - 2 + 1]
        else:
            merge_lines = list(merges)[: 49152 - 256 - 2]
        pairs = [tuple(m.split()) for m in merge_lines if len(m.split()) == 2]
        vocab = list(self.byte_encoder.values())
        vocab = vocab + [v + "</w>" for v in vocab]
        for a, b in pairs:
            vocab.append(a + b)
        vocab.extend(["<|startoftext|>", "<|endoftext|>"])
        self.encoder = {tok: idx for idx, tok in enumerate(vocab)}
        self.bpe_ranks = {pair: idx for idx, pair in enumerate(pairs)}
        self.cache: dict[str, str] = {"<|startoftext|>": "<|startoftext|>", "<|endoftext|>": "<|endoftext|>"}
        self.pat = re.compile(
            r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"""
            if False
            else r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[a-zA-Z]+|[0-9]|[^\s\da-zA-Z]+""",
            re.IGNORECASE,
        )

    def _bpe(self, token: str) -> str:
        if token in self.cache:
            return self.cache[token]
        word: tuple[str, ...] = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = _get_pairs(word)
        if not pairs:
            return token + "</w>"
        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: list[str] = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                except ValueError:
                    new_word.extend(word[i:])
                    break
                new_word.extend(word[i:j])
                i = j
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = _get_pairs(word)
        out = " ".join(word)
        self.cache[token] = out
        return out

    def encode(self, text: str) -> tuple[list[int], list[int]]:
        """Encode `text` to `(input_ids[32], attention_mask[32])` matching `SAM3Tokenizer`."""
        cleaned = re.sub(r"\s+", " ", html.unescape(html.unescape(str(text or "")))).strip().lower()
        bpe_tokens: list[int] = []
        for tok in re.findall(self.pat, cleaned):
            encoded = "".join(self.byte_encoder[b] for b in tok.encode("utf-8"))
            for sub in self._bpe(encoded).split(" "):
                tid = self.encoder.get(sub)
                if tid is not None:
                    bpe_tokens.append(tid)
        # Truncate to max_length - 2 so START and END always fit.
        bpe_tokens = bpe_tokens[: self.MAX_LENGTH - 2]
        ids = [self.START_TOKEN] + bpe_tokens + [self.END_TOKEN]
        mask = [1] * len(ids)
        pad_len = self.MAX_LENGTH - len(ids)
        if pad_len > 0:
            ids.extend([self.PAD_TOKEN] * pad_len)
            mask.extend([0] * pad_len)
        return ids, mask


def parse_sam3_prompts(text: str) -> list[tuple[str, int]]:
    """Split comma-separated prompts with optional `:N` max detections (matching `sam3_clip._parse_prompts`)."""
    cleaned = str(text or "").replace("(", "").replace(")", "")
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    result: list[tuple[str, int]] = []
    for part in parts:
        m = re.match(r"^(.+?)\s*:\s*([\d.]+)\s*$", part)
        if m:
            result.append((m.group(1).strip(), max(1, round(float(m.group(2))))))
        else:
            result.append((part, 1))
    return result


# ---------------------------------------------------------------------------
# Pure-PyTorch SAM 3.1 Architecture (CLIP Text + ViTDet + Detector + Interactive SAM)
# ---------------------------------------------------------------------------

def _rope_1d(pos: torch.Tensor, dim: int, theta: float = 10000.0) -> torch.Tensor:
    scale = torch.linspace(0, (dim - 2) / dim, steps=dim // 2, dtype=torch.float64, device=pos.device)
    omega = 1.0 / (theta ** scale)
    out = torch.einsum("...n,d->...nd", pos.to(dtype=torch.float64), omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    return out.reshape(*out.shape[:-1], 2, 2).to(dtype=torch.float32)


def _rope_2d(end_x: int, end_y: int, dim: int, theta: float = 10000.0, scale_pos: float = 1.0) -> torch.Tensor:
    t = torch.arange(end_x * end_y, dtype=torch.float32)
    ids = torch.stack(
        [(t % end_x) * scale_pos, torch.div(t, end_x, rounding_mode="floor") * scale_pos],
        dim=-1,
    ).unsqueeze(0)
    emb = torch.cat([_rope_1d(ids[..., 0], dim // 2, theta), _rope_1d(ids[..., 1], dim // 2, theta)], dim=-3)
    return emb.unsqueeze(1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    def _rot(x: torch.Tensor) -> torch.Tensor:
        x_ = x.to(dtype=freqs_cis.dtype).reshape(*x.shape[:-1], -1, 1, 2)
        out = freqs_cis[..., 0] * x_[..., 0] + freqs_cis[..., 1] * x_[..., 1]
        return out.reshape(*x.shape).type_as(x)

    return _rot(q), _rot(k)


def _box_cxcywh_to_xyxy(x: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = x.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def _gen_sineembed_for_position(pos_tensor: torch.Tensor, num_feats: int = 256) -> torch.Tensor:
    hdim = num_feats // 2
    freqs = 10000.0 ** (2 * (torch.arange(hdim, dtype=torch.float32, device=pos_tensor.device) // 2) / hdim)
    embeds = []
    for c in (1, 0, 2, 3):
        raw = (pos_tensor[..., c].float() * 2.0 * math.pi).unsqueeze(-1) / freqs
        embeds.append(torch.stack([raw[..., 0::2].sin(), raw[..., 1::2].cos()], dim=-1).flatten(-2))
    return torch.cat(embeds, dim=-1).to(pos_tensor.dtype)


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
        return self.weight[:, None, None].to(x.dtype) * x + self.bias[:, None, None].to(x.dtype)


class _MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int) -> None:
        super().__init__()
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < len(self.layers) - 1 else layer(x)
        return x


class _MLPWithNorm(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int, residual: bool = True) -> None:
        super().__init__()
        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers)])
        self.out_norm = nn.LayerNorm(output_dim)
        self.residual = residual and (input_dim == output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        if self.residual:
            x = x + orig
        return self.out_norm(x)


# --- CLIP Text Encoder (OpenCLIP ViT-H/14 layout matching sam3.1 checkpoint) ---

class _CLIPResBlock(nn.Module):
    def __init__(self, d_model: int = 1024, num_heads: int = 16, mlp_dim: int = 4096) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.ln_1 = nn.LayerNorm(d_model, eps=1e-5)
        self.attn = nn.Module()
        self.attn.q_proj = nn.Linear(d_model, d_model)
        self.attn.k_proj = nn.Linear(d_model, d_model)
        self.attn.v_proj = nn.Linear(d_model, d_model)
        self.attn.out_proj = nn.Linear(d_model, d_model)
        self.ln_2 = nn.LayerNorm(d_model, eps=1e-5)
        self.mlp = nn.Module()
        self.mlp.c_fc = nn.Linear(d_model, mlp_dim)
        self.mlp.c_proj = nn.Linear(mlp_dim, d_model)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln_1(x)
        b, t, c = h.shape
        q = self.attn.q_proj(h).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.attn.k_proj(h).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.attn.v_proj(h).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask).transpose(1, 2).reshape(b, t, c)
        x = x + self.attn.out_proj(out)
        x = x + self.mlp.c_proj(F.gelu(self.mlp.c_fc(self.ln_2(x))))
        return x


class SAM3ClipTextEncoder(nn.Module):
    """24-layer OpenCLIP text encoder matching `detector.backbone.language_backbone.encoder.*`."""

    def __init__(
        self,
        vocab_size: int = 49408,
        max_len: int = 32,
        d_model: int = 1024,
        num_heads: int = 16,
        num_layers: int = 24,
        mlp_dim: int = 4096,
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.positional_embedding = nn.Parameter(torch.empty(max_len, d_model))
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.ModuleList(
            [_CLIPResBlock(d_model, num_heads, mlp_dim) for _ in range(num_layers)]
        )
        self.ln_final = nn.LayerNorm(d_model, eps=1e-5)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t = input_ids.shape
        x = self.token_embedding(input_ids) + self.positional_embedding[:t].to(self.token_embedding.weight.dtype)
        # Causal + key padding additive mask matching CLIPTextModel
        causal = torch.full((t, t), float("-inf"), device=x.device, dtype=x.dtype).triu(1)
        mask = causal.unsqueeze(0).unsqueeze(0).expand(b, 1, t, t)
        if attention_mask is not None:
            pad_bias = torch.where(
                attention_mask[:, None, None, :].bool(),
                torch.zeros(1, device=x.device, dtype=x.dtype),
                torch.full((1,), float("-inf"), device=x.device, dtype=x.dtype),
            )
            mask = mask + pad_bias
        for blk in self.transformer.resblocks:
            x = blk(x, mask)
        return self.ln_final(x)


# --- ViTDet Vision Backbone + FPN ---

def _window_partition(x: torch.Tensor, window_size: int) -> tuple[torch.Tensor, tuple[int, int]]:
    b, h, w, c = x.shape
    pad_h = (window_size - h % window_size) % window_size
    pad_w = (window_size - w % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    hp, wp = h + pad_h, w + pad_w
    x = x.view(b, hp // window_size, window_size, wp // window_size, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c), (hp, wp)


def _window_unpartition(
    windows: torch.Tensor, window_size: int, pad_hw: tuple[int, int], hw: tuple[int, int],
) -> torch.Tensor:
    hp, wp = pad_hw
    h, w = hw
    b = windows.shape[0] // (hp * wp // window_size // window_size)
    x = windows.view(b, hp // window_size, wp // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, hp, wp, -1)
    if hp > h or wp > w:
        x = x[:, :h, :w, :].contiguous()
    return x


class _ViTMLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.625) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _ViTAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16, qkv_bias: bool = True, use_rope: bool = True) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.use_rope = use_rope
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor | None = None) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        if self.use_rope and freqs_cis is not None:
            q, k = _apply_rope(q, k, freqs_cis)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class _ViTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.625, window_size: int = 0) -> None:
        super().__init__()
        self.window_size = window_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _ViTAttention(dim, num_heads, qkv_bias=True, use_rope=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _ViTMLP(dim, mlp_ratio)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor | None = None) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        if self.window_size > 0:
            h, w = x.shape[1], x.shape[2]
            x, pad_hw = _window_partition(x, self.window_size)
            x = x.view(x.shape[0], self.window_size * self.window_size, -1)
            x = self.attn(x, freqs_cis=freqs_cis)
            x = x.view(-1, self.window_size, self.window_size, x.shape[-1])
            x = _window_unpartition(x, self.window_size, pad_hw, (h, w))
        else:
            b, h, w, c = x.shape
            x = self.attn(x.view(b, h * w, c), freqs_cis=freqs_cis).view(b, h, w, c)
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class _PatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 14, in_chans: int = 3, embed_dim: int = 1024) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _ViTDet(nn.Module):
    def __init__(
        self,
        img_size: int = SAM31_IMAGE_SIZE,
        patch_size: int = 14,
        embed_dim: int = 1024,
        depth: int = 32,
        num_heads: int = 16,
        mlp_ratio: float = 4.625,
        window_size: int = 24,
        global_att_blocks: tuple[int, ...] = (7, 15, 23, 31),
        pretrain_img_size: int = 336,
    ) -> None:
        super().__init__()
        self.patch_embed = _PatchEmbed(patch_size, 3, embed_dim)
        num_patches = (pretrain_img_size // patch_size) ** 2 + 1
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.ln_pre = nn.LayerNorm(embed_dim)
        global_set = set(global_att_blocks)
        self.blocks = nn.ModuleList([
            _ViTBlock(embed_dim, num_heads, mlp_ratio, window_size=0 if i in global_set else window_size)
            for i in range(depth)
        ])
        grid_size = img_size // patch_size
        pretrain_grid = pretrain_img_size // patch_size
        rope_scale = pretrain_grid / grid_size
        self.register_buffer("freqs_cis", _rope_2d(grid_size, grid_size, embed_dim // num_heads, scale_pos=rope_scale), persistent=False)
        self.register_buffer("freqs_cis_window", _rope_2d(window_size, window_size, embed_dim // num_heads), persistent=False)

    def _get_pos_embed(self, num_tokens: int) -> torch.Tensor:
        pos = self.pos_embed
        if pos.shape[1] == num_tokens:
            return pos
        cls_pos = pos[:, :1]
        spatial_pos = pos[:, 1:]
        old_size = int(math.sqrt(spatial_pos.shape[1]))
        new_size = int(math.sqrt(num_tokens - 1)) if num_tokens > 1 else old_size
        spatial_2d = spatial_pos.reshape(1, old_size, old_size, -1).permute(0, 3, 1, 2)
        tiles_h = new_size // old_size + 1
        tiles_w = new_size // old_size + 1
        tiled = spatial_2d.tile([1, 1, tiles_h, tiles_w])[:, :, :new_size, :new_size]
        tiled = tiled.permute(0, 2, 3, 1).reshape(1, new_size * new_size, -1)
        return torch.cat([cls_pos, tiled], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x * 2.0 - 1.0)
        b, c, hp, wp = x.shape
        x = x.permute(0, 2, 3, 1).reshape(b, hp * wp, c)
        pos = self._get_pos_embed(hp * wp + 1).to(dtype=x.dtype, device=x.device)
        x = (x + pos[:, 1 : hp * wp + 1]).view(b, hp, wp, c)
        x = self.ln_pre(x)
        fc_global = self.freqs_cis.to(device=x.device)
        fc_win = self.freqs_cis_window.to(device=x.device)
        for blk in self.blocks:
            x = blk(x, freqs_cis=fc_win if blk.window_size > 0 else fc_global)
        return x.permute(0, 3, 1, 2)


class _FPNScaleConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, scale: float) -> None:
        super().__init__()
        self.scale = scale
        if scale == 4.0:
            self.dconv_2x2_0 = nn.ConvTranspose2d(in_dim, in_dim // 2, kernel_size=2, stride=2)
            self.dconv_2x2_1 = nn.ConvTranspose2d(in_dim // 2, in_dim // 4, kernel_size=2, stride=2)
            proj_in = in_dim // 4
        elif scale == 2.0:
            self.dconv_2x2 = nn.ConvTranspose2d(in_dim, in_dim // 2, kernel_size=2, stride=2)
            proj_in = in_dim // 2
        else:
            proj_in = in_dim
        self.conv_1x1 = nn.Conv2d(proj_in, out_dim, kernel_size=1)
        self.conv_3x3 = nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale == 4.0:
            x = self.dconv_2x2_1(F.gelu(self.dconv_2x2_0(x)))
        elif self.scale == 2.0:
            x = self.dconv_2x2(x)
        return self.conv_3x3(self.conv_1x1(x))


class _PositionEmbeddingSine(nn.Module):
    def __init__(self, num_pos_feats: int = 256, temperature: float = 10000.0, normalize: bool = True) -> None:
        super().__init__()
        self.half_dim = num_pos_feats // 2
        self.temperature = temperature
        self.normalize = normalize
        self.scale = 2.0 * math.pi
        self._cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}

    def _sincos(self, vals: torch.Tensor) -> torch.Tensor:
        freqs = self.temperature ** (2 * (torch.arange(self.half_dim, dtype=torch.float32, device=vals.device) // 2) / self.half_dim)
        raw = vals[..., None] * self.scale / freqs
        return torch.stack((raw[..., 0::2].sin(), raw[..., 1::2].cos()), dim=-1).flatten(-2)

    def _encode_xy(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dim_t = self.temperature ** (2 * (torch.arange(self.half_dim, dtype=torch.float32, device=x.device) // 2) / self.half_dim)
        pos_x = x[:, None] * self.scale / dim_t
        pos_y = y[:, None] * self.scale / dim_t
        pos_x = torch.stack((pos_x[:, 0::2].sin(), pos_x[:, 1::2].cos()), dim=2).flatten(1)
        pos_y = torch.stack((pos_y[:, 0::2].sin(), pos_y[:, 1::2].cos()), dim=2).flatten(1)
        return pos_x, pos_y

    def encode_boxes(self, cx: torch.Tensor, cy: torch.Tensor, w: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        pos_x, pos_y = self._encode_xy(cx, cy)
        return torch.cat((pos_y, pos_x, h[:, None], w[:, None]), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _c, h, w = x.shape
        key = (h, w, x.device)
        if key not in self._cache:
            gy = torch.arange(1, h + 1, dtype=torch.float32, device=x.device)
            gx = torch.arange(1, w + 1, dtype=torch.float32, device=x.device)
            if self.normalize:
                gy, gx = gy / (h + 1e-6), gx / (w + 1e-6)
            yy, xx = torch.meshgrid(gy, gx, indexing="ij")
            self._cache[key] = torch.cat((self._sincos(yy), self._sincos(xx)), dim=-1).permute(2, 0, 1).unsqueeze(0)
        return self._cache[key].expand(b, -1, -1, -1).to(dtype=x.dtype)


class _SAM31VisionBackbone(nn.Module):
    def __init__(self, embed_dim: int = 1024, d_model: int = 256) -> None:
        super().__init__()
        self.trunk = _ViTDet(embed_dim=embed_dim)
        self.position_encoding = _PositionEmbeddingSine(num_pos_feats=d_model, normalize=True)
        scales = (4.0, 2.0, 1.0)
        self.convs = nn.ModuleList([_FPNScaleConv(embed_dim, d_model, s) for s in scales])
        self.interactive_convs = nn.ModuleList([_FPNScaleConv(embed_dim, d_model, s) for s in scales])

    def detector_fpn(self, trunk_out: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        feats = [conv(trunk_out) for conv in self.convs]
        pos = [self.position_encoding(f) for f in feats]
        return feats, pos

    def interactive_fpn(self, trunk_out: torch.Tensor) -> list[torch.Tensor]:
        return [conv(trunk_out) for conv in self.interactive_convs]


# --- Detector Transformer, Geometry Encoder, Segmentation Head, Scoring ---

class _SplitMHA(nn.Module):
    def __init__(self, d_model: int = 256, num_heads: int = 8) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor | None = None,
        v_in: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.q_proj(q_in)
        if k_in is None:
            k = self.k_proj(q_in)
            v = self.v_proj(q_in)
        else:
            k = self.k_proj(k_in)
            v = self.v_proj(v_in if v_in is not None else k_in)
        b, nq, c = q.shape
        nk = k.shape[1]
        qh = q.view(b, nq, self.num_heads, self.head_dim).transpose(1, 2)
        kh = k.to(q.dtype).view(b, nk, self.num_heads, self.head_dim).transpose(1, 2)
        vh = v.to(q.dtype).view(b, nk, self.num_heads, self.head_dim).transpose(1, 2)
        attn_mask = mask
        if attn_mask is not None and attn_mask.ndim == 2:
            attn_mask = attn_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_mask).transpose(1, 2).reshape(b, nq, c)
        return self.out_proj(out)


class _EncoderLayer(nn.Module):
    def __init__(self, d_model: int = 256, num_heads: int = 8, dim_ff: int = 2048) -> None:
        super().__init__()
        self.self_attn = _SplitMHA(d_model, num_heads)
        self.cross_attn_image = _SplitMHA(d_model, num_heads)
        self.linear1 = nn.Linear(d_model, dim_ff)
        self.linear2 = nn.Linear(dim_ff, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        text_memory: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        normed = self.norm1(x)
        q_k = normed + pos
        x = x + self.self_attn(q_k, q_k, normed)
        if text_memory is not None:
            normed = self.norm2(x)
            x = x + self.cross_attn_image(normed, text_memory, text_memory, mask=text_mask)
        return x + self.linear2(F.relu(self.linear1(self.norm3(x))))


class _TransformerEncoder(nn.Module):
    def __init__(self, d_model: int = 256, num_heads: int = 8, dim_ff: int = 2048, num_layers: int = 6) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_EncoderLayer(d_model, num_heads, dim_ff) for _ in range(num_layers)])

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        text_memory: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, pos, text_memory, text_mask)
        return x


class _DecoderLayer(nn.Module):
    def __init__(self, d_model: int = 256, num_heads: int = 8, dim_ff: int = 2048) -> None:
        super().__init__()
        self.self_attn = _SplitMHA(d_model, num_heads)
        self.cross_attn = _SplitMHA(d_model, num_heads)
        self.ca_text = _SplitMHA(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.catext_norm = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, dim_ff)
        self.linear2 = nn.Linear(dim_ff, d_model)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        x_pos: torch.Tensor,
        memory_pos: torch.Tensor,
        text_memory: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        cross_attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q_k = x + x_pos
        x = self.norm2(x + self.self_attn(q_k, q_k, x))
        if text_memory is not None:
            x = self.catext_norm(x + self.ca_text(x + x_pos, text_memory, text_memory, mask=text_mask))
        x = self.norm1(x + self.cross_attn(x + x_pos, memory + memory_pos, memory, mask=cross_attn_bias))
        return self.norm3(x + self.linear2(F.relu(self.linear1(x))))


class _TransformerDecoder(nn.Module):
    def __init__(
        self, d_model: int = 256, num_heads: int = 8, dim_ff: int = 2048, num_layers: int = 6, num_queries: int = 200,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.layers = nn.ModuleList([_DecoderLayer(d_model, num_heads, dim_ff) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.query_embed = nn.Embedding(num_queries, d_model)
        self.reference_points = nn.Embedding(num_queries, 4)
        self.ref_point_head = _MLP(d_model * 2, d_model, d_model, 2)
        self.bbox_embed = _MLP(d_model, d_model, 4, 3)
        self.boxRPB_embed_x = _MLP(2, d_model, num_heads, 2)
        self.boxRPB_embed_y = _MLP(2, d_model, num_heads, 2)
        self.presence_token = nn.Embedding(1, d_model)
        self.presence_token_head = _MLP(d_model, d_model, 1, 3)
        self.presence_token_out_norm = nn.LayerNorm(d_model)

    @staticmethod
    def _inverse_sigmoid(x: torch.Tensor) -> torch.Tensor:
        return torch.log(x / (1.0 - x + 1e-6) + 1e-6)

    def _compute_box_rpb(self, ref_points: torch.Tensor, h: int, w: int) -> torch.Tensor:
        boxes_xyxy = _box_cxcywh_to_xyxy(ref_points)
        b = boxes_xyxy.shape[0]
        coords_h = torch.arange(h, device=ref_points.device, dtype=torch.float32) / h
        coords_w = torch.arange(w, device=ref_points.device, dtype=torch.float32) / w
        deltas_x = coords_w.view(1, 1, -1, 1) - boxes_xyxy[:, :, None, 0:3:2]
        deltas_y = coords_h.view(1, 1, -1, 1) - boxes_xyxy[:, :, None, 1:4:2]
        log2_8 = float(math.log2(8))

        def _log_scale(d: torch.Tensor) -> torch.Tensor:
            return torch.sign(d * 8.0) * torch.log2(torch.abs(d * 8.0) + 1.0) / log2_8

        rpb_x = self.boxRPB_embed_x(_log_scale(deltas_x).to(ref_points.dtype))
        rpb_y = self.boxRPB_embed_y(_log_scale(deltas_y).to(ref_points.dtype))
        bias = (rpb_y.unsqueeze(3) + rpb_x.unsqueeze(2)).flatten(2, 3).permute(0, 3, 1, 2)
        pres_bias = torch.zeros(b, bias.shape[1], 1, bias.shape[3], device=bias.device, dtype=bias.dtype)
        return torch.cat([pres_bias, bias], dim=2)

    def forward(
        self,
        memory: torch.Tensor,
        memory_pos: torch.Tensor,
        text_memory: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        h: int = 72,
        w: int = 72,
    ) -> dict[str, torch.Tensor]:
        b = memory.shape[0]
        tgt = self.query_embed.weight.to(memory.dtype).unsqueeze(0).expand(b, -1, -1)
        presence_out = self.presence_token.weight.to(memory.dtype)[None].expand(b, -1, -1)
        ref_points = self.reference_points.weight.to(memory.dtype).unsqueeze(0).expand(b, -1, -1).sigmoid()

        for idx, layer in enumerate(self.layers):
            query_pos = self.ref_point_head(_gen_sineembed_for_position(ref_points, self.d_model))
            tgt_with_pres = torch.cat([presence_out, tgt], dim=1)
            pos_with_pres = torch.cat([torch.zeros_like(presence_out), query_pos], dim=1)
            tgt_with_pres = layer(
                tgt_with_pres, memory, pos_with_pres, memory_pos,
                text_memory, text_mask, self._compute_box_rpb(ref_points, h, w),
            )
            presence_out, tgt = tgt_with_pres[:, :1], tgt_with_pres[:, 1:]
            if idx < len(self.layers) - 1:
                ref_points = (self._inverse_sigmoid(ref_points) + self.bbox_embed(self.norm(tgt))).sigmoid().detach()

        query_out = self.norm(tgt)
        boxes = (self._inverse_sigmoid(ref_points) + self.bbox_embed(query_out)).sigmoid()
        presence = self.presence_token_head(self.presence_token_out_norm(presence_out)).squeeze(-1)
        return {"decoder_output": query_out, "pred_boxes": boxes, "presence": presence}


class _GeometryEncoder(nn.Module):
    def __init__(self, d_model: int = 256, num_heads: int = 8, num_layers: int = 3, roi_size: int = 7) -> None:
        super().__init__()
        self.d_model = d_model
        self.roi_size = roi_size
        self.pos_enc = _PositionEmbeddingSine(num_pos_feats=d_model, normalize=True)
        self.points_direct_project = nn.Linear(2, d_model)
        self.points_pool_project = nn.Linear(d_model, d_model)
        self.points_pos_enc_project = nn.Linear(d_model, d_model)
        self.boxes_direct_project = nn.Linear(4, d_model)
        self.boxes_pool_project = nn.Conv2d(d_model, d_model, kernel_size=roi_size)
        self.boxes_pos_enc_project = nn.Linear(d_model + 2, d_model)
        self.label_embed = nn.Embedding(2, d_model)
        self.cls_embed = nn.Embedding(1, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.img_pre_norm = nn.LayerNorm(d_model)
        self.encode = nn.ModuleList([_EncoderLayer(d_model, num_heads, 2048) for _ in range(num_layers)])
        self.encode_norm = nn.LayerNorm(d_model)
        self.final_proj = nn.Linear(d_model, d_model)

    def _encode_points(self, coords: torch.Tensor, labels: torch.Tensor, img_feat_2d: torch.Tensor) -> torch.Tensor:
        b, n, _ = coords.shape
        embed = self.points_direct_project(coords)
        grid = (coords * 2.0 - 1.0).unsqueeze(2)
        sampled = F.grid_sample(img_feat_2d, grid, align_corners=False)
        embed = embed + self.points_pool_project(sampled.squeeze(-1).permute(0, 2, 1))
        pos_x, pos_y = self.pos_enc._encode_xy(coords[:, :, 0].flatten(), coords[:, :, 1].flatten())
        enc = torch.cat([pos_x, pos_y], dim=-1).view(b, n, -1).to(embed.dtype)
        embed = embed + self.points_pos_enc_project(enc)
        return embed + self.label_embed(labels.long()).to(embed.dtype)

    def _encode_boxes(self, boxes: torch.Tensor, labels: torch.Tensor, img_feat_2d: torch.Tensor) -> torch.Tensor:
        b, n, _ = boxes.shape
        embed = self.boxes_direct_project(boxes)
        h, w = img_feat_2d.shape[-2:]
        boxes_xyxy = _box_cxcywh_to_xyxy(boxes)
        scale = torch.tensor([w, h, w, h], dtype=boxes_xyxy.dtype, device=boxes_xyxy.device)
        from torchvision.ops import roi_align

        sampled = roi_align(img_feat_2d, (boxes_xyxy * scale).view(-1, 4).split(n), self.roi_size)
        embed = embed + self.boxes_pool_project(sampled).view(b, n, -1)
        enc = self.pos_enc.encode_boxes(
            boxes[:, :, 0].flatten(), boxes[:, :, 1].flatten(), boxes[:, :, 2].flatten(), boxes[:, :, 3].flatten(),
        ).view(b, n, -1).to(embed.dtype)
        embed = embed + self.boxes_pos_enc_project(enc)
        return embed + self.label_embed(labels.long()).to(embed.dtype)

    def forward(
        self,
        points: tuple[torch.Tensor, torch.Tensor] | None = None,
        boxes: torch.Tensor | None = None,
        image_features: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        img_feat_2d = None
        if image_features is not None:
            b, hw_n, c = image_features.shape
            hw = int(math.sqrt(hw_n))
            img_feat_2d = self.img_pre_norm(image_features).permute(0, 2, 1).view(b, c, hw, hw)
        embeddings: list[torch.Tensor] = []
        if points is not None and img_feat_2d is not None:
            embeddings.append(self._encode_points(points[0], points[1], img_feat_2d))
        if boxes is not None and img_feat_2d is not None:
            box_labels = torch.ones(boxes.shape[0], boxes.shape[1], dtype=torch.long, device=boxes.device)
            embeddings.append(self._encode_boxes(boxes, box_labels, img_feat_2d))
        if not embeddings:
            return None
        geo = self.norm(torch.cat(embeddings, dim=1))
        if image_features is not None:
            zeros = torch.zeros_like(geo)
            for layer in self.encode:
                geo = layer(geo, zeros, image_features)
        return self.final_proj(self.encode_norm(geo))


class _PixelDecoder(nn.Module):
    def __init__(self, d_model: int = 256, num_stages: int = 3) -> None:
        super().__init__()
        self.conv_layers = nn.ModuleList([nn.Conv2d(d_model, d_model, kernel_size=3, padding=1) for _ in range(num_stages)])
        self.norms = nn.ModuleList([nn.GroupNorm(8, d_model) for _ in range(num_stages)])

    def forward(self, backbone_features: list[torch.Tensor]) -> torch.Tensor:
        prev = backbone_features[-1]
        for i, feat in enumerate(backbone_features[:-1][::-1]):
            prev = F.relu(self.norms[i](self.conv_layers[i](feat + F.interpolate(prev, size=feat.shape[-2:], mode="nearest"))))
        return prev


class _MaskPredictor(nn.Module):
    def __init__(self, d_model: int = 256) -> None:
        super().__init__()
        self.mask_embed = _MLP(d_model, d_model, d_model, 3)

    def forward(self, query_embeddings: torch.Tensor, pixel_features: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bqc,bchw->bqhw", self.mask_embed(query_embeddings), pixel_features)


class _SegmentationHead(nn.Module):
    def __init__(self, d_model: int = 256, num_heads: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.pixel_decoder = _PixelDecoder(d_model, 3)
        self.mask_predictor = _MaskPredictor(d_model)
        self.cross_attend_prompt = _SplitMHA(d_model, num_heads)
        self.cross_attn_norm = nn.LayerNorm(d_model)
        self.instance_seg_head = nn.Conv2d(d_model, d_model, kernel_size=1)
        self.semantic_seg_head = nn.Conv2d(d_model, 1, kernel_size=1)

    def forward(
        self,
        query_embeddings: torch.Tensor,
        backbone_features: list[torch.Tensor],
        encoder_hidden_states: torch.Tensor | None = None,
        prompt: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if encoder_hidden_states is not None and prompt is not None:
            enc_normed = self.cross_attn_norm(encoder_hidden_states)
            encoder_hidden_states = self.cross_attend_prompt(enc_normed, prompt, prompt, mask=prompt_mask) + encoder_hidden_states
        if encoder_hidden_states is not None:
            b = encoder_hidden_states.shape[0]
            h, w = backbone_features[-1].shape[-2:]
            enc_vis = encoder_hidden_states[:, : h * w].permute(0, 2, 1).view(b, self.d_model, h, w)
            backbone_features = list(backbone_features)
            backbone_features[-1] = enc_vis
        pixel_features = self.pixel_decoder(backbone_features)
        return self.mask_predictor(query_embeddings, self.instance_seg_head(pixel_features))


class _DotProductScoring(nn.Module):
    def __init__(self, d_model: int = 256) -> None:
        super().__init__()
        self.hs_proj = nn.Linear(d_model, d_model)
        self.prompt_proj = nn.Linear(d_model, d_model)
        self.prompt_mlp = _MLPWithNorm(d_model, 2048, d_model, 2)
        self.scale = 1.0 / (d_model ** 0.5)

    def forward(
        self, query_embeddings: torch.Tensor, prompt_embeddings: torch.Tensor, prompt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        prompt = self.prompt_mlp(prompt_embeddings)
        if prompt_mask is not None:
            weight = prompt_mask.unsqueeze(-1).to(dtype=prompt.dtype)
            pooled = (prompt * weight).sum(dim=1) / weight.sum(dim=1).clamp(min=1)
        else:
            pooled = prompt.mean(dim=1)
        hs = self.hs_proj(query_embeddings)
        pp = self.prompt_proj(pooled).unsqueeze(-1).to(hs.dtype)
        return (torch.matmul(hs, pp) * self.scale).clamp(-12.0, 12.0).squeeze(-1)


# --- Interactive SAM Prompt Encoder & Mask Decoder (from SAM31Tracker) ---

class _SAMAttention(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int, downsample_rate: int = 1) -> None:
        super().__init__()
        self.num_heads = num_heads
        internal_dim = embedding_dim // downsample_rate
        self.head_dim = internal_dim // num_heads
        self.q_proj = nn.Linear(embedding_dim, internal_dim)
        self.k_proj = nn.Linear(embedding_dim, internal_dim)
        self.v_proj = nn.Linear(embedding_dim, internal_dim)
        self.out_proj = nn.Linear(internal_dim, embedding_dim)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        b, nq, _ = q.shape
        nk = k.shape[1]
        qh = self.q_proj(q).view(b, nq, self.num_heads, self.head_dim).transpose(1, 2)
        kh = self.k_proj(k).view(b, nk, self.num_heads, self.head_dim).transpose(1, 2)
        vh = self.v_proj(v).view(b, nk, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(qh, kh, vh).transpose(1, 2).reshape(b, nq, -1)
        return self.out_proj(out)


class _TwoWayAttentionBlock(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int, mlp_dim: int = 2048, skip_first_layer_pe: bool = False) -> None:
        super().__init__()
        self.skip_first_layer_pe = skip_first_layer_pe
        self.self_attn = _SAMAttention(embedding_dim, num_heads)
        self.cross_attn_token_to_image = _SAMAttention(embedding_dim, num_heads, downsample_rate=2)
        self.cross_attn_image_to_token = _SAMAttention(embedding_dim, num_heads, downsample_rate=2)
        self.mlp = nn.Sequential(nn.Linear(embedding_dim, mlp_dim), nn.ReLU(), nn.Linear(mlp_dim, embedding_dim))
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.norm3 = nn.LayerNorm(embedding_dim)
        self.norm4 = nn.LayerNorm(embedding_dim)

    def forward(
        self, queries: torch.Tensor, keys: torch.Tensor, query_pe: torch.Tensor, key_pe: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.skip_first_layer_pe:
            queries = self.norm1(self.self_attn(queries, queries, queries))
        else:
            q = queries + query_pe
            queries = self.norm1(queries + self.self_attn(q, q, queries))
        queries = self.norm2(queries + self.cross_attn_token_to_image(queries + query_pe, keys + key_pe, keys))
        queries = self.norm3(queries + self.mlp(queries))
        keys = self.norm4(keys + self.cross_attn_image_to_token(keys + key_pe, queries + query_pe, queries))
        return queries, keys


class _TwoWayTransformer(nn.Module):
    def __init__(self, depth: int = 2, embedding_dim: int = 256, num_heads: int = 8, mlp_dim: int = 2048) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            _TwoWayAttentionBlock(embedding_dim, num_heads, mlp_dim, skip_first_layer_pe=(i == 0))
            for i in range(depth)
        ])
        self.final_attn_token_to_image = _SAMAttention(embedding_dim, num_heads, downsample_rate=2)
        self.norm_final = nn.LayerNorm(embedding_dim)

    def forward(
        self, image_embedding: torch.Tensor, image_pe: torch.Tensor, point_embedding: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        queries, keys = point_embedding, image_embedding
        for layer in self.layers:
            queries, keys = layer(queries, keys, point_embedding, image_pe)
        queries = self.norm_final(queries + self.final_attn_token_to_image(queries + point_embedding, keys + image_pe, keys))
        return queries, keys


class _PositionEmbeddingRandom(nn.Module):
    def __init__(self, num_pos_feats: int = 128) -> None:
        super().__init__()
        self.register_buffer("positional_encoding_gaussian_matrix", torch.randn(2, num_pos_feats))

    def _encode(self, normalized_coords: torch.Tensor) -> torch.Tensor:
        proj = self.positional_encoding_gaussian_matrix.to(device=normalized_coords.device, dtype=torch.float32)
        projected = 2.0 * math.pi * (2.0 * normalized_coords.float() - 1.0) @ proj
        return torch.cat([projected.sin(), projected.cos()], dim=-1).to(normalized_coords.dtype)

    def forward(self, size: tuple[int, int], device: torch.device | None = None) -> torch.Tensor:
        h, w = size
        dev = device if device is not None else self.positional_encoding_gaussian_matrix.device
        ones = torch.ones((h, w), device=dev, dtype=torch.float32)
        norm_xy = torch.stack([(ones.cumsum(1) - 0.5) / w, (ones.cumsum(0) - 0.5) / h], dim=-1)
        return self._encode(norm_xy).permute(2, 0, 1).unsqueeze(0)

    def forward_with_coords(self, pixel_coords: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
        norm = pixel_coords.clone()
        norm[:, :, 0] /= image_size[1]
        norm[:, :, 1] /= image_size[0]
        return self._encode(norm)


class _SAMPromptEncoder(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        image_embedding_size: tuple[int, int] = (72, 72),
        input_image_size: tuple[int, int] = (SAM31_IMAGE_SIZE, SAM31_IMAGE_SIZE),
    ) -> None:
        super().__init__()
        self.embed_dim = d_model
        self.image_embedding_size = image_embedding_size
        self.input_image_size = input_image_size
        self.pe_layer = _PositionEmbeddingRandom(d_model // 2)
        self.point_embeddings = nn.ModuleList([nn.Embedding(1, d_model) for _ in range(4)])
        self.not_a_point_embed = nn.Embedding(1, d_model)
        self.mask_downscaling = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=2, stride=2),
            _LayerNorm2d(4),
            nn.GELU(),
            nn.Conv2d(4, 16, kernel_size=2, stride=2),
            _LayerNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, d_model, kernel_size=1),
        )
        self.no_mask_embed = nn.Embedding(1, d_model)

    def get_dense_pe(self) -> torch.Tensor:
        return self.pe_layer(self.image_embedding_size)

    def forward(
        self,
        points: tuple[torch.Tensor, torch.Tensor] | None = None,
        boxes: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ref = points[0] if points is not None else (boxes if boxes is not None else masks)
        assert ref is not None
        b = 1
        sparse = torch.empty((b, 0, self.embed_dim), device=ref.device, dtype=ref.dtype)
        if points is not None:
            coords, labels = points
            b = coords.shape[0]
            if boxes is None:
                coords = torch.cat([coords, torch.zeros(b, 1, 2, device=coords.device, dtype=coords.dtype)], dim=1)
                labels = torch.cat([labels, -torch.ones(b, 1, device=labels.device, dtype=labels.dtype)], dim=1)
            pe = self.pe_layer.forward_with_coords(coords + 0.5, self.input_image_size)
            for i in range(4):
                pe[labels == i] += self.point_embeddings[i].weight.to(pe.dtype)
            invalid = labels == -1
            pe[invalid] = 0.0
            pe[invalid] += self.not_a_point_embed.weight.to(pe.dtype)
            sparse = torch.cat([sparse.expand(b, -1, -1), pe], dim=1)
        if boxes is not None:
            b = boxes.shape[0]
            corners = self.pe_layer.forward_with_coords(boxes.reshape(-1, 2, 2) + 0.5, self.input_image_size)
            corners[:, 0] += self.point_embeddings[2].weight.to(corners.dtype)
            corners[:, 1] += self.point_embeddings[3].weight.to(corners.dtype)
            sparse = torch.cat([sparse.expand(b, -1, -1), corners], dim=1)
        if masks is not None:
            dense = self.mask_downscaling(masks)
        else:
            dense = self.no_mask_embed.weight.to(ref.dtype).reshape(1, -1, 1, 1).expand(
                b, -1, self.image_embedding_size[0], self.image_embedding_size[1],
            )
        return sparse, dense


class _SAMMaskDecoder(nn.Module):
    def __init__(self, d_model: int = 256, num_multimask_outputs: int = 3) -> None:
        super().__init__()
        self.num_mask_tokens = num_multimask_outputs + 1
        self.transformer = _TwoWayTransformer(depth=2, embedding_dim=d_model, num_heads=8, mlp_dim=2048)
        self.iou_token = nn.Embedding(1, d_model)
        self.mask_tokens = nn.Embedding(self.num_mask_tokens, d_model)
        self.obj_score_token = nn.Embedding(1, d_model)
        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(d_model, d_model // 4, kernel_size=2, stride=2),
            _LayerNorm2d(d_model // 4),
            nn.GELU(),
            nn.ConvTranspose2d(d_model // 4, d_model // 8, kernel_size=2, stride=2),
            nn.GELU(),
        )
        self.conv_s0 = nn.Conv2d(d_model, d_model // 8, kernel_size=1)
        self.conv_s1 = nn.Conv2d(d_model, d_model // 4, kernel_size=1)
        self.output_hypernetworks_mlps = nn.ModuleList([
            _MLP(d_model, d_model, d_model // 8, 3) for _ in range(self.num_mask_tokens)
        ])
        self.iou_prediction_head = _MLP(d_model, d_model, self.num_mask_tokens, 3)
        self.pred_obj_score_head = _MLP(d_model, d_model, 1, 3)

    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        high_res_features: list[torch.Tensor] | None = None,
        multimask_output: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = sparse_prompt_embeddings.shape[0]
        dt = sparse_prompt_embeddings.dtype
        tokens = torch.cat(
            [self.obj_score_token.weight.to(dt), self.iou_token.weight.to(dt), self.mask_tokens.weight.to(dt)],
            dim=0,
        )
        tokens = torch.cat([tokens.unsqueeze(0).expand(b, -1, -1), sparse_prompt_embeddings], dim=1)
        src = image_embeddings.expand(b, -1, -1, -1) if image_embeddings.shape[0] != b else image_embeddings
        src = src + dense_prompt_embeddings
        pos_src = image_pe.expand(b, -1, -1, -1)
        bs, c, h, w = src.shape
        hs, src_out = self.transformer(src.flatten(2).permute(0, 2, 1), pos_src.flatten(2).permute(0, 2, 1), tokens)
        obj_score_tok = hs[:, 0, :]
        iou_tok = hs[:, 1, :]
        mask_toks = hs[:, 2 : 2 + self.num_mask_tokens, :]
        src_out = src_out.permute(0, 2, 1).view(bs, c, h, w)

        dc1, ln1, act1, dc2, act2 = self.output_upscaling
        if high_res_features is not None:
            upscaled = act1(ln1(dc1(src_out) + self.conv_s1(high_res_features[1])))
            upscaled = act2(dc2(upscaled) + self.conv_s0(high_res_features[0]))
        else:
            upscaled = act2(dc2(act1(ln1(dc1(src_out)))))

        hyper_in = torch.stack([mlp(mask_toks[:, i, :]) for i, mlp in enumerate(self.output_hypernetworks_mlps)], dim=1)
        masks = (hyper_in @ upscaled.flatten(2)).view(b, self.num_mask_tokens, upscaled.shape[2], upscaled.shape[3])
        iou_pred = self.iou_prediction_head(iou_tok)
        obj_score_logits = self.pred_obj_score_head(obj_score_tok)
        if multimask_output:
            return masks[:, 1:], iou_pred[:, 1:], obj_score_logits
        return masks[:, 0:1], iou_pred[:, 0:1], obj_score_logits


# --- Unified SAM 3.1 Detect Model (Detector + CLIP Text + Interactive SAM Decoder) ---

class SAM31DetectModel(nn.Module):
    """Exact pure-PyTorch subset of `sam3.1_multiplex_fp16.safetensors` needed for `SAM3_Detect`."""

    def __init__(self, d_model: int = 256, embed_dim: int = 1024, num_queries: int = 200) -> None:
        super().__init__()
        self.text_encoder = SAM3ClipTextEncoder()
        self.detector = nn.Module()
        self.detector.backbone = nn.ModuleDict({
            "vision_backbone": _SAM31VisionBackbone(embed_dim=embed_dim, d_model=d_model),
            "language_backbone": nn.ModuleDict({"resizer": nn.Linear(embed_dim, d_model)}),
        })
        self.detector.transformer = nn.Module()
        self.detector.transformer.encoder = _TransformerEncoder(d_model, 8, 2048, 6)
        self.detector.transformer.decoder = _TransformerDecoder(d_model, 8, 2048, 6, num_queries)
        self.detector.segmentation_head = _SegmentationHead(d_model, 8)
        self.detector.geometry_encoder = _GeometryEncoder(d_model, 8, 3, 7)
        self.detector.dot_prod_scoring = _DotProductScoring(d_model)

        self.tracker = nn.Module()
        self.tracker.interactive_sam_prompt_encoder = _SAMPromptEncoder(d_model)
        self.tracker.interactive_sam_mask_decoder = _SAMMaskDecoder(d_model, num_multimask_outputs=3)
        self.tracker.interactivity_no_mem_embed = nn.Parameter(torch.zeros(1, 1, d_model))

    def encode_trunk(self, image_1008: torch.Tensor) -> torch.Tensor:
        return self.detector.backbone["vision_backbone"].trunk(image_1008)

    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.text_encoder(input_ids, attention_mask)

    @staticmethod
    def _run_geo_layer(layer: _EncoderLayer, x: torch.Tensor, memory: torch.Tensor, memory_pos: torch.Tensor) -> torch.Tensor:
        x = x + layer.self_attn(layer.norm1(x))
        x = x + layer.cross_attn_image(layer.norm2(x), memory + memory_pos, memory)
        return x + layer.linear2(F.relu(layer.linear1(layer.norm3(x))))

    def detect_from_fpn(
        self,
        features: list[torch.Tensor],
        positions: list[torch.Tensor],
        *,
        text_embeddings: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        boxes: torch.Tensor | None = None,
        orig_size: tuple[int, int] | None = None,
        resize_masks: bool = True,
    ) -> dict[str, torch.Tensor]:
        if text_embeddings is not None:
            text_embeddings = self.detector.backbone["language_backbone"]["resizer"](text_embeddings)
            if text_mask is not None:
                text_mask = text_mask.bool()
        b = features[0].shape[0]
        enc_feat, enc_pos = features[-1], positions[-1]
        _, _, h, w = enc_feat.shape
        img_flat = enc_feat.flatten(2).permute(0, 2, 1)
        pos_flat = enc_pos.flatten(2).permute(0, 2, 1)

        if text_embeddings is not None or boxes is not None:
            geo_enc: _GeometryEncoder = self.detector.geometry_encoder
            geo_prompts = geo_enc(points=None, boxes=boxes, image_features=img_flat)
            geo_cls = geo_enc.norm(
                geo_enc.final_proj(geo_enc.cls_embed.weight.to(img_flat.dtype).view(1, 1, -1).expand(b, -1, -1))
            )
            for layer in geo_enc.encode:
                geo_cls = self._run_geo_layer(layer, geo_cls, img_flat, pos_flat)
            geo_cls = geo_enc.encode_norm(geo_cls)
            if text_embeddings is not None and text_embeddings.shape[0] != b:
                text_embeddings = text_embeddings.expand(b, -1, -1)
            if text_mask is not None and text_mask.shape[0] != b:
                text_mask = text_mask.expand(b, -1)
            parts = [t for t in (text_embeddings, geo_prompts, geo_cls) if t is not None]
            text_embeddings = torch.cat(parts, dim=1)
            n_new = text_embeddings.shape[1] - (text_mask.shape[1] if text_mask is not None else 0)
            if text_mask is not None:
                text_mask = torch.cat([text_mask, torch.ones(b, n_new, dtype=torch.bool, device=text_mask.device)], dim=1)
            else:
                text_mask = torch.ones(b, text_embeddings.shape[1], dtype=torch.bool, device=text_embeddings.device)

        memory = self.detector.transformer.encoder(img_flat, pos_flat, text_embeddings, text_mask)
        dec_out = self.detector.transformer.decoder(memory, pos_flat, text_embeddings, text_mask, h, w)
        query_out, pred_boxes = dec_out["decoder_output"], dec_out["pred_boxes"]
        scores = (
            self.detector.dot_prod_scoring(query_out, text_embeddings, text_mask)
            if text_embeddings is not None
            else torch.zeros(b, query_out.shape[1], device=query_out.device)
        )
        masks = self.detector.segmentation_head(
            query_out, features, encoder_hidden_states=memory, prompt=text_embeddings, prompt_mask=text_mask,
        )
        boxes_xyxy = _box_cxcywh_to_xyxy(pred_boxes)
        if orig_size is not None:
            oh, ow = orig_size
            boxes_xyxy = boxes_xyxy * torch.tensor([ow, oh, ow, oh], device=boxes_xyxy.device, dtype=boxes_xyxy.dtype)
            if resize_masks:
                masks = F.interpolate(masks, size=orig_size, mode="bilinear", align_corners=False)
        return {"boxes": boxes_xyxy, "scores": scores, "masks": masks}

    def prepare_interactive_features(self, trunk_out: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        tracker_features = self.detector.backbone["vision_backbone"].interactive_fpn(trunk_out)
        high_res = list(tracker_features[:-1])
        backbone_feat = tracker_features[-1]
        b, c, h, w = backbone_feat.shape
        feat_flat = backbone_feat.flatten(2).permute(0, 2, 1)
        feat_flat = feat_flat + self.tracker.interactivity_no_mem_embed.to(feat_flat.dtype)
        backbone_feat = feat_flat.view(b, h, w, c).permute(0, 3, 1, 2)
        return backbone_feat, high_res

    def segment_from_interactive(
        self,
        backbone_feat: torch.Tensor,
        high_res: list[torch.Tensor],
        *,
        point_inputs: dict[str, torch.Tensor] | None = None,
        box_inputs: torch.Tensor | None = None,
        mask_inputs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        device = backbone_feat.device
        pe_enc: _SAMPromptEncoder = self.tracker.interactive_sam_prompt_encoder
        decoder: _SAMMaskDecoder = self.tracker.interactive_sam_mask_decoder
        if mask_inputs is not None:
            b = mask_inputs.shape[0]
        elif box_inputs is not None:
            b = box_inputs.shape[0]
        elif point_inputs is not None:
            b = point_inputs["point_coords"].shape[0]
        else:
            b = backbone_feat.shape[0]

        if point_inputs is not None:
            sam_pts = (point_inputs["point_coords"], point_inputs["point_labels"])
            num_pts = int(point_inputs["point_labels"].size(1))
        else:
            sam_pts = (
                torch.zeros(b, 1, 2, device=device, dtype=backbone_feat.dtype),
                -torch.ones(b, 1, dtype=torch.int32, device=device),
            )
            num_pts = 0

        sam_mask_prompt = None
        if mask_inputs is not None:
            prompt_size = (pe_enc.image_embedding_size[0] * 4, pe_enc.image_embedding_size[1] * 4)
            if mask_inputs.shape[-2:] != prompt_size:
                sam_mask_prompt = F.interpolate(
                    mask_inputs, size=prompt_size, mode="bilinear", align_corners=False, antialias=True,
                )
            else:
                sam_mask_prompt = mask_inputs

        sparse, dense = pe_enc(points=sam_pts, boxes=box_inputs, masks=sam_mask_prompt)
        sparse = sparse.to(backbone_feat.dtype)
        dense = dense.to(backbone_feat.dtype)
        image_pe = pe_enc.get_dense_pe().to(device=device, dtype=backbone_feat.dtype)
        multimask = 0 < num_pts <= 1
        low_res_multimasks, ious, obj_score_logits = decoder(
            backbone_feat, image_pe, sparse, dense, high_res_features=high_res, multimask_output=multimask,
        )
        is_obj = obj_score_logits > 0
        low_res_multimasks = torch.where(
            is_obj[:, None, None],
            low_res_multimasks,
            torch.tensor(NO_OBJ_SCORE, device=device, dtype=low_res_multimasks.dtype),
        )
        high_res_multimasks = F.interpolate(
            low_res_multimasks, size=(SAM31_IMAGE_SIZE, SAM31_IMAGE_SIZE), mode="bilinear", align_corners=False,
        )
        if multimask:
            best_idx = torch.argmax(ious, dim=-1)
            batch_idx = torch.arange(b, device=device)
            return high_res_multimasks[batch_idx, best_idx].unsqueeze(1)
        return high_res_multimasks


# ---------------------------------------------------------------------------
# Checkpoint Key Remapping & Selective Tensor Loading
# ---------------------------------------------------------------------------

def _needed_checkpoint_keys(header_keys: Sequence[str]) -> list[str]:
    """Select only detector + CLIP text + interactive SAM keys (skips video memory bank weights)."""
    keep: list[str] = []
    for k in header_keys:
        if ".attn.freqs_cis" in k:
            continue
        if k.startswith("detector."):
            if ".propagation_convs." in k:
                continue
            keep.append(k)
        elif k.startswith((
            "tracker.model.interactive_sam_prompt_encoder.",
            "tracker.model.interactive_sam_mask_decoder.",
            "tracker.interactive_sam_prompt_encoder.",
            "tracker.interactive_sam_mask_decoder.",
        )) or k in ("tracker.model.interactivity_no_mem_embed", "tracker.interactivity_no_mem_embed"):
            keep.append(k)
    return keep


def remap_sam31_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Remap raw `sam3.1_multiplex_fp16.safetensors` keys into `SAM31DetectModel` key layout."""
    out: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if ".attn.freqs_cis" in k or ".propagation_convs." in k:
            continue
        # Language backbone CLIP encoder -> text_encoder.*
        if k.startswith("detector.backbone.language_backbone.encoder."):
            sub = k[len("detector.backbone.language_backbone.encoder."):]
            if sub.endswith((".in_proj_weight", ".in_proj_bias")):
                base, suffix = sub.rsplit(".in_proj_", 1)
                s = ".weight" if suffix == "weight" else ".bias"
                d = v.shape[0] // 3
                out["text_encoder." + base + ".q_proj" + s] = v[:d]
                out["text_encoder." + base + ".k_proj" + s] = v[d : 2 * d]
                out["text_encoder." + base + ".v_proj" + s] = v[2 * d :]
            else:
                out["text_encoder." + sub] = v
            continue
        if k.startswith("detector.backbone.language_backbone.") and ".resizer." not in k:
            continue

        # SAM3.1 tracker.model.* -> tracker.*
        nk = "tracker." + k[len("tracker.model."):] if k.startswith("tracker.model.") else k
        if nk.startswith("tracker.") and not (
            nk.startswith(("tracker.interactive_sam_prompt_encoder.", "tracker.interactive_sam_mask_decoder."))
            or nk == "tracker.interactivity_no_mem_embed"
        ):
            continue

        # Remap SAM decoder transformer key names
        if "sam_mask_decoder.transformer." in nk:
            nk = (
                nk.replace(".mlp.lin1.", ".mlp.0.")
                .replace(".mlp.lin2.", ".mlp.2.")
                .replace(".norm_final_attn.", ".norm_final.")
            )

        # Split fused QKV projections
        if nk.endswith((".in_proj_weight", ".in_proj_bias")):
            base, suffix = nk.rsplit(".in_proj_", 1)
            s = ".weight" if suffix == "weight" else ".bias"
            d = v.shape[0] // 3
            out[base + ".q_proj" + s] = v[:d]
            out[base + ".k_proj" + s] = v[d : 2 * d]
            out[base + ".v_proj" + s] = v[2 * d :]
        else:
            out[nk] = v
    return out


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _load_pil_rgb(source: Path | bytes) -> Image.Image:
    if isinstance(source, Path):
        with Image.open(source) as raw:
            return ImageOps.exif_transpose(raw).convert("RGB")
    with Image.open(io.BytesIO(source)) as raw:
        return ImageOps.exif_transpose(raw).convert("RGB")


def _encode_mask_png_b64(mask_hw: np.ndarray) -> str:
    arr = mask_hw.astype(np.uint8) * 255
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("ascii")


@dataclass
class SAM31Query:
    text: str = ""
    bboxes: list[dict[str, float]] | None = None
    positive_coords: list[dict[str, float]] | None = None
    negative_coords: list[dict[str, float]] | None = None
    threshold: float = 0.5
    refine_iterations: int = 2
    individual_masks: bool = True


class SAM31Runner:
    """Resident `h3-serve` runner for SAM 3.1 Multiplex detection & interactive segmentation."""

    model_id: str = DEFAULT_SAM31_MODEL_ID

    def __init__(
        self,
        model: SAM31DetectModel,
        tokenizer: SimpleCLIPTokenizer,
        *,
        model_id: str = DEFAULT_SAM31_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.device = torch.device(device)
        self._stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        if dtype is not None:
            self.dtype = dtype
        elif self.device.type == "cuda":
            self.dtype = torch.float16
        else:
            self.dtype = torch.float32

        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._sleeping = False
        self._active_requests = 0
        self._processed_images = 0
        self._processed_queries = 0
        # Repeated labels across stills share the same frozen CLIP encoder.
        self._text_cache = lru_cache(maxsize=128)(self._encode_prompt)

    def _encode_prompt(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        ids, mask = self.tokenizer.encode(text)
        ids_t = torch.tensor([ids], dtype=torch.long, device=self.device)
        mask_t = torch.tensor([mask], dtype=torch.int64, device=self.device)
        return self.model.encode_text(ids_t, mask_t).to(dtype=self.dtype), mask_t

    @property
    def is_sleeping(self) -> bool:
        with self._state_lock:
            return self._sleeping

    @property
    def active_requests(self) -> int:
        with self._state_lock:
            return self._active_requests

    def footprint_mib(self) -> float:
        return 1.8 * 1024.0

    def stats(self) -> dict[str, Any]:
        with self._state_lock:
            return {
                "active_requests": int(self._active_requests),
                "processed_images": int(self._processed_images),
                "processed_queries": int(self._processed_queries),
            }

    def sleep(self) -> None:
        with self._lock:
            with self._state_lock:
                if self._sleeping:
                    return
                if self._active_requests > 0:
                    raise RuntimeError(f"Cannot sleep {self.model_id!r} while requests are active")
            self._text_cache.cache_clear()
            _offload_module_to_pinned_cpu(self.model, self.device)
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
            _restore_module_to_device(self.model, self.device)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            with self._state_lock:
                self._sleeping = False

    def stop(self) -> None:
        with self._lock:
            self._text_cache.cache_clear()
            self.model = None  # type: ignore[assignment]
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    @classmethod
    def load(
        cls,
        model_path: str | Path,
        *,
        bpe_path: str | Path | None = None,
        model_id: str = DEFAULT_SAM31_MODEL_ID,
        device: torch.device | str = "cuda:0",
        dtype: torch.dtype | None = None,
        stamp: Callable[[str], None] = lambda _m: None,
    ) -> "SAM31Runner":
        dev = torch.device(device)
        act_dtype = dtype if dtype is not None else (torch.float16 if dev.type == "cuda" else torch.float32)

        src = Path(model_path).resolve()
        if src.is_dir():
            cands = sorted(src.glob("*.safetensors"))
            if not cands:
                raise FileNotFoundError(f"No SAM 3.1 safetensors found in {src}")
            ckpt_file = cands[0]
        else:
            ckpt_file = src
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"Missing SAM 3.1 checkpoint: {ckpt_file}")

        resolved_bpe = _resolve_clip_bpe_path(
            Path(bpe_path).resolve() if bpe_path else None,
            ckpt_file.parent,
        )
        tokenizer = SimpleCLIPTokenizer(resolved_bpe)

        stamp(f"DMA-streaming SAM 3.1 Multiplex ({ckpt_file.name})")
        with PinnedBulkLoader(dev) as bulk:
            _, hdr, _ = bulk.read_header(ckpt_file)
            needed = _needed_checkpoint_keys(list(hdr.keys()))
            raw_sd, _ = bulk.load_tensors_to_device(ckpt_file, needed)

        mapped = remap_sam31_state_dict(raw_sd)
        del raw_sd

        model = SAM31DetectModel()
        model.load_state_dict(mapped, strict=True, assign=True)
        model.eval().to(device=dev, dtype=act_dtype)
        del mapped
        return cls(model, tokenizer, model_id=model_id, device=dev, dtype=act_dtype)

    def _refine_coarse_mask(
        self,
        orig_rgb_hwc: torch.Tensor,
        coarse_mask: torch.Tensor,
        box_xyxy: torch.Tensor,
        h: int,
        w: int,
        iterations: int,
        full_features: Callable[[], tuple[torch.Tensor, list[torch.Tensor]]],
    ) -> torch.Tensor:
        # Detection supplies full-resolution logits for the selected boxes.
        combined = (coarse_mask > 0).unsqueeze(0)
        if iterations <= 0:
            return combined

        pad_frac = 0.1
        x1, y1, x2, y2 = box_xyxy.tolist()
        bw, bh = x2 - x1, y2 - y1
        cx1 = max(0, int(x1 - bw * pad_frac))
        cy1 = max(0, int(y1 - bh * pad_frac))
        cx2 = min(w, int(x2 + bw * pad_frac))
        cy2 = min(h, int(y2 + bh * pad_frac))
        if cx2 <= cx1 or cy2 <= cy1:
            return combined

        crop_h, crop_w = cy2 - cy1, cx2 - cx1
        if (crop_h, crop_w) == (h, w):
            # Padding can expand a large detection to the entire image.
            crop_feat, crop_hr = full_features()
        else:
            crop = orig_rgb_hwc[cy1:cy2, cx1:cx2, :3].permute(2, 0, 1).unsqueeze(0)
            crop_1008 = F.interpolate(
                crop, size=(SAM31_IMAGE_SIZE, SAM31_IMAGE_SIZE), mode="bilinear", align_corners=False,
            ).to(device=self.device, dtype=self.dtype)
            crop_trunk = self.model.encode_trunk(crop_1008)
            crop_feat, crop_hr = self.model.prepare_interactive_features(crop_trunk)

        mask_logit = coarse_mask[None, None, cy1:cy2, cx1:cx2]
        for _ in range(iterations):
            coarse_in = F.interpolate(
                mask_logit, size=(SAM31_IMAGE_SIZE, SAM31_IMAGE_SIZE), mode="bilinear", align_corners=False,
            )
            mask_logit = self.model.segment_from_interactive(crop_feat, crop_hr, mask_inputs=coarse_in)

        refined_crop = F.interpolate(mask_logit, size=(crop_h, crop_w), mode="bilinear", align_corners=False)
        combined[:, cy1:cy2, cx1:cx2] |= refined_crop[0].to(self.dtype) > 0
        return combined

    @torch.inference_mode()
    def segment_image(
        self,
        image_source: Path | bytes,
        queries: Sequence[SAM31Query],
        *,
        cancel_event: threading.Event | None = None,
    ) -> list[dict[str, Any]]:
        if not queries:
            return []
        img = _load_pil_rgb(image_source)
        w, h = img.size
        rgb_np = np.asarray(img, dtype=np.float32) / 255.0

        with self._state_lock:
            self._active_requests += 1
        try:
            with ThreadPoolExecutor(max_workers=2) as pool, self._lock, vision_stream(self._stream):
                if self._sleeping:
                    raise RuntimeError(f"{self.model_id!r} is sleeping; wake_up() before inference")
                orig_hwc = torch.from_numpy(np.ascontiguousarray(rgb_np)).to(device=self.device, dtype=torch.float32)
                img_1008 = F.interpolate(
                    orig_hwc.permute(2, 0, 1).unsqueeze(0),
                    size=(SAM31_IMAGE_SIZE, SAM31_IMAGE_SIZE),
                    mode="bilinear",
                    align_corners=False,
                ).to(dtype=self.dtype)

                # Run ViTDet trunk ONCE for the entire batch of queries on this image.
                trunk_out = self.model.encode_trunk(img_1008)
                det_features: list[torch.Tensor] | None = None
                det_positions: list[torch.Tensor] | None = None
                inter_feat: torch.Tensor | None = None
                inter_hr: list[torch.Tensor] | None = None

                def _get_det_fpn() -> tuple[list[torch.Tensor], list[torch.Tensor]]:
                    nonlocal det_features, det_positions
                    if det_features is None or det_positions is None:
                        det_features, det_positions = self.model.detector.backbone["vision_backbone"].detector_fpn(trunk_out)
                    return det_features, det_positions

                def _get_inter_fpn() -> tuple[torch.Tensor, list[torch.Tensor]]:
                    nonlocal inter_feat, inter_hr
                    if inter_feat is None or inter_hr is None:
                        inter_feat, inter_hr = self.model.prepare_interactive_features(trunk_out)
                    return inter_feat, inter_hr

                outputs: list[dict[str, Any]] = []
                for q in queries:
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError("Cancelled")
                    parsed_prompts = parse_sam3_prompts(q.text) if q.text.strip() else []
                    has_text = bool(parsed_prompts)
                    pos_pts = list(q.positive_coords or ())
                    neg_pts = list(q.negative_coords or ())
                    has_points = bool(pos_pts or neg_pts)
                    box_list = list(q.bboxes or ())

                    b_boxes: torch.Tensor | None = None
                    if box_list:
                        coords = [
                            [
                                (float(d["x"]) + float(d["width"]) * 0.5) / w,
                                (float(d["y"]) + float(d["height"]) * 0.5) / h,
                                float(d["width"]) / w,
                                float(d["height"]) / h,
                            ]
                            for d in box_list
                        ]
                        b_boxes = torch.tensor([coords], dtype=self.dtype, device=self.device)

                    frame_masks: list[torch.Tensor] = []
                    frame_bboxes: list[dict[str, float]] = []

                    # 1. Interactive point prompts
                    if has_points:
                        feat, hr = _get_inter_fpn()
                        all_coords = [
                            [float(p["x"]) / w * SAM31_IMAGE_SIZE, float(p["y"]) / h * SAM31_IMAGE_SIZE]
                            for p in pos_pts
                        ] + [
                            [float(p["x"]) / w * SAM31_IMAGE_SIZE, float(p["y"]) / h * SAM31_IMAGE_SIZE]
                            for p in neg_pts
                        ]
                        all_labels = [1] * len(pos_pts) + [0] * len(neg_pts)
                        pt_in = {
                            "point_coords": torch.tensor([all_coords], dtype=self.dtype, device=self.device),
                            "point_labels": torch.tensor([all_labels], dtype=torch.int32, device=self.device),
                        }
                        mask_logit = self.model.segment_from_interactive(feat, hr, point_inputs=pt_in)
                        for _ in range(max(0, int(q.refine_iterations) - 1)):
                            mask_logit = self.model.segment_from_interactive(feat, hr, mask_inputs=mask_logit)
                        m = F.interpolate(mask_logit, size=(h, w), mode="bilinear", align_corners=False)
                        frame_masks.append(m[0] > 0)

                    # 2. Interactive box prompts (when no text prompt is given)
                    if b_boxes is not None and not has_text:
                        feat, hr = _get_inter_fpn()
                        for box_cxcywh in b_boxes[0]:
                            cx, cy, bw, bh = box_cxcywh.tolist()
                            sam_box = torch.tensor(
                                [[
                                    [(cx - bw * 0.5) * SAM31_IMAGE_SIZE, (cy - bh * 0.5) * SAM31_IMAGE_SIZE],
                                    [(cx + bw * 0.5) * SAM31_IMAGE_SIZE, (cy + bh * 0.5) * SAM31_IMAGE_SIZE],
                                ]],
                                device=self.device,
                                dtype=self.dtype,
                            )
                            mask_logit = self.model.segment_from_interactive(feat, hr, box_inputs=sam_box)
                            for _ in range(max(0, int(q.refine_iterations) - 1)):
                                mask_logit = self.model.segment_from_interactive(feat, hr, mask_inputs=mask_logit)
                            m = F.interpolate(mask_logit, size=(h, w), mode="bilinear", align_corners=False)
                            frame_masks.append(m[0] > 0)

                    # 3. Text-prompted open-vocabulary detection
                    if has_text:
                        df, dp = _get_det_fpn()
                        for ptext, max_det in parsed_prompts:
                            t_emb, t_mask = self._text_cache(ptext)
                            res = self.model.detect_from_fpn(
                                df, dp, text_embeddings=t_emb, text_mask=t_mask, boxes=b_boxes, orig_size=(h, w),
                                resize_masks=False,
                            )
                            pred_boxes = res["boxes"][0]
                            scores = res["scores"][0]
                            masks = res["masks"][0]
                            # Rank the small score vector on CPU as before. Upsampling
                            # all 200 logits to 1080p would allocate ~791 MiB in fp16.
                            probs = scores.sigmoid().cpu()
                            keep = (probs > float(q.threshold)).nonzero().flatten()
                            if not keep.numel():
                                continue
                            order = keep[probs[keep].argsort(descending=True)[:max_det]]
                            kept_scores = probs[order]
                            kept_boxes = pred_boxes.cpu()[order]
                            kept_masks = masks.index_select(0, order.to(masks.device))
                            if kept_masks.shape[-2:] != (h, w):
                                kept_masks = F.interpolate(
                                    kept_masks[None], size=(h, w), mode="bilinear", align_corners=False,
                                )[0]

                            for box, score in zip(kept_boxes, kept_scores):
                                frame_bboxes.append({
                                    "x": float(box[0]),
                                    "y": float(box[1]),
                                    "width": float(box[2] - box[0]),
                                    "height": float(box[3] - box[1]),
                                    "score": float(score),
                                })
                            for cm, box in zip(kept_masks, kept_boxes):
                                frame_masks.append(
                                    self._refine_coarse_mask(
                                        orig_hwc, cm, box, h, w, int(q.refine_iterations), _get_inter_fpn,
                                    )
                                )

                    if frame_masks:
                        combined = torch.cat(frame_masks, dim=0)  # [N, H, W]
                        if not q.individual_masks:
                            combined = combined.any(dim=0, keepdim=True)
                        masks_np = combined.detach().cpu().numpy()
                        encoded = [pool.submit(_encode_mask_png_b64, mask) for mask in masks_np]
                    else:
                        encoded = []

                    outputs.append({
                        "masks_png_base64": encoded,
                        "bboxes": frame_bboxes,
                        "width": int(w),
                        "height": int(h),
                    })

                with self._state_lock:
                    self._processed_images += 1
                    self._processed_queries += len(queries)
            for output in outputs:
                output["masks_png_base64"] = [job.result() for job in output["masks_png_base64"]]
            return outputs
        finally:
            with self._state_lock:
                self._active_requests = max(0, self._active_requests - 1)

    def segment_http(
        self,
        *,
        image_source: Path | bytes,
        queries: list[dict[str, Any]],
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        parsed = [
            SAM31Query(
                text=str(item.get("text") or ""),
                bboxes=item.get("bboxes"),
                positive_coords=item.get("positive_coords"),
                negative_coords=item.get("negative_coords"),
                threshold=float(item.get("threshold", 0.5)),
                refine_iterations=int(item.get("refine_iterations", 2)),
                individual_masks=bool(item.get("individual_masks", True)),
            )
            for item in queries
        ]
        results = self.segment_image(image_source, parsed, cancel_event=cancel_event)
        return {"results": results}


__all__ = [
    "DEFAULT_SAM31_MODEL_ID",
    "SAM31DetectModel",
    "SAM31Query",
    "SAM31Runner",
    "SimpleCLIPTokenizer",
    "parse_sam3_prompts",
    "remap_sam31_state_dict",
]
