"""Shared Fish Audio Drama 3 & S2-Pro Modded-DAC Codec (`44.1 kHz <-> 10 codebooks, hop=2048`) (`h3_app.serve.codecs.modded_dac`).

Self-contained pure-PyTorch implementation with zero ComfyUI or `descript-audiotools` dependency:
- Folds `codec.pth` weight-norm parameters once and caches `codec_folded_<hash>.safetensors`
  atomically on disk so subsequent `h3-serve` startups DMA straight onto a `meta`-device model
  via `PinnedBulkLoader` in `<0.1s`.
- Co-resident Drama 3 and S2-Pro share one single `ModdedDACCodec` instance (~1.0 GiB) in VRAM.
- Supports causal windowed decoding (`DECODE_WINDOW = 256, DECODE_CONTEXT = 320`, >61 dB SNR match
  to whole-take decode at bounded VRAM) and persistent SHA-256 reference-code caching.
"""

from __future__ import annotations

import collections
import hashlib
import math
import os
from pathlib import Path
import tempfile
import threading

import torch
import torch.nn as nn
import torch.nn.functional as F

from h3_app.serve.audio_io import (
    decode_audio_bytes_mono as _decode_audio_bytes_mono,
    encode_float32_wav,
    encode_pcm16_wav,
)
from h3_app.serve.io import PinnedBulkLoader

SAMPLE_RATE = 44100
FRAME_LENGTH = 2048
FRAMES_PER_SECOND = SAMPLE_RATE / float(FRAME_LENGTH)  # ~21.5332 fps
NUM_CODEBOOKS = 10
SEMANTIC_CODEBOOK_SIZE = 4096
RESIDUAL_CODEBOOK_SIZE = 1024
DECODE_WINDOW = 256
DECODE_CONTEXT = 320


class Snake1d(nn.Module):
    def __init__(self, channels: int, *, dtype=None, device=None):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones((1, channels, 1), dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        a = self.alpha.float()
        s = torch.sin(a * xf)
        out = xf + (1.0 / (a + 1e-9)) * (s * s)
        return out.to(x.dtype)


class CausalConv1d(nn.Module):
    """Causal Conv1d with `(kernel - 1) * dilation + 1 - stride` left padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        *,
        dtype=None,
        device=None,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            dtype=dtype,
            device=device,
        )
        self.stride = stride
        self.eff_kernel = (kernel_size - 1) * dilation + 1
        self.padding = self.eff_kernel - stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[-1]
        frames = math.ceil((length - self.eff_kernel + self.padding) / self.stride + 1)
        extra = max(0, (frames - 1) * self.stride + self.eff_kernel - self.padding - length)
        return self.conv(F.pad(x, (self.padding, extra)))


class CausalConvTranspose1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        *,
        dtype=None,
        device=None,
    ):
        super().__init__()
        self.conv = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dtype=dtype,
            device=device,
        )
        self.trim = kernel_size - stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv(x)
        return y[..., : y.shape[-1] - self.trim] if self.trim > 0 else y


class ResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int, *, dtype=None, device=None):
        super().__init__()
        self.block = nn.Sequential(
            Snake1d(dim, dtype=dtype, device=device),
            CausalConv1d(dim, dim, 7, dilation=dilation, dtype=dtype, device=device),
            Snake1d(dim, dtype=dtype, device=device),
            CausalConv1d(dim, dim, 1, dtype=dtype, device=device),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        return x[..., : y.shape[-1]] + y


def _codec_interleaved_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Interleaved 2x2 RoPE for codec `WindowTransformer` (`x` is `[B, H, T, D]`)."""
    xf = x.float()
    even = xf[..., 0::2]
    odd = xf[..., 1::2]
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
    return rotated.to(x.dtype)


def _codec_rope_cos_sin(length: int, head_dim: int, base: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Match Fish DAC's bf16-cached cos/sin table `[1, 1, T, D // 2]`."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    angles = torch.outer(torch.arange(length, device=device, dtype=torch.float32), inv_freq)
    cos = angles.cos().to(torch.bfloat16).float().view(1, 1, length, head_dim // 2)
    sin = angles.sin().to(torch.bfloat16).float().view(1, 1, length, head_dim // 2)
    return cos, sin


class CodecAttention(nn.Module):
    def __init__(self, dim: int, n_head: int, head_dim: int = 64, *, dtype=None, device=None):
        super().__init__()
        self.n_head = n_head
        self.head_dim = head_dim
        self.wqkv = nn.Linear(dim, 3 * n_head * head_dim, bias=False, dtype=dtype, device=device)
        self.wo = nn.Linear(n_head * head_dim, dim, bias=False, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q, k, v = (
            part.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
            for part in self.wqkv(x).chunk(3, dim=-1)
        )
        q = _codec_interleaved_rope(q, cos, sin)
        k = _codec_interleaved_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.wo(out.transpose(1, 2).reshape(b, t, -1))


class CodecFeedForward(nn.Module):
    def __init__(self, dim: int, hidden: int, *, dtype=None, device=None):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False, dtype=dtype, device=device)
        self.w3 = nn.Linear(dim, hidden, bias=False, dtype=dtype, device=device)
        self.w2 = nn.Linear(hidden, dim, bias=False, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class CodecRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5, *, dtype=None, device=None):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight.to(x.dtype)


class LayerScale(nn.Module):
    def __init__(self, dim: int, *, dtype=None, device=None):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma.to(x.dtype)


class CodecTransformerBlock(nn.Module):
    def __init__(self, dim: int, n_head: int, hidden: int, *, dtype=None, device=None):
        super().__init__()
        self.attention = CodecAttention(dim, n_head, 64, dtype=dtype, device=device)
        self.feed_forward = CodecFeedForward(dim, hidden, dtype=dtype, device=device)
        self.attention_norm = CodecRMSNorm(dim, 1e-5, dtype=dtype, device=device)
        self.ffn_norm = CodecRMSNorm(dim, 1e-5, dtype=dtype, device=device)
        self.attention_layer_scale = LayerScale(dim, dtype=dtype, device=device)
        self.ffn_layer_scale = LayerScale(dim, dtype=dtype, device=device)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attention_layer_scale(self.attention(self.attention_norm(x), cos, sin, mask))
        return x + self.ffn_layer_scale(self.feed_forward(self.ffn_norm(x)))


class WindowTransformer(nn.Module):
    def __init__(self, dim: int, n_layer: int, window: int, *, dtype=None, device=None):
        super().__init__()
        self.window = window
        self.layers = nn.ModuleList(
            CodecTransformerBlock(dim, dim // 64, 3 * dim, dtype=dtype, device=device)
            for _ in range(n_layer)
        )
        self.norm = CodecRMSNorm(dim, 1e-5, dtype=dtype, device=device)
        self._rope_mask_cache: dict[torch.device, tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _get_rope_and_mask(self, length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cached = self._rope_mask_cache.get(device)
        if cached is None or cached[0] < length:
            cap = max(length, DECODE_CONTEXT + DECODE_WINDOW)
            rows = torch.arange(cap, device=device)
            mask = (rows[None, :] <= rows[:, None]) & (rows[None, :] > rows[:, None] - self.window)
            cos, sin = _codec_rope_cos_sin(cap, 64, 10000.0, device)
            cached = (cap, cos, sin, mask)
            self._rope_mask_cache[device] = cached
        _, cos, sin, mask = cached
        return cos[:, :, :length, :], sin[:, :, :length, :], mask[:length, :length]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        length = x.shape[1]
        cos, sin, mask = self._get_rope_and_mask(length, x.device)
        for layer in self.layers:
            x = layer(x, cos, sin, mask)
        return self.norm(x).transpose(1, 2)


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, *, dtype=None, device=None):
        super().__init__()
        self.dwconv = CausalConv1d(dim, dim, 7, groups=dim, dtype=dtype, device=device)
        self.norm = nn.LayerNorm(dim, eps=1e-6, dtype=dtype, device=device)
        self.pwconv1 = nn.Linear(dim, 4 * dim, dtype=dtype, device=device)
        self.pwconv2 = nn.Linear(4 * dim, dim, dtype=dtype, device=device)
        self.gamma = nn.Parameter(torch.ones(dim, dtype=dtype, device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(self.dwconv(x).transpose(1, 2))
        y = self.pwconv2(F.gelu(self.pwconv1(y))) * self.gamma.to(x.dtype)
        return x + y.transpose(1, 2)


class VectorQuantize(nn.Module):
    def __init__(self, dim: int, codebook_size: int, codebook_dim: int = 8, *, dtype=None, device=None):
        super().__init__()
        self.in_proj = nn.Conv1d(dim, codebook_dim, 1, dtype=dtype, device=device)
        self.out_proj = nn.Conv1d(codebook_dim, dim, 1, dtype=dtype, device=device)
        self.codebook = nn.Embedding(codebook_size, codebook_dim, dtype=dtype, device=device)

    def encode(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latents = self.in_proj(z)
        flat = F.normalize(latents.transpose(1, 2).reshape(-1, latents.shape[1]).float(), dim=-1)
        cb = F.normalize(self.codebook.weight.float(), dim=-1)
        codes = (flat @ cb.T).argmax(dim=-1).view(latents.shape[0], -1)
        return self.decode(codes, z.dtype), codes

    def decode(self, codes: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        emb = self.codebook(codes).to(dtype).transpose(1, 2)
        return self.out_proj(emb)


class ResidualVectorQuantize(nn.Module):
    def __init__(self, n_codebooks: int, codebook_size: int, *, dtype=None, device=None):
        super().__init__()
        self.quantizers = nn.ModuleList(
            VectorQuantize(1024, codebook_size, 8, dtype=dtype, device=device)
            for _ in range(n_codebooks)
        )


def _resample_stage(down: bool, *, dtype=None, device=None) -> nn.Sequential:
    conv = (
        CausalConv1d(1024, 1024, 2, stride=2, dtype=dtype, device=device)
        if down
        else CausalConvTranspose1d(1024, 1024, 2, 2, dtype=dtype, device=device)
    )
    return nn.Sequential(conv, ConvNeXtBlock(1024, dtype=dtype, device=device))


class CodecQuantizer(nn.Module):
    def __init__(self, *, dtype=None, device=None):
        super().__init__()
        kw = dict(dtype=dtype, device=device)
        self.semantic_quantizer = ResidualVectorQuantize(1, SEMANTIC_CODEBOOK_SIZE, **kw)
        self.quantizer = ResidualVectorQuantize(NUM_CODEBOOKS - 1, RESIDUAL_CODEBOOK_SIZE, **kw)
        self.downsample = nn.Sequential(*(_resample_stage(True, **kw) for _ in range(2)))
        self.upsample = nn.Sequential(*(_resample_stage(False, **kw) for _ in range(2)))
        self.pre_module = WindowTransformer(1024, 8, 128, **kw)
        self.post_module = WindowTransformer(1024, 8, 128, **kw)

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        z = self.pre_module(self.downsample(z))
        sem_q, code0 = self.semantic_quantizer.quantizers[0].encode(z)
        residual = z - sem_q
        codes = [code0]
        for q in self.quantizer.quantizers:
            quantized, c = q.encode(residual)
            residual = residual - quantized
            codes.append(c)
        return torch.stack(codes, dim=1)

    def decode(self, codes: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        z = self.semantic_quantizer.quantizers[0].decode(codes[:, 0].clamp(0, SEMANTIC_CODEBOOK_SIZE - 1), dtype)
        for idx, q in enumerate(self.quantizer.quantizers):
            z = z + q.decode(codes[:, 1 + idx].clamp(0, RESIDUAL_CODEBOOK_SIZE - 1), dtype)
        return self.upsample(self.post_module(z))


class EncoderBlock(nn.Module):
    def __init__(self, dim: int, stride: int, transformer_layers: int, *, dtype=None, device=None):
        super().__init__()
        kw = dict(dtype=dtype, device=device)
        half = dim // 2
        stages: list[nn.Module] = [ResidualUnit(half, d, **kw) for d in (1, 3, 9)]
        stages += [Snake1d(half, **kw), CausalConv1d(half, dim, 2 * stride, stride=stride, **kw)]
        if transformer_layers:
            stages.append(WindowTransformer(dim, transformer_layers, 512, **kw))
        self.block = nn.Sequential(*stages)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, stride: int, *, dtype=None, device=None):
        super().__init__()
        kw = dict(dtype=dtype, device=device)
        self.block = nn.Sequential(
            Snake1d(in_dim, **kw),
            CausalConvTranspose1d(in_dim, out_dim, 2 * stride, stride, **kw),
            *(ResidualUnit(out_dim, d, **kw) for d in (1, 3, 9)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CodecEncoder(nn.Module):
    def __init__(self, *, dtype=None, device=None):
        super().__init__()
        kw = dict(dtype=dtype, device=device)
        self.block = nn.Sequential(
            CausalConv1d(1, 64, 7, **kw),
            *(EncoderBlock(dim, stride, layers, **kw) for dim, stride, layers in ((128, 2, 0), (256, 4, 0), (512, 8, 0), (1024, 8, 4))),
            Snake1d(1024, **kw),
            CausalConv1d(1024, 1024, 3, **kw),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CodecDecoder(nn.Module):
    def __init__(self, *, dtype=None, device=None):
        super().__init__()
        kw = dict(dtype=dtype, device=device)
        self.model = nn.Sequential(
            CausalConv1d(1024, 1536, 7, **kw),
            *(DecoderBlock(1536 // (2 ** i), 768 // (2 ** i), stride, **kw) for i, stride in enumerate((8, 8, 4, 2))),
            Snake1d(96, **kw),
            CausalConv1d(96, 1, 7, **kw),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class ModdedDACCodec(nn.Module):
    """Standalone Fish Audio Drama 3 / S2-Pro Modded-DAC encoder + decoder."""

    def __init__(self, *, dtype=torch.float32, device=None):
        super().__init__()
        kw = dict(dtype=dtype, device=device)
        self.encoder = CodecEncoder(**kw)
        self.quantizer = CodecQuantizer(**kw)
        self.decoder = CodecDecoder(**kw)
        self._codec_dtype = dtype
        self.lock = threading.RLock()

    def clear_runtime_caches(self) -> None:
        with self.lock:
            for sub in self.modules():
                cache = getattr(sub, "_rope_mask_cache", None)
                if isinstance(cache, dict):
                    cache.clear()

    def _param_dtype(self) -> torch.dtype:
        return self.decoder.model[0].conv.weight.dtype

    @torch.inference_mode()
    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        """Mono audio `[B, samples]` at 44.1 kHz -> int64 codes `[B, 10, frames]`."""
        with self.lock:
            rem = (-audio.shape[-1]) % FRAME_LENGTH
            if rem:
                audio = F.pad(audio, (0, rem))
            param_dtype = self._param_dtype()
            return self.quantizer.encode(self.encoder(audio.to(param_dtype).unsqueeze(1)))

    @torch.inference_mode()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Codes `[B, 10, frames]` -> mono float32 audio `[B, frames * 2048]`."""
        with self.lock:
            if codes.shape[-1] == 0:
                return torch.zeros((codes.shape[0], 0), dtype=torch.float32, device=codes.device)
            param_dtype = self._param_dtype()
            pieces: list[torch.Tensor] = []
            total_frames = codes.shape[-1]
            for start in range(0, total_frames, DECODE_WINDOW):
                first = max(0, start - DECODE_CONTEXT)
                end = min(total_frames, start + DECODE_WINDOW)
                wav = self.decoder(self.quantizer.decode(codes[..., first:end], param_dtype))[:, 0]
                pieces.append(wav[:, (start - first) * FRAME_LENGTH :].float())
            return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-1)


def fold_codec_weight_norm(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Fold both `.weight_g`/`.weight_v` and `.parametrizations.weight.original0/1` weight norms."""
    folded: dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        if key.endswith(("freqs_cis", "causal_mask")):
            continue
        matched = False
        for g_sfx, v_sfx, w_sfx in (
            (".weight_g", ".weight_v", ".weight"),
            (".parametrizations.weight.original0", ".parametrizations.weight.original1", ".weight"),
        ):
            if key.endswith(g_sfx):
                base = key[: -len(g_sfx)]
                folded[base + w_sfx] = torch._weight_norm(state[base + v_sfx].float(), tensor.float(), 0).contiguous()
                matched = True
                break
            if key.endswith(v_sfx):
                matched = True
                break
        if not matched:
            folded[key] = (tensor.float() if tensor.is_floating_point() else tensor).contiguous()
    return folded


def _atomic_write_text(dest: Path, content: str) -> None:
    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), prefix=f".{dest.name}_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(content)
        try:
            os.chmod(tmp_name, 0o644)
        except OSError:
            pass
        os.replace(tmp_name, dest)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _codec_content_fingerprint(codec_pth: Path) -> tuple[str, str]:
    """Fast (<0.2 ms) mtime- and mount-path-independent content fingerprint of `codec.pth`."""
    sample_bytes = 64 << 10
    size = codec_pth.stat().st_size
    hasher = hashlib.sha256()
    hasher.update(size.to_bytes(8, "little", signed=False))
    with codec_pth.open("rb") as fp:
        head = fp.read(sample_bytes)
        hasher.update(head)
        if size > sample_bytes:
            fp.seek(max(0, size - sample_bytes))
            hasher.update(fp.read(sample_bytes))
    digest = hasher.hexdigest()
    return digest[:12], f"v1-{size}-{digest[:24]}"


def ensure_folded_codec_safetensors(codec_pth: Path, cache_dir: Path | None = None) -> Path:
    """Fold `codec.pth` once and atomically cache `codec_folded_<hash>.safetensors` on persistent storage."""
    from safetensors.torch import save_file

    short_digest, fingerprint = _codec_content_fingerprint(codec_pth)
    dest_dir = cache_dir if cache_dir is not None else codec_pth.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    stem = f"codec_folded_{short_digest}"
    dest = dest_dir / f"{stem}.safetensors"
    marker = dest.with_suffix(".ready")
    if dest.is_file() and marker.is_file() and marker.read_text(encoding="utf-8").strip() == fingerprint:
        return dest

    lock_file = dest_dir / f".{stem}.lock"
    lock_fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        try:
            import fcntl

            fcntl.flock(lock_fd, fcntl.LOCK_EX)
        except (ImportError, OSError):
            pass
        if dest.is_file() and marker.is_file() and marker.read_text(encoding="utf-8").strip() == fingerprint:
            return dest

        raw_state = torch.load(str(codec_pth), map_location="cpu", weights_only=True)
        if isinstance(raw_state, dict) and "state_dict" in raw_state and isinstance(raw_state["state_dict"], dict):
            raw_state = raw_state["state_dict"]
        folded = fold_codec_weight_norm(raw_state)
        fd, tmp_name = tempfile.mkstemp(dir=str(dest_dir), prefix=".codec_folded_", suffix=".tmp")
        os.close(fd)
        try:
            save_file(folded, tmp_name)
            try:
                os.chmod(tmp_name, 0o644)
            except OSError:
                pass
            os.replace(tmp_name, dest)
            _atomic_write_text(marker, fingerprint + "\n")
        finally:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
    finally:
        try:
            os.close(lock_fd)
        except OSError:
            pass
    return dest


class ReferenceCodesCache:
    """Thread-safe in-memory LRU + optional persistent disk cache for encoded `[10, frames]` voice codes."""

    def __init__(self, cache_dir: Path | None = None, *, max_entries: int = 128):
        self.cache_dir = cache_dir
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_entries = max_entries
        self._mem: collections.OrderedDict[str, torch.Tensor] = collections.OrderedDict()
        self._lock = threading.Lock()

    def get(self, digest: str) -> torch.Tensor | None:
        with self._lock:
            hit = self._mem.get(digest)
            if hit is not None:
                self._mem.move_to_end(digest)
                return hit
        if self.cache_dir is not None:
            disk_file = self.cache_dir / f"{digest}.pt"
            if disk_file.is_file():
                try:
                    codes = torch.load(str(disk_file), map_location="cpu", weights_only=True)
                    if isinstance(codes, torch.Tensor) and codes.ndim == 2 and codes.shape[0] == NUM_CODEBOOKS:
                        with self._lock:
                            self._mem[digest] = codes
                            while len(self._mem) > self.max_entries:
                                self._mem.popitem(last=False)
                        return codes
                except Exception:
                    pass
        return None

    def put(self, digest: str, codes: torch.Tensor) -> None:
        clean = codes.detach().to(device="cpu", dtype=torch.int64).contiguous()
        with self._lock:
            self._mem[digest] = clean
            self._mem.move_to_end(digest)
            while len(self._mem) > self.max_entries:
                self._mem.popitem(last=False)
        if self.cache_dir is not None:
            dest = self.cache_dir / f"{digest}.pt"
            if not dest.is_file():
                tmp = ""
                try:
                    fd, tmp = tempfile.mkstemp(dir=str(self.cache_dir), prefix=".ref_", suffix=".tmp")
                    os.close(fd)
                    torch.save(clean, tmp)
                    try:
                        os.chmod(tmp, 0o644)
                    except OSError:
                        pass
                    os.replace(tmp, dest)
                except OSError:
                    pass
                finally:
                    if tmp and os.path.exists(tmp):
                        try:
                            os.unlink(tmp)
                        except OSError:
                            pass


def decode_audio_bytes_mono(raw: bytes, target_sr: int = SAMPLE_RATE):
    """Decode WAV/FLAC/OGG/MP3/M4A bytes into a 1D float32 mono array at `target_sr` Hz."""
    return _decode_audio_bytes_mono(raw, target_sr=target_sr)


def load_modded_dac_codec(
    codec_pth: Path,
    device: torch.device | str,
    *,
    cache_dir: Path | None = None,
    bulk: PinnedBulkLoader | None = None,
) -> ModdedDACCodec:
    """Fold `codec.pth` once into `codec_folded_*.safetensors` and DMA straight onto a `meta` `ModdedDACCodec`."""
    folded_path = ensure_folded_codec_safetensors(codec_pth, cache_dir)
    with torch.device("meta"):
        codec = ModdedDACCodec(dtype=torch.float32)
    own_bulk = bulk is None
    loader = bulk if bulk is not None else PinnedBulkLoader(device=device, slots=8, readers=8)
    try:
        tensors, _ = loader.load_tensors_to_device(folded_path)
    finally:
        if own_bulk:
            loader.close()
    codec.load_state_dict(tensors, strict=True, assign=True)
    codec.eval().requires_grad_(False)
    return codec


__all__ = [
    "DECODE_CONTEXT",
    "DECODE_WINDOW",
    "FRAMES_PER_SECOND",
    "FRAME_LENGTH",
    "ModdedDACCodec",
    "NUM_CODEBOOKS",
    "RESIDUAL_CODEBOOK_SIZE",
    "ReferenceCodesCache",
    "SAMPLE_RATE",
    "SEMANTIC_CODEBOOK_SIZE",
    "decode_audio_bytes_mono",
    "encode_float32_wav",
    "encode_pcm16_wav",
    "ensure_folded_codec_safetensors",
    "fold_codec_weight_norm",
    "load_modded_dac_codec",
]
