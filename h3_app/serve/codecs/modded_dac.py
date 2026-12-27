"""Shared Fish Audio Drama 3 & S2-Pro Modded-DAC Codec (`44.1 kHz <-> 10 codebooks, hop=2048`) (`h3_app.serve.codecs.modded_dac`).

Re-exports and extends the pure-PyTorch folded-weight-norm Modded-DAC implementation with
WAV encoding/decoding and sleep/wake support so co-resident Drama 3 and S2-Pro share one
single codec instance (~1.0 GiB) in VRAM.
"""

from __future__ import annotations

import io
import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

import numpy as np
import torch

from h3_app.drama3.serving.drama3_codec import (
    DECODE_CONTEXT,
    DECODE_WINDOW,
    FRAME_LENGTH,
    FRAMES_PER_SECOND,
    NUM_CODEBOOKS,
    RESIDUAL_CODEBOOK_SIZE,
    ReferenceCodesCache,
    SAMPLE_RATE,
    SEMANTIC_CODEBOOK_SIZE,
    Drama3NativeCodec as ModdedDACCodec,
    ensure_folded_codec_safetensors,
    fold_codec_weight_norm,
)
from h3_app.serve.io import PinnedBulkLoader


def encode_float32_wav(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode 1D or `(N, C)` float32 audio into an IEEE Float32 RIFF WAV byte buffer."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        channels = 1
        payload = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    else:
        channels = int(arr.shape[1])
        payload = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    byte_rate = int(sample_rate) * channels * 4
    block_align = channels * 4
    fmt = struct.pack("<HHIIHH", 3, channels, int(sample_rate), byte_rate, block_align, 32)
    return (
        b"RIFF"
        + struct.pack("<I", 36 + len(payload))
        + b"WAVEfmt "
        + struct.pack("<I", 16)
        + fmt
        + b"data"
        + struct.pack("<I", len(payload))
        + payload
    )


def encode_pcm16_wav(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode 1D or `(N, C)` float32 `[-1, 1]` audio into a PCM16 RIFF WAV byte buffer."""
    arr = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    channels = 1 if arr.ndim == 1 else int(arr.shape[1])
    pcm16 = np.ascontiguousarray(np.rint(arr * 32767.0).astype("<i2"))
    payload = pcm16.tobytes()
    byte_rate = int(sample_rate) * channels * 2
    block_align = channels * 2
    fmt = struct.pack("<HHIIHH", 1, channels, int(sample_rate), byte_rate, block_align, 16)
    return (
        b"RIFF"
        + struct.pack("<I", 36 + len(payload))
        + b"WAVEfmt "
        + struct.pack("<I", 16)
        + fmt
        + b"data"
        + struct.pack("<I", len(payload))
        + payload
    )


def _resample_1d(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    gcd = math.gcd(int(orig_sr), int(target_sr))
    up, down = int(target_sr) // gcd, int(orig_sr) // gcd
    try:
        from scipy.signal import resample_poly

        return resample_poly(samples, up, down).astype(np.float32, copy=False)
    except ImportError:
        target_len = max(1, int(round(samples.shape[0] * float(target_sr) / float(orig_sr))))
        x_old = np.linspace(0.0, 1.0, samples.shape[0], endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        return np.interp(x_new, x_old, samples).astype(np.float32, copy=False)


def decode_audio_bytes_mono(raw: bytes, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode WAV/FLAC/OGG/MP3/M4A bytes into a 1D float32 mono array at `target_sr` Hz."""
    if not raw:
        return np.zeros(0, dtype=np.float32)

    if len(raw) >= 44 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        pos = 12
        fmt_tag = 0
        channels = 1
        rate = target_sr
        bits = 16
        data_bytes: bytes | None = None
        while pos + 8 <= len(raw):
            cid = raw[pos : pos + 4]
            csz = struct.unpack_from("<I", raw, pos + 4)[0]
            b0 = pos + 8
            b1 = min(len(raw), b0 + csz)
            if cid == b"fmt " and csz >= 16:
                fmt_tag, channels, rate, _br, _al, bits = struct.unpack_from("<HHIIHH", raw, b0)
                if fmt_tag == 0xFFFE and csz >= 40:
                    fmt_tag = struct.unpack_from("<H", raw, b0 + 24)[0]
            elif cid == b"data":
                data_bytes = raw[b0:b1]
                break
            pos = b0 + csz + (csz & 1)
        if data_bytes is not None and channels >= 1:
            arr: np.ndarray | None = None
            if fmt_tag == 3 and bits == 32:
                arr = np.frombuffer(data_bytes, dtype="<f4").astype(np.float32, copy=True)
            elif fmt_tag == 3 and bits == 64:
                arr = np.frombuffer(data_bytes, dtype="<f8").astype(np.float32)
            elif fmt_tag == 1 and bits == 16:
                arr = np.frombuffer(data_bytes, dtype="<i2").astype(np.float32) / 32768.0
            elif fmt_tag == 1 and bits == 32:
                arr = np.frombuffer(data_bytes, dtype="<i4").astype(np.float32) / 2147483648.0
            elif fmt_tag == 1 and bits == 24:
                nt = len(data_bytes) // 3
                u8 = np.frombuffer(data_bytes[: nt * 3], dtype=np.uint8).reshape(nt, 3)
                i32 = u8[:, 0].astype(np.int32) | (u8[:, 1].astype(np.int32) << 8) | (u8[:, 2].astype(np.int32) << 16)
                i32 = np.where(i32 & 0x800000, i32 - 0x1000000, i32)
                arr = i32.astype(np.float32) / 8388608.0
            elif fmt_tag == 1 and bits == 8:
                arr = (np.frombuffer(data_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
            if arr is not None:
                if channels > 1:
                    frames = arr.size // channels
                    arr = arr[: frames * channels].reshape(frames, channels).mean(axis=1)
                return np.ascontiguousarray(_resample_1d(arr, int(rate), target_sr), dtype=np.float32)

    try:
        import soundfile as sf

        samples, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        arr2 = np.asarray(samples, dtype=np.float32)
        if arr2.ndim == 2:
            arr2 = arr2.mean(axis=1)
        return np.ascontiguousarray(_resample_1d(arr2, int(sr), target_sr), dtype=np.float32)
    except Exception:
        pass

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise ValueError("Unsupported audio format and `ffmpeg` is not on PATH.")
    fd, tmp_name = tempfile.mkstemp(prefix="h3_serve_audio_", suffix=".bin")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_bytes(raw)
        proc = subprocess.run(
            [ffmpeg_bin, "-nostdin", "-v", "error", "-i", str(tmp_path), "-vn", "-ac", "1", "-ar", str(int(target_sr)), "-f", "f32le", "pipe:1"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
            check=False,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
    if proc.returncode != 0 or not proc.stdout:
        raise ValueError(f"Failed to decode audio via ffmpeg: {proc.stderr.decode('utf-8', 'replace')[:240]}")
    return np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32, copy=True)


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
