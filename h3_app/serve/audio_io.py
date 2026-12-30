"""Shared zero-dependency WAV/audio decoding, resampling, and Slaney mel DSP (`h3_app.serve.audio_io`)."""

from __future__ import annotations

import functools
import hashlib
import io
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

import numpy as np
from typing import Any

DEFAULT_ASR_SAMPLE_RATE = 16000
DEFAULT_DAC_SAMPLE_RATE = 44100


def encode_float32_wav(samples: np.ndarray, sample_rate: int = DEFAULT_DAC_SAMPLE_RATE) -> bytes:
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


def encode_pcm16_wav(samples: np.ndarray, sample_rate: int = DEFAULT_DAC_SAMPLE_RATE) -> bytes:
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


def float_wav_to_pcm16_bytes(wav_bytes: bytes) -> bytes:
    """Extract raw signed 16-bit PCM bytes from an IEEE Float32 or PCM16 RIFF WAV buffer."""
    if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        return wav_bytes
    pos = 12
    fmt_tag = 1
    bits = 16
    data_bytes = b""
    while pos + 8 <= len(wav_bytes):
        cid = wav_bytes[pos : pos + 4]
        (csz,) = struct.unpack_from("<I", wav_bytes, pos + 4)
        b0 = pos + 8
        b1 = min(len(wav_bytes), b0 + csz)
        if cid == b"fmt " and csz >= 16:
            fmt_tag, _ch, _sr, _br, _ba, bits = struct.unpack_from("<HHIIHH", wav_bytes, b0)
        elif cid == b"data":
            data_bytes = wav_bytes[b0:b1]
            break
        pos = b0 + csz + (csz & 1)
    if fmt_tag == 3 and bits == 32 and data_bytes:
        arr = np.frombuffer(data_bytes, dtype="<f4")
        return np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2").tobytes()
    if fmt_tag == 1 and bits == 16 and data_bytes:
        return data_bytes
    return wav_bytes


@functools.lru_cache(maxsize=32)
def _kaiser_polyphase_bank(up: int, down: int) -> tuple[np.ndarray, int]:
    """Build a reversed `(up, taps_per_phase)` Kaiser-windowed sinc polyphase filter bank."""
    max_rate = max(up, down)
    half_len = 16 * max_rate
    n = np.arange(-half_len, half_len + 1, dtype=np.float64)
    fc = 0.945 / float(max_rate)
    h = fc * np.sinc(fc * n) * np.kaiser(2 * half_len + 1, 6.0)
    h *= float(up) / float(np.sum(h))
    taps_per_phase = (h.shape[0] + up - 1) // up
    h_pad = np.zeros(up * taps_per_phase, dtype=np.float32)
    h_pad[: h.shape[0]] = h.astype(np.float32)
    poly_rev = np.ascontiguousarray(h_pad.reshape(taps_per_phase, up).T[:, ::-1])
    return poly_rev, half_len


def _resample_poly_sinc_fallback(samples: np.ndarray, up: int, down: int) -> np.ndarray:
    """Zero-SciPy anti-aliased polyphase Kaiser-sinc resampler matching `scipy.signal.resample_poly`."""
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    n_in = int(arr.shape[0])
    if n_in == 0 or up == down:
        return arr.astype(np.float32, copy=False)
    n_out = (n_in * up + down - 1) // down
    poly_rev, half_len = _kaiser_polyphase_bank(int(up), int(down))
    p_taps = int(poly_rev.shape[1])
    max_k = ((n_out - 1) * down + half_len) // up
    pad_left = p_taps - 1
    pad_right = max(0, max_k - n_in + 1)
    padded = np.pad(arr, (pad_left, pad_right), mode="constant")
    windows = np.lib.stride_tricks.sliding_window_view(padded, p_taps)
    out = np.empty(n_out, dtype=np.float32)
    chunk = 32768
    for start in range(0, n_out, chunk):
        stop = min(n_out, start + chunk)
        t = np.arange(start, stop, dtype=np.int64) * down + half_len
        k_idx = t // up
        phases = t % up
        out[start:stop] = np.einsum("cp,cp->c", windows[k_idx], poly_rev[phases], optimize=True)
    return out


def resample_1d(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    gcd = math.gcd(int(orig_sr), int(target_sr))
    up, down = int(target_sr) // gcd, int(orig_sr) // gcd
    try:
        from scipy.signal import resample_poly

        return resample_poly(samples, up, down).astype(np.float32, copy=False)
    except ImportError:
        return _resample_poly_sinc_fallback(samples, up, down)


def decode_riff_wav_bytes(raw: bytes, *, default_sr: int = DEFAULT_ASR_SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """Fast pure-Python RIFF WAV decoder supporting PCM 8/16/24/32 and IEEE Float 32/64."""
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("Not a RIFF WAVE stream")
    pos = 12
    fmt_tag = 0
    channels = 1
    rate = default_sr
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
    if data_bytes is None or fmt_tag not in (1, 3) or channels < 1:
        raise ValueError("Unsupported or truncated WAV chunks")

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
    else:
        raise ValueError(f"Unsupported WAV encoding (tag={fmt_tag}, bits={bits})")

    if channels > 1:
        frames = arr.size // channels
        arr = arr[: frames * channels].reshape(frames, channels).mean(axis=1)
    return arr.astype(np.float32, copy=False), int(rate)


def _decode_compressed_via_ffmpeg(
    raw_bytes: bytes,
    target_sr: int,
    *,
    source_path: Path | None = None,
    timeout: int = 300,
) -> np.ndarray:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise ValueError("Unsupported compressed audio container and `ffmpeg` is not on PATH.")
    tmp_media_path: Path | None = None
    try:
        if source_path is not None and source_path.is_file():
            ffmpeg_input = str(source_path)
        else:
            shm_dir = (
                "/dev/shm"
                if (os.name == "posix" and os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK))
                else None
            )
            fd, tmp_name = tempfile.mkstemp(prefix="h3_serve_audio_", suffix=".bin", dir=shm_dir)
            tmp_media_path = Path(tmp_name)
            with os.fdopen(fd, "wb") as tf:
                tf.write(raw_bytes)
            ffmpeg_input = str(tmp_media_path)
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-nostdin",
                "-v",
                "error",
                "-i",
                ffmpeg_input,
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(int(target_sr)),
                "-f",
                "f32le",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    finally:
        if tmp_media_path is not None:
            tmp_media_path.unlink(missing_ok=True)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()[:300]
        raise ValueError(f"Failed to decode audio stream via ffmpeg: {err or 'empty PCM output'}")
    return np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32, copy=True)


def decode_audio_bytes_mono(raw: bytes, target_sr: int = DEFAULT_DAC_SAMPLE_RATE) -> np.ndarray:
    """Decode WAV/FLAC/OGG/MP3/M4A bytes into a 1D float32 mono array at `target_sr` Hz."""
    if not raw:
        return np.zeros(0, dtype=np.float32)
    if len(raw) >= 44 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        try:
            arr, sr = decode_riff_wav_bytes(raw, default_sr=target_sr)
            return np.ascontiguousarray(resample_1d(arr, sr, target_sr), dtype=np.float32)
        except ValueError:
            pass
    try:
        import soundfile as sf

        samples, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        arr2 = np.asarray(samples, dtype=np.float32)
        if arr2.ndim == 2:
            arr2 = arr2.mean(axis=1)
        return np.ascontiguousarray(resample_1d(arr2, int(sr), target_sr), dtype=np.float32)
    except Exception:
        pass
    return _decode_compressed_via_ffmpeg(raw, target_sr, timeout=120)


def decode_audio_to_mono_16k(
    source: str | Path | bytes | np.ndarray | Any,
    *,
    target_sr: int = DEFAULT_ASR_SAMPLE_RATE,
) -> tuple[np.ndarray, str]:
    """Decode `source` into `(mono_float32_waveform, sha256_fingerprint)` at `target_sr` Hz."""
    if hasattr(source, "detach") and hasattr(source, "cpu"):
        arr = source.detach().cpu().float().numpy()
        arr = np.squeeze(arr)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        elif arr.ndim == 2:
            arr = arr.mean(axis=0 if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1] else 1)
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        return arr, hashlib.sha256(arr.tobytes()).hexdigest()[:32]

    if isinstance(source, np.ndarray):
        arr = np.asarray(source, dtype=np.float32)
        arr = np.squeeze(arr)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        elif arr.ndim == 2:
            arr = arr.mean(axis=0 if arr.shape[0] <= 8 and arr.shape[0] < arr.shape[1] else 1)
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        return arr, hashlib.sha256(arr.tobytes()).hexdigest()[:32]

    source_path: Path | None = None
    if isinstance(source, (str, Path)):
        source_path = Path(source)
        raw_bytes = source_path.read_bytes()
    elif isinstance(source, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(source)
    else:
        raise TypeError(f"Unsupported audio source type: {type(source).__name__}")

    if not raw_bytes:
        raise ValueError("Audio input is empty.")
    fingerprint = hashlib.sha256(raw_bytes).hexdigest()[:32]

    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        try:
            samples, sr = decode_riff_wav_bytes(raw_bytes, default_sr=target_sr)
            if samples.size == 0:
                raise ValueError("Audio contains zero samples.")
            return np.ascontiguousarray(resample_1d(samples, sr, target_sr), dtype=np.float32), fingerprint
        except ValueError:
            pass

    try:
        import soundfile as sf

        samples, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        arr = np.asarray(samples, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        if arr.size == 0:
            raise ValueError("Audio contains zero samples.")
        return np.ascontiguousarray(resample_1d(arr, int(sr), target_sr), dtype=np.float32), fingerprint
    except Exception:
        pass

    arr = _decode_compressed_via_ffmpeg(raw_bytes, target_sr, source_path=source_path, timeout=300)
    if arr.size == 0:
        raise ValueError("Audio decoded to zero samples.")
    return arr, fingerprint


def _hertz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray | float:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    if isinstance(freq, np.ndarray):
        mels = 3.0 * freq / 200.0
        log_region = freq >= min_log_hertz
        mels[log_region] = min_log_mel + np.log(freq[log_region] / min_log_hertz) * logstep
        return mels
    if freq >= min_log_hertz:
        return float(min_log_mel + np.log(freq / min_log_hertz) * logstep)
    return float(3.0 * freq / 200.0)


def _mel_to_hertz_slaney(mels: np.ndarray | float) -> np.ndarray | float:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    if isinstance(mels, np.ndarray):
        freq = 200.0 * mels / 3.0
        log_region = mels >= min_log_mel
        freq[log_region] = min_log_hertz * np.exp(logstep * (mels[log_region] - min_log_mel))
        return freq
    if mels >= min_log_mel:
        return float(min_log_hertz * np.exp(logstep * (mels - min_log_mel)))
    return float(200.0 * mels / 3.0)


def build_slaney_mel_filters(
    num_frequency_bins: int = 201,
    num_mel_filters: int = 80,
    min_frequency: float = 0.0,
    max_frequency: float = 8000.0,
    sampling_rate: int = DEFAULT_ASR_SAMPLE_RATE,
) -> np.ndarray:
    """Exact Slaney-normalized mel filterbank `[num_frequency_bins, num_mel_filters]` matching `WhisperFeatureExtractor`."""
    mel_min = _hertz_to_mel_slaney(min_frequency)
    mel_max = _hertz_to_mel_slaney(max_frequency)
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2)
    filter_freqs = _mel_to_hertz_slaney(mel_freqs)
    assert isinstance(filter_freqs, np.ndarray)
    fft_freqs = np.linspace(0.0, float(sampling_rate // 2), num_frequency_bins)

    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    mel_filters = np.maximum(np.zeros(1), np.minimum(down_slopes, up_slopes))

    enorm = 2.0 / (filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters])
    mel_filters *= np.expand_dims(enorm, 0)
    return mel_filters.astype(np.float32, copy=False)


__all__ = [
    "DEFAULT_ASR_SAMPLE_RATE",
    "DEFAULT_DAC_SAMPLE_RATE",
    "build_slaney_mel_filters",
    "decode_audio_bytes_mono",
    "decode_audio_to_mono_16k",
    "decode_riff_wav_bytes",
    "encode_float32_wav",
    "encode_pcm16_wav",
    "float_wav_to_pcm16_bytes",
    "resample_1d",
]
