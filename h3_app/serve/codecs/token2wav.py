"""Zero-ONNX pure-PyTorch `Token2wav` vocoder for MiniCPM-o 5.5 (`h3_app.serve.codecs.token2wav`).

Implements the complete MiniCPM-o 5.5 speech vocoding & reference-conditioning
stack in pure PyTorch + NumPy + SciPy with **zero** ``onnx``, ``onnxruntime``,
``torchaudio``, ``librosa``, ``whisper``, ``einops``, or ``pyyaml`` dependencies:

1. **Pure-Python ONNX Protobuf reader** (:func:`parse_onnx_graph`): parses ONNX
   ``ModelProto`` / ``GraphProto`` / ``NodeProto`` / ``TensorProto`` directly
   from the wire format to extract weights from ``campplus.onnx`` and
   ``speech_tokenizer_v2_25hz.onnx``.
2. **Audio frontends**: exact Kaldi 80-bin fbank (16 kHz, Povey window,
   preemphasis=0.97, DC removal), exact Whisper 128-bin Slaney log10-mel
   (16 kHz, n_fft=400, hop=160), and exact CosyVoice2/Token2wav 80-bin Slaney
   log-mel (24 kHz, n_fft=1920, hop=480, reflect pad 720).
3. **``CAMPPlus``** speaker embedding network (192-d x-vector) matching the
   exact BN-folded ONNX export shipped in ``campplus.onnx``.
4. **``S3TokenizerV2``** (25 Hz Whisper-FSMN + FSQ-6561 speech tokenizer)
   loading directly from ``speech_tokenizer_v2_25hz.onnx``.
5. **``CausalMaskedDiffWithXvec``** streaming Conformer-V2 + 16-layer DiT
   conditional flow matching (``flow.pt``).
6. **``HiFTGenerator``** neural source-filter + iSTFT vocoder
   (``hift_original.pt`` / ``hift.pt``) producing 24 kHz audio.
7. **``Token2WavCodec``** with reference prompt caching, streaming turn-start
   click suppression (silence prefix, mel floor, seam notch, overlap-add),
   and pinned-RAM sleep/wake offload support.
"""

from __future__ import annotations

import hashlib
import io
import logging
import math
import os
import struct
import threading
import wave
from bisect import bisect_left
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import get_window, resample_poly
from torch.nn.utils.parametrizations import weight_norm
from torch.nn.utils.rnn import pad_sequence

logger = logging.getLogger(__name__)

TOKEN2WAV_SAMPLE_RATE = 24000
TOKEN2WAV_TOKEN_RATE = 25
TOKEN2WAV_SAMPLES_PER_TOKEN = TOKEN2WAV_SAMPLE_RATE // TOKEN2WAV_TOKEN_RATE  # 960
TOKEN2WAV_SAMPLES_PER_MEL_FRAME = 480  # 50 Hz mel -> 24 kHz audio
TOKEN2WAV_SILENCE_TOKEN = 4218
TOKEN2WAV_CHUNK_SIZE = 25
TOKEN2WAV_MEL_CACHE_FRAMES = 8
TOKEN2WAV_FLOW_CACHE_TAIL_FRAMES = 100
TOKEN2WAV_NOISE_SEED = 123

_HIFT_WEIGHTS_FILE = "hift.pt"
_CAUSAL_VOCODER_HIFT_WEIGHTS_FILE = "hift_original.pt"
_DEFAULT_REFERENCE_AUDIO_NAMES = ("HT_ref_audio.wav", "ref_audio_en.wav")


# =============================================================================
# 1. Pure-Python ONNX Protobuf wire-format reader (zero onnx / onnxruntime)
# =============================================================================


@dataclass(frozen=True)
class OnnxNode:
    """Minimal representation of an ONNX ``NodeProto``."""

    name: str
    op_type: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


# ONNX TensorProto.DataType enum -> numpy dtype (None for BFLOAT16 handled separately)
_ONNX_DTYPE_TO_NP: dict[int, np.dtype | None] = {
    1: np.dtype("<f4"),   # FLOAT
    2: np.dtype("u1"),    # UINT8
    3: np.dtype("i1"),    # INT8
    4: np.dtype("<u2"),   # UINT16
    5: np.dtype("<i2"),   # INT16
    6: np.dtype("<i4"),   # INT32
    7: np.dtype("<i8"),   # INT64
    9: np.dtype("?"),     # BOOL
    10: np.dtype("<f2"),  # FLOAT16
    11: np.dtype("<f8"),  # DOUBLE
    12: np.dtype("<u4"),  # UINT32
    13: np.dtype("<u8"),  # UINT64
    16: None,             # BFLOAT16 (converted via torch.bfloat16)
}


def _read_varint(buf: bytes | memoryview, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


def _iter_proto_fields(
    buf: bytes | memoryview, start: int = 0, end: int | None = None
) -> Iterator[tuple[int, int, Any]]:
    pos = start
    limit = len(buf) if end is None else end
    mv = memoryview(buf)
    while pos < limit:
        tag, pos = _read_varint(mv, pos)
        field_num = tag >> 3
        wire_type = tag & 7
        if wire_type == 0:
            val, pos = _read_varint(mv, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            yield field_num, wire_type, mv[pos : pos + 8]
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(mv, pos)
            yield field_num, wire_type, mv[pos : pos + length]
            pos += length
        elif wire_type == 5:
            yield field_num, wire_type, mv[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type} at byte {pos}")


def _decode_signed_varint(val: int, bits: int = 64) -> int:
    sign_bit = 1 << (bits - 1)
    if val >= sign_bit:
        val -= 1 << bits
    return val


def _parse_tensor_proto(buf: memoryview) -> tuple[str, torch.Tensor]:
    dims: list[int] = []
    data_type = 0
    name = ""
    raw_data: bytes | None = None
    float_vals: list[float] = []
    double_vals: list[float] = []
    int32_vals: list[int] = []
    int64_vals: list[int] = []
    uint64_vals: list[int] = []

    for fn, wt, val in _iter_proto_fields(buf):
        if fn == 1:  # dims
            if wt == 0:
                dims.append(int(val))
            else:
                p = 0
                n = len(val)
                while p < n:
                    d, p = _read_varint(val, p)
                    dims.append(int(d))
        elif fn == 2:  # data_type
            data_type = int(val)
        elif fn == 4:  # float_data
            if wt == 5:
                float_vals.append(struct.unpack("<f", val)[0])
            else:
                float_vals.extend(np.frombuffer(val, dtype="<f4").tolist())
        elif fn == 5:  # int32_data
            if wt == 0:
                int32_vals.append(_decode_signed_varint(int(val), 32))
            else:
                p = 0
                n = len(val)
                while p < n:
                    v, p = _read_varint(val, p)
                    int32_vals.append(_decode_signed_varint(int(v), 32))
        elif fn == 7:  # int64_data
            if wt == 0:
                int64_vals.append(_decode_signed_varint(int(val), 64))
            else:
                p = 0
                n = len(val)
                while p < n:
                    v, p = _read_varint(val, p)
                    int64_vals.append(_decode_signed_varint(int(v), 64))
        elif fn == 8:  # name
            name = bytes(val).decode("utf-8")
        elif fn == 9:  # raw_data
            raw_data = bytes(val)
        elif fn == 10:  # double_data
            if wt == 1:
                double_vals.append(struct.unpack("<d", val)[0])
            else:
                double_vals.extend(np.frombuffer(val, dtype="<f8").tolist())
        elif fn == 11:  # uint64_data
            if wt == 0:
                uint64_vals.append(int(val))
            else:
                p = 0
                n = len(val)
                while p < n:
                    v, p = _read_varint(val, p)
                    uint64_vals.append(int(v))

    shape = tuple(dims)
    if data_type == 16:  # BFLOAT16
        if raw_data is not None:
            arr = np.frombuffer(raw_data, dtype="<u2").copy()
        elif int32_vals:
            arr = np.asarray(int32_vals, dtype="<u2")
        else:
            arr = np.zeros(int(np.prod(shape)) if shape else 1, dtype="<u2")
        t = torch.from_numpy(arr.view(np.uint16)).view(torch.bfloat16)
        return name, t.reshape(shape) if shape else t.reshape(())

    np_dtype = _ONNX_DTYPE_TO_NP.get(data_type)
    if np_dtype is None:
        raise ValueError(f"Unsupported ONNX TensorProto data_type={data_type} for {name!r}")

    if raw_data is not None:
        arr = np.frombuffer(raw_data, dtype=np_dtype).copy()
    elif data_type == 1:
        arr = np.asarray(float_vals, dtype=np.float32)
    elif data_type == 11:
        arr = np.asarray(double_vals, dtype=np.float64)
    elif data_type == 7:
        arr = np.asarray(int64_vals, dtype=np.int64)
    elif data_type in (12, 13):
        arr = np.asarray(uint64_vals, dtype=np_dtype)
    elif data_type == 10:
        arr = np.asarray(int32_vals, dtype=np.uint16).view(np.float16).copy()
    elif data_type == 9:
        arr = np.asarray(int32_vals, dtype=np.bool_)
    else:
        arr = np.asarray(int32_vals, dtype=np_dtype)

    if shape:
        arr = arr.reshape(shape)
    elif arr.size == 1:
        arr = arr.reshape(())
    # PyTorch does not have native uint32/uint64 tensors on all builds
    if arr.dtype == np.uint32:
        arr = arr.astype(np.int64)
    elif arr.dtype == np.uint64:
        arr = arr.astype(np.int64)
    return name, torch.from_numpy(arr)


def parse_onnx_graph(onnx_path: str | Path) -> tuple[list[OnnxNode], dict[str, torch.Tensor]]:
    """Parse ONNX ``GraphProto`` nodes and initializers using pure Python."""
    data = Path(onnx_path).read_bytes()
    graph_buf: memoryview | None = None
    for fn, _wt, val in _iter_proto_fields(data):
        if fn == 7:  # ModelProto.graph
            graph_buf = val
            break
    if graph_buf is None:
        raise ValueError(f"No GraphProto (field 7) found in ONNX file: {onnx_path}")

    nodes: list[OnnxNode] = []
    initializers: dict[str, torch.Tensor] = {}
    for fn, _wt, val in _iter_proto_fields(graph_buf):
        if fn == 1:  # GraphProto.node
            inputs: list[str] = []
            outputs: list[str] = []
            node_name = ""
            op_type = ""
            for nf, _nwt, nv in _iter_proto_fields(val):
                if nf == 1:
                    inputs.append(bytes(nv).decode("utf-8"))
                elif nf == 2:
                    outputs.append(bytes(nv).decode("utf-8"))
                elif nf == 3:
                    node_name = bytes(nv).decode("utf-8")
                elif nf == 4:
                    op_type = bytes(nv).decode("utf-8")
            nodes.append(
                OnnxNode(
                    name=node_name,
                    op_type=op_type,
                    inputs=tuple(inputs),
                    outputs=tuple(outputs),
                )
            )
        elif fn == 5:  # GraphProto.initializer
            t_name, tensor = _parse_tensor_proto(val)
            if t_name:
                initializers[t_name] = tensor
    return nodes, initializers


# =============================================================================
# 2. Pure-PyTorch audio loading, resampling & mel / fbank frontends
# =============================================================================


def resample_audio_np(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample 1-D or 2-D ``(C, T)`` float32 audio using ``scipy.signal.resample_poly``."""
    arr = np.asarray(audio, dtype=np.float32)
    if src_sr == dst_sr or arr.size == 0:
        return arr
    g = math.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    if arr.ndim == 1:
        return resample_poly(arr, up, down).astype(np.float32, copy=False)
    channels = [resample_poly(arr[c], up, down).astype(np.float32, copy=False) for c in range(arr.shape[0])]
    return np.stack(channels, axis=0)


def load_wav_audio(source: str | Path | bytes | np.ndarray, sample_rate: int | None = None) -> tuple[np.ndarray, int]:
    """Load WAV audio into float32 ``(C, T)`` in ``[-1, 1]`` plus its sample rate.

    Supports file paths, raw WAV bytes, or already-decoded NumPy arrays (requires
    ``sample_rate`` when passing a NumPy array). Falls back to ``soundfile`` or
    ``scipy.io.wavfile`` for non-PCM WAV encodings (e.g. IEEE float WAV).
    """
    if isinstance(source, np.ndarray):
        if sample_rate is None:
            raise ValueError("sample_rate is required when passing a numpy array")
        arr = np.asarray(source, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        elif arr.ndim == 2 and arr.shape[0] > arr.shape[1] and arr.shape[1] <= 8:
            arr = arr.T
        return np.ascontiguousarray(arr, dtype=np.float32), int(sample_rate)

    raw_bytes = source if isinstance(source, (bytes, bytearray, memoryview)) else Path(source).read_bytes()
    raw_bytes = bytes(raw_bytes)
    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if sampwidth == 2:
            pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        elif sampwidth == 1:
            pcm = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sampwidth == 4:
            pcm = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
        elif sampwidth == 3:
            b = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
            s = (
                b[:, 0].astype(np.int32)
                | (b[:, 1].astype(np.int32) << 8)
                | (b[:, 2].astype(np.int32) << 16)
            )
            s = np.where(s & 0x800000, s - 0x1000000, s)
            pcm = s.astype(np.float32) / 8388608.0
        else:
            raise ValueError(f"Unsupported WAV sampwidth={sampwidth}")
        if n_channels > 1:
            pcm = pcm.reshape(-1, n_channels).T
        else:
            pcm = pcm[None, :]
        return np.ascontiguousarray(pcm, dtype=np.float32), int(sr)
    except Exception:
        from scipy.io import wavfile

        sr, data = wavfile.read(io.BytesIO(raw_bytes))
        if np.issubdtype(data.dtype, np.integer):
            info = np.iinfo(data.dtype)
            scale = float(max(abs(info.min), info.max))
            arr = data.astype(np.float32) / scale
        else:
            arr = data.astype(np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        else:
            arr = arr.T
        return np.ascontiguousarray(arr, dtype=np.float32), int(sr)


@lru_cache(maxsize=16)
def slaney_mel_filterbank(
    sr: int, n_fft: int, n_mels: int, fmin: float = 0.0, fmax: float | None = None
) -> np.ndarray:
    """Exact Slaney-normalized mel filterbank matching ``librosa.filters.mel`` and Whisper."""
    fmax_val = float(sr) / 2.0 if fmax is None else float(fmax)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - 0.0) / f_sp
    logstep = math.log(6.4) / 27.0

    def _hz_to_mel(freq: float) -> float:
        if freq >= min_log_hz:
            return min_log_mel + math.log(freq / min_log_hz) / logstep
        return freq / f_sp

    def _mel_to_hz(mels: np.ndarray) -> np.ndarray:
        hz = mels * f_sp
        log_mask = mels >= min_log_mel
        hz[log_mask] = min_log_hz * np.exp(logstep * (mels[log_mask] - min_log_mel))
        return hz

    m_min = _hz_to_mel(float(fmin))
    m_max = _hz_to_mel(fmax_val)
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = _mel_to_hz(m_pts)
    fftfreqs = np.linspace(0.0, float(sr) / 2.0, n_fft // 2 + 1, dtype=np.float64)
    fdiff = np.diff(f_pts)
    ramps = f_pts[:, None] - fftfreqs[None, :]
    weights = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


@lru_cache(maxsize=4)
def _kaldi_mel_banks(
    num_bins: int = 80,
    window_length_padded: int = 512,
    sample_freq: float = 16000.0,
    low_freq: float = 20.0,
    high_freq: float = 8000.0,
) -> torch.Tensor:
    """Exact Kaldi mel filterbank matching ``torchaudio.compliance.kaldi.get_mel_banks``."""
    num_fft_bins = window_length_padded // 2
    nyquist = 0.5 * sample_freq
    hi = nyquist + high_freq if high_freq <= 0.0 else high_freq
    fft_bin_width = sample_freq / window_length_padded

    def _mel(f: float) -> float:
        return 1127.0 * math.log(1.0 + f / 700.0)

    mel_low = _mel(low_freq)
    mel_high = _mel(hi)
    mel_delta = (mel_high - mel_low) / (num_bins + 1)
    bins = np.arange(num_bins, dtype=np.float64)[:, None]
    left_mel = mel_low + bins * mel_delta
    center_mel = mel_low + (bins + 1.0) * mel_delta
    right_mel = mel_low + (bins + 2.0) * mel_delta

    fft_bins = np.arange(num_fft_bins, dtype=np.float64)[None, :]
    mel_freqs = 1127.0 * np.log(1.0 + (fft_bin_width * fft_bins) / 700.0)
    up_slope = (mel_freqs - left_mel) / (center_mel - left_mel)
    down_slope = (right_mel - mel_freqs) / (right_mel - center_mel)
    fb = np.maximum(0.0, np.minimum(up_slope, down_slope))
    # Pad Nyquist bin with 0 (Kaldi convention: 257 bins for n_fft=512)
    fb_padded = np.zeros((num_bins, num_fft_bins + 1), dtype=np.float32)
    fb_padded[:, :num_fft_bins] = fb.astype(np.float32)
    return torch.from_numpy(fb_padded)


def kaldi_fbank_80(
    waveform_16k: torch.Tensor,
    *,
    sample_frequency: int = 16000,
    num_mel_bins: int = 80,
    frame_length_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    preemphasis: float = 0.97,
    low_freq: float = 20.0,
    high_freq: float = 0.0,
) -> torch.Tensor:
    """Pure-PyTorch Kaldi 80-bin log-mel filterbank matching ``torchaudio.compliance.kaldi.fbank``.

    Args:
        waveform_16k: ``(T,)`` or ``(1, T)`` float32 waveform at ``sample_frequency``.
    Returns:
        ``(num_frames, num_mel_bins)`` float32 log-mel features.
    """
    wav = waveform_16k.reshape(-1).to(torch.float32)
    win_len = int(round(sample_frequency * frame_length_ms * 0.001))
    hop_len = int(round(sample_frequency * frame_shift_ms * 0.001))
    n_fft = 1 << (win_len - 1).bit_length()
    if wav.numel() < win_len:
        wav = F.pad(wav, (0, win_len - wav.numel()))
    num_frames = 1 + (wav.numel() - win_len) // hop_len
    frames = wav.as_strided(size=(num_frames, win_len), stride=(hop_len, 1)).clone()
    # remove_dc_offset=True
    frames = frames - frames.mean(dim=1, keepdim=True)
    # preemphasis=0.97 (Kaldi pads left by repeating sample 0)
    if preemphasis != 0.0:
        prev = torch.cat([frames[:, :1], frames[:, :-1]], dim=1)
        frames = frames - preemphasis * prev
    # Povey window: hann(periodic=False) ** 0.85
    n = torch.arange(win_len, device=wav.device, dtype=torch.float32)
    povey = (0.5 - 0.5 * torch.cos(2.0 * math.pi * n / float(win_len - 1))).pow(0.85)
    frames = frames * povey.unsqueeze(0)
    if n_fft > win_len:
        frames = F.pad(frames, (0, n_fft - win_len))
    spectrum = torch.fft.rfft(frames, n=n_fft)
    power = spectrum.real.pow(2) + spectrum.imag.pow(2)
    mel_fb = _kaldi_mel_banks(
        num_bins=num_mel_bins,
        window_length_padded=n_fft,
        sample_freq=float(sample_frequency),
        low_freq=low_freq,
        high_freq=high_freq,
    ).to(device=wav.device, dtype=torch.float32)
    energies = torch.matmul(power, mel_fb.transpose(0, 1))
    eps = float(torch.finfo(torch.float32).eps)
    return torch.log(torch.clamp(energies, min=eps))


def whisper_log_mel_spectrogram(
    waveform_16k: torch.Tensor,
    *,
    n_mels: int = 128,
    n_fft: int = 400,
    hop_length: int = 160,
    sr: int = 16000,
) -> torch.Tensor:
    """Pure-PyTorch Whisper log10-mel spectrogram matching ``whisper.log_mel_spectrogram``."""
    wav = waveform_16k.reshape(-1).to(torch.float32)
    window = torch.hann_window(n_fft, device=wav.device, dtype=torch.float32)
    stft = torch.stft(
        wav,
        n_fft=n_fft,
        hop_length=hop_length,
        window=window,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )
    magnitudes = stft[..., :-1].abs().pow(2)
    filters = torch.from_numpy(slaney_mel_filterbank(sr, n_fft, n_mels)).to(
        device=wav.device, dtype=torch.float32
    )
    mel_spec = filters @ magnitudes
    log_spec = torch.clamp(mel_spec, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec


@lru_cache(maxsize=2)
def _prompt_mel_filters() -> tuple[torch.Tensor, torch.Tensor]:
    fb = slaney_mel_filterbank(24000, 1920, 80, fmin=0.0, fmax=8000.0)
    return torch.from_numpy(fb).float(), torch.hann_window(1920)


def prompt_mel_spectrogram(audio_24k: torch.Tensor) -> torch.Tensor:
    """Compute the checkpoint's 24 kHz, 80-bin, 50 Hz prompt mel features ``(B, 80, T)``."""
    if audio_24k.ndim == 1:
        audio_24k = audio_24k.unsqueeze(0)
    mel, window = _prompt_mel_filters()
    audio = F.pad(audio_24k.to(torch.float32).unsqueeze(1), (720, 720), mode="reflect").squeeze(1)
    spec = torch.view_as_real(
        torch.stft(
            audio,
            1920,
            hop_length=480,
            win_length=1920,
            window=window.to(audio.device),
            center=False,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
    )
    mag = torch.sqrt(spec.pow(2).sum(-1) + 1e-9)
    return torch.log(torch.clamp(torch.matmul(mel.to(audio.device), mag), min=1e-5))


# =============================================================================
# 3. Pure-PyTorch CAMPPlus speaker encoder (loads directly from campplus.onnx)
# =============================================================================


class _FoldedBasicResBlock(nn.Module):
    """BasicResBlock with ONNX-folded Conv2d+BatchNorm2d."""

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=(stride, 1), padding=1, bias=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=True)
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=(stride, 1), bias=True)
            )
        else:
            self.shortcut = nn.Sequential()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.conv1(x))
        out = self.conv2(out)
        out = out + self.shortcut(x)
        return F.relu(out)


class _FoldedFCM(nn.Module):
    def __init__(self, m_channels: int = 32, feat_dim: int = 80) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, m_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.layer1 = nn.Sequential(
            _FoldedBasicResBlock(m_channels, m_channels, stride=2),
            _FoldedBasicResBlock(m_channels, m_channels, stride=1),
        )
        self.layer2 = nn.Sequential(
            _FoldedBasicResBlock(m_channels, m_channels, stride=2),
            _FoldedBasicResBlock(m_channels, m_channels, stride=1),
        )
        self.conv2 = nn.Conv2d(m_channels, m_channels, kernel_size=3, stride=(2, 1), padding=1, bias=True)
        self.out_channels = m_channels * (feat_dim // 8)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.conv1(x.unsqueeze(1)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = F.relu(self.conv2(out))
        b, c, f, t = out.shape
        return out.reshape(b, c * f, t)


class _CAMLayer(nn.Module):
    def __init__(
        self,
        bn_channels: int,
        out_channels: int,
        kernel_size: int,
        padding: int,
        dilation: int,
        reduction: int = 2,
    ) -> None:
        super().__init__()
        self.linear_local = nn.Conv1d(
            bn_channels, out_channels, kernel_size, stride=1, padding=padding, dilation=dilation, bias=False
        )
        self.linear1 = nn.Conv1d(bn_channels, bn_channels // reduction, 1, bias=True)
        self.linear2 = nn.Conv1d(bn_channels // reduction, out_channels, 1, bias=True)

    @staticmethod
    def _seg_pooling(x: torch.Tensor, seg_len: int = 100) -> torch.Tensor:
        seg = F.avg_pool1d(x, kernel_size=seg_len, stride=seg_len, ceil_mode=True)
        shape = seg.shape
        seg = seg.unsqueeze(-1).expand(*shape, seg_len).reshape(*shape[:-1], -1)
        return seg[..., : x.shape[-1]]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.linear_local(x)
        context = x.mean(-1, keepdim=True) + self._seg_pooling(x)
        m = torch.sigmoid(self.linear2(F.relu(self.linear1(context))))
        return y * m


class _FoldedCAMDenseTDNNLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bn_channels: int,
        kernel_size: int,
        dilation: int,
    ) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2 * dilation
        self.nonlinear1 = nn.Sequential(OrderedDict([("batchnorm", nn.BatchNorm1d(in_channels))]))
        self.linear1 = nn.Conv1d(in_channels, bn_channels, 1, bias=True)  # folded nonlinear2.batchnorm
        self.cam_layer = _CAMLayer(bn_channels, out_channels, kernel_size, padding, dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.nonlinear1(x))
        h = F.relu(self.linear1(h))
        return self.cam_layer(h)


class _FoldedCAMDenseTDNNBlock(nn.Module):
    def __init__(
        self,
        num_layers: int,
        in_channels: int,
        out_channels: int,
        bn_channels: int,
        kernel_size: int,
        dilation: int,
    ) -> None:
        super().__init__()
        for i in range(num_layers):
            self.add_module(
                f"tdnnd{i + 1}",
                _FoldedCAMDenseTDNNLayer(
                    in_channels=in_channels + i * out_channels,
                    out_channels=out_channels,
                    bn_channels=bn_channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                ),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.children():
            x = torch.cat([x, layer(x)], dim=1)
        return x


class _FoldedTransitLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, bias: bool) -> None:
        super().__init__()
        self.nonlinear = nn.Sequential(OrderedDict([("batchnorm", nn.BatchNorm1d(in_channels))]))
        self.linear = nn.Conv1d(in_channels, out_channels, 1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(F.relu(self.nonlinear(x)))


class _FoldedTDNNLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5, stride: int = 2) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.linear = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.linear(x))


class _StatsPool(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1)
        std = x.std(dim=-1, unbiased=True)
        return torch.cat([mean, std], dim=-1)


class _DenseLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.linear = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        self.nonlinear = nn.Sequential(OrderedDict([("batchnorm", nn.BatchNorm1d(out_channels, affine=False))]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = self.linear(x.unsqueeze(-1)).squeeze(-1)
        else:
            x = self.linear(x)
        return self.nonlinear(x)


class CAMPPlus(nn.Module):
    """Pure-PyTorch 3D-Speaker CAMPPlus matching the exact BN-folded ``campplus.onnx`` graph."""

    def __init__(
        self,
        feat_dim: int = 80,
        embedding_size: int = 192,
        growth_rate: int = 32,
        bn_size: int = 4,
        init_channels: int = 128,
    ) -> None:
        super().__init__()
        self.head = _FoldedFCM(feat_dim=feat_dim)
        channels = self.head.out_channels
        xvec = OrderedDict[str, nn.Module]()
        xvec["tdnn"] = _FoldedTDNNLayer(channels, init_channels, kernel_size=5, stride=2)
        channels = init_channels
        for idx, (num_layers, kernel_size, dilation) in enumerate(zip((12, 24, 16), (3, 3, 3), (1, 2, 2))):
            xvec[f"block{idx + 1}"] = _FoldedCAMDenseTDNNBlock(
                num_layers=num_layers,
                in_channels=channels,
                out_channels=growth_rate,
                bn_channels=bn_size * growth_rate,
                kernel_size=kernel_size,
                dilation=dilation,
            )
            channels += num_layers * growth_rate
            # transit3 has out_nonlinear.batchnorm folded into its Conv1d weight+bias
            xvec[f"transit{idx + 1}"] = _FoldedTransitLayer(channels, channels // 2, bias=(idx == 2))
            channels //= 2
        xvec["out_relu"] = nn.ReLU(inplace=True)
        xvec["stats"] = _StatsPool()
        xvec["dense"] = _DenseLayer(channels * 2, embedding_size)
        self.xvector = nn.Sequential(xvec)

    def forward(self, fbank: torch.Tensor) -> torch.Tensor:
        """Args: ``fbank`` of shape ``(B, T, 80)`` -> returns ``(B, 192)``."""
        x = fbank.permute(0, 2, 1)
        x = self.head(x)
        return self.xvector(x)


def _campplus_onnx_node_to_prefix(node_name: str) -> str:
    """Convert ONNX node name like ``/head/layer1/layer1.0/conv1/Conv`` -> ``head.layer1.0.conv1``."""
    parts = [p for p in node_name.strip("/").split("/") if p]
    if parts and parts[-1] in ("Conv", "BatchNormalization"):
        parts = parts[:-1]
    cleaned: list[str] = []
    for part in parts:
        # Collapse PyTorch Sequential export names: layer1 / layer1.0 -> layer1.0
        if cleaned and part.startswith(cleaned[-1] + "."):
            cleaned[-1] = part
        else:
            cleaned.append(part)
    return ".".join(cleaned)


def load_campplus_weights_from_onnx(onnx_path: str | Path) -> dict[str, torch.Tensor]:
    """Extract PyTorch state_dict for :class:`CAMPPlus` directly from ``campplus.onnx``."""
    nodes, initializers = parse_onnx_graph(onnx_path)
    state: dict[str, torch.Tensor] = {}
    for node in nodes:
        if node.op_type == "Conv":
            prefix = _campplus_onnx_node_to_prefix(node.name)
            w_name = node.inputs[1]
            state[f"{prefix}.weight"] = initializers[w_name].to(torch.float32)
            if len(node.inputs) >= 3 and node.inputs[2] in initializers:
                state[f"{prefix}.bias"] = initializers[node.inputs[2]].to(torch.float32)
        elif node.op_type == "BatchNormalization":
            prefix = _campplus_onnx_node_to_prefix(node.name)
            # ONNX BatchNormalization inputs: (X, scale, B, input_mean, input_var)
            if len(node.inputs) >= 5:
                scale_name, bias_name, mean_name, var_name = node.inputs[1:5]
                if scale_name in initializers:
                    state[f"{prefix}.weight"] = initializers[scale_name].to(torch.float32)
                if bias_name in initializers:
                    state[f"{prefix}.bias"] = initializers[bias_name].to(torch.float32)
                if mean_name in initializers:
                    state[f"{prefix}.running_mean"] = initializers[mean_name].to(torch.float32)
                if var_name in initializers:
                    state[f"{prefix}.running_var"] = initializers[var_name].to(torch.float32)
    return state


def load_campplus_from_onnx(onnx_path: str | Path) -> CAMPPlus:
    """Instantiate :class:`CAMPPlus` and load weights from ``campplus.onnx`` with ``strict=True``."""
    model = CAMPPlus()
    weights = load_campplus_weights_from_onnx(onnx_path)
    model.load_state_dict(weights, strict=True)
    model.eval()
    return model


# =============================================================================
# 4. Pure-PyTorch S3TokenizerV2 (loads directly from speech_tokenizer_v2_25hz.onnx)
# =============================================================================


class _S3LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).type(x.dtype)


class _S3Linear(nn.Linear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


class _S3Conv1d(nn.Conv1d):
    def _conv_forward(self, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        return super()._conv_forward(x, weight.to(x.dtype), None if bias is None else bias.to(x.dtype))


def _s3_precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0) -> torch.Tensor:
    freqs = 1.0 / theta ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim)
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return torch.cat((freqs_cis, freqs_cis), dim=-1)


def _s3_apply_rotary_emb(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    real = torch.view_as_real(freqs_cis)
    cos = real[:, :, 0].unsqueeze(0).unsqueeze(2)
    sin = real[:, :, 1].unsqueeze(0).unsqueeze(2)
    half_d = xq.shape[-1] // 2
    xq_r = torch.cat((-xq[..., half_d:], xq[..., :half_d]), dim=-1)
    xk_r = torch.cat((-xk[..., half_d:], xk[..., :half_d]), dim=-1)
    return xq * cos + xq_r * sin, xk * cos + xk_r * sin


def _make_non_pad_mask(lengths: torch.Tensor, max_len: int = 0) -> torch.Tensor:
    batch_size = lengths.size(0)
    limit = max_len if max_len > 0 else int(lengths.max().item())
    seq_range = torch.arange(0, limit, dtype=torch.int64, device=lengths.device)
    return ~(seq_range.unsqueeze(0).expand(batch_size, limit) >= lengths.unsqueeze(-1))


def _mask_to_bias(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return (1.0 - mask.to(dtype)) * -10000000000.0


class _FSQCodebook(nn.Module):
    def __init__(self, dim: int, level: int = 3) -> None:
        super().__init__()
        self.project_down = nn.Linear(dim, 8)
        self.level = level

    @torch.inference_mode()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.project_down(x.reshape(b * t, d)).float()
        levels = int(self.level)
        eps = 1e-6
        h = torch.clamp(torch.tanh(h), -1.0 + eps, 1.0 - eps)
        h = ((h + 1.0) * (levels - 1) / 2.0).round().to(torch.int64)
        powers = levels ** torch.arange(h.size(-1), device=h.device, dtype=torch.int64)
        idx = (h * powers.unsqueeze(0)).sum(dim=-1)
        return idx.reshape(b, t).int()


class _FSQVectorQuantization(nn.Module):
    def __init__(self, dim: int, codebook_size: int = 6561) -> None:
        super().__init__()
        if codebook_size != 3**8:
            raise ValueError(f"Expected FSQ codebook_size=6561, got {codebook_size}")
        self.codebook = _FSQCodebook(dim=dim, level=3)
        self.codebook_size = codebook_size

    @torch.inference_mode()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.codebook.encode(x)


class _FSMNMultiHeadAttention(nn.Module):
    def __init__(self, n_state: int, n_head: int, kernel_size: int = 31) -> None:
        super().__init__()
        self.n_head = n_head
        self.query = _S3Linear(n_state, n_state)
        self.key = _S3Linear(n_state, n_state, bias=False)
        self.value = _S3Linear(n_state, n_state)
        self.out = _S3Linear(n_state, n_state)
        self.fsmn_block = nn.Conv1d(
            n_state, n_state, kernel_size, stride=1, padding=0, groups=n_state, bias=False
        )
        left_pad = (kernel_size - 1) // 2
        right_pad = kernel_size - 1 - left_pad
        self.pad_fn = nn.ConstantPad1d((left_pad, right_pad), 0.0)

    def _forward_fsmn(self, inputs: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        b, t = inputs.shape[:2]
        x = inputs.view(b, t, -1)
        if mask is not None and mask.size(2) > 0:
            x = x * mask
        h = self.fsmn_block(self.pad_fn(x.transpose(1, 2))).transpose(1, 2) + x
        return h * mask if mask is not None else h

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        mask_pad: torch.Tensor | None = None,
        freqs_cis: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        d = q.shape[-1]
        scale = (d // self.n_head) ** (-0.25)
        q = q.view(*q.shape[:2], self.n_head, -1)
        k = k.view(*k.shape[:2], self.n_head, -1)
        v = v.view(*v.shape[:2], self.n_head, -1)
        if freqs_cis is not None:
            q, k = _s3_apply_rotary_emb(q, k, freqs_cis)
        fsm_memory = self._forward_fsmn(v, mask_pad)
        q = q.permute(0, 2, 1, 3) * scale
        k = k.permute(0, 2, 3, 1) * scale
        v = v.permute(0, 2, 1, 3)
        qk = q @ k
        if mask is not None:
            qk = qk + mask
        w = torch.softmax(qk.float(), dim=-1).to(q.dtype)
        wv = (w @ v).permute(0, 2, 1, 3).flatten(start_dim=2)
        return self.out(wv) + fsm_memory


class _S3ResidualAttentionBlock(nn.Module):
    def __init__(self, n_state: int, n_head: int, kernel_size: int = 31) -> None:
        super().__init__()
        self.attn = _FSMNMultiHeadAttention(n_state, n_head, kernel_size)
        self.attn_ln = _S3LayerNorm(n_state, eps=1e-6)
        self.mlp = nn.Sequential(
            _S3Linear(n_state, n_state * 4),
            nn.GELU(),
            _S3Linear(n_state * 4, n_state),
        )
        self.mlp_ln = _S3LayerNorm(n_state)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        mask_pad: torch.Tensor | None = None,
        freqs_cis: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_ln(x), mask=mask, mask_pad=mask_pad, freqs_cis=freqs_cis)
        x = x + self.mlp(self.mlp_ln(x))
        return x


class _AudioEncoderV2(nn.Module):
    def __init__(
        self,
        n_mels: int = 128,
        n_state: int = 1280,
        n_head: int = 20,
        n_layer: int = 6,
        stride: int = 2,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.conv1 = _S3Conv1d(n_mels, n_state, kernel_size=3, stride=stride, padding=1)
        self.conv2 = _S3Conv1d(n_state, n_state, kernel_size=3, stride=2, padding=1)
        self.register_buffer("freqs_cis", _s3_precompute_freqs_cis(64, 2048), persistent=False)
        self.blocks = nn.ModuleList([_S3ResidualAttentionBlock(n_state, n_head) for _ in range(n_layer)])

    def forward(self, x: torch.Tensor, x_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = _make_non_pad_mask(x_len).unsqueeze(1)
        x = F.gelu(self.conv1(x * mask))
        x_len = (x_len + 2 - 2 - 1) // self.stride + 1
        mask = _make_non_pad_mask(x_len).unsqueeze(1)
        x = F.gelu(self.conv2(x * mask))
        x_len = (x_len + 2 - 2 - 1) // 2 + 1
        mask = _make_non_pad_mask(x_len).unsqueeze(1)
        x = x.permute(0, 2, 1)
        freqs_cis = self.freqs_cis.to(x.device)
        mask_pad = mask.transpose(1, 2)
        attn_bias = _mask_to_bias(mask, x.dtype).unsqueeze(1)
        for block in self.blocks:
            x = block(x, attn_bias, mask_pad, freqs_cis[: x.size(1)])
        return x, x_len


def _rename_s3_weights(weights_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    renamed: dict[str, torch.Tensor] = {}
    for k, v in weights_dict.items():
        if "quantizer" in k:
            if k == "/quantizer/rq/model/layers.0/_codebook/Pow_1":
                renamed["quantizer.codebook.embed"] = v
            elif "project_down" in k:
                renamed[k] = v
        elif "positional_embedding" in k or "conv" in k:
            renamed[k] = v
        elif "blocks" in k:
            new_k = (
                k.lstrip("/")
                .replace("/", ".")
                .replace("MatMul", "weight")
                .replace("Add_1", "bias")
                .replace("Mul", "weight")
                .replace("Add", "bias")
                .replace("mlp.mlp", "mlp")
                .replace("fsmn_block.Conv", "fsmn_block.weight")
            )
            renamed[f"encoder.{new_k}"] = v
    return renamed


def load_s3_tokenizer_weights_from_onnx(onnx_path: str | Path) -> dict[str, torch.Tensor]:
    """Extract PyTorch state_dict for :class:`S3TokenizerV2` directly from ``speech_tokenizer_v2_25hz.onnx``."""
    nodes, initializers = parse_onnx_graph(onnx_path)
    weights: dict[str, torch.Tensor] = {}
    for node in nodes:
        for input_name in node.inputs:
            if input_name not in initializers:
                continue
            if node.op_type == "LayerNormalization":
                ln_name = node.name.replace("/LayerNormalization", "")
                scale_name = node.inputs[1]
                bias_name = node.inputs[2]
                if scale_name in initializers and bias_name in initializers:
                    weights[ln_name + ".weight"] = initializers[scale_name].clone()
                    weights[ln_name + ".bias"] = initializers[bias_name].clone()
                continue

            if input_name in ("onnx::Conv_1519", "encoders.conv1.weight", "onnx::Conv_2216"):
                weight_name = "encoder.conv1.weight"
            elif input_name in ("onnx::Conv_1520", "encoders.conv1.bias", "onnx::Conv_2217"):
                weight_name = "encoder.conv1.bias"
            elif input_name in ("onnx::Conv_1521", "encoders.conv2.weight", "onnx::Conv_2218"):
                weight_name = "encoder.conv2.weight"
            elif input_name in ("onnx::Conv_1522", "encoders.conv2.bias", "onnx::Conv_2219"):
                weight_name = "encoder.conv2.bias"
            elif input_name == "encoders.positional_embedding":
                weight_name = "encoder.positional_embedding"
            elif input_name == "quantizer.project_in.bias":
                weight_name = "quantizer.codebook.project_down.bias"
            elif input_name == "onnx::MatMul_2536":
                weight_name = "quantizer.codebook.project_down.weight"
            else:
                weight_name = node.name

            t = initializers[input_name].clone()
            if t.ndim > 2 or weight_name == "encoder.positional_embedding":
                weights[weight_name] = t
            elif t.ndim == 2:
                weights[weight_name] = t.t().contiguous()
            else:
                weights[weight_name] = t
    return _rename_s3_weights(weights)


class S3TokenizerV2(nn.Module):
    """Pure-PyTorch 25 Hz speech tokenizer matching ``speech_tokenizer_v2_25hz.onnx``."""

    WINDOW_FRAMES = 3000
    OVERLAP_FRAMES = 400
    HALF_OVERLAP_TOKENS = 50

    def __init__(
        self,
        *,
        n_mels: int = 128,
        n_audio_state: int = 1280,
        n_audio_head: int = 20,
        n_audio_layer: int = 6,
        n_codebook_size: int = 6561,
    ) -> None:
        super().__init__()
        self.encoder = _AudioEncoderV2(n_mels, n_audio_state, n_audio_head, n_audio_layer, stride=2)
        self.quantizer = _FSQVectorQuantization(n_audio_state, n_codebook_size)

    @classmethod
    def from_onnx(cls, onnx_path: str | Path) -> "S3TokenizerV2":
        model = cls()
        model.load_state_dict(load_s3_tokenizer_weights_from_onnx(onnx_path), strict=True)
        model.eval()
        return model

    @torch.inference_mode()
    def forward(self, mel: torch.Tensor, mel_len: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        frames = int(mel_len.item())
        if frames <= self.WINDOW_FRAMES:
            hidden, code_len = self.encoder(mel, mel_len)
            code = self.quantizer.encode(hidden)
            return code, code_len

        segments: list[torch.Tensor] = []
        lengths: list[int] = []
        step = self.WINDOW_FRAMES - self.OVERLAP_FRAMES
        for start in range(0, frames, step):
            seg = mel[0, :, start : min(start + self.WINDOW_FRAMES, frames)]
            lengths.append(int(seg.shape[1]))
            segments.append(F.pad(seg, (0, self.WINDOW_FRAMES - seg.shape[1])))
        hidden, code_len = self.encoder(
            torch.stack(segments),
            torch.tensor(lengths, dtype=torch.int64, device=mel.device),
        )
        codes = self.quantizer.encode(hidden)
        merged: list[torch.Tensor] = []
        for idx, length in enumerate(code_len.tolist()):
            seg_code = codes[idx, :length]
            s = 0 if idx == 0 else self.HALF_OVERLAP_TOKENS
            e = -self.HALF_OVERLAP_TOKENS if idx < len(segments) - 1 else length
            merged.append(seg_code[s:e])
        tokens = torch.cat(merged).to(torch.int64).unsqueeze(0)
        return tokens, torch.tensor([tokens.shape[1]], dtype=torch.int64, device=mel.device)


# =============================================================================
# 5. Pure-PyTorch CausalMaskedDiffWithXvec (Conformer-V2 + 16-layer DiT CFM)
# =============================================================================


@dataclass(frozen=True)
class ConvState:
    history: torch.Tensor | None = None
    valid_frame_counts: torch.Tensor | None = None


@dataclass(frozen=True)
class AttentionState:
    history: torch.Tensor | None = None


@dataclass(frozen=True)
class ConvBlockState:
    first: ConvState = field(default_factory=ConvState)
    second: ConvState = field(default_factory=ConvState)


@dataclass(frozen=True)
class ConformerState:
    lookahead: ConvState = field(default_factory=ConvState)
    upsample: ConvState = field(default_factory=ConvState)
    attention: tuple[AttentionState, ...] = ()
    up_attention: tuple[AttentionState, ...] = ()

    @classmethod
    def from_packed(
        cls,
        packed_convolution: torch.Tensor | None,
        packed_attention: torch.Tensor | None,
        num_blocks: int,
        stride: int,
    ) -> "ConformerState":
        if packed_attention is None:
            return cls()
        assert packed_convolution is not None
        history_length = packed_attention.shape[3] // stride
        return cls(
            lookahead=ConvState(history=packed_convolution[:, :, :2]),
            upsample=ConvState(history=packed_convolution[:, :, 2:]),
            attention=tuple(
                AttentionState(history=layer[:, :, :history_length])
                for layer in packed_attention[:num_blocks]
            ),
            up_attention=tuple(
                AttentionState(history=layer[:, :, : history_length * stride])
                for layer in packed_attention[num_blocks:]
            ),
        )

    def to_packed(self, stride: int) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.lookahead.history is not None and self.upsample.history is not None
        convolution = torch.cat((self.lookahead.history, self.upsample.history), dim=2)
        histories = [layer.history for layer in (self.attention + self.up_attention)]
        assert all(h is not None for h in histories)
        first = torch.stack(histories[: len(self.attention)]).repeat(1, 1, 1, stride, 1)  # type: ignore[arg-type]
        second = torch.stack(histories[len(self.attention) :])  # type: ignore[arg-type]
        return convolution, torch.cat((first, second))


@dataclass(frozen=True)
class DiTState:
    convolution: torch.Tensor | None = None
    attention: torch.Tensor | None = None
    attention_mask: torch.Tensor | None = None
    valid_frame_counts: torch.Tensor | None = None


class CausalConv1d(nn.Conv1d):
    def forward(self, x: torch.Tensor, state: ConvState | None = None) -> tuple[torch.Tensor, ConvState | None]:
        history_len = (self.kernel_size[0] - 1) * self.dilation[0]
        if state is not None and state.history is not None:
            x = torch.cat((state.history, x), dim=2)
        else:
            x = F.pad(x, (history_len, 0))
        if state is None:
            next_state = None
        elif state.valid_frame_counts is None:
            next_state = ConvState(history=x[:, :, x.shape[2] - history_len :].clone())
        else:
            positions = state.valid_frame_counts[:, None] + torch.arange(history_len, device=x.device)
            next_state = ConvState(
                history=torch.gather(x, 2, positions[:, None, :].expand(-1, x.shape[1], -1))
            )
        return super().forward(x), next_state


def _make_pad_mask(lengths: torch.Tensor, max_len: int = 0) -> torch.Tensor:
    batch_size = lengths.size(0)
    limit = max_len if max_len > 0 else int(lengths.max().item())
    seq_range = torch.arange(0, limit, dtype=torch.int64, device=lengths.device)
    return seq_range.unsqueeze(0).expand(batch_size, limit) >= lengths.unsqueeze(-1)


class _MultiHeadedAttention(nn.Module):
    def __init__(self, n_head: int, n_feat: int, dropout_rate: float, key_bias: bool = True) -> None:
        super().__init__()
        self.d_k = n_feat // n_head
        self.h = n_head
        self.linear_q = nn.Linear(n_feat, n_feat)
        self.linear_k = nn.Linear(n_feat, n_feat, bias=key_bias)
        self.linear_v = nn.Linear(n_feat, n_feat)
        self.linear_out = nn.Linear(n_feat, n_feat)
        self.dropout = nn.Dropout(p=dropout_rate)

    def _forward_qkv(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = query.size(0)
        q = self.linear_q(query).view(b, -1, self.h, self.d_k).transpose(1, 2)
        k = self.linear_k(key).view(b, -1, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(value).view(b, -1, self.h, self.d_k).transpose(1, 2)
        return q, k, v

    def _forward_attention(
        self, value: torch.Tensor, scores: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        b = value.size(0)
        if mask.size(2) > 0:
            m = mask.unsqueeze(1).eq(0)[:, :, :, : scores.size(-1)]
            scores = scores.masked_fill(m, -float("inf"))
            attn = torch.softmax(scores, dim=-1).masked_fill(m, 0.0)
        else:
            attn = torch.softmax(scores, dim=-1)
        x = torch.matmul(self.dropout(attn), value)
        x = x.transpose(1, 2).contiguous().view(b, -1, self.h * self.d_k)
        return self.linear_out(x)


class _RelPositionMultiHeadedAttention(_MultiHeadedAttention):
    def __init__(self, n_head: int, n_feat: int, dropout_rate: float, key_bias: bool = True) -> None:
        super().__init__(n_head, n_feat, dropout_rate, key_bias)
        self.linear_pos = nn.Linear(n_feat, n_feat, bias=False)
        self.pos_bias_u = nn.Parameter(torch.empty(self.h, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.empty(self.h, self.d_k))
        nn.init.xavier_uniform_(self.pos_bias_u)
        nn.init.xavier_uniform_(self.pos_bias_v)

    @staticmethod
    def _rel_shift(x: torch.Tensor) -> torch.Tensor:
        zero_pad = torch.zeros((x.size(0), x.size(1), x.size(2), 1), device=x.device, dtype=x.dtype)
        x_padded = torch.cat([zero_pad, x], dim=-1)
        x_padded = x_padded.view(x.size(0), x.size(1), x.size(3) + 1, x.size(2))
        return x_padded[:, :, 1:].view_as(x)[:, :, :, : x.size(-1) // 2 + 1]

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor,
        pos_emb: torch.Tensor,
        state: AttentionState | None = None,
    ) -> tuple[torch.Tensor, AttentionState | None]:
        q, k, v = self._forward_qkv(query, key, value)
        if state is not None:
            if state.history is not None:
                prev_k, prev_v = state.history.chunk(2, dim=-1)
                k = torch.cat((prev_k, k), dim=2)
                v = torch.cat((prev_v, v), dim=2)
            next_state: AttentionState | None = AttentionState(history=torch.cat((k, v), dim=-1))
        else:
            next_state = None
        q_t = q.transpose(1, 2)
        p = self.linear_pos(pos_emb).view(pos_emb.size(0), -1, self.h, self.d_k).transpose(1, 2)
        q_u = (q_t + self.pos_bias_u).transpose(1, 2)
        q_v = (q_t + self.pos_bias_v).transpose(1, 2)
        matrix_ac = torch.matmul(q_u, k.transpose(-2, -1))
        matrix_bd = torch.matmul(q_v, p.transpose(-2, -1))
        if matrix_ac.shape != matrix_bd.shape:
            matrix_bd = self._rel_shift(matrix_bd)
        scores = (matrix_ac + matrix_bd) / math.sqrt(self.d_k)
        return self._forward_attention(v, scores, mask), next_state


class _EspnetRelPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout_rate: float, max_len: int = 5000) -> None:
        super().__init__()
        self.d_model = d_model
        self.xscale = math.sqrt(d_model)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.pe: torch.Tensor | None = None
        self._extend_pe(torch.zeros(1, max_len))

    def _extend_pe(self, x: torch.Tensor) -> None:
        if self.pe is not None and self.pe.size(1) >= x.size(1) * 2 - 1:
            if self.pe.dtype != x.dtype or self.pe.device != x.device:
                self.pe = self.pe.to(dtype=x.dtype, device=x.device)
            return
        length = x.size(1)
        pos = torch.arange(0, length, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, self.d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / self.d_model))
        pe_pos = torch.zeros(length, self.d_model)
        pe_neg = torch.zeros(length, self.d_model)
        pe_pos[:, 0::2] = torch.sin(pos * div)
        pe_pos[:, 1::2] = torch.cos(pos * div)
        pe_neg[:, 0::2] = torch.sin(-pos * div)
        pe_neg[:, 1::2] = torch.cos(-pos * div)
        pe = torch.cat([torch.flip(pe_pos, [0]).unsqueeze(0), pe_neg[1:].unsqueeze(0)], dim=1)
        self.pe = pe.to(device=x.device, dtype=x.dtype)

    def position_embedding(self, x: torch.Tensor, history_length: int = 0) -> torch.Tensor:
        size = history_length + x.size(1)
        self._extend_pe(x.new_empty((1, size)))
        assert self.pe is not None
        center = self.pe.size(1) // 2
        return self.dropout(self.pe[:, center - size + 1 : center + size])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.dropout(x * self.xscale), self.position_embedding(x)


class _LinearNoSubsampling(nn.Module):
    def __init__(self, idim: int, odim: int, dropout_rate: float, pos_enc: _EspnetRelPositionalEncoding) -> None:
        super().__init__()
        self.out = nn.Sequential(
            nn.Linear(idim, odim),
            nn.LayerNorm(odim, eps=1e-5),
            nn.Dropout(dropout_rate),
        )
        self.pos_enc = pos_enc

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.out(x)
        x, pos_emb = self.pos_enc(x)
        return x, pos_emb, x_mask


class _PositionwiseFeedForward(nn.Module):
    def __init__(self, idim: int, hidden_units: int, dropout_rate: float) -> None:
        super().__init__()
        self.w_1 = nn.Linear(idim, hidden_units)
        self.activation = nn.SiLU()
        self.dropout = nn.Dropout(dropout_rate)
        self.w_2 = nn.Linear(hidden_units, idim)

    def forward(self, xs: torch.Tensor) -> torch.Tensor:
        return self.w_2(self.dropout(self.activation(self.w_1(xs))))


class _ConformerEncoderLayer(nn.Module):
    def __init__(
        self,
        size: int,
        self_attn: _RelPositionMultiHeadedAttention,
        feed_forward: _PositionwiseFeedForward,
        dropout_rate: float = 0.1,
        normalize_before: bool = True,
    ) -> None:
        super().__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.norm_ff = nn.LayerNorm(size, eps=1e-12)
        self.norm_mha = nn.LayerNorm(size, eps=1e-12)
        self.dropout = nn.Dropout(dropout_rate)
        self.normalize_before = normalize_before

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        pos_emb: torch.Tensor,
        state: AttentionState | None = None,
    ) -> tuple[torch.Tensor, AttentionState | None]:
        res = x
        if self.normalize_before:
            x = self.norm_mha(x)
        x_att, next_state = self.self_attn(x, x, x, mask, pos_emb, state)
        x = res + self.dropout(x_att)
        if not self.normalize_before:
            x = self.norm_mha(x)
        res = x
        if self.normalize_before:
            x = self.norm_ff(x)
        x = res + self.dropout(self.feed_forward(x))
        if not self.normalize_before:
            x = self.norm_ff(x)
        return x, next_state


class _Upsample1D(nn.Module):
    def __init__(self, channels: int, out_channels: int, stride: int = 2, scale_factor: float | None = None) -> None:
        super().__init__()
        self.stride = stride
        self.conv = CausalConv1d(channels, out_channels, stride * 2 + 1, stride=1, padding=0)
        self.scale_factor = float(stride) if scale_factor is None else float(scale_factor)

    def forward(
        self, inputs: torch.Tensor, input_lengths: torch.Tensor, state: ConvState | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, ConvState | None]:
        outputs = F.interpolate(inputs, scale_factor=self.scale_factor, mode="nearest")
        outputs, next_state = self.conv(outputs, state)
        return outputs, input_lengths * self.stride, next_state


class _PreLookaheadLayer(nn.Module):
    def __init__(self, channels: int, pre_lookahead_len: int = 3) -> None:
        super().__init__()
        self.pre_lookahead_len = pre_lookahead_len
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=pre_lookahead_len + 1, stride=1, padding=0)
        self.conv2 = CausalConv1d(channels, channels, kernel_size=3, stride=1, padding=0)

    def forward(
        self, inputs: torch.Tensor, state: ConvState | None = None, is_last_chunk: bool = True
    ) -> tuple[torch.Tensor, ConvState | None]:
        outputs = inputs.transpose(1, 2)
        if state is None:
            outputs = outputs.contiguous()
        if is_last_chunk:
            outputs = F.pad(outputs, (0, self.pre_lookahead_len))
        outputs = F.leaky_relu(self.conv1(outputs))
        outputs, next_state = self.conv2(outputs, state)
        outputs = outputs.transpose(1, 2)
        if state is None:
            outputs = outputs.contiguous()
        return outputs + inputs[:, : outputs.shape[1]], next_state


class UpsampleConformerEncoderV2(nn.Module):
    def __init__(
        self,
        input_size: int = 512,
        output_size: int = 512,
        pre_lookahead_len: int = 3,
        num_blocks: int = 6,
        num_up_blocks: int = 4,
        up_stride: int = 2,
        up_scale_factor: float = 2.0,
        attention_heads: int = 8,
        key_bias: bool = True,
        linear_units: int = 2048,
        dropout_rate: float = 0.1,
        positional_dropout_rate: float = 0.1,
        attention_dropout_rate: float = 0.1,
        normalize_before: bool = True,
    ) -> None:
        super().__init__()
        self.output_dim = output_size
        self.normalize_before = normalize_before
        self.embed = _LinearNoSubsampling(
            input_size, output_size, dropout_rate, _EspnetRelPositionalEncoding(output_size, positional_dropout_rate)
        )
        self.after_norm = nn.LayerNorm(output_size, eps=1e-5)
        self.pre_lookahead_layer = _PreLookaheadLayer(output_size, pre_lookahead_len=pre_lookahead_len)
        self.encoders = nn.ModuleList(
            [
                _ConformerEncoderLayer(
                    output_size,
                    _RelPositionMultiHeadedAttention(attention_heads, output_size, attention_dropout_rate, key_bias),
                    _PositionwiseFeedForward(output_size, linear_units, dropout_rate),
                    dropout_rate,
                    normalize_before,
                )
                for _ in range(num_blocks)
            ]
        )
        self.up_layer = _Upsample1D(output_size, output_size, stride=up_stride, scale_factor=up_scale_factor)
        self.up_embed = _LinearNoSubsampling(
            input_size, output_size, dropout_rate, _EspnetRelPositionalEncoding(output_size, positional_dropout_rate)
        )
        self.up_encoders = nn.ModuleList(
            [
                _ConformerEncoderLayer(
                    output_size,
                    _RelPositionMultiHeadedAttention(attention_heads, output_size, attention_dropout_rate, key_bias),
                    _PositionwiseFeedForward(output_size, linear_units, dropout_rate),
                    dropout_rate,
                    normalize_before,
                )
                for _ in range(num_up_blocks)
            ]
        )

    def _run_stages(
        self,
        xs: torch.Tensor,
        xs_lens: torch.Tensor,
        state: ConformerState | None,
        is_last_chunk: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, ConformerState | None]:
        attn_prev = state.attention if state is not None else ()
        history_length = (
            attn_prev[0].history.shape[2] if attn_prev and attn_prev[0].history is not None else 0
        )
        lookahead_state = state.lookahead if state is not None else None
        upsample_state = state.upsample if state is not None else None
        attn_out: list[AttentionState] = []

        for stage, (embedding, layers) in enumerate(((self.embed, self.encoders), (self.up_embed, self.up_encoders))):
            masks = ~_make_pad_mask(xs_lens, xs.size(1)).unsqueeze(1) if state is None else xs.new_empty((0, 0, 0))
            xs, positions, masks = embedding(xs, masks)
            if state is None:
                xs = xs * masks.transpose(1, 2).to(xs)
            if stage == 0:
                xs, lookahead_state = self.pre_lookahead_layer(xs, lookahead_state, is_last_chunk)
                if state is None:
                    xs = xs * masks.transpose(1, 2).to(xs)
            if state is not None:
                positions = embedding.pos_enc.position_embedding(xs, history_length)
            prev_states = (state.attention if stage == 0 else state.up_attention) if state is not None else ()
            for idx, layer in enumerate(layers):
                l_state = None if state is None else (prev_states[idx] if prev_states else AttentionState())
                xs, next_l_state = layer(xs, masks, positions, l_state)
                if next_l_state is not None:
                    attn_out.append(next_l_state)
            if stage == 0:
                xs = xs.transpose(1, 2)
                if state is None:
                    xs = xs.contiguous()
                xs, xs_lens, upsample_state = self.up_layer(xs, xs_lens, upsample_state)
                xs = xs.transpose(1, 2)
                if state is None:
                    xs = xs.contiguous()
                history_length *= self.up_layer.stride

        if self.normalize_before:
            xs = self.after_norm(xs)
        if state is None:
            return xs, masks, None
        assert lookahead_state is not None and upsample_state is not None
        return (
            xs,
            masks,
            ConformerState(
                lookahead=lookahead_state,
                upsample=upsample_state,
                attention=tuple(attn_out[: len(self.encoders)]),
                up_attention=tuple(attn_out[len(self.encoders) :]),
            ),
        )

    def forward(self, xs: torch.Tensor, xs_lens: torch.Tensor, is_last_chunk: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        xs, masks, _ = self._run_stages(xs, xs_lens, None, is_last_chunk)
        return xs, masks

    def forward_chunk(
        self, xs: torch.Tensor, is_last_chunk: bool = False, state: ConformerState | None = None
    ) -> tuple[torch.Tensor, ConformerState]:
        st = ConformerState() if state is None else state
        lengths = torch.full((xs.shape[0],), xs.shape[1], device=xs.device, dtype=torch.int64)
        xs, _, next_state = self._run_stages(xs, lengths, st, is_last_chunk)
        assert next_state is not None
        return xs, next_state


class _DiTMLP(nn.Module):
    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.act = nn.GELU(approximate="tanh")
        self.drop1 = nn.Dropout(0.0)
        self.norm = nn.Identity()
        self.fc2 = nn.Linear(hidden_features, in_features, bias=True)
        self.drop2 = nn.Dropout(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.norm(self.drop1(self.act(self.fc1(x))))))


class _DiTAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, head_dim: int = 64) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.to_q = nn.Linear(dim, self.inner_dim, bias=True)
        self.to_k = nn.Linear(dim, self.inner_dim, bias=True)
        self.to_v = nn.Linear(dim, self.inner_dim, bias=True)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.attn_drop = nn.Dropout(0.0)
        self.proj = nn.Linear(self.inner_dim, dim)
        self.proj_drop = nn.Dropout(0.0)

    def _to_heads(self, ts: torch.Tensor) -> torch.Tensor:
        b, t, _ = ts.shape
        return ts.reshape(b, t, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None,
        state: AttentionState | None = None,
        window: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, AttentionState | None]:
        b, t, _ = x.shape
        q = self._to_heads(self.to_q(x))
        k = self._to_heads(self.to_k(x))
        v = self._to_heads(self.to_v(x))
        q = self.q_norm(q).to(v.dtype)
        k = self.k_norm(k).to(v.dtype)
        if window is not None:
            window[:, :, :t, : self.head_dim].copy_(k)
            window[:, :, :t, self.head_dim :].copy_(v)
            k, v = window.chunk(2, dim=-1)
            next_state: AttentionState | None = None
        elif state is not None:
            if state.history is not None:
                prev_k, prev_v = state.history.chunk(2, dim=-1)
                k = torch.cat((k, prev_k), dim=2)
                v = torch.cat((v, prev_v), dim=2)
            next_state = AttentionState(history=torch.cat((k, v), dim=-1))
        else:
            next_state = None
        if attn_mask is not None:
            attn_mask = attn_mask.unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        out = out.transpose(1, 2).reshape(b, t, -1)
        return self.proj_drop(self.proj(out)), next_state


class _TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.scale = 1000.0
        half = frequency_embedding_size // 2
        self.register_buffer(
            "frequencies",
            torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half),
            persistent=False,
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        freqs = self.frequencies.to(device=t.device, dtype=t.dtype)
        angles = (t * self.scale)[:, None] * freqs[None]
        emb = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
        if self.frequency_embedding_size % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return self.mlp(emb)


class _Transpose(nn.Module):
    def __init__(self, dim0: int, dim1: int) -> None:
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.transpose(x, self.dim0, self.dim1)


class _CausalConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.block = nn.Sequential(
            _Transpose(1, 2),
            CausalConv1d(in_channels, out_channels, kernel_size),
            _Transpose(1, 2),
            nn.LayerNorm(out_channels),
            nn.Mish(),
            _Transpose(1, 2),
            CausalConv1d(out_channels, out_channels, kernel_size),
            _Transpose(1, 2),
        )

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None, state: ConvBlockState | None = None
    ) -> tuple[torch.Tensor, ConvBlockState | None]:
        if mask is not None:
            x = x * mask
        prev_iter = iter((state.first, state.second) if state is not None else (None, None))
        histories: list[ConvState] = []
        for module in self.block:
            if isinstance(module, CausalConv1d):
                x, hist = module(x, next(prev_iter))
                if hist is not None:
                    histories.append(hist)
            else:
                x = module(x)
        next_state = ConvBlockState(first=histories[0], second=histories[1]) if state is not None else None
        if mask is not None:
            x = x * mask
        return x, next_state


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


class _DiTBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, head_dim: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = _DiTAttention(hidden_size, num_heads=num_heads, head_dim=head_dim)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = _DiTMLP(hidden_size, int(hidden_size * mlp_ratio))
        self.norm3 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.conv = _CausalConvBlock(hidden_size, hidden_size, kernel_size=3)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 9 * hidden_size, bias=True))

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        attn_mask: torch.Tensor | None,
        conv_state: ConvBlockState | None = None,
        attn_state: AttentionState | None = None,
        attn_window: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ConvBlockState | None, AttentionState | None]:
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
            shift_conv,
            scale_conv,
            gate_conv,
        ) = self.adaLN_modulation(t_emb).chunk(9, dim=-1)
        attn_out, next_attn = self.attn(
            _modulate(self.norm1(x), shift_msa, scale_msa), attn_mask, attn_state, attn_window
        )
        x = x + gate_msa * attn_out
        conv_out, next_conv = self.conv(_modulate(self.norm3(x), shift_conv, scale_conv), state=conv_state)
        x = x + gate_conv * conv_out
        x = x + gate_mlp * self.mlp(_modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x, next_conv, next_attn


class _DiTFinalLayer(nn.Module):
    def __init__(self, hidden_size: int, out_channels: int) -> None:
        super().__init__()
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True))
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, out_channels, bias=True)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(t_emb).chunk(2, dim=-1)
        return self.linear(_modulate(self.norm_final(x), shift, scale))


class DiT(nn.Module):
    def __init__(
        self,
        in_channels: int = 320,
        out_channels: int = 80,
        mlp_ratio: float = 4.0,
        depth: int = 16,
        num_heads: int = 8,
        head_dim: int = 64,
        hidden_size: int = 512,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.t_embedder = _TimestepEmbedder(hidden_size)
        self.in_proj = nn.Linear(in_channels, hidden_size)
        self.blocks = nn.ModuleList(
            [_DiTBlock(hidden_size, num_heads, head_dim, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.final_layer = _DiTFinalLayer(hidden_size, out_channels)

    @staticmethod
    def _pack_inputs(
        x: torch.Tensor,
        mu: torch.Tensor,
        speaker_embeddings: torch.Tensor | None,
        mel_conditioning: torch.Tensor | None,
    ) -> torch.Tensor:
        parts = [x, mu]
        if speaker_embeddings is not None:
            parts.append(speaker_embeddings.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        if mel_conditioning is not None:
            parts.append(mel_conditioning)
        return torch.cat(parts, dim=1).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        mu: torch.Tensor,
        t: torch.Tensor,
        speaker_embeddings: torch.Tensor | None = None,
        mel_conditioning: torch.Tensor | None = None,
    ) -> torch.Tensor:
        packed = self._pack_inputs(x, mu, speaker_embeddings, mel_conditioning)
        t_emb = self.t_embedder(t).unsqueeze(1)
        h = self.in_proj(packed)
        attn_mask = mask.bool()
        for block in self.blocks:
            h, _, _ = block(h, t_emb, attn_mask)
        return self.final_layer(h, t_emb).transpose(1, 2)

    def forward_chunk(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        t: torch.Tensor,
        speaker_embeddings: torch.Tensor,
        mel_conditioning: torch.Tensor,
        state: DiTState,
    ) -> tuple[torch.Tensor, DiTState]:
        t_emb = self.t_embedder(t).unsqueeze(1)
        h = self.in_proj(self._pack_inputs(x, mu, speaker_embeddings, mel_conditioning))
        next_conv: list[torch.Tensor] = []
        next_attn: list[torch.Tensor] = []
        for idx, block in enumerate(self.blocks):
            if state.attention is not None:
                assert state.convolution is not None
                first, second = state.convolution[idx].split((block.conv.in_channels, block.conv.out_channels), dim=1)
                c_state = ConvBlockState(
                    first=ConvState(history=first, valid_frame_counts=state.valid_frame_counts),
                    second=ConvState(history=second, valid_frame_counts=state.valid_frame_counts),
                )
                h, c_out, _ = block(h, t_emb, state.attention_mask, c_state, None, state.attention[idx])
            else:
                h, c_out, a_out = block(h, t_emb, state.attention_mask, ConvBlockState(), AttentionState())
                assert a_out is not None and a_out.history is not None
                next_attn.append(a_out.history)
            assert c_out is not None and c_out.first.history is not None and c_out.second.history is not None
            next_conv.append(torch.cat((c_out.first.history, c_out.second.history), dim=1))
        out = self.final_layer(h, t_emb).transpose(1, 2)
        next_attn_window = state.attention if state.attention is not None else torch.stack(next_attn)
        return out, DiTState(convolution=torch.stack(next_conv), attention=next_attn_window)


class CausalConditionalCFM(nn.Module):
    def __init__(self, estimator: DiT, inference_cfg_rate: float = 0.7) -> None:
        super().__init__()
        self.estimator = estimator
        self.inference_cfg_rate = inference_cfg_rate
        self.out_channels = estimator.out_channels
        gen = torch.Generator().manual_seed(TOKEN2WAV_NOISE_SEED)
        self.register_buffer(
            "rand_noise",
            torch.randn([1, self.out_channels, 50 * 600], generator=gen),
            persistent=False,
        )

    def _draw_noise(self, noise_offsets: list[int], frames: int, temperature: float, dtype: torch.dtype) -> torch.Tensor:
        if max(noise_offsets) + frames > self.rand_noise.size(2):
            raise ValueError("Combined reference and generated audio exceed 600 seconds")
        noise = torch.cat([self.rand_noise[:, :, off : off + frames] for off in noise_offsets], dim=0)
        return (noise * temperature).to(dtype=dtype)

    @staticmethod
    def _time_span(n_timesteps: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        t_span = torch.linspace(0.0, 1.0, n_timesteps + 1, device=device, dtype=dtype)
        return 1.0 - torch.cos(t_span * 0.5 * math.pi)

    def _solve_euler(
        self,
        x: torch.Tensor,
        t_span: torch.Tensor,
        mu: torch.Tensor,
        mask: torch.Tensor,
        speaker_embeddings: torch.Tensor,
        mel_conditioning: torch.Tensor,
        states: list[DiTState] | None = None,
    ) -> tuple[torch.Tensor, list[DiTState] | None]:
        t = t_span[0].expand(x.size(0))
        dt = t_span[1] - t_span[0]
        paired_mask = torch.cat([mask, mask], dim=0)
        paired_mu = torch.cat([mu, torch.zeros_like(mu)], dim=0)
        paired_spk = torch.cat([speaker_embeddings, torch.zeros_like(speaker_embeddings)], dim=0)
        paired_mel = torch.cat([mel_conditioning, torch.zeros_like(mel_conditioning)], dim=0)
        next_states: list[DiTState] = []

        for step in range(1, len(t_span)):
            if states is not None:
                deriv, next_st = self.estimator.forward_chunk(
                    torch.cat([x, x], dim=0),
                    paired_mu,
                    torch.cat([t, t], dim=0),
                    paired_spk,
                    paired_mel,
                    states[step - 1],
                )
                next_states.append(next_st)
            else:
                deriv = self.estimator.forward(
                    torch.cat([x, x], dim=0),
                    paired_mask,
                    paired_mu,
                    torch.cat([t, t], dim=0),
                    paired_spk,
                    paired_mel,
                )
            cond, uncond = deriv.chunk(2, dim=0)
            x = x + dt * ((1.0 + self.inference_cfg_rate) * cond - self.inference_cfg_rate * uncond)
            t = t + dt
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t_span[step]
        return x, (next_states if states is not None else None)

    @torch.inference_mode()
    def forward(
        self,
        mu: torch.Tensor,
        mask: torch.Tensor,
        speaker_embeddings: torch.Tensor,
        mel_conditioning: torch.Tensor,
        n_timesteps: int = 10,
        temperature: float = 1.0,
        states: list[DiTState] | None = None,
        noise_offsets: list[int] | None = None,
    ) -> tuple[torch.Tensor, list[DiTState] | None]:
        offsets = [0] * mu.size(0) if noise_offsets is None else noise_offsets
        noise = self._draw_noise(offsets, mu.size(2), temperature, mu.dtype)
        t_span = self._time_span(n_timesteps, mu.device, mu.dtype)
        return self._solve_euler(noise, t_span, mu, mask, speaker_embeddings, mel_conditioning, states)

    @torch.inference_mode()
    def forward_chunk(
        self,
        mu: torch.Tensor,
        speaker_embeddings: torch.Tensor,
        mel_conditioning: torch.Tensor,
        n_timesteps: int = 10,
        temperature: float = 1.0,
        convolution_cache: torch.Tensor | None = None,
        attention_window: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if attention_window is None:
            noise_offsets = [0] * mu.size(0)
            states = [DiTState() for _ in range(n_timesteps)]
        else:
            assert convolution_cache is not None
            noise_offsets = [attention_window.shape[4] - mu.size(2)] * mu.size(0)
            states = [
                DiTState(convolution=convolution_cache[idx], attention=attention_window[idx])
                for idx in range(n_timesteps)
            ]
        mel, next_states = self.forward(
            mu,
            torch.ones_like(mu[:, :1]),
            speaker_embeddings,
            mel_conditioning,
            n_timesteps=n_timesteps,
            temperature=temperature,
            states=states,
            noise_offsets=noise_offsets,
        )
        assert next_states is not None
        next_attn = torch.stack([s.attention for s in next_states]) if attention_window is None else attention_window  # type: ignore[arg-type]
        next_conv = torch.stack([s.convolution for s in next_states])  # type: ignore[arg-type]
        return mel, next_conv, next_attn


class CausalMaskedDiffWithXvec(nn.Module):
    def __init__(
        self,
        encoder: UpsampleConformerEncoderV2 | None = None,
        decoder: CausalConditionalCFM | None = None,
        input_size: int = 512,
        output_size: int = 80,
        spk_embed_dim: int = 192,
        vocab_size: int = 6561,
    ) -> None:
        super().__init__()
        self.encoder = encoder if encoder is not None else UpsampleConformerEncoderV2(input_size=input_size, output_size=input_size)
        self.decoder = (
            decoder
            if decoder is not None
            else CausalConditionalCFM(
                estimator=DiT(
                    in_channels=output_size * 4,
                    out_channels=output_size,
                    mlp_ratio=4.0,
                    depth=16,
                    num_heads=8,
                    head_dim=64,
                    hidden_size=input_size,
                ),
                inference_cfg_rate=0.7,
            )
        )
        self.input_size = input_size
        self.output_size = output_size
        self.vocab_size = vocab_size
        self.pre_lookahead_len = int(self.encoder.pre_lookahead_layer.pre_lookahead_len)
        self.up_rate = int(self.encoder.up_layer.stride)
        self.input_embedding = nn.Embedding(vocab_size, input_size)
        self.speaker_embedding_projection = nn.Linear(spk_embed_dim, output_size)
        self.encoder_proj = nn.Linear(self.encoder.output_dim, output_size)

    @torch.inference_mode()
    def setup_cache(
        self,
        token_ids: torch.Tensor,
        prompt_mel: torch.Tensor,
        speaker_embeddings: torch.Tensor,
        n_timesteps: int = 10,
    ) -> dict[str, torch.Tensor]:
        _, cache = self.inference_chunk(
            token_ids, speaker_embeddings, is_last_chunk=False, n_timesteps=n_timesteps, prompt_mel=prompt_mel
        )
        return cache

    @torch.inference_mode()
    def inference_chunk(
        self,
        token_ids: torch.Tensor,
        speaker_embeddings: torch.Tensor,
        *,
        is_last_chunk: bool = False,
        n_timesteps: int = 10,
        prompt_mel: torch.Tensor | None = None,
        cache: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        spk = self.speaker_embedding_projection(F.normalize(speaker_embeddings, dim=1))
        if cache is None:
            hidden, conf_state = self.encoder.forward_chunk(
                xs=self.input_embedding(token_ids.clamp(0, self.vocab_size - 1)),
                is_last_chunk=is_last_chunk,
                state=ConformerState(),
            )
            conf_conv, conf_attn = conf_state.to_packed(self.up_rate)
            mu = self.encoder_proj(hidden).transpose(1, 2).contiguous()
            mel_cond = torch.zeros_like(mu) if prompt_mel is None else prompt_mel.transpose(1, 2).contiguous()
            pred_mel, est_conv, est_attn = self.decoder.forward_chunk(
                mu=mu,
                speaker_embeddings=spk,
                mel_conditioning=mel_cond,
                n_timesteps=n_timesteps,
            )
            return pred_mel, {
                "conformer_convolution_cache": conf_conv,
                "conformer_attention_cache": conf_attn,
                "estimator_convolution_cache": est_conv,
                "estimator_attention_cache": est_attn,
            }

        conf_state = ConformerState.from_packed(
            cache["conformer_convolution_cache"],
            cache["conformer_attention_cache"],
            len(self.encoder.encoders),
            self.up_rate,
        )
        hidden, conf_state = self.encoder.forward_chunk(
            xs=self.input_embedding(token_ids.clamp(0, self.vocab_size - 1)),
            is_last_chunk=is_last_chunk,
            state=conf_state,
        )
        conf_conv, conf_attn = conf_state.to_packed(self.up_rate)
        mu = self.encoder_proj(hidden).transpose(1, 2).contiguous()
        new_frames = mu.shape[2]
        hist_attn = cache["estimator_attention_cache"]
        hist_frames = hist_attn.shape[4]
        attn_window = hist_attn.new_empty(
            hist_attn.shape[0],
            hist_attn.shape[1],
            hist_attn.shape[2],
            hist_attn.shape[3],
            new_frames + hist_frames,
            hist_attn.shape[5],
        )
        attn_window[:, :, :, :, new_frames:] = hist_attn
        pred_mel, est_conv, attn_window = self.decoder.forward_chunk(
            mu=mu,
            speaker_embeddings=spk,
            mel_conditioning=torch.zeros_like(mu),
            n_timesteps=n_timesteps,
            convolution_cache=cache["estimator_convolution_cache"],
            attention_window=attn_window,
        )
        return pred_mel, {
            "conformer_convolution_cache": conf_conv,
            "conformer_attention_cache": conf_attn,
            "estimator_convolution_cache": est_conv,
            "estimator_attention_cache": attn_window,
        }

    @torch.inference_mode()
    def inference(
        self,
        speech_tokens: torch.Tensor,
        token_lengths: torch.Tensor,
        prompt_tokens: torch.Tensor,
        prompt_token_lengths: torch.Tensor,
        prompt_mel: torch.Tensor,
        speaker_embeddings: torch.Tensor,
        n_timesteps: int = 10,
    ) -> torch.Tensor:
        spk = self.speaker_embedding_projection(F.normalize(speaker_embeddings, dim=1))
        p_lens = prompt_token_lengths.tolist()
        g_lens = token_lengths.tolist()
        combined = pad_sequence(
            [torch.cat([prompt_tokens[i, :pl], speech_tokens[i, :gl]]) for i, (pl, gl) in enumerate(zip(p_lens, g_lens))],
            batch_first=True,
        )
        comb_lens = prompt_token_lengths + token_lengths
        tok_mask = (~_make_pad_mask(comb_lens)).unsqueeze(-1).to(spk)
        emb = self.input_embedding(combined.clamp(0, self.vocab_size - 1)) * tok_mask
        hidden, _ = self.encoder.forward(emb, comb_lens)
        frame_mask = (~_make_pad_mask(comb_lens * self.up_rate, hidden.shape[1])).to(hidden)
        hidden = self.encoder_proj(hidden) * frame_mask.unsqueeze(-1)
        mel_cond = torch.zeros_like(hidden)
        for i, pl in enumerate(p_lens):
            pf = pl * self.up_rate
            mel_cond[i, :pf] = prompt_mel[i, :pf]
        pred_mel, _ = self.decoder.forward(
            mu=hidden.transpose(1, 2).contiguous(),
            mask=frame_mask.unsqueeze(1),
            speaker_embeddings=spk,
            mel_conditioning=mel_cond.transpose(1, 2).contiguous(),
            n_timesteps=n_timesteps,
        )
        outs = [
            pred_mel[i, :, pl * self.up_rate : (pl + gl) * self.up_rate].transpose(0, 1)
            for i, (pl, gl) in enumerate(zip(p_lens, g_lens))
        ]
        return pad_sequence(outs, batch_first=True).transpose(1, 2)


# =============================================================================
# 6. Pure-PyTorch HiFTGenerator (loads hift_original.pt / hift.pt)
# =============================================================================


def _get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


class _Snake(nn.Module):
    def __init__(self, in_features: int, alpha: float = 1.0, alpha_logscale: bool = False) -> None:
        super().__init__()
        self.alpha_logscale = alpha_logscale
        self.alpha = nn.Parameter(torch.zeros(in_features) if alpha_logscale else torch.ones(in_features) * alpha)
        self.no_div_by_zero = 1e-9

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
        if self.alpha_logscale:
            alpha = torch.exp(alpha)
        return x + (1.0 / (alpha + self.no_div_by_zero)) * torch.pow(torch.sin(x * alpha), 2)


class _HiFTResBlock(nn.Module):
    def __init__(self, channels: int = 512, kernel_size: int = 3, dilations: tuple[int, ...] = (1, 3, 5)) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList(
            [
                weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=d, padding=_get_padding(kernel_size, d)))
                for d in dilations
            ]
        )
        self.convs2 = nn.ModuleList(
            [
                weight_norm(nn.Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=_get_padding(kernel_size, 1)))
                for _ in dilations
            ]
        )
        self.activations1 = nn.ModuleList([_Snake(channels) for _ in dilations])
        self.activations2 = nn.ModuleList([_Snake(channels) for _ in dilations])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2, a1, a2 in zip(self.convs1, self.convs2, self.activations1, self.activations2):
            xt = a1(x)
            xt = c1(xt)
            xt = a2(xt)
            xt = c2(xt)
            x = xt + x
        return x


class _SineGen2(nn.Module):
    def __init__(
        self,
        samp_rate: int,
        upsample_scale: int,
        harmonic_num: int = 8,
        sine_amp: float = 0.1,
        noise_std: float = 0.003,
        voiced_threshold: float = 10.0,
    ) -> None:
        super().__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold
        self.upsample_scale = upsample_scale
        self.register_buffer(
            "harmonic_multipliers",
            torch.arange(1, harmonic_num + 2, dtype=torch.float32)[None, None, :],
            persistent=False,
        )

    def _f02sine(self, f0_values: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        rad = (f0_values / self.sampling_rate) % 1.0
        init_phase = torch.rand(f0_values.shape[0], f0_values.shape[2], device=f0_values.device, generator=gen)
        init_phase[:, 0] = 0.0
        rad[:, 0, :] = rad[:, 0, :] + init_phase
        rad = F.interpolate(rad.transpose(1, 2), scale_factor=1.0 / self.upsample_scale, mode="linear").transpose(1, 2)
        phase = torch.cumsum(rad, dim=1) * 2.0 * math.pi
        phase = F.interpolate(
            phase.transpose(1, 2) * self.upsample_scale, scale_factor=self.upsample_scale, mode="linear"
        ).transpose(1, 2)
        return torch.sin(phase)

    def forward(self, f0: torch.Tensor, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        harmonics = f0 * self.harmonic_multipliers
        sine_waves = self._f02sine(harmonics, gen) * self.sine_amp
        voiced = (f0 > self.voiced_threshold).to(torch.float32)
        noise_amp = voiced * self.noise_std + (1.0 - voiced) * (self.sine_amp / 3.0)
        noise = noise_amp * torch.empty_like(sine_waves).normal_(generator=gen)
        return sine_waves * voiced + noise, voiced, noise


class _SourceModuleHnNSF2(nn.Module):
    def __init__(
        self,
        sampling_rate: int,
        upsample_scale: int,
        harmonic_num: int = 8,
        sine_amp: float = 0.1,
        add_noise_std: float = 0.003,
        voiced_threshold: float = 10.0,
    ) -> None:
        super().__init__()
        self.sine_amp = sine_amp
        self.l_sin_gen = _SineGen2(
            sampling_rate, upsample_scale, harmonic_num, sine_amp, add_noise_std, voiced_threshold
        )
        self.l_linear = nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = nn.Tanh()

    def forward(self, x: torch.Tensor, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            sine_waves, voiced, _ = self.l_sin_gen(x, gen)
        merged = self.l_tanh(self.l_linear(sine_waves))
        noise = torch.empty_like(voiced).normal_(generator=gen) * (self.sine_amp / 3.0)
        return merged, noise, voiced


class ConvRNNF0Predictor(nn.Module):
    def __init__(self, num_class: int = 1, in_channels: int = 80, cond_channels: int = 512) -> None:
        super().__init__()
        self.condnet = nn.Sequential(
            weight_norm(nn.Conv1d(in_channels, cond_channels, kernel_size=3, padding=1)),
            nn.ELU(),
            weight_norm(nn.Conv1d(cond_channels, cond_channels, kernel_size=3, padding=1)),
            nn.ELU(),
            weight_norm(nn.Conv1d(cond_channels, cond_channels, kernel_size=3, padding=1)),
            nn.ELU(),
            weight_norm(nn.Conv1d(cond_channels, cond_channels, kernel_size=3, padding=1)),
            nn.ELU(),
            weight_norm(nn.Conv1d(cond_channels, cond_channels, kernel_size=3, padding=1)),
            nn.ELU(),
        )
        self.classifier = nn.Linear(cond_channels, num_class)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.abs(self.classifier(self.condnet(x).transpose(1, 2)).squeeze(-1))


class HiFTGenerator(nn.Module):
    def __init__(
        self,
        in_channels: int = 80,
        base_channels: int = 512,
        nb_harmonics: int = 8,
        sampling_rate: int = 24000,
        nsf_alpha: float = 0.1,
        nsf_sigma: float = 0.003,
        nsf_voiced_threshold: float = 10.0,
        upsample_rates: tuple[int, ...] = (8, 5, 3),
        upsample_kernel_sizes: tuple[int, ...] = (16, 11, 7),
        istft_params: dict[str, int] | None = None,
        resblock_kernel_sizes: tuple[int, ...] = (3, 7, 11),
        resblock_dilation_sizes: tuple[tuple[int, ...], ...] = ((1, 3, 5), (1, 3, 5), (1, 3, 5)),
        source_resblock_kernel_sizes: tuple[int, ...] = (7, 7, 11),
        source_resblock_dilation_sizes: tuple[tuple[int, ...], ...] = ((1, 3, 5), (1, 3, 5), (1, 3, 5)),
        lrelu_slope: float = 0.1,
        audio_limit: float = 0.99,
    ) -> None:
        super().__init__()
        self.sampling_rate = sampling_rate
        self.istft_params = {"n_fft": 16, "hop_len": 4} if istft_params is None else dict(istft_params)
        self.lrelu_slope = lrelu_slope
        self.audio_limit = audio_limit
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.upsample_rates = upsample_rates
        total_upsample = int(math.prod(upsample_rates)) * int(self.istft_params["hop_len"])

        self.m_source = _SourceModuleHnNSF2(
            sampling_rate=sampling_rate,
            upsample_scale=total_upsample,
            harmonic_num=nb_harmonics,
            sine_amp=nsf_alpha,
            add_noise_std=nsf_sigma,
            voiced_threshold=nsf_voiced_threshold,
        )
        self.f0_upsamp = nn.Upsample(scale_factor=total_upsample)
        self.conv_pre = weight_norm(nn.Conv1d(in_channels, base_channels, 7, 1, padding=3))
        self.ups = nn.ModuleList(
            [
                weight_norm(
                    nn.ConvTranspose1d(
                        base_channels // (2**i),
                        base_channels // (2 ** (i + 1)),
                        k,
                        u,
                        padding=(k - u) // 2,
                    )
                )
                for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes))
            ]
        )

        self.source_downs = nn.ModuleList()
        self.source_resblocks = nn.ModuleList()
        ds_rates = (1,) + upsample_rates[::-1][:-1]
        ds_cum = np.cumprod(ds_rates).tolist()[::-1]
        n_fft_bins = self.istft_params["n_fft"] + 2
        for i, (u, k, d) in enumerate(zip(ds_cum, source_resblock_kernel_sizes, source_resblock_dilation_sizes)):
            ch = base_channels // (2 ** (i + 1))
            if u == 1:
                self.source_downs.append(nn.Conv1d(n_fft_bins, ch, 1, 1))
            else:
                self.source_downs.append(nn.Conv1d(n_fft_bins, ch, u * 2, u, padding=u // 2))
            self.source_resblocks.append(_HiFTResBlock(ch, k, d))

        self.resblocks = nn.ModuleList()
        ch = base_channels
        for i in range(len(self.ups)):
            ch = base_channels // (2 ** (i + 1))
            for k, d in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                self.resblocks.append(_HiFTResBlock(ch, k, d))

        self.conv_post = weight_norm(nn.Conv1d(ch, n_fft_bins, 7, 1, padding=3))
        self.reflection_pad = nn.ReflectionPad1d((1, 0))
        self.register_buffer(
            "stft_window",
            torch.from_numpy(get_window("hann", self.istft_params["n_fft"], fftbins=True).astype(np.float32)),
            persistent=False,
        )
        self.f0_predictor = ConvRNNF0Predictor(in_channels=in_channels, cond_channels=base_channels)
        self._noise_gen: torch.Generator | None = None

    def _stft(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spec = torch.stft(
            x,
            self.istft_params["n_fft"],
            self.istft_params["hop_len"],
            self.istft_params["n_fft"],
            window=self.stft_window.to(x.device),
            return_complex=True,
        )
        spec_r = torch.view_as_real(spec)
        return spec_r[..., 0], spec_r[..., 1]

    def _istft(self, magnitude: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        magnitude = torch.clip(magnitude, max=100.0)
        real = magnitude * torch.cos(phase)
        imag = magnitude * torch.sin(phase)
        return torch.istft(
            torch.complex(real, imag),
            self.istft_params["n_fft"],
            self.istft_params["hop_len"],
            self.istft_params["n_fft"],
            window=self.stft_window.to(magnitude.device),
        )

    def decode(self, x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        s_real, s_imag = self._stft(s.squeeze(1))
        s_stft = torch.cat([s_real, s_imag], dim=1)
        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, self.lrelu_slope)
            x = self.ups[i](x)
            if i == self.num_upsamples - 1:
                x = self.reflection_pad(x)
            si = self.source_resblocks[i](self.source_downs[i](s_stft))
            x = x + si
            xs: torch.Tensor | None = None
            for j in range(self.num_kernels):
                r = self.resblocks[i * self.num_kernels + j](x)
                xs = r if xs is None else xs + r
            assert xs is not None
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        split = self.istft_params["n_fft"] // 2 + 1
        magnitude = torch.exp(x[:, :split, :])
        phase = torch.sin(x[:, split:, :])
        return torch.clamp(self._istft(magnitude, phase), -self.audio_limit, self.audio_limit)

    @torch.inference_mode()
    def forward(
        self, speech_feat: torch.Tensor, cache_source: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._noise_gen is None or self._noise_gen.device != speech_feat.device:
            gen = torch.Generator(device=speech_feat.device)
            gen.manual_seed(TOKEN2WAV_NOISE_SEED)
            self._noise_gen = gen
        f0 = self.f0_predictor(speech_feat)
        s = self.f0_upsamp(f0[:, None]).transpose(1, 2)
        s, _, _ = self.m_source(s, self._noise_gen)
        s = s.transpose(1, 2)
        if cache_source is not None and cache_source.shape[2]:
            s[:, :, : cache_source.shape[2]] = cache_source
        wav = self.decode(speech_feat, s)
        return wav, s


def _normalize_hift_state_dict(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip ``generator.`` prefix and upgrade legacy ``weight_g``/``weight_v`` keys if needed."""
    out: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        nk = k.removeprefix("generator.")
        if nk.endswith(".weight_g"):
            nk = nk[: -len(".weight_g")] + ".parametrizations.weight.original0"
        elif nk.endswith(".weight_v"):
            nk = nk[: -len(".weight_v")] + ".parametrizations.weight.original1"
        out[nk] = v
    return out


# =============================================================================
# 7. Token2WavCodec: prompt conditioning, FC turn-start streaming, sleep/wake
# =============================================================================


@dataclass(frozen=True)
class SpeakerPrompt:
    prompt_tokens: torch.Tensor
    prompt_token_lengths: torch.Tensor
    speaker_embedding: torch.Tensor
    prompt_mel: torch.Tensor


@dataclass
class Token2WavFlushPolicy:
    """OpenBMB MiniCPM-o 5.5 FC turn-start click-suppression & streaming flush policy."""

    silence_prefix: int = 3
    first_flush_min: int | None = 10
    short_turn_pad_to: int = 8
    mel_flat_prefix: bool = True
    mel_flat_frames: int = 2
    seam_notch_half_ms: float = 30.0
    left_pad_non_final_to_1s: bool = False

    def mel_floor_budget(self) -> int:
        if not self.mel_flat_prefix or self.silence_prefix <= 0:
            return 0
        return min(self.mel_flat_frames or 2 * self.silence_prefix, 2 * self.silence_prefix)

    def notch_samples(self) -> tuple[int, int] | None:
        if self.silence_prefix <= 0 or self.seam_notch_half_ms <= 0:
            return None
        centre_mel = 2 * self.silence_prefix
        centre_samples = centre_mel * TOKEN2WAV_SAMPLES_PER_MEL_FRAME
        half_samples = int(round(self.seam_notch_half_ms * (TOKEN2WAV_SAMPLE_RATE / 1000.0)))
        return (centre_samples, half_samples)


@dataclass
class Token2WavStreamState:
    prompt: SpeakerPrompt
    flow_cache: dict[str, torch.Tensor]
    hift_cache: dict[str, torch.Tensor]
    flow_cache_base: dict[str, torch.Tensor]
    hift_cache_base: dict[str, torch.Tensor]
    policy: Token2WavFlushPolicy = field(default_factory=Token2WavFlushPolicy)
    token_buffer: list[int] = field(default_factory=list)
    turn_flushed: bool = False
    prefix_floor_left: int = 0
    emitted_samples: int = 0

    def reset_turn(self) -> None:
        self.flow_cache = {k: v.clone() for k, v in self.flow_cache_base.items()}
        self.hift_cache = {k: v.clone() for k, v in self.hift_cache_base.items()}
        self.token_buffer = [TOKEN2WAV_SILENCE_TOKEN] * self.policy.silence_prefix
        self.turn_flushed = False
        self.prefix_floor_left = self.policy.mel_floor_budget()
        self.emitted_samples = 0


def resolve_token2wav_assets(model_dir: str | Path) -> tuple[Path, str]:
    """Locate the checkpoint's Token2wav asset directory and HiFT weight filename."""
    root = Path(model_dir)
    if (root / "flow.pt").is_file():
        hift_file = _CAUSAL_VOCODER_HIFT_WEIGHTS_FILE if (root / _CAUSAL_VOCODER_HIFT_WEIGHTS_FILE).is_file() else _HIFT_WEIGHTS_FILE
        return root, hift_file
    for sub in ("assets/token2wav_causal_vocoder", "assets/token2wav"):
        cand = root / sub
        if cand.is_dir() and (cand / "flow.pt").is_file():
            hift_file = (
                _CAUSAL_VOCODER_HIFT_WEIGHTS_FILE
                if (cand / _CAUSAL_VOCODER_HIFT_WEIGHTS_FILE).is_file()
                else _HIFT_WEIGHTS_FILE
            )
            return cand, hift_file
    raise FileNotFoundError(
        f"MiniCPM-o Token2wav assets (flow.pt, hift*.pt, campplus.onnx, speech_tokenizer_v2_25hz.onnx) "
        f"not found under {root}"
    )


def default_reference_audio_path(model_dir: str | Path) -> Path | None:
    root = Path(model_dir)
    for name in _DEFAULT_REFERENCE_AUDIO_NAMES:
        cand = root / "assets" / name
        if cand.is_file():
            return cand
    return None


def _apply_mel_floor(predicted_mel: torch.Tensor, frames: int) -> torch.Tensor:
    if frames <= 0 or predicted_mel.shape[2] == 0:
        return predicted_mel
    count = min(frames, predicted_mel.shape[2])
    lowest = predicted_mel.amin(dim=2, keepdim=True)
    out = predicted_mel.clone()
    out[:, :, :count] = lowest.expand(-1, -1, count)
    return out


def _apply_seam_notch(
    speech: np.ndarray, *, notch_centre: int, notch_half: int, gate_pos: int
) -> np.ndarray:
    if notch_half <= 0 or speech.shape[-1] == 0:
        return speech
    length = speech.shape[-1]
    start = gate_pos
    end = start + length
    if start < notch_centre + notch_half and end > notch_centre - notch_half:
        pos = np.arange(start, end, dtype=np.float32)
        dist = np.clip(np.abs(pos - notch_centre) / float(notch_half), 0.0, 1.0)
        gain = 0.5 - 0.5 * np.cos(np.pi * dist)
        return (speech * gain).astype(np.float32, copy=False)
    return speech


class Token2WavCodec(nn.Module):
    """Zero-ONNX pure-PyTorch Token2wav vocoder for MiniCPM-o 5.5."""

    def __init__(
        self,
        *,
        campplus: CAMPPlus,
        audio_tokenizer: S3TokenizerV2,
        flow: CausalMaskedDiffWithXvec,
        hift: HiFTGenerator,
        device: torch.device | str = "cuda",
        flow_dtype: torch.dtype = torch.float32,
        n_timesteps: int = 10,
        default_prompt_wav: Path | None = None,
        prompt_cache_capacity: int = 32,
    ) -> None:
        super().__init__()
        self.device = torch.device(device)
        self.flow_dtype = flow_dtype
        self.n_timesteps = int(n_timesteps)
        self.default_prompt_wav = default_prompt_wav

        self.campplus = campplus.to(self.device).eval()
        self.audio_tokenizer = audio_tokenizer.to(self.device).eval()
        self.flow = flow.to(device=self.device, dtype=self.flow_dtype).eval()
        self.hift = hift.to(device=self.device, dtype=torch.float32).eval()

        self.mel_cache_len = TOKEN2WAV_MEL_CACHE_FRAMES
        self.source_cache_len = TOKEN2WAV_MEL_CACHE_FRAMES * TOKEN2WAV_SAMPLES_PER_MEL_FRAME
        self.register_buffer(
            "speech_window",
            torch.from_numpy(np.hamming(2 * self.source_cache_len).astype(np.float32)).to(self.device),
            persistent=False,
        )
        self._prompt_cache: OrderedDict[str, SpeakerPrompt] = OrderedDict()
        self._prompt_cache_capacity = max(1, int(prompt_cache_capacity))
        self._prompt_lock = threading.Lock()
        self._lock = threading.Lock()

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path,
        *,
        device: torch.device | str = "cuda",
        flow_dtype: torch.dtype = torch.float32,
        n_timesteps: int = 10,
    ) -> "Token2WavCodec":
        asset_dir, hift_file = resolve_token2wav_assets(model_dir)
        campplus = load_campplus_from_onnx(asset_dir / "campplus.onnx")
        s3_tok = S3TokenizerV2.from_onnx(asset_dir / "speech_tokenizer_v2_25hz.onnx")

        flow = CausalMaskedDiffWithXvec()
        raw_flow = torch.load(asset_dir / "flow.pt", map_location="cpu", weights_only=True)
        flow_sd = {
            (
                k.replace("spk_embed_affine_layer.", "speaker_embedding_projection.", 1)
                if k.startswith("spk_embed_affine_layer.")
                else k
            ): v
            for k, v in raw_flow.items()
        }
        flow.load_state_dict(flow_sd, strict=True)

        hift = HiFTGenerator()
        raw_hift = torch.load(asset_dir / hift_file, map_location="cpu", weights_only=True)
        hift.load_state_dict(_normalize_hift_state_dict(raw_hift), strict=True)

        return cls(
            campplus=campplus,
            audio_tokenizer=s3_tok,
            flow=flow,
            hift=hift,
            device=device,
            flow_dtype=flow_dtype,
            n_timesteps=n_timesteps,
            default_prompt_wav=default_reference_audio_path(model_dir),
        )

    @property
    def pre_lookahead_len(self) -> int:
        return int(self.flow.pre_lookahead_len)

    def _autocast_ctx(self):
        if self.device.type == "cuda" and self.flow_dtype != torch.float32:
            return torch.amp.autocast("cuda", dtype=self.flow_dtype)
        return _null_ctx()

    @torch.inference_mode()
    def prepare_prompt(
        self,
        source: str | Path | bytes | np.ndarray | None,
        *,
        sample_rate: int | None = None,
    ) -> SpeakerPrompt:
        if source is None:
            if self.default_prompt_wav is not None:
                source = self.default_prompt_wav
            else:
                # Fallback neutral 1-second quiet silence reference when no wav provided
                source = np.zeros(TOKEN2WAV_SAMPLE_RATE, dtype=np.float32)
                sample_rate = TOKEN2WAV_SAMPLE_RATE

        cache_key: str | None = None
        if isinstance(source, (bytes, bytearray, memoryview)):
            cache_key = "bytes:" + hashlib.sha256(bytes(source)).hexdigest()
        elif isinstance(source, (str, Path)):
            p = Path(source)
            st = p.stat()
            cache_key = f"path:{p.resolve()}:{st.st_mtime_ns}:{st.st_size}"

        if cache_key is not None:
            with self._prompt_lock:
                cached = self._prompt_cache.get(cache_key)
                if cached is not None:
                    self._prompt_cache.move_to_end(cache_key)
                    return cached

        audio_ct, sr = load_wav_audio(source, sample_rate=sample_rate)
        speech_16k = resample_audio_np(audio_ct[0], sr, 16000)
        speech_16k_t = torch.from_numpy(speech_16k)

        tok_mel = whisper_log_mel_spectrogram(speech_16k_t, n_mels=128).unsqueeze(0).to(self.device)
        mel_len = torch.tensor([tok_mel.shape[2]], dtype=torch.int64, device=self.device)
        prompt_tokens, prompt_token_lengths = self.audio_tokenizer(tok_mel, mel_len)

        fbank = kaldi_fbank_80(speech_16k_t)
        fbank = fbank - fbank.mean(dim=0, keepdim=True)
        spk_emb = self.campplus(fbank.unsqueeze(0).to(self.device))

        mono_24k = resample_audio_np(audio_ct.mean(axis=0), sr, TOKEN2WAV_SAMPLE_RATE)
        prompt_mel = prompt_mel_spectrogram(torch.from_numpy(mono_24k)).transpose(1, 2).to(self.device)
        target_mel_frames = int(prompt_tokens.shape[1]) * self.flow.up_rate
        diff = target_mel_frames - int(prompt_mel.shape[1])
        if diff > 0:
            prompt_mel = F.pad(prompt_mel, (0, 0, 0, diff), mode="replicate")
        elif diff < 0:
            prompt_mel = prompt_mel[:, :target_mel_frames, :]

        prompt = SpeakerPrompt(
            prompt_tokens=prompt_tokens.to(torch.int64),
            prompt_token_lengths=prompt_token_lengths.to(torch.int64),
            speaker_embedding=spk_emb.to(self.flow_dtype),
            prompt_mel=prompt_mel.to(self.flow_dtype),
        )
        if cache_key is not None:
            with self._prompt_lock:
                self._prompt_cache[cache_key] = prompt
                self._prompt_cache.move_to_end(cache_key)
                while len(self._prompt_cache) > self._prompt_cache_capacity:
                    self._prompt_cache.popitem(last=False)
        return prompt

    @torch.inference_mode()
    def open_stream(
        self,
        prompt: SpeakerPrompt,
        *,
        policy: Token2WavFlushPolicy | None = None,
    ) -> Token2WavStreamState:
        pol = Token2WavFlushPolicy() if policy is None else policy
        right_pad = torch.full(
            (1, self.flow.pre_lookahead_len),
            TOKEN2WAV_SILENCE_TOKEN,
            device=prompt.prompt_tokens.device,
            dtype=prompt.prompt_tokens.dtype,
        )
        with self._lock, self._autocast_ctx():
            flow_cache_base = self.flow.setup_cache(
                torch.cat([prompt.prompt_tokens, right_pad], dim=1),
                prompt.prompt_mel,
                prompt.speaker_embedding,
                n_timesteps=self.n_timesteps,
            )
        hift_cache_base = {
            "mel": torch.zeros(1, prompt.prompt_mel.shape[2], 0, device=self.device, dtype=torch.float32),
            "source": torch.zeros(1, 1, 0, device=self.device, dtype=torch.float32),
            "speech": torch.zeros(1, 0, device=self.device, dtype=torch.float32),
        }
        state = Token2WavStreamState(
            prompt=prompt,
            flow_cache={},
            hift_cache={},
            flow_cache_base=flow_cache_base,
            hift_cache_base=hift_cache_base,
            policy=pol,
        )
        state.reset_turn()
        return state

    def _trim_flow_history(
        self, prompt: SpeakerPrompt, new_frames: int, prev_cache: dict[str, torch.Tensor], flow_cache: dict[str, torch.Tensor]
    ) -> None:
        prompt_mel_frames = int(prompt.prompt_mel.shape[1])
        est = flow_cache["estimator_attention_cache"]
        prompt_start = est.shape[4] - prompt_mel_frames
        win_ends = [new_frames]
        prev_ends = prev_cache.get("estimator_window_ends")
        if prev_ends is not None:
            win_ends.extend(new_frames + int(x) for x in prev_ends.tolist())
        if prompt_start > TOKEN2WAV_FLOW_CACHE_TAIL_FRAMES:
            b_idx = bisect_left(win_ends, TOKEN2WAV_FLOW_CACHE_TAIL_FRAMES)
            w_start = win_ends[b_idx - 1] if b_idx else 0
            w_end = win_ends[b_idx]
            skip = w_end - TOKEN2WAV_FLOW_CACHE_TAIL_FRAMES
            flow_cache["estimator_attention_cache"] = torch.cat(
                (
                    est[..., :w_start, :],
                    est[..., w_start + skip : w_end, :],
                    est[..., prompt_start:, :],
                ),
                dim=4,
            )
            win_ends = win_ends[:b_idx] + [TOKEN2WAV_FLOW_CACHE_TAIL_FRAMES]
        flow_cache["estimator_window_ends"] = torch.tensor(win_ends, device="cpu")

        conf = flow_cache["conformer_attention_cache"]
        if conf.shape[3] > prompt_mel_frames + TOKEN2WAV_FLOW_CACHE_TAIL_FRAMES:
            stride = self.flow.up_rate
            lower_layers = len(self.flow.encoder.encoders)
            p_tok = prompt_mel_frames // stride
            h_tok = TOKEN2WAV_FLOW_CACHE_TAIL_FRAMES // stride
            lower = torch.cat((conf[:lower_layers, :, :, :p_tok], conf[:lower_layers, :, :, -h_tok:]), dim=3)
            upper = torch.cat(
                (conf[lower_layers:, :, :, :prompt_mel_frames], conf[lower_layers:, :, :, -TOKEN2WAV_FLOW_CACHE_TAIL_FRAMES:]),
                dim=3,
            )
            flow_cache["conformer_attention_cache"] = torch.cat((lower.repeat(1, 1, 1, stride, 1), upper))

    @torch.inference_mode()
    def _decode_chunk_raw(self, state: Token2WavStreamState, tokens: list[int], *, is_last_chunk: bool) -> np.ndarray:
        if not tokens:
            return np.zeros(0, dtype=np.float32)
        tok_t = torch.tensor([tokens], dtype=torch.int64, device=self.device)
        prev_flow = state.flow_cache
        with self._lock, self._autocast_ctx():
            pred_mel, next_flow = self.flow.inference_chunk(
                tok_t,
                state.prompt.speaker_embedding,
                is_last_chunk=is_last_chunk,
                n_timesteps=self.n_timesteps,
                cache=prev_flow,
            )
            if state.prefix_floor_left > 0:
                applied = min(state.prefix_floor_left, int(pred_mel.shape[2]))
                pred_mel = _apply_mel_floor(pred_mel, applied)
                state.prefix_floor_left -= applied
            self._trim_flow_history(state.prompt, int(pred_mel.shape[2]), prev_flow, next_flow)
            state.flow_cache = next_flow

            hc = state.hift_cache
            mel = torch.cat([hc["mel"], pred_mel.float()], dim=2)
            speech, source = self.hift(mel, hc["source"])

            prev_speech = hc["speech"]
            if prev_speech.shape[-1] > 0:
                overlap = min(self.source_cache_len, int(speech.shape[-1]), int(prev_speech.shape[-1]))
                speech = speech.clone()
                win = self.speech_window.to(speech.device)
                speech[..., :overlap] = (
                    speech[..., :overlap] * win[:overlap]
                    + prev_speech[..., -overlap:] * win[self.source_cache_len : self.source_cache_len + overlap]
                )

            state.hift_cache = {
                "mel": mel[..., -self.mel_cache_len :],
                "source": source[:, :, -self.source_cache_len :],
                "speech": speech[:, -self.source_cache_len :],
            }
            if not is_last_chunk and speech.shape[-1] > self.source_cache_len:
                out_wav = speech[:, : -self.source_cache_len]
            else:
                out_wav = speech

        row = out_wav[0].detach().cpu().numpy().astype(np.float32, copy=False)
        notch = state.policy.notch_samples()
        if notch is not None and row.size > 0:
            row = _apply_seam_notch(row, notch_centre=notch[0], notch_half=notch[1], gate_pos=state.emitted_samples)
        state.emitted_samples += int(row.size)
        return np.clip(row, -1.0, 1.0)

    @torch.inference_mode()
    def push_tokens(
        self,
        state: Token2WavStreamState,
        new_tokens: Sequence[int] | torch.Tensor,
        *,
        is_last_chunk: bool = False,
        force_flush: bool = False,
        chunk_terminator_token_ids: Sequence[int] = (),
    ) -> np.ndarray | None:
        """Buffer incoming 25 Hz codec tokens and emit 24 kHz float32 audio chunks."""
        if isinstance(new_tokens, torch.Tensor):
            token_ids = [int(x) for x in new_tokens.reshape(-1).tolist()]
        else:
            token_ids = [int(x) for x in new_tokens]
        # Filter out invalid/EOS tokens >= vocab_size before buffering
        valid_ids = [t for t in token_ids if 0 <= t < self.flow.vocab_size]
        state.token_buffer.extend(valid_ids)

        pol = state.policy
        lookahead = self.pre_lookahead_len
        has_chunk_eos = bool(chunk_terminator_token_ids) and any(t in chunk_terminator_token_ids for t in token_ids)
        chunks: list[np.ndarray] = []

        if pol.first_flush_min is not None and (has_chunk_eos or force_flush):
            min_flush = max(int(pol.first_flush_min), lookahead + 1)
            while len(state.token_buffer) >= min_flush:
                take = min(TOKEN2WAV_CHUNK_SIZE + lookahead, len(state.token_buffer))
                chunks.append(self._decode_chunk_raw(state, state.token_buffer[:take], is_last_chunk=False))
                step = min(TOKEN2WAV_CHUNK_SIZE, take - lookahead)
                state.token_buffer = state.token_buffer[step:]
                state.turn_flushed = True
        else:
            while len(state.token_buffer) >= TOKEN2WAV_CHUNK_SIZE + lookahead:
                take = TOKEN2WAV_CHUNK_SIZE + lookahead
                chunks.append(self._decode_chunk_raw(state, state.token_buffer[:take], is_last_chunk=False))
                state.token_buffer = state.token_buffer[TOKEN2WAV_CHUNK_SIZE:]
                state.turn_flushed = True

        if is_last_chunk:
            pad_to = int(pol.short_turn_pad_to or 0)
            if pad_to and not state.turn_flushed and len(state.token_buffer) < pad_to:
                state.token_buffer.extend([TOKEN2WAV_SILENCE_TOKEN] * (pad_to - len(state.token_buffer)))
            if state.token_buffer:
                chunks.append(self._decode_chunk_raw(state, state.token_buffer, is_last_chunk=True))
                state.token_buffer = []

        if not chunks:
            return None
        wav = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
        if pol.left_pad_non_final_to_1s and not is_last_chunk and wav.size < TOKEN2WAV_SAMPLE_RATE:
            wav = np.pad(wav, (TOKEN2WAV_SAMPLE_RATE - wav.size, 0), mode="constant")
        return wav

    @torch.inference_mode()
    def decode_offline(self, tokens: Sequence[int] | torch.Tensor, prompt: SpeakerPrompt) -> np.ndarray:
        """Non-streaming full-utterance decode from 25 Hz codec tokens to 24 kHz float32 audio."""
        if isinstance(tokens, torch.Tensor):
            tok_ids = [int(x) for x in tokens.reshape(-1).tolist() if 0 <= int(x) < self.flow.vocab_size]
        else:
            tok_ids = [int(x) for x in tokens if 0 <= int(x) < self.flow.vocab_size]
        if not tok_ids:
            return np.zeros(0, dtype=np.float32)
        tok_t = torch.tensor([tok_ids], dtype=torch.int64, device=self.device)
        tok_len = torch.tensor([len(tok_ids)], dtype=torch.int64, device=self.device)
        with self._lock, self._autocast_ctx():
            mel = self.flow.inference(
                tok_t,
                tok_len,
                prompt.prompt_tokens,
                prompt.prompt_token_lengths,
                prompt.prompt_mel,
                prompt.speaker_embedding,
                n_timesteps=self.n_timesteps,
            )
            wav, _ = self.hift(mel.float(), torch.zeros(1, 1, 0, device=self.device))
        return np.clip(wav[0].detach().cpu().numpy().astype(np.float32, copy=False), -1.0, 1.0)

    def clear_prompt_cache(self) -> None:
        with self._prompt_lock:
            self._prompt_cache.clear()


@contextmanager
def _null_ctx():
    yield


__all__ = [
    "CAMPPlus",
    "CausalConditionalCFM",
    "CausalConv1d",
    "CausalMaskedDiffWithXvec",
    "ConformerState",
    "ConvRNNF0Predictor",
    "ConvState",
    "DiT",
    "DiTState",
    "HiFTGenerator",
    "OnnxNode",
    "S3TokenizerV2",
    "SpeakerPrompt",
    "TOKEN2WAV_CHUNK_SIZE",
    "TOKEN2WAV_FLOW_CACHE_TAIL_FRAMES",
    "TOKEN2WAV_MEL_CACHE_FRAMES",
    "TOKEN2WAV_SAMPLE_RATE",
    "TOKEN2WAV_SAMPLES_PER_MEL_FRAME",
    "TOKEN2WAV_SAMPLES_PER_TOKEN",
    "TOKEN2WAV_SILENCE_TOKEN",
    "TOKEN2WAV_TOKEN_RATE",
    "Token2WavCodec",
    "Token2WavFlushPolicy",
    "Token2WavStreamState",
    "UpsampleConformerEncoderV2",
    "default_reference_audio_path",
    "kaldi_fbank_80",
    "load_campplus_from_onnx",
    "load_campplus_weights_from_onnx",
    "load_s3_tokenizer_weights_from_onnx",
    "load_wav_audio",
    "parse_onnx_graph",
    "prompt_mel_spectrogram",
    "resample_audio_np",
    "resolve_token2wav_assets",
    "slaney_mel_filterbank",
    "whisper_log_mel_spectrogram",
]
