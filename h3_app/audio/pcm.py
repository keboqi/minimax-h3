"""Shared PCM, WAV/MP3 encoding, resampling, slicing, ducking, and FFmpeg audio muxing helpers."""

from __future__ import annotations

from pathlib import Path
import wave

import numpy as np

from h3_app.drama3.serving.audio import (
    TakeCheck,
    check_take,
    check_take_transcript,
    decode_wav,
    encode_wav,
    limit_peaks,
    load_audio_file,
    loop_to_length,
    resample_audio,
    save_mp3,
    speech_duck_gain,
    tidy_take,
)
from h3_app.errors import H3Error
from h3_app.processes import run_media_process

FITTED_AUDIO_RATE = 44100


def write_wav(samples: np.ndarray, rate: int, target: Path) -> Path:
    """Write float32 mono or stereo samples as PCM16 WAV."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(encode_wav(samples, int(rate)))
    return target


def read_wav_slice(path: Path, start: float, end: float, *, target_rate: int = FITTED_AUDIO_RATE) -> np.ndarray:
    """Read and resample a mono slice [start, end) seconds from a PCM16 WAV file."""
    with wave.open(str(path), "rb") as source:
        rate, channels, frames = source.getframerate(), source.getnchannels(), source.getnframes()
        first = max(0, min(frames, int(round(start * rate))))
        last = max(first, min(frames, int(round(end * rate))))
        source.setpos(first)
        pcm = np.frombuffer(source.readframes(last - first), dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        pcm = pcm[: len(pcm) // channels * channels].reshape(-1, channels).mean(axis=1)
    return pcm if rate == target_rate else resample_audio(pcm, rate, target_rate)


def extract_mono_wav(source: str | Path, target: Path, *, sample_rate: int = 16000) -> Path:
    """Extract mono PCM16 WAV via FFmpeg for ASR, alignment, or reference staging."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    proc = run_media_process(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(int(sample_rate)),
            "-c:a",
            "pcm_s16le",
            str(target),
        ],
        partial_outputs=(target,),
    )
    if proc.returncode != 0 or not target.is_file() or target.stat().st_size <= 44:
        raise H3Error(f"Audio extraction failed: {proc.stderr.strip() or 'empty output'}")
    return target


def mix_underscore_with_speech(
    speech_source: Path,
    music_cue: Path,
    target_mp3: Path,
    *,
    volume_percent: float = 24.0,
    ducking: bool = True,
    duck_depth_db: float = 6.0,
    crossfade_seconds: float = 0.18,
    sample_rate: int = 48000,
) -> Path:
    """Loop an instrumental underscore to match speech length, optionally duck under speech, and encode MP3."""
    base = load_audio_file(Path(speech_source), sample_rate, stereo=True)
    cue = load_audio_file(Path(music_cue), sample_rate, stereo=True)
    if not len(base) or not len(cue):
        raise H3Error("The speech audio or its background music contains no audio.")
    bed = loop_to_length(cue, len(base), sample_rate, crossfade=crossfade_seconds)
    bed = bed * (float(volume_percent) / 100.0)
    if ducking:
        activity = np.maximum(np.abs(base[:, 0]), np.abs(base[:, 1]))
        bed = bed * speech_duck_gain(activity, sample_rate, depth_db=duck_depth_db)[:, None]
    fade = min(int(0.35 * sample_rate), len(bed) // 2)
    if fade > 0:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
        bed[:fade] *= ramp
        bed[-fade:] *= ramp[::-1]
    target_mp3 = Path(target_mp3)
    target_mp3.parent.mkdir(parents=True, exist_ok=True)
    save_mp3(limit_peaks(base + bed, sample_rate), sample_rate, target_mp3)
    return target_mp3


__all__ = [
    "FITTED_AUDIO_RATE",
    "TakeCheck",
    "check_take",
    "check_take_transcript",
    "decode_wav",
    "encode_wav",
    "extract_mono_wav",
    "limit_peaks",
    "load_audio_file",
    "loop_to_length",
    "mix_underscore_with_speech",
    "read_wav_slice",
    "resample_audio",
    "save_mp3",
    "speech_duck_gain",
    "tidy_take",
    "write_wav",
]
