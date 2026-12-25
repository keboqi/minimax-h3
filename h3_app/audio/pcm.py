"""Shared PCM, WAV/MP3 I/O, take QC, resampling, looping, ducking, and BS.1770 loudness/limiting."""

from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
import re
import struct
import tempfile
import wave

import numpy as np

from h3_app.errors import H3Error
from h3_app.processes import run_media_process

SILENCE_DBFS = -45.0
FRAME_SECONDS = 0.02
EDGE_PAD_SECONDS = 0.08
MAX_INTERNAL_GAP = 1.0  # longer silences inside a take are shortened ...
KEPT_GAP = 0.5  # ... to this


def decode_wav(data: bytes, *, keep_channels: bool = False) -> tuple[np.ndarray, int]:
    """Float32 samples from PCM16/24/32 or float32 WAV, including WAVE_FORMAT_EXTENSIBLE.

    Mono unless ``keep_channels``, which returns a multichannel file as (frames, channels).
    """
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("SGLang-Omni did not return a WAV file.")
    position, fmt, payload = 12, None, None
    while position + 8 <= len(data):
        tag, size = data[position:position + 4], struct.unpack("<I", data[position + 4:position + 8])[0]
        body = data[position + 8:position + 8 + size]
        if tag == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16]) + ((struct.unpack("<H", body[24:26])[0],) if len(body) >= 26 else (None,))
        elif tag == b"data":
            payload = body
        position += 8 + size + (size & 1)
    if fmt is None or payload is None:
        raise ValueError("The WAV file has no format or data chunk.")
    format_tag, channels, rate, _byte_rate, _align, bits, sub_format = fmt
    if format_tag == 0xFFFE:
        format_tag = sub_format
    if format_tag == 3 and bits == 32:
        samples = np.frombuffer(payload, dtype="<f4").astype(np.float32)
    elif format_tag == 1 and bits == 16:
        samples = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
    elif format_tag == 1 and bits == 32:
        samples = np.frombuffer(payload, dtype="<i4").astype(np.float32) / 2147483648.0
    elif format_tag == 1 and bits == 24:
        raw = np.frombuffer(payload[: len(payload) // 3 * 3], dtype=np.uint8).reshape(-1, 3)
        ints = (raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8) | (raw[:, 2].astype(np.int32) << 16))
        samples = (np.where(ints >= 1 << 23, ints - (1 << 24), ints)).astype(np.float32) / 8388608.0
    else:
        raise ValueError(f"Unsupported WAV encoding (format {format_tag}, {bits} bits).")
    if channels > 1:
        samples = samples[: len(samples) // channels * channels].reshape(-1, channels)
        if not keep_channels:
            samples = samples.mean(axis=1)
    return samples, int(rate)


def encode_wav(samples: np.ndarray, rate: int) -> bytes:
    """16-bit PCM WAV of mono samples, or of (frames, channels) samples."""
    samples = np.asarray(samples)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as target:
        target.setnchannels(1 if samples.ndim == 1 else samples.shape[1])
        target.setsampwidth(2)
        target.setframerate(rate)
        target.writeframes(pcm.tobytes())
    return buffer.getvalue()


def encode_mp3_from_wav(source_wav: Path, target: Path) -> None:
    """Encode an existing WAV file once into a constant-bitrate 256k MP3, publishing atomically.

    Constant bitrate: browsers seek a variable-bitrate MP3 by estimate and land away from
    the time they report, so the subtitles lit after a click would sit on the wrong speech.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_suffix(".mp3.partial")
    try:
        proc = run_media_process(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(source_wav),
             "-c:a", "libmp3lame", "-b:a", "256k", "-f", "mp3", str(pending)],
            partial_outputs=(pending,),
        )
        if proc.returncode != 0 or not pending.is_file() or pending.stat().st_size == 0:
            raise H3Error(f"TTS MP3 encoding failed: {proc.stderr.strip()}")
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


def save_mp3(samples: np.ndarray, rate: int, target: Path) -> None:
    """Encode the joined PCM once, publishing only a complete MP3."""
    with tempfile.TemporaryDirectory(prefix="drama3-audio-") as directory:
        source = Path(directory) / "joined.wav"
        write_wav_streamed(samples, rate, source)
        encode_mp3_from_wav(source, target)


def silent_frames(samples: np.ndarray, rate: int, below_peak_db: float = 30.0) -> np.ndarray:
    size = max(1, int(rate * FRAME_SECONDS))
    frames = samples[: len(samples) // size * size].reshape(-1, size)
    if not len(frames):
        return np.zeros(0, dtype=bool)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    # Quiet/whispered takes need a lower threshold, including when trimming.
    # This is an activity detector, not a speech recognizer.
    peak = float(rms.max())
    threshold = max(10 ** (-75 / 20), min(10 ** (SILENCE_DBFS / 20), peak * 10 ** (-below_peak_db / 20)))
    return rms < threshold


def frame_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) frame ranges where ``mask`` holds."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


@dataclass(frozen=True)
class TakeCheck:
    ok: bool
    reason: str
    seconds: float
    voiced_seconds: float
    score: float  # lower is better; ranks failed takes when every retry fails
    warnings: tuple[str, ...] = ()  # uncertain heuristics never trigger regeneration


def check_take_transcript(expected_text: str, heard_text: str, *, min_similarity: float = 0.55) -> tuple[bool, float, str]:
    """Compare expected spoken text against an ASR transcript using normalized sequence similarity.

    Returns ``(ok, similarity, reason)`` so piloted ASR checks inside ``check_take`` can catch
    garbled, skipped, or hallucinated takes that pass pure RMS/duration checks.
    """
    from difflib import SequenceMatcher

    norm_exp = re.sub(r"[^\w\u4e00-\u9fff]+", "", str(expected_text or "").casefold())
    norm_heard = re.sub(r"[^\w\u4e00-\u9fff]+", "", str(heard_text or "").casefold())
    if not norm_exp:
        return True, 1.0, "ok"
    if not norm_heard:
        return False, 0.0, "ASR heard no speech"
    sim = SequenceMatcher(None, norm_exp, norm_heard, autojunk=False).ratio()
    if sim < min_similarity:
        return False, round(sim, 3), f"ASR transcript mismatch ({sim:.2f} < {min_similarity:.2f})"
    return True, round(sim, 3), "ok"


def check_take(samples: np.ndarray, rate: int, expected_seconds: float,
               max_seconds: float | None = None, *,
               expected_text: str | None = None,
               asr_transcribe=None,
               min_asr_similarity: float = 0.55) -> TakeCheck:
    """Fail clearly broken takes; report uncertain duration estimates as advice only.

    A take fails when it is silent, holds a fifth or less of the activity a line of at
    least three seconds needs (the model skipped most of it), or ran until ``max_seconds``,
    the request's frame budget, stopped it.
    """
    if rate <= 0 or not np.isfinite(samples).all():
        raise ValueError("TTS audio has an invalid sample rate or non-finite samples.")
    silent = silent_frames(samples, rate)
    seconds = len(samples) / rate
    voiced = float((~silent).sum()) * FRAME_SECONDS
    expected = max(0.8, expected_seconds)
    ratio = voiced / expected
    score = abs(np.log(max(ratio, 1e-3)))
    if voiced < 0.08:
        return TakeCheck(False, "no speech", seconds, voiced, 99.0)
    if expected_seconds >= 3.0 and voiced < 0.2 * expected_seconds:
        return TakeCheck(False, f"far too short ({voiced:.1f}s of activity for ~{expected:.1f}s of text)",
                         seconds, voiced, score + 10.0)
    if max_seconds and seconds >= 0.97 * max_seconds:
        return TakeCheck(False, "ran until the length cap stopped it", seconds, voiced, score + 10.0)
    warnings = []
    if voiced < 0.35 * expected - 1.0:
        warnings.append(f"possibly too short ({voiced:.1f}s of activity for ~{expected:.1f}s of text)")
    if voiced > 2.5 * expected + 3.0:
        warnings.append(f"possibly runs on ({voiced:.1f}s of activity for ~{expected:.1f}s of text)")
    # Padding is trimmed later; only assess gaps between the first and last activity.
    active = np.flatnonzero(~silent)
    interior = silent[active[0]:active[-1] + 1]
    if len(interior) * FRAME_SECONDS > 1.5 and interior.mean() > 0.6:
        warnings.append("long internal pauses")
    if asr_transcribe is not None and expected_text:
        try:
            heard = asr_transcribe(samples, rate)
        except Exception:
            heard = None
        if heard is not None:
            ok_asr, sim, reason = check_take_transcript(expected_text, heard, min_similarity=min_asr_similarity)
            if not ok_asr:
                return TakeCheck(False, reason, seconds, voiced, score + 10.0 - sim, tuple(warnings))
    return TakeCheck(True, "; ".join(warnings) or "ok", seconds, voiced, score, tuple(warnings))


# Edges are found with a lower threshold than activity, so a soft breath before a line or a
# sigh trailing after it is kept; the cut is faded so it never clicks.
EDGE_BELOW_PEAK_DB = 42.0
EDGE_FADE_SECONDS = 0.02


def tidy_take(samples: np.ndarray, rate: int, *, shorten_internal_pauses: bool = True) -> np.ndarray:
    """Trim edge silence (even over slight background noise), keep soft breaths on clean takes, and shorten long internal silences."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0 or rate <= 0:
        return arr[:0]
    mono = arr.mean(axis=1) if arr.ndim == 2 else arr.reshape(-1)
    if silent_frames(mono, rate).all():
        return arr[:0]

    size = max(1, int(rate * FRAME_SECONDS))
    frame_count = len(mono) // size
    pad = int(EDGE_PAD_SECONDS / FRAME_SECONDS)

    if frame_count >= 8:
        raw_frames = mono[: frame_count * size].reshape(frame_count, size).astype(np.float64)
        raw_rms = np.sqrt(np.mean(raw_frames ** 2, axis=1))
        peak_rms = float(raw_rms.max())
        classic_edge_thresh = max(
            10.0 ** (-75.0 / 20.0),
            min(10.0 ** (SILENCE_DBFS / 20.0), peak_rms * (10.0 ** (-EDGE_BELOW_PEAK_DB / 20.0))),
        )

        det = mono
        if rate >= 16000 and len(mono) > 64:
            from scipy import signal

            nyq = 0.5 * float(rate)
            hi_cut = min(6500.0, 0.45 * float(rate))
            if hi_cut > 300.0 and nyq > hi_cut:
                sos = signal.butter(2, [100.0 / nyq, hi_cut / nyq], btype="bandpass", output="sos")
                det = signal.sosfilt(sos, mono.astype(np.float64)).astype(np.float32, copy=False)

        det_frames = det[: frame_count * size].reshape(frame_count, size).astype(np.float64)
        det_rms = np.sqrt(np.mean(det_frames ** 2, axis=1))
        speech_ref = float(np.percentile(det_rms, 92))
        windows = np.lib.stride_tricks.sliding_window_view(det_rms, 4)
        win_val = np.sort(windows, axis=1)[:, 2]
        noise_floor = float(np.percentile(win_val, 2))

        if (
            speech_ref > 1e-7
            and 0.0 < noise_floor < speech_ref * 0.30
            and (noise_floor * 2.4) > classic_edge_thresh
        ):
            rel_thresh = max(classic_edge_thresh, speech_ref * (10.0 ** (-28.0 / 20.0)))
            noise_thresh = min(speech_ref * 0.32, noise_floor * 2.4)
            edge_thresh = max(rel_thresh, noise_thresh)
            active = det_rms >= edge_thresh
            if active.any():
                # Reject isolated <35 ms codec pops/clicks at clip boundaries (even across 2 frames)
                if int(active.sum()) >= 4 and frame_count >= 5:
                    window_hits = np.convolve(active.astype(np.int32), np.ones(5, dtype=np.int32), mode="same")
                    sustained = active & (window_hits >= 3)
                    if not sustained.any():
                        sustained = active & (window_hits >= 2)
                    voiced_idx = np.flatnonzero(sustained) if sustained.any() else np.flatnonzero(active)
                elif int(active.sum()) >= 2 and frame_count >= 5:
                    window_hits = np.convolve(active.astype(np.int32), np.ones(5, dtype=np.int32), mode="same")
                    sustained = active & (window_hits >= 2)
                    voiced_idx = np.flatnonzero(sustained) if sustained.any() else np.flatnonzero(active)
                else:
                    voiced_idx = np.flatnonzero(active)

                first_f, last_f = int(voiced_idx[0]), int(voiced_idx[-1])
                soft_onset_thresh = max(
                    classic_edge_thresh,
                    noise_floor * 1.65,
                    speech_ref * (10.0 ** (-34.0 / 20.0)),
                )
                for _ in range(2):
                    if first_f > 0 and det_rms[first_f - 1] >= soft_onset_thresh:
                        first_f -= 1
                    if last_f + 1 < frame_count and det_rms[last_f + 1] >= soft_onset_thresh:
                        last_f += 1

                start_f = max(0, first_f - pad)
                end_f = min(frame_count, last_f + 1 + pad)
                end_sample = len(arr) if end_f >= frame_count else end_f * size
                trimmed = np.array(arr[start_f * size:end_sample], dtype=np.float32, copy=True)
                trimmed = apply_edge_fade(trimmed, rate, EDGE_FADE_SECONDS)
                if not shorten_internal_pauses:
                    return trimmed
                interior_silent = ~(det_rms[start_f:end_f] >= soft_onset_thresh)
                return _shorten_pause_mask(
                    trimmed, rate, interior_silent, longer_than=MAX_INTERNAL_GAP, keep=KEPT_GAP
                )

    silent = silent_frames(mono, rate, EDGE_BELOW_PEAK_DB)
    voiced = np.flatnonzero(~silent)
    first, last = max(0, int(voiced[0]) - pad), min(len(silent), int(voiced[-1]) + 1 + pad)
    end_sample = len(arr) if last >= len(silent) else last * size
    trimmed = np.array(arr[first * size:end_sample], dtype=np.float32)
    fade = min(int(EDGE_FADE_SECONDS * rate), len(trimmed) // 4)
    if fade > 0:
        ramp = np.sin(np.linspace(0.0, np.pi / 2, fade, dtype=np.float32)) ** 2
        shape = ramp if trimmed.ndim == 1 else ramp[:, None]
        trimmed[:fade] *= shape
        trimmed[-fade:] *= shape[::-1]
    if not shorten_internal_pauses:
        return trimmed
    return shorten_pauses(trimmed, rate, longer_than=MAX_INTERNAL_GAP, keep=KEPT_GAP)


def condition_speech_take(samples: np.ndarray, rate: int) -> np.ndarray:
    """Length-preserving speech conditioning: remove DC offset and subsonic rumble (< 45 Hz).

    Runs after ``tidy_take`` and alignment so cached alignment digests remain untouched while
    downstream compression, distortion, rooms, and limiting receive a clean baseline.
    """
    from scipy import signal

    arr = np.asarray(samples, dtype=np.float32)
    if arr.size < 16 or rate <= 0:
        return arr
    mean = float(np.mean(arr, dtype=np.float64))
    cleaned = arr - np.float32(mean) if abs(mean) > 1e-6 else arr
    cutoff = 45.0 / (0.5 * rate)
    if 1e-4 < cutoff < 0.9:
        sos = signal.butter(2, cutoff, btype="highpass", output="sos")
        cleaned = signal.sosfilt(sos, cleaned, axis=0).astype(np.float32, copy=False)
    return cleaned


def biquad_low_shelf(cutoff_hz: float, gain_db: float, rate: int, q: float = 0.70710678) -> np.ndarray | None:
    """RBJ audio-EQ low-shelf filter as a single second-order section, or None if identity/invalid."""
    if rate <= 0 or abs(gain_db) < 1e-4 or not (0.0 < cutoff_hz < 0.49 * rate):
        return None
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * cutoff_hz / rate
    cos_w0, sin_w0 = np.cos(w0), np.sin(w0)
    alpha = sin_w0 / (2.0 * max(q, 0.05))
    sq = 2.0 * np.sqrt(a) * alpha
    b0 = a * ((a + 1.0) - (a - 1.0) * cos_w0 + sq)
    b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w0)
    b2 = a * ((a + 1.0) - (a - 1.0) * cos_w0 - sq)
    a0 = (a + 1.0) + (a - 1.0) * cos_w0 + sq
    a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cos_w0)
    a2 = (a + 1.0) + (a - 1.0) * cos_w0 - sq
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def biquad_high_shelf(cutoff_hz: float, gain_db: float, rate: int, q: float = 0.70710678) -> np.ndarray | None:
    """RBJ audio-EQ high-shelf filter as a single second-order section, or None if identity/invalid."""
    if rate <= 0 or abs(gain_db) < 1e-4 or not (0.0 < cutoff_hz < 0.49 * rate):
        return None
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * cutoff_hz / rate
    cos_w0, sin_w0 = np.cos(w0), np.sin(w0)
    alpha = sin_w0 / (2.0 * max(q, 0.05))
    sq = 2.0 * np.sqrt(a) * alpha
    b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + sq)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)
    b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - sq)
    a0 = (a + 1.0) - (a - 1.0) * cos_w0 + sq
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)
    a2 = (a + 1.0) - (a - 1.0) * cos_w0 - sq
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def biquad_peak(cutoff_hz: float, gain_db: float, rate: int, q: float = 1.0) -> np.ndarray | None:
    """RBJ audio-EQ peaking filter as a single second-order section, or None if identity/invalid."""
    if rate <= 0 or abs(gain_db) < 1e-4 or not (0.0 < cutoff_hz < 0.49 * rate):
        return None
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * cutoff_hz / rate
    cos_w0, sin_w0 = np.cos(w0), np.sin(w0)
    alpha = sin_w0 / (2.0 * max(q, 0.05))
    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def apply_edge_fade(
    samples: np.ndarray,
    rate: int,
    seconds: float = 0.010,
    *,
    head: bool = True,
    tail: bool = True,
) -> np.ndarray:
    """Apply a short cosine-squared micro-fade at clip boundaries to prevent splice clicks."""
    arr = np.asarray(samples, dtype=np.float32)
    fade = min(int(round(seconds * rate)), len(arr) // 4)
    if fade <= 0 or (not head and not tail):
        return arr
    out = arr.copy()
    ramp = np.sin(np.linspace(0.0, np.pi / 2, fade, dtype=np.float32)) ** 2
    shape = ramp if out.ndim == 1 else ramp[:, None]
    if head:
        out[:fade] *= shape
    if tail:
        out[-fade:] *= shape[::-1]
    return out


def _shorten_pause_mask(
    samples: np.ndarray,
    rate: int,
    silent: np.ndarray,
    *,
    longer_than: float,
    keep: float,
) -> np.ndarray:
    """Shorten interior spans of ``silent`` longer than ``longer_than`` seconds to ``keep`` seconds."""
    if not silent.size or silent.all() or not silent.any():
        return samples
    size = max(1, int(rate * FRAME_SECONDS))
    keep_frames = int(round(keep / FRAME_SECONDS))
    pieces: list[np.ndarray] = []
    cursor = 0
    max_xfade = max(0, int(round(0.012 * rate)))
    for start, end in frame_runs(silent):
        if start > 0 and end < len(silent) and (end - start) * FRAME_SECONDS > longer_than:
            half = keep_frames // 2
            left_end = (start + half) * size
            right_start = (end - (keep_frames - half)) * size
            piece = np.array(samples[cursor * size:left_end], dtype=np.float32, copy=True)
            xfade = min(max_xfade, len(piece), half * size, right_start - left_end)
            if xfade > 0:
                theta = np.linspace(0.0, np.pi / 2, xfade, dtype=np.float32)
                fade_out = np.cos(theta) if piece.ndim == 1 else np.cos(theta)[:, None]
                fade_in = np.sin(theta) if piece.ndim == 1 else np.sin(theta)[:, None]
                tail_src = np.asarray(samples[right_start - xfade:right_start], dtype=np.float32)
                piece[-xfade:] = piece[-xfade:] * fade_out + tail_src * fade_in
            pieces.append(piece)
            cursor = end - (keep_frames - half)
    pieces.append(samples[cursor * size:])
    return np.concatenate(pieces) if len(pieces) > 1 else samples


def shorten_pauses(samples: np.ndarray, rate: int, *, longer_than: float, keep: float) -> np.ndarray:
    """Shorten every silence inside the take longer than ``longer_than`` seconds to ``keep`` seconds.

    Silence at either edge is not a pause and is left as it is. Interior cuts are equal-power
    crossfaded across surplus pause samples so breath/room-tone seams never click while preserving
    exact output sample count.
    """
    mono = samples.mean(axis=1) if samples.ndim == 2 else samples
    silent = silent_frames(mono, rate)
    return _shorten_pause_mask(samples, rate, silent, longer_than=longer_than, keep=keep)

_silent_frames = silent_frames
_runs = frame_runs


def active_level_db(samples: np.ndarray, rate: int) -> float | None:
    """RMS level of a take's voiced frames in dBFS, or None for a silent take."""
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    silent = silent_frames(samples, rate)
    if not silent.size or silent.all():
        return None
    size = max(1, int(rate * FRAME_SECONDS))
    frames = samples[: silent.size * size].reshape(-1, size)[~silent].astype(np.float64)
    return float(10.0 * np.log10(max(np.mean(frames ** 2), 1e-12)))


def k_weighted_active_db(samples: np.ndarray, rate: int, *, active_mask: np.ndarray | None = None) -> tuple[float | None, int]:
    """BS.1770 K-weighted active loudness (dB) and voiced sample count for mono or stereo audio.

    When ``active_mask`` (boolean per ``FRAME_SECONDS`` frame) is supplied, energy is measured
    on those exact frames (e.g. matching an effected take against the dry voice's speaking mask).
    """
    from scipy import signal

    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0 or rate <= 0:
        return None, 0
    size = max(1, int(rate * FRAME_SECONDS))
    if active_mask is None:
        mono = np.sqrt(np.mean(arr.astype(np.float64) ** 2, axis=1)).astype(np.float32) if arr.ndim == 2 else arr.reshape(-1)
        silent = silent_frames(mono, rate)
        active = ~silent
    else:
        active = np.asarray(active_mask, dtype=bool)
    if not active.size or not active.any():
        return None, 0
    usable = min(active.size * size, len(arr))
    frame_count = usable // size
    if frame_count <= 0:
        return None, 0
    active = active[:frame_count]
    if not active.any():
        return None, 0
    sos = k_weighting(rate)
    data = arr[: frame_count * size].astype(np.float64)
    weighted = signal.sosfilt(sos, data, axis=0)
    if weighted.ndim == 2:
        frames = weighted.reshape(frame_count, size, weighted.shape[1])[active]
        mean_sq = float(np.mean(np.mean(frames ** 2, axis=2)))
    else:
        frames = weighted.reshape(frame_count, size)[active]
        mean_sq = float(np.mean(frames ** 2))
    return float(10.0 * np.log10(max(mean_sq, 1e-12))), int(active.sum()) * size


def active_rms(samples: np.ndarray, rate: int, *, below_peak_db: float = 25.0) -> float:
    """RMS of active frames (within ``below_peak_db`` of clip peak RMS) for mono or stereo SFX.

    Prevents sparse one-shot effects with long silent tails from measuring artificially quiet.
    """
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0 or rate <= 0:
        return 0.0
    size = max(1, int(rate * FRAME_SECONDS))
    frame_count = len(arr) // size
    if frame_count <= 0:
        return float(np.sqrt(np.mean(arr ** 2)))
    trimmed = arr[: frame_count * size]
    if trimmed.ndim == 2:
        rms_frames = np.sqrt(np.mean(trimmed.reshape(frame_count, size, trimmed.shape[1]) ** 2, axis=(1, 2)))
    else:
        rms_frames = np.sqrt(np.mean(trimmed.reshape(frame_count, size) ** 2, axis=1))
    peak = float(rms_frames.max())
    if peak <= 1e-9:
        return 0.0
    threshold = max(10.0 ** (-65.0 / 20.0), peak * (10.0 ** (-below_peak_db / 20.0)))
    active = rms_frames >= threshold
    if not active.any():
        return float(np.sqrt(np.mean(arr ** 2)))
    return float(np.sqrt(np.mean(rms_frames[active] ** 2)))


def resample_audio(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample mono or (frames, channels) float32 audio from src_rate to dst_rate."""
    audio = np.asarray(samples, dtype=np.float32)
    audio = audio if audio.ndim == 2 else audio.reshape(-1)
    if src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate or audio.size == 0:
        return audio
    import math
    from scipy import signal

    divisor = math.gcd(int(src_rate), int(dst_rate))
    up = int(dst_rate) // divisor
    down = int(src_rate) // divisor
    return signal.resample_poly(audio, up, down, axis=0).astype(np.float32, copy=False)


def load_audio_file(path: str | Path, target_rate: int, *, stereo: bool = False) -> np.ndarray:
    """Load an audio file (WAV or ffmpeg-decoded format) as float32 at target_rate.

    Mono, or with ``stereo`` (frames, 2), a mono file on both channels.
    """
    source = Path(path)
    if not source.is_file():
        raise H3Error(f"Sound audio file is missing: {source}")
    raw = source.read_bytes()
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        samples, rate = decode_wav(raw, keep_channels=stereo)
        return resample_audio(as_stereo(samples) if stereo else samples, rate, target_rate)
    with tempfile.TemporaryDirectory(prefix="drama3-sound-decode-") as directory:
        decoded_wav = Path(directory) / "decoded.wav"
        proc = run_media_process(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(source),
                "-ac",
                "2" if stereo else "1",
                "-ar",
                str(int(target_rate)),
                "-f",
                "wav",
                str(decoded_wav),
            ],
            partial_outputs=(decoded_wav,),
        )
        if proc.returncode != 0 or not decoded_wav.is_file():
            raise H3Error(f"Failed to decode sound clip {source.name}: {proc.stderr.strip()}")
        samples, rate = decode_wav(decoded_wav.read_bytes(), keep_channels=stereo)
        return resample_audio(as_stereo(samples) if stereo else samples, rate, target_rate)


def as_stereo(samples: np.ndarray) -> np.ndarray:
    """(frames, 2) float32: mono on both channels, the first two channels of a wider file."""
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 1:
        return np.repeat(samples[:, None], 2, axis=1)
    if samples.shape[1] == 1:
        return np.repeat(samples, 2, axis=1)
    return samples[:, :2]


def along_frames(gain: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """``gain`` per frame, shaped to scale mono or (frames, channels) ``samples``."""
    return gain if samples.ndim == 1 else gain[:, None]

_along = along_frames


LOOP_CROSSFADE_SECONDS = 0.5
LOOP_SEARCH_SECONDS = 2.0  # how far before a clip's end a better loop point is looked for


def loop_end(clip: np.ndarray, overlap: int, rate: int) -> int:
    """Where a looped clip should end so its crossfade into its own start is least audible.

    The last ``overlap`` samples before the chosen end are the ones most like the clip's
    first ``overlap`` samples, searched within ``LOOP_SEARCH_SECONDS`` of the end and
    without giving up more than a quarter of the clip.
    """
    from scipy import signal

    mono = clip.mean(axis=1) if clip.ndim == 2 else clip
    search = min(int(LOOP_SEARCH_SECONDS * rate), len(mono) // 4)
    if search <= 0 or len(mono) < 4 * overlap:
        return len(mono)
    head = mono[:overlap].astype(np.float64)
    region = mono[len(mono) - search - overlap:].astype(np.float64)
    score = signal.correlate(region, head, mode="valid", method="fft")
    energy = np.cumsum(np.concatenate(([0.0], region ** 2)))
    windows = energy[overlap:] - energy[:-overlap]
    score = score / np.sqrt(np.maximum(windows[: len(score)] * float(np.dot(head, head)), 1e-12))
    return len(mono) - search + int(np.argmax(score))


def loop_to_length(samples: np.ndarray, length: int, rate: int,
                   crossfade: float = LOOP_CROSSFADE_SECONDS) -> np.ndarray:
    """Repeat a clip to ``length`` samples, equal-power crossfading each seam instead of hard-cutting.

    Generated clips do not end where they begin, so a plain tile clicks at every repeat.
    """
    clip = np.asarray(samples, dtype=np.float32)
    clip = clip if clip.ndim == 2 else clip.reshape(-1)
    if len(clip) == 0 or length <= 0:
        return np.zeros((max(0, length), *clip.shape[1:]), dtype=np.float32)
    if len(clip) >= length:
        return clip[:length].copy()
    overlap = min(int(crossfade * rate), len(clip) // 4)
    if overlap > 0:
        clip = clip[:loop_end(clip, overlap, rate)]
    if overlap <= 0:
        return np.tile(clip, (-(-length // len(clip)), *([1] * (clip.ndim - 1))))[:length].astype(np.float32)
    ramp = np.linspace(0.0, np.pi / 2, overlap, dtype=np.float32)
    fade_in, fade_out = along_frames(np.sin(ramp), clip), along_frames(np.cos(ramp), clip)
    step = len(clip) - overlap
    repeats = -(-(length - overlap) // step)
    out = np.zeros((repeats * step + overlap, *clip.shape[1:]), dtype=np.float32)
    for index in range(repeats):
        piece = clip.copy()
        if index:
            piece[:overlap] *= fade_in
        if index < repeats - 1:
            piece[-overlap:] *= fade_out
        out[index * step:index * step + len(clip)] += piece
    return out[:length]


DUCK_DEPTH_DB = 12.0
DUCK_ATTACK_SECONDS = 0.05
DUCK_RELEASE_SECONDS = 0.6
# Speech stays "on" this long after it stops, so a bed holds its dip through breaths and
# short turn gaps instead of pumping up between every phrase.
DUCK_HOLD_SECONDS = 0.35
DUCK_LOOKAHEAD_SECONDS = 0.035  # pre-duck slightly so opening consonants hit an already-dipped bed
DUCK_FRAME_SECONDS = 0.01


def frame_rms_envelope(samples: np.ndarray, rate: int, frame_seconds: float = DUCK_FRAME_SECONDS) -> np.ndarray:
    """Compact per-frame RMS envelope (channel-power invariant for stereo) at ``1 / frame_seconds`` Hz."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0 or rate <= 0:
        return np.zeros(0, dtype=np.float32)
    frame = max(1, int(rate * frame_seconds))
    count = -(-len(arr) // frame)
    out = np.empty(count, dtype=np.float32)
    step = frame * 100
    channels = arr.shape[1] if arr.ndim == 2 else 1
    for start in range(0, len(arr), step):
        block = arr[start:start + step]
        frames = -(-len(block) // frame)
        if arr.ndim == 2:
            padded = np.zeros((frames * frame, channels), dtype=np.float64)
            padded[:len(block)] = block
            rms = np.sqrt(np.mean(padded.reshape(frames, frame, channels) ** 2, axis=(1, 2)))
        else:
            padded = np.zeros(frames * frame, dtype=np.float64)
            padded[:len(block)] = block
            rms = np.sqrt(np.mean(padded.reshape(frames, frame) ** 2, axis=1))
        first = start // frame
        out[first:first + frames] = rms.astype(np.float32)
    return out


def speech_duck_curve_from_rms(
    rms_frames: np.ndarray,
    rate: int,
    sample_count: int,
    *,
    depth_db: float = DUCK_DEPTH_DB,
    attack: float = DUCK_ATTACK_SECONDS,
    release: float = DUCK_RELEASE_SECONDS,
    hold: float = DUCK_HOLD_SECONDS,
    lookahead: float = DUCK_LOOKAHEAD_SECONDS,
    speech_gain: float = 1.0,
    adaptive_floor: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ducking gain control points from a precomputed ``DUCK_FRAME_SECONDS`` RMS envelope."""
    frame = max(1, int(rate * DUCK_FRAME_SECONDS))
    count = -(-sample_count // frame)
    if count <= 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    rms = np.zeros(count, dtype=np.float64)
    usable = min(count, len(rms_frames))
    if usable > 0:
        rms[:usable] = np.asarray(rms_frames[:usable], dtype=np.float64) * float(speech_gain)
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-10))
    threshold_db = SILENCE_DBFS
    if adaptive_floor and usable > 0:
        peak_db = float(np.max(rms_db[:usable]))
        if peak_db > -65.0:
            threshold_db = max(-58.0, min(SILENCE_DBFS, peak_db - 28.0))
    speaking = rms_db > threshold_db
    look_frames = int(round(max(0.0, lookahead) / DUCK_FRAME_SECONDS))
    if look_frames > 0 and speaking.any() and look_frames < count:
        # Extend speech activity slightly early so beds dip smoothly before opening consonants.
        extended = speaking.copy()
        extended[:-look_frames] |= speaking[look_frames:]
        speaking = extended
    held = int(round(hold / DUCK_FRAME_SECONDS))
    if held > 0 and speaking.any():
        # Frames since speech was last heard; within the hold they still count as speaking.
        index = np.arange(count)
        last = np.maximum.accumulate(np.where(speaking, index, -held - 1))
        speaking = index - last <= held
    floor = float(10.0 ** (-abs(depth_db) / 20.0))
    down = float(np.exp(-DUCK_FRAME_SECONDS / max(attack, 1e-4)))
    up = float(np.exp(-DUCK_FRAME_SECONDS / max(release, 1e-4)))
    gains = np.empty(count, dtype=np.float64)
    gain = 1.0
    for index, active in enumerate(speaking):
        target = floor if active else 1.0
        gain = target + (gain - target) * (down if target < gain else up)
        gains[index] = gain
    return (np.arange(count) + 0.5) * frame, gains


def speech_duck_gain(speech: np.ndarray, rate: int, *, depth_db: float = DUCK_DEPTH_DB,
                     attack: float = DUCK_ATTACK_SECONDS, release: float = DUCK_RELEASE_SECONDS,
                     hold: float = DUCK_HOLD_SECONDS, lookahead: float = DUCK_LOOKAHEAD_SECONDS) -> np.ndarray:
    """Per-sample gain for sound tracks: ``depth_db`` lower while ``speech`` is audible.

    A lookahead sidechain envelope follower: 10 ms frames above the silence floor pull the
    gain down over ``attack`` (starting ``lookahead`` early), hold it for ``hold`` after
    speech stops, then let it recover over ``release``. Accepts mono or stereo speech.
    """
    samples = np.asarray(speech, dtype=np.float32)
    sample_count = len(samples) if samples.ndim >= 1 else 0
    if sample_count == 0 or rate <= 0:
        return np.ones(sample_count, dtype=np.float32)
    centers, gains = speech_duck_curve(samples, rate, sample_count,
                                       depth_db=depth_db, attack=attack, release=release,
                                       hold=hold, lookahead=lookahead)
    return np.interp(np.arange(sample_count), centers, gains).astype(np.float32)


def speech_duck_gain_from_rms(
    rms_frames: np.ndarray,
    rate: int,
    sample_count: int,
    *,
    depth_db: float = DUCK_DEPTH_DB,
    attack: float = DUCK_ATTACK_SECONDS,
    release: float = DUCK_RELEASE_SECONDS,
    hold: float = DUCK_HOLD_SECONDS,
    lookahead: float = DUCK_LOOKAHEAD_SECONDS,
) -> np.ndarray:
    """Per-sample ducking gain synthesized directly from a 100 Hz RMS envelope."""
    if sample_count <= 0 or rate <= 0:
        return np.ones(max(0, sample_count), dtype=np.float32)
    centers, gains = speech_duck_curve_from_rms(
        rms_frames, rate, sample_count,
        depth_db=depth_db, attack=attack, release=release, hold=hold, lookahead=lookahead,
    )
    return np.interp(np.arange(sample_count), centers, gains).astype(np.float32)


def speech_duck_curve(samples: np.ndarray, rate: int, sample_count: int, *,
                      depth_db: float = DUCK_DEPTH_DB, attack: float = DUCK_ATTACK_SECONDS,
                      release: float = DUCK_RELEASE_SECONDS, hold: float = DUCK_HOLD_SECONDS,
                      lookahead: float = DUCK_LOOKAHEAD_SECONDS,
                      speech_gain: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Return gain control points, treating samples beyond the speech track as silence."""
    arr = np.asarray(samples, dtype=np.float32)
    rms = frame_rms_envelope(arr[:sample_count], rate, DUCK_FRAME_SECONDS)
    return speech_duck_curve_from_rms(
        rms, rate, sample_count,
        depth_db=depth_db, attack=attack, release=release, hold=hold, lookahead=lookahead,
        speech_gain=speech_gain,
    )


def _lr4_split(arr: np.ndarray, cutoff_hz: float, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Phase-coherent Linkwitz-Riley 4th-order lowpass + highpass split (sums to flat 0 dB allpass)."""
    from scipy import signal

    wn = min(max(cutoff_hz / (0.5 * rate), 1e-4), 0.99)
    sos_lp = signal.butter(2, wn, btype="lowpass", output="sos")
    sos_hp = signal.butter(2, wn, btype="highpass", output="sos")
    lp = signal.sosfilt(np.vstack([sos_lp, sos_lp]), arr, axis=0)
    hp = signal.sosfilt(np.vstack([sos_hp, sos_hp]), arr, axis=0)
    return lp, hp


def _lr4_allpass_sos(cutoff_hz: float, rate: int) -> np.ndarray:
    """2nd-order allpass matching the phase shift of an LR4 split at ``cutoff_hz``."""
    from scipy import signal

    wn = min(max(cutoff_hz / (0.5 * rate), 1e-4), 0.99)
    sos = signal.butter(2, wn, btype="lowpass", output="sos")
    a0, a1, a2 = sos[0, 3], sos[0, 4], sos[0, 5]
    return np.array([[a2, a1, a0, a0, a1, a2]], dtype=np.float64)


def spectral_duck(
    arr: np.ndarray,
    duck_env: np.ndarray,
    rate: int,
    *,
    bed: bool,
    duck_depth_db: float = DUCK_DEPTH_DB,
    bed_duck_db: float = 7.0,
    low_hz: float = 200.0,
    low_share: float = 0.4,
    presence_band_hz: tuple[float, float] = (1000.0, 4000.0),
    oneshot_band_hz: tuple[float, float] = (500.0, 3000.0),
    oneshot_duck_db: float = 3.5,
) -> np.ndarray:
    """Phase-coherent Linkwitz-Riley 4th-order (LR4) multiband sidechain ducking.

    Zero phase cancellation or out-of-band boost humps when bands recombine. Beds keep
    low-end warmth (< ``low_hz``) dipping gently and carve the ``presence_band_hz`` vocal
    intelligibility band cleanly to ``duck_depth_db`` while body/air dip ``bed_duck_db``.
    One-shots keep transients intact and gently carve ``oneshot_band_hz`` during speech.
    """
    from scipy import signal

    if not len(arr) or rate <= 0:
        return arr
    env = np.asarray(duck_env[: len(arr)], dtype=np.float32)
    if env.size == 0 or float(np.min(env)) >= 0.9995:
        return arr
    nyq = 0.5 * rate
    data = np.asarray(arr, dtype=np.float64)
    if bed:
        broad = env ** (bed_duck_db / max(duck_depth_db, 1e-3))
        if nyq <= presence_band_hz[1] or len(arr) <= 16:
            return (arr * along_frames(broad, arr)).astype(np.float32, copy=False)
        low_edge, high_edge = presence_band_hz
        sub_mid, super_mid = _lr4_split(data, low_edge, rate)
        pres, high = _lr4_split(super_mid, high_edge, rate)
        if nyq > low_hz and low_hz < low_edge:
            low, lowmid = _lr4_split(sub_mid, low_hz, rate)
            ap_high = _lr4_allpass_sos(high_edge, rate)
            ap_low = _lr4_allpass_sos(low_hz, rate)
            low = signal.sosfilt(ap_high, low, axis=0)
            lowmid = signal.sosfilt(ap_high, lowmid, axis=0)
            pres = signal.sosfilt(ap_low, pres, axis=0)
            high = signal.sosfilt(ap_low, high, axis=0)
            g_low = env ** low_share
            out = (
                low * along_frames(g_low, low)
                + (lowmid + high) * along_frames(broad, lowmid)
                + pres * along_frames(env, pres)
            )
        else:
            ap_high = _lr4_allpass_sos(high_edge, rate)
            sub_mid = signal.sosfilt(ap_high, sub_mid, axis=0)
            out = (sub_mid + high) * along_frames(broad, sub_mid) + pres * along_frames(env, pres)
        return out.astype(np.float32, copy=False)

    low_edge, high_edge = oneshot_band_hz
    if nyq <= high_edge or len(arr) <= 16:
        return arr
    sub_f, super_f = _lr4_split(data, low_edge, rate)
    formant, above_f = _lr4_split(super_f, high_edge, rate)
    sub_f = signal.sosfilt(_lr4_allpass_sos(high_edge, rate), sub_f, axis=0)
    formant_gain = env ** (oneshot_duck_db / max(duck_depth_db, 1e-3))
    out = sub_f + above_f + formant * along_frames(formant_gain, formant)
    return out.astype(np.float32, copy=False)


# Loudness of the finished mix (ITU-R BS.1770). A mono file plays on both speakers,
# about 3 LU louder than it measures, so -19 LUFS mono matches the usual -16 LUFS stereo.
TARGET_LUFS = -16.0
TARGET_LUFS_MONO = -19.0
MAX_LOUDNESS_GAIN_DB = 12.0
PEAK_CEILING_DBFS = -1.5  # sample peaks, leaving room for inter-sample and MP3 overshoot
LIMITER_BLOCK_SECONDS = 0.0025
LIMITER_LOOKAHEAD_SECONDS = 0.005
LIMITER_RELEASE_SECONDS = 0.08
LIMITER_FAST_RELEASE_SECONDS = 0.035
LIMITER_SLOW_RELEASE_SECONDS = 0.12
LEVEL_CHUNK_STEPS = 600  # blocks per piece when metering or limiting a long mix


def k_weighting(rate: int) -> np.ndarray:
    """BS.1770 K-weighting (high shelf, then high-pass) as second-order sections for ``rate``.

    The analog prototypes behind the standard's 48 kHz coefficients, re-discretized for ``rate``.
    """
    k = np.tan(np.pi * 1681.9744509555319 / rate)
    q = 0.7071752369554193
    vh = 10.0 ** (3.99984385397 / 20.0)
    vb = vh ** 0.499666774155
    norm = 1.0 + k / q + k * k
    shelf = [(vh + vb * k / q + k * k) / norm, 2.0 * (k * k - vh) / norm, (vh - vb * k / q + k * k) / norm,
             1.0, 2.0 * (k * k - 1.0) / norm, (1.0 - k / q + k * k) / norm]
    k = np.tan(np.pi * 38.13547087613982 / rate)
    q = 0.5003270373253953
    norm = 1.0 + k / q + k * k
    highpass = [1.0, -2.0, 1.0, 1.0, 2.0 * (k * k - 1.0) / norm, (1.0 - k / q + k * k) / norm]
    return np.array([shelf, highpass], dtype=np.float64)


_k_weighting = k_weighting


def integrated_loudness(samples: np.ndarray, rate: int) -> float | None:
    """Gated integrated loudness in LUFS, or None when the audio is too short or silent.

    Channels of (frames, channels) audio are summed with equal weight, as for stereo.
    """
    from scipy import signal

    samples = np.asarray(samples, dtype=np.float32)
    samples = samples if samples.ndim == 2 else samples.reshape(-1, 1)
    step = int(0.1 * rate)  # 400 ms blocks overlap by 75%: four 100 ms steps each
    steps = len(samples) // step if rate > 0 else 0
    if steps < 4:
        return None
    sos = _k_weighting(rate)
    state = np.zeros((sos.shape[0], 2, samples.shape[1]))
    energy = np.empty(steps, dtype=np.float64)
    # Filtered in pieces so a long chapter never needs a float64 copy of itself.
    for first in range(0, steps, LEVEL_CHUNK_STEPS):
        last = min(first + LEVEL_CHUNK_STEPS, steps)
        weighted, state = signal.sosfilt(sos, samples[first * step:last * step].astype(np.float64), axis=0, zi=state)
        energy[first:last] = (weighted.reshape(-1, step, samples.shape[1]) ** 2).sum(axis=(1, 2))
    z = np.convolve(energy, np.ones(4), mode="valid") / (4 * step)
    z = z[-0.691 + 10.0 * np.log10(np.maximum(z, 1e-20)) > -70.0]  # absolute gate
    if not z.size:
        return None
    relative = -0.691 + 10.0 * np.log10(np.mean(z)) - 10.0
    z = z[-0.691 + 10.0 * np.log10(z) > relative]
    return float(-0.691 + 10.0 * np.log10(np.mean(z)))


def limit_peaks(
    samples: np.ndarray,
    rate: int,
    ceiling_db: float = PEAK_CEILING_DBFS,
    *,
    true_peak: bool = True,
    inplace: bool = False,
) -> np.ndarray:
    """True-peak lookahead limiter with smooth cosine attack and dual-stage release.

    Blocks approaching ``ceiling_db`` are 4x-oversampled to detect inter-sample peaks before
    MP3 encoding, gain drops smoothly across the lookahead window, and isolated spikes recover
    faster than sustained peaks to prevent pumping.
    """
    from scipy import signal as scipy_signal
    from scipy.ndimage import minimum_filter1d

    arr = np.asarray(samples, dtype=np.float32)
    arr = arr if arr.ndim == 2 else arr.reshape(-1)
    ceiling = float(10.0 ** (ceiling_db / 20.0))
    if not arr.size:
        return arr
    sample_max = float(np.max(np.abs(arr)))
    if sample_max <= ceiling * (0.72 if true_peak else 1.0):
        return arr
    size = max(1, int(rate * LIMITER_BLOCK_SECONDS))
    count = -(-len(arr) // size)
    peaks = np.empty(count, dtype=np.float32)
    piece_blocks = LEVEL_CHUNK_STEPS
    for first in range(0, count, piece_blocks):
        last = min(first + piece_blocks, count)
        start, stop = first * size, min(last * size, len(arr))
        chunk = arr[start:stop]
        padded = np.zeros((last - first) * size, dtype=np.float32)
        padded[: len(chunk)] = np.abs(chunk).max(axis=1) if chunk.ndim == 2 else np.abs(chunk)
        peaks[first:last] = padded.reshape(last - first, size).max(axis=1)

    if true_peak and rate > 0:
        # 4x oversample only contiguous spans that cross 72% of ceiling, catching inter-sample peaks cheaply.
        hot = peaks > ceiling * 0.72
        if hot.any():
            for run_start, run_end in frame_runs(hot):
                pad_s = max(0, run_start * size - 16)
                pad_e = min(len(arr), run_end * size + 16)
                seg = arr[pad_s:pad_e]
                if len(seg) < 8:
                    continue
                up = scipy_signal.resample_poly(seg, 4, 1, axis=0)
                up_abs = np.abs(up).max(axis=1) if up.ndim == 2 else np.abs(up)
                lead_up = (run_start * size - pad_s) * 4
                for blk in range(run_start, run_end):
                    u0 = lead_up + (blk - run_start) * size * 4
                    u1 = min(len(up_abs), u0 + size * 4)
                    if u1 > u0:
                        tp = float(up_abs[u0:u1].max())
                        if tp > peaks[blk]:
                            peaks[blk] = tp

    if float(peaks.max()) <= ceiling:
        return arr

    needed = np.minimum(1.0, ceiling / np.maximum(peaks, 1e-9))
    reach = max(1, -(-int(rate * LIMITER_LOOKAHEAD_SECONDS) // size))
    held = minimum_filter1d(needed, size=2 * reach + 1, mode="nearest")

    # Smooth cosine lookahead attack into dips + dual-stage release (fast on brief spikes, slower on sustained GR).
    fast_rec = 1.0 - float(np.exp(-LIMITER_BLOCK_SECONDS / LIMITER_FAST_RELEASE_SECONDS))
    slow_rec = 1.0 - float(np.exp(-LIMITER_BLOCK_SECONDS / LIMITER_SLOW_RELEASE_SECONDS))
    gains = np.empty(count, dtype=np.float64)
    fast_g = 1.0
    slow_g = 1.0
    for index, target in enumerate(held):
        fast_g = target if target < fast_g else fast_g + (target - fast_g) * fast_rec
        slow_g = target if target < slow_g else slow_g + (target - slow_g) * slow_rec
        # Blend fast/slow so brief peaks recover crisply while heavy sustained limiting stays smooth.
        gains[index] = min(fast_g, 0.65 * fast_g + 0.35 * slow_g)

    # Cosine smoothing kernel over the lookahead attack transition (never raises gain above held target).
    if reach >= 2 and count > 2 * reach:
        kernel = np.hanning(2 * reach + 1)
        kernel /= kernel.sum()
        smoothed = np.convolve(np.pad(gains, reach, mode="edge"), kernel, mode="valid")
        gains = np.minimum(gains, smoothed)

    centers = (np.arange(count) + 0.5) * size
    out = arr if (inplace and arr.flags.writeable) else np.empty_like(arr)
    piece = LEVEL_CHUNK_STEPS * size
    for start in range(0, len(arr), piece):
        stop = min(start + piece, len(arr))
        envelope = np.interp(np.arange(start, stop), centers, gains).astype(np.float32)
        np.multiply(arr[start:stop], along_frames(envelope, arr), out=out[start:stop])
        np.clip(out[start:stop], -ceiling, ceiling, out=out[start:stop])
    return out


def master(
    samples: np.ndarray,
    rate: int,
    target_lufs: float | None = None,
    *,
    loudness: float | None = None,
    inplace: bool = False,
) -> np.ndarray:
    """Bring the finished mix to ``target_lufs`` and keep its true peaks under the ceiling.

    The target defaults to ``TARGET_LUFS`` for stereo and ``TARGET_LUFS_MONO`` for mono.
    One gain for the whole piece keeps whispers, shouts and scene levels as mixed.
    """
    arr = np.asarray(samples, dtype=np.float32)
    arr = arr if arr.ndim == 2 else arr.reshape(-1)
    if target_lufs is None:
        target_lufs = TARGET_LUFS if arr.ndim == 2 else TARGET_LUFS_MONO
    measured = integrated_loudness(arr, rate) if loudness is None else loudness
    if measured is not None:
        gain_db = min(target_lufs - measured, MAX_LOUDNESS_GAIN_DB)
        scale = np.float32(10.0 ** (gain_db / 20.0))
        if inplace and arr.flags.writeable:
            arr *= scale
        else:
            arr = arr * scale
    return limit_peaks(arr, rate, inplace=inplace)


FITTED_AUDIO_RATE = 44100


def write_wav_streamed(samples: np.ndarray, rate: int, target: Path, *, chunk_seconds: float = 2.0) -> Path:
    """Atomically stream float32 mono or stereo samples to PCM16 WAV without a full-file BytesIO copy."""
    import os
    import time
    import uuid

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples)
    channels = 1 if arr.ndim == 1 else arr.shape[1]
    block = max(1024, int(round(chunk_seconds * max(int(rate), 1))))
    scratch = target.with_name(f".{target.stem}.{uuid.uuid4().hex[:8]}.wav.tmp")
    try:
        with wave.open(str(scratch), "wb") as out:
            out.setnchannels(channels)
            out.setsampwidth(2)
            out.setframerate(int(rate))
            for start in range(0, len(arr), block):
                pcm = (np.clip(arr[start:start + block], -1.0, 1.0) * 32767.0).astype("<i2")
                out.writeframes(pcm.tobytes())
        for attempt in range(10):
            try:
                os.replace(scratch, target)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.03)
    except Exception:
        scratch.unlink(missing_ok=True)
        raise
    return target


def write_wav(samples: np.ndarray, rate: int, target: Path) -> Path:
    """Atomically write float32 mono or stereo samples as PCM16 WAV via a same-directory temp file."""
    return write_wav_streamed(samples, rate, target)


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


def _probe_wav_rate(path: Path) -> int | None:
    try:
        with wave.open(str(path), "rb") as src:
            rate = int(src.getframerate())
            return rate if rate > 0 else None
    except Exception:
        return None


UNDERSCORE_TARGET_LUFS = -14.0


def mix_underscore_with_speech(
    speech_source: Path,
    music_cue: Path,
    target_mp3: Path,
    *,
    volume_percent: float = 24.0,
    ducking: bool = True,
    duck_depth_db: float = 6.0,
    crossfade_seconds: float = 0.75,
    sample_rate: int | None = None,
    dialogue_activity: np.ndarray | None = None,
) -> Path:
    """Loop a loudness-calibrated instrumental underscore under speech with spectral ducking and encode MP3.

    Preserves ``speech_source``'s native WAV sample rate when ``sample_rate`` is omitted (falling back
    to 44100 Hz), calibrates the music cue to ``UNDERSCORE_TARGET_LUFS`` before ``volume_percent``,
    and applies phase-coherent LR4 spectral ducking (``duck_depth_db`` broadband body dip plus an
    extra 4 dB vocal-presence carve at 1–4 kHz) driven by ``dialogue_activity`` when supplied or a
    stereo speech-band detector otherwise.
    """
    from scipy import signal

    source_path = Path(speech_source)
    rate = int(sample_rate) if sample_rate else (_probe_wav_rate(source_path) or FITTED_AUDIO_RATE)
    base = load_audio_file(source_path, rate, stereo=True)
    cue = load_audio_file(Path(music_cue), rate, stereo=True)
    if not len(base) or not len(cue):
        raise H3Error("The speech audio or its background music contains no audio.")
    cue_lufs = integrated_loudness(cue, rate)
    if cue_lufs is not None:
        cue_gain_db = float(np.clip(UNDERSCORE_TARGET_LUFS - cue_lufs, -5.0, 14.0))
        gain = float(10.0 ** (cue_gain_db / 20.0))
        cue_peak = float(np.max(np.abs(cue)))
        if cue_peak > 1e-6:
            gain = min(gain, 0.95 / cue_peak)
        cue = (cue * np.float32(gain)).astype(np.float32, copy=False)
    bed = loop_to_length(cue, len(base), rate, crossfade=crossfade_seconds)
    bed = bed * np.float32(float(volume_percent) / 100.0)
    if ducking:
        depth = max(float(duck_depth_db), 1.0)
        presence_depth = depth + 4.0
        if dialogue_activity is not None and len(dialogue_activity) > 0:
            env = speech_duck_gain_from_rms(dialogue_activity, rate, len(base), depth_db=presence_depth)
        else:
            # Per-channel speech-band detection handles centered, hard-panned, and wide/anti-phase audio.
            nyq = 0.5 * rate
            if nyq > 3600.0 and len(base) > 16:
                sos = signal.butter(2, [300.0 / nyq, 3500.0 / nyq], btype="bandpass", output="sos")
                band = signal.sosfilt(sos, base, axis=0).astype(np.float32, copy=False)
            else:
                band = base
            rms = frame_rms_envelope(band, rate, DUCK_FRAME_SECONDS)
            if rms.size > 20:
                floor = float(np.percentile(rms, 20))
                peak = float(np.percentile(rms, 95))
                if floor > 10.0 ** (SILENCE_DBFS / 20.0) and peak > floor * 2.2:
                    # Subtract a steady ambience bed floor without eroding silence-gapped dialogue.
                    rms = np.maximum(0.0, rms - floor * 1.15)
            env = speech_duck_gain_from_rms(rms, rate, len(base), depth_db=presence_depth)
        bed = spectral_duck(
            bed, env, rate, bed=True,
            duck_depth_db=presence_depth,
            bed_duck_db=depth,
        )
    fade = min(int(0.35 * rate), len(bed) // 2)
    if fade > 0:
        theta = np.linspace(0.0, np.pi / 2, fade, dtype=np.float32)[:, None]
        bed[:fade] *= np.sin(theta)
        bed[-fade:] *= np.cos(theta)
    target_mp3 = Path(target_mp3)
    target_mp3.parent.mkdir(parents=True, exist_ok=True)
    mixed = base + bed
    save_mp3(limit_peaks(mixed, rate, inplace=True), rate, target_mp3)
    return target_mp3


__all__ = [
    "DUCK_ATTACK_SECONDS",
    "DUCK_DEPTH_DB",
    "DUCK_FRAME_SECONDS",
    "DUCK_HOLD_SECONDS",
    "DUCK_LOOKAHEAD_SECONDS",
    "DUCK_RELEASE_SECONDS",
    "EDGE_BELOW_PEAK_DB",
    "EDGE_FADE_SECONDS",
    "EDGE_PAD_SECONDS",
    "FITTED_AUDIO_RATE",
    "FRAME_SECONDS",
    "KEPT_GAP",
    "LEVEL_CHUNK_STEPS",
    "LIMITER_BLOCK_SECONDS",
    "LIMITER_FAST_RELEASE_SECONDS",
    "LIMITER_LOOKAHEAD_SECONDS",
    "LIMITER_RELEASE_SECONDS",
    "LIMITER_SLOW_RELEASE_SECONDS",
    "LOOP_CROSSFADE_SECONDS",
    "LOOP_SEARCH_SECONDS",
    "MAX_INTERNAL_GAP",
    "MAX_LOUDNESS_GAIN_DB",
    "PEAK_CEILING_DBFS",
    "SILENCE_DBFS",
    "TARGET_LUFS",
    "TARGET_LUFS_MONO",
    "TakeCheck",
    "UNDERSCORE_TARGET_LUFS",
    "active_level_db",
    "active_rms",
    "along_frames",
    "as_stereo",
    "biquad_high_shelf",
    "biquad_low_shelf",
    "biquad_peak",
    "check_take",
    "check_take_transcript",
    "condition_speech_take",
    "decode_wav",
    "encode_mp3_from_wav",
    "encode_wav",
    "extract_mono_wav",
    "frame_rms_envelope",
    "frame_runs",
    "integrated_loudness",
    "k_weighted_active_db",
    "k_weighting",
    "limit_peaks",
    "load_audio_file",
    "loop_end",
    "loop_to_length",
    "master",
    "mix_underscore_with_speech",
    "read_wav_slice",
    "resample_audio",
    "save_mp3",
    "shorten_pauses",
    "silent_frames",
    "spectral_duck",
    "speech_duck_curve",
    "speech_duck_curve_from_rms",
    "speech_duck_gain",
    "speech_duck_gain_from_rms",
    "tidy_take",
    "write_wav",
    "write_wav_streamed",
]
