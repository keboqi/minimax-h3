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


def save_mp3(samples: np.ndarray, rate: int, target: Path) -> None:
    """Encode the joined PCM once, publishing only a complete MP3.

    Constant bitrate: browsers seek a variable-bitrate MP3 by estimate and land away from
    the time they report, so the subtitles lit after a click would sit on the wrong speech.
    """
    pending = target.with_suffix(".mp3.partial")
    try:
        with tempfile.TemporaryDirectory(prefix="drama3-audio-") as directory:
            source = Path(directory) / "joined.wav"
            source.write_bytes(encode_wav(samples, rate))
            proc = run_media_process(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(source),
                 "-c:a", "libmp3lame", "-b:a", "256k", "-f", "mp3", str(pending)],
                partial_outputs=(pending,),
            )
            if proc.returncode != 0 or not pending.is_file() or pending.stat().st_size == 0:
                raise H3Error(f"TTS MP3 encoding failed: {proc.stderr.strip()}")
            pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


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


def tidy_take(samples: np.ndarray, rate: int) -> np.ndarray:
    """Trim edge silence, keeping soft breaths at the edges, and shorten long silences inside the take."""
    if silent_frames(samples, rate).all():
        return samples[:0]
    silent = silent_frames(samples, rate, EDGE_BELOW_PEAK_DB)
    size = max(1, int(rate * FRAME_SECONDS))
    voiced = np.flatnonzero(~silent)
    pad = int(EDGE_PAD_SECONDS / FRAME_SECONDS)
    first, last = max(0, voiced[0] - pad), min(len(silent), voiced[-1] + 1 + pad)
    trimmed = np.array(samples[first * size:last * size], dtype=np.float32)
    fade = min(int(EDGE_FADE_SECONDS * rate), len(trimmed) // 4)
    if fade > 0:
        ramp = np.sin(np.linspace(0.0, np.pi / 2, fade, dtype=np.float32)) ** 2
        trimmed[:fade] *= ramp
        trimmed[-fade:] *= ramp[::-1]
    return shorten_pauses(trimmed, rate, longer_than=MAX_INTERNAL_GAP, keep=KEPT_GAP)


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


def shorten_pauses(samples: np.ndarray, rate: int, *, longer_than: float, keep: float) -> np.ndarray:
    """Shorten every silence inside the take longer than ``longer_than`` seconds to ``keep`` seconds.

    Silence at either edge is not a pause and is left as it is. Interior cuts are equal-power
    crossfaded across surplus pause samples so breath/room-tone seams never click while preserving
    exact output sample count.
    """
    silent = silent_frames(samples, rate)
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
    return np.concatenate(pieces)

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
DUCK_FRAME_SECONDS = 0.01


def speech_duck_gain(speech: np.ndarray, rate: int, *, depth_db: float = DUCK_DEPTH_DB,
                     attack: float = DUCK_ATTACK_SECONDS, release: float = DUCK_RELEASE_SECONDS,
                     hold: float = DUCK_HOLD_SECONDS) -> np.ndarray:
    """Per-sample gain for sound tracks: ``depth_db`` lower while ``speech`` is audible.

    A sidechain envelope follower: 10 ms frames above the silence floor pull the
    gain down over ``attack``, hold it for ``hold`` after speech stops, then let it
    recover over ``release``.
    """
    samples = np.asarray(speech, dtype=np.float32).reshape(-1)
    if samples.size == 0 or rate <= 0:
        return np.ones(samples.size, dtype=np.float32)
    centers, gains = speech_duck_curve(samples, rate, samples.size,
                                       depth_db=depth_db, attack=attack, release=release, hold=hold)
    return np.interp(np.arange(samples.size), centers, gains).astype(np.float32)


def speech_duck_curve(samples: np.ndarray, rate: int, sample_count: int, *,
                      depth_db: float = DUCK_DEPTH_DB, attack: float = DUCK_ATTACK_SECONDS,
                      release: float = DUCK_RELEASE_SECONDS, hold: float = DUCK_HOLD_SECONDS,
                      speech_gain: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Return gain control points, treating samples beyond the speech track as silence."""
    frame = max(1, int(rate * DUCK_FRAME_SECONDS))
    count = -(-sample_count // frame)
    speaking = np.zeros(count, dtype=bool)
    samples = samples[:sample_count]
    step = frame * 100
    for start in range(0, samples.size, step):
        block = samples[start:start + step]
        frames = -(-block.size // frame)
        padded = np.zeros(frames * frame, dtype=np.float64)
        padded[:block.size] = block
        rms = np.sqrt(np.mean(padded.reshape(frames, frame) ** 2, axis=1)) * speech_gain
        first = start // frame
        speaking[first:first + frames] = 20.0 * np.log10(np.maximum(rms, 1e-10)) > SILENCE_DBFS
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


# Loudness of the finished mix (ITU-R BS.1770). A mono file plays on both speakers,
# about 3 LU louder than it measures, so -19 LUFS mono matches the usual -16 LUFS stereo.
TARGET_LUFS = -16.0
TARGET_LUFS_MONO = -19.0
MAX_LOUDNESS_GAIN_DB = 12.0
PEAK_CEILING_DBFS = -1.5  # sample peaks, leaving room for inter-sample and MP3 overshoot
LIMITER_BLOCK_SECONDS = 0.0025
LIMITER_LOOKAHEAD_SECONDS = 0.005
LIMITER_RELEASE_SECONDS = 0.08
LEVEL_CHUNK_STEPS = 600  # blocks per piece when metering or limiting a long mix


def _k_weighting(rate: int) -> np.ndarray:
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


def limit_peaks(samples: np.ndarray, rate: int, ceiling_db: float = PEAK_CEILING_DBFS) -> np.ndarray:
    """Look-ahead peak limiter: gain falls just before a peak and recovers smoothly after it."""
    from scipy.ndimage import minimum_filter1d

    samples = np.asarray(samples, dtype=np.float32)
    samples = samples if samples.ndim == 2 else samples.reshape(-1)
    ceiling = float(10.0 ** (ceiling_db / 20.0))
    if not samples.size or float(np.max(np.abs(samples))) <= ceiling:
        return samples
    size = max(1, int(rate * LIMITER_BLOCK_SECONDS))
    count = -(-len(samples) // size)
    padded = np.zeros(count * size, dtype=np.float32)
    # Linked channels: one gain for both keeps a voice where it was placed.
    padded[: len(samples)] = np.abs(samples).max(axis=1) if samples.ndim == 2 else np.abs(samples)
    peaks = padded.reshape(count, size).max(axis=1)
    needed = np.minimum(1.0, ceiling / np.maximum(peaks, 1e-9))
    # Each block also covers its neighbours, so gain interpolated between blocks never overshoots.
    reach = max(1, -(-int(rate * LIMITER_LOOKAHEAD_SECONDS) // size))
    needed = minimum_filter1d(needed, size=2 * reach + 1, mode="nearest")
    recover = 1.0 - float(np.exp(-LIMITER_BLOCK_SECONDS / LIMITER_RELEASE_SECONDS))
    gains = np.empty(count, dtype=np.float64)
    gain = 1.0
    for index, target in enumerate(needed):
        gain = target if target < gain else gain + (target - gain) * recover
        gains[index] = gain
    centers = (np.arange(count) + 0.5) * size
    out = np.empty_like(samples)
    piece = LEVEL_CHUNK_STEPS * size
    for start in range(0, len(samples), piece):
        stop = min(start + piece, len(samples))
        envelope = np.interp(np.arange(start, stop), centers, gains).astype(np.float32)
        out[start:stop] = np.clip(samples[start:stop] * along_frames(envelope, samples), -ceiling, ceiling)
    return out


def master(samples: np.ndarray, rate: int, target_lufs: float | None = None) -> np.ndarray:
    """Bring the finished mix to ``target_lufs`` and keep its peaks under the ceiling.

    The target defaults to ``TARGET_LUFS`` for stereo and ``TARGET_LUFS_MONO`` for mono.
    One gain for the whole piece keeps whispers, shouts and scene levels as mixed.
    """
    samples = np.asarray(samples, dtype=np.float32)
    samples = samples if samples.ndim == 2 else samples.reshape(-1)
    if target_lufs is None:
        target_lufs = TARGET_LUFS if samples.ndim == 2 else TARGET_LUFS_MONO
    loudness = integrated_loudness(samples, rate)
    if loudness is not None:
        gain_db = min(target_lufs - loudness, MAX_LOUDNESS_GAIN_DB)
        samples = samples * float(10.0 ** (gain_db / 20.0))
    return limit_peaks(samples, rate)


FITTED_AUDIO_RATE = 44100


def write_wav(samples: np.ndarray, rate: int, target: Path) -> Path:
    """Atomically write float32 mono or stereo samples as PCM16 WAV via a same-directory temp file."""
    import os
    import time
    import uuid

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = encode_wav(samples, int(rate))
    scratch = target.with_name(f".{target.stem}.{uuid.uuid4().hex[:8]}.wav.tmp")
    try:
        scratch.write_bytes(data)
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
    "DUCK_ATTACK_SECONDS",
    "DUCK_DEPTH_DB",
    "DUCK_FRAME_SECONDS",
    "DUCK_HOLD_SECONDS",
    "DUCK_RELEASE_SECONDS",
    "EDGE_BELOW_PEAK_DB",
    "EDGE_FADE_SECONDS",
    "EDGE_PAD_SECONDS",
    "FITTED_AUDIO_RATE",
    "FRAME_SECONDS",
    "KEPT_GAP",
    "LEVEL_CHUNK_STEPS",
    "LIMITER_BLOCK_SECONDS",
    "LIMITER_LOOKAHEAD_SECONDS",
    "LIMITER_RELEASE_SECONDS",
    "LOOP_CROSSFADE_SECONDS",
    "LOOP_SEARCH_SECONDS",
    "MAX_INTERNAL_GAP",
    "MAX_LOUDNESS_GAIN_DB",
    "PEAK_CEILING_DBFS",
    "SILENCE_DBFS",
    "TARGET_LUFS",
    "TARGET_LUFS_MONO",
    "TakeCheck",
    "active_level_db",
    "along_frames",
    "as_stereo",
    "check_take",
    "check_take_transcript",
    "decode_wav",
    "encode_wav",
    "extract_mono_wav",
    "frame_runs",
    "integrated_loudness",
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
    "speech_duck_gain",
    "tidy_take",
    "write_wav",
]
