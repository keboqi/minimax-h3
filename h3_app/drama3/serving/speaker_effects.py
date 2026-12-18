"""Speaker vocal post-processing effects for Drama 3 / Soundstage turns.

Defines the single source of truth for vocal effect metadata (``EFFECT_SPECS``), a
stereo- and tail-preserving DSP renderer (``render_speaker_effects``) used by the
Soundstage mixer, and a 1D mono compatibility wrapper (``apply_speaker_effects``).
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
import sys
from typing import Literal, Sequence
import zlib

import numpy as np

from h3_app.audio import pcm
from h3_gpu import is_cpu_only

logger = logging.getLogger(__name__)

EffectCategory = Literal["character", "place", "device", "proximity"]


@dataclass(frozen=True)
class EffectSpec:
    name: str
    category: EffectCategory
    has_own_space: bool = False        # contributes a reverb/space; only the last one runs, or none in a room
    bypasses_scene_room: bool = False  # remote device or own acoustic world stays outside the scene room
    room_name: str = ""                # maps real-room tags (reverb_small_room -> small_room)
    space_ir: str = ""                 # procedural stereo IR in ``rooms.EFFECT_SPACES``
    space_send: float = 1.0            # multiplier on the procedural space IR send
    room_send_scale: float = 1.0       # multiplier on an enclosing scene room send (e.g. intimate_whisper)
    stereo: bool = False               # preserves/creates true stereo width when rendered by Soundstage
    tail_seconds: float = 0.0          # extra delay/modulation tail budget beyond dry speech length
    level_offset_db: float = 0.0       # K-weighted loudness offset relative to dry voice


EFFECT_SPECS: dict[str, EffectSpec] = {
    # Communication & Tech (devices)
    "phone_call": EffectSpec("phone_call", "device", bypasses_scene_room=True),
    "radio_broadcast": EffectSpec("radio_broadcast", "device", bypasses_scene_room=True),
    "walkie_talkie": EffectSpec("walkie_talkie", "device", bypasses_scene_room=True, tail_seconds=0.08),
    "bad_signal": EffectSpec("bad_signal", "device", bypasses_scene_room=True, tail_seconds=0.06, level_offset_db=-1.0),
    "megaphone": EffectSpec("megaphone", "device", stereo=True, tail_seconds=0.45, level_offset_db=1.5),
    "old_gramophone": EffectSpec("old_gramophone", "device", bypasses_scene_room=True, tail_seconds=0.06),
    "metallic_helmet": EffectSpec("metallic_helmet", "device", has_own_space=True, room_send_scale=0.55,
                                  stereo=True, tail_seconds=0.25),
    # Environment & Space (places)
    "reverb_small_room": EffectSpec("reverb_small_room", "place", room_name="small_room", stereo=True, tail_seconds=0.6),
    "reverb_large_hall": EffectSpec("reverb_large_hall", "place", room_name="large_hall", stereo=True, tail_seconds=2.4),
    "stadium_announcement": EffectSpec("stadium_announcement", "place", has_own_space=True, bypasses_scene_room=True,
                                       space_ir="stadium", space_send=1.0, stereo=True, tail_seconds=2.2,
                                       level_offset_db=1.5),
    "dream_sequence": EffectSpec("dream_sequence", "place", has_own_space=True, bypasses_scene_room=True,
                                 space_ir="ethereal", space_send=1.05, stereo=True, tail_seconds=2.5),
    "underwater": EffectSpec("underwater", "place", has_own_space=True, bypasses_scene_room=True,
                             space_ir="submerged", space_send=1.0, stereo=True, tail_seconds=1.0),
    # Character & Creature
    "robotic_voice": EffectSpec("robotic_voice", "character", tail_seconds=0.08),
    "monster_voice": EffectSpec("monster_voice", "character", has_own_space=True, space_ir="dark_short",
                                space_send=0.95, stereo=True, tail_seconds=0.9, level_offset_db=1.0),
    "intimate_whisper": EffectSpec("intimate_whisper", "place", room_send_scale=0.25),
    "ghost_spirit": EffectSpec("ghost_spirit", "character", has_own_space=True, space_ir="ethereal",
                               space_send=0.9, stereo=True, tail_seconds=2.2, level_offset_db=-1.0),
    "giant_titan": EffectSpec("giant_titan", "character", has_own_space=True, space_ir="cavern",
                              space_send=0.95, stereo=True, tail_seconds=2.2, level_offset_db=1.5),
    "fairy_tiny": EffectSpec("fairy_tiny", "character", has_own_space=True, space_ir="sparkle",
                             space_send=0.9, stereo=True, tail_seconds=0.7, level_offset_db=-1.0),
    "alien_voice": EffectSpec("alien_voice", "character", stereo=True, tail_seconds=0.15),
    "ancient_god": EffectSpec("ancient_god", "character", has_own_space=True, space_ir="cavern",
                              space_send=1.1, stereo=True, tail_seconds=2.6, level_offset_db=1.5),
    # Proximity / placement tags (handled by spatialization, not vocal DSP)
    "far": EffectSpec("far", "proximity"),
    "near": EffectSpec("near", "proximity", room_send_scale=0.6),
}

SPEAKER_EFFECTS: tuple[str, ...] = tuple(
    name for name, spec in EFFECT_SPECS.items() if spec.category != "proximity"
)
# Where a voice stands, written in the effect slot; the mix places the voice, no effect runs.
DISTANCE_TAGS: tuple[str, ...] = tuple(
    name for name, spec in EFFECT_SPECS.items() if spec.category == "proximity"
)
SPEAKER_TAGS: tuple[str, ...] = (*SPEAKER_EFFECTS, *DISTANCE_TAGS)
CHARACTER_EFFECTS: frozenset[str] = frozenset(
    name for name, spec in EFFECT_SPECS.items() if spec.category == "character"
)
DEVICE_EFFECTS: frozenset[str] = frozenset(
    name for name, spec in EFFECT_SPECS.items() if spec.category == "device"
)
# Place effects heard as a real room (see ``rooms``), by the room each names.
ROOM_EFFECT_ROOMS: dict[str, str] = {
    name: spec.room_name for name, spec in EFFECT_SPECS.items() if spec.room_name
}
# Place effects that describe the space a scene happens in, which its sounds share.
SCENE_ROOM_EFFECTS: tuple[str, ...] = ("reverb_small_room", "reverb_large_hall", "underwater", "dream_sequence")
# Voices heard through a remote device or in a space of their own stay outside the enclosing scene room.
OWN_SPACE_EFFECTS: frozenset[str] = frozenset(
    name for name, spec in EFFECT_SPECS.items() if spec.bypasses_scene_room
)
# Effects that carry a space/reverb of their own: a voice is heard in at most one space.
SPACE_EFFECTS: frozenset[str] = frozenset(
    name for name, spec in EFFECT_SPECS.items() if spec.has_own_space
)
# K-weighted loudness offsets relative to the dry voice.
EFFECT_LEVEL_DB: dict[str, float] = {
    name: spec.level_offset_db for name, spec in EFFECT_SPECS.items() if spec.level_offset_db != 0.0
}
MAX_LEVEL_MATCH_DB = 15.0  # never lift a nearly silenced effect into a roar of its noise
RING_MODS: dict[str, tuple[float, float]] = {"robotic_voice": (65.0, 0.28), "alien_voice": (42.0, 0.24)}
_CATEGORY_ORDER = {"character": 0, "place": 1, "proximity": 1, "device": 2}

SPEAKER_EFFECT_SET: frozenset[str] = frozenset(SPEAKER_TAGS)
_EFFECT_ALTERNATION = "|".join(re.escape(name) for name in SPEAKER_TAGS)
SPEAKER_EFFECT_TAG_RE = re.compile(rf"</?({_EFFECT_ALTERNATION})\s*>", re.IGNORECASE)
_OPENING_EFFECT_TAG_RE = re.compile(rf"<({_EFFECT_ALTERNATION})\s*>", re.IGNORECASE)


def order_effects(effects: Sequence[str]) -> tuple[str, ...]:
    """Order vocal tags as character -> place/proximity -> device, preserving relative order within categories."""
    unique = list(dict.fromkeys(str(e).lower() for e in effects if str(e).lower() in EFFECT_SPECS))
    return tuple(sorted(unique, key=lambda name: _CATEGORY_ORDER[EFFECT_SPECS[name].category]))


def room_send_scale(effects: Sequence[str]) -> float:
    """Room-send multiplier across active tags (e.g. ``near`` -> 0.6, ``intimate_whisper`` -> 0.25)."""
    scale = 1.0
    for name in effects:
        spec = EFFECT_SPECS.get(str(name).lower())
        if spec is not None:
            scale = min(scale, spec.room_send_scale)
    return scale


def extract_speaker_effects(text: str) -> tuple[str, tuple[str, ...]]:
    """Extract speaker vocal effect tags from turn text and return (cleaned_text, effects)."""
    effects: list[str] = []
    for match in _OPENING_EFFECT_TAG_RE.finditer(text or ""):
        effect_name = match.group(1).lower()
        if effect_name in SPEAKER_EFFECT_SET and effect_name not in effects:
            effects.append(effect_name)
    cleaned = SPEAKER_EFFECT_TAG_RE.sub("", text or "")
    cleaned = re.sub(r" {2,}", " ", cleaned).strip()
    return cleaned, tuple(effects)


def strip_speaker_effects(text: str) -> str:
    """Remove all speaker vocal effect tags from a script or line while preserving line breaks."""
    if not text:
        return ""
    lines: list[str] = []
    for line in text.splitlines():
        cleaned = SPEAKER_EFFECT_TAG_RE.sub("", line)
        cleaned = re.sub(r" {2,}", " ", cleaned).rstrip()
        lines.append(cleaned)
    return "\n".join(lines)


def has_speaker_effects(text: str) -> bool:
    """Return True when `text` contains any `<speaker_effect>` tag."""
    return bool(_OPENING_EFFECT_TAG_RE.search(text or ""))


@dataclass(frozen=True)
class EffectRender:
    """Rendered vocal effect output keeping stereo width and natural decay tails past ``advance``."""
    audio: np.ndarray   # (frames,) mono or (frames, 2) stereo float32
    advance: int        # dry speech length in samples; audio past advance is reverb/delay tail
    stereo: bool


def _audio_seed(samples: np.ndarray, salt: str) -> int:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    step = max(1, arr.size // 64)
    digest = np.round(arr[::step] * 1000.0).astype(np.int32).tobytes()
    return zlib.crc32(salt.encode("utf-8") + digest) & 0xFFFFFFFF


def _as_2ch(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr[:, :2]
    mono = arr.reshape(-1)
    return np.stack([mono, mono], axis=1)


def _to_mono(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    return arr.mean(axis=1).astype(np.float32, copy=False) if arr.ndim == 2 else arr.reshape(-1)


def _pad_tail(samples: np.ndarray, extra: int) -> np.ndarray:
    if extra <= 0:
        return samples
    if samples.ndim == 2:
        return np.pad(samples, ((0, extra), (0, 0)))
    return np.pad(samples, (0, extra))


def _trim_quiet_tail(samples: np.ndarray, advance: int, rate: int, floor_db: float = -66.0) -> np.ndarray:
    """Trim inaudible trailing silence beyond ``advance`` and cosine-fade the tail end to zero."""
    if len(samples) <= advance:
        return samples
    tail = samples[advance:]
    amp = np.abs(tail).max(axis=1) if tail.ndim == 2 else np.abs(tail)
    threshold = float(10.0 ** (floor_db / 20.0))
    above = np.flatnonzero(amp > threshold)
    if not above.size:
        return samples[:advance]
    fade = max(16, int(0.025 * rate))
    keep = min(len(tail), int(above[-1]) + 1 + fade)
    out = samples[: advance + keep].copy()
    fade = min(fade, keep)
    if fade > 0:
        ramp = np.cos(np.linspace(0.0, np.pi / 2.0, fade, dtype=np.float32)) ** 2
        out[-fade:] *= ramp if out.ndim == 1 else ramp[:, None]
    return out


def _soft_peak_guard(samples: np.ndarray, ceiling: float = 0.95, knee: float = 0.90) -> np.ndarray:
    """Transparent soft-knee peak limiter above ``knee``, asymptoting cleanly to ``ceiling``.

    Avoids dragging an entire take's RMS down because of a single plosive or sibilant spike,
    while guaranteeing strict peak safety under full scale.
    """
    arr = np.asarray(samples, dtype=np.float32)
    # Link stereo channels so a transient cannot move the voice across the stage.
    mag = np.abs(arr)
    if arr.ndim == 2:
        mag = mag.max(axis=1)
    if not mag.size or mag.max() <= knee:
        return arr
    headroom = max(ceiling - knee, 1e-4)
    over = mag > knee
    excess = (mag[over] - knee) / headroom
    gain = (knee + headroom * np.tanh(excess)) / mag[over]
    out = arr.copy()
    out[over] *= gain[:, None] if arr.ndim == 2 else gain
    return out


def _match_level(dry: np.ndarray, wet: np.ndarray, rate: int, offset_db: float) -> np.ndarray:
    """Scale ``wet`` to match ``dry``'s BS.1770 K-weighted voiced loudness plus ``offset_db``.

    Both are measured on the dry voice's active frames so reverb/delay tails in pauses never
    bias the measurement, and Pedalboard and SciPy paths land at the same perceived loudness.
    """
    # Channel power preserves hard-panned and out-of-phase speech.
    activity = np.sqrt(np.mean(dry ** 2, axis=1)) if dry.ndim == 2 else dry
    silent = pcm.silent_frames(activity, rate)
    if not silent.size or silent.all():
        return wet
    active = ~silent
    dry_db, _ = pcm.k_weighted_active_db(dry, rate, active_mask=active)
    wet_db, _ = pcm.k_weighted_active_db(wet[: len(dry)], rate, active_mask=active)
    if dry_db is None or wet_db is None:
        return wet
    gain = 10.0 ** ((dry_db + offset_db - wet_db) / 20.0)
    return (wet * np.float32(min(gain, 10.0 ** (MAX_LEVEL_MATCH_DB / 20.0)))).astype(np.float32, copy=False)


def _voiced_gate(samples: np.ndarray, rate: int, *, hold_s: float = 0.08, release_s: float = 0.06) -> np.ndarray:
    """Smooth [0, 1] activity gate matching speech presence, so comms/vinyl noise stays off in silences."""
    mono = _to_mono(samples)
    if not mono.size or rate <= 0:
        return np.zeros(len(mono), dtype=np.float32)
    frame = max(1, int(0.01 * rate))
    rms = pcm.frame_rms_envelope(mono, rate, 0.01)
    peak = float(np.max(rms)) if rms.size else 0.0
    if peak <= 1e-7:
        return np.zeros(len(mono), dtype=np.float32)
    thresh = max(10.0 ** (-55.0 / 20.0), peak * (10.0 ** (-34.0 / 20.0)))
    active = rms > thresh
    held = int(round(hold_s / 0.01))
    if held > 0 and active.any():
        idx = np.arange(len(active))
        last = np.maximum.accumulate(np.where(active, idx, -held - 1))
        active = idx - last <= held
    atk = float(np.exp(-0.01 / 0.015))
    rel = float(np.exp(-0.01 / max(release_s, 0.01)))
    env = np.empty(len(active), dtype=np.float64)
    val = 0.0
    for i, on in enumerate(active):
        tgt = 1.0 if on else 0.0
        val = tgt + (val - tgt) * (atk if tgt > val else rel)
        env[i] = val
    centers = (np.arange(len(active)) + 0.5) * frame
    return np.interp(np.arange(len(mono)), centers, env).astype(np.float32)


def _biquad(audio: np.ndarray, sos: np.ndarray | None) -> np.ndarray:
    if sos is None or audio.size == 0:
        return audio
    from scipy import signal

    return signal.sosfilt(sos, audio, axis=0).astype(np.float32, copy=False)


def _highpass(audio: np.ndarray, rate: int, cutoff_hz: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * rate
    if nyq <= 0 or cutoff_hz >= nyq * 0.98:
        return audio
    norm = min(max(cutoff_hz / nyq, 0.001), 0.99)
    from scipy import signal

    sos = signal.butter(order, norm, btype="highpass", output="sos")
    return signal.sosfilt(sos, audio, axis=0).astype(np.float32, copy=False)


def _lowpass(audio: np.ndarray, rate: int, cutoff_hz: float, order: int = 2) -> np.ndarray:
    nyq = 0.5 * rate
    if nyq <= 0 or cutoff_hz >= nyq * 0.98:
        return audio
    norm = min(max(cutoff_hz / nyq, 0.001), 0.99)
    from scipy import signal

    sos = signal.butter(order, norm, btype="lowpass", output="sos")
    return signal.sosfilt(sos, audio, axis=0).astype(np.float32, copy=False)


def _bandpass(audio: np.ndarray, rate: int, low_hz: float, high_hz: float, order: int = 2) -> np.ndarray:
    return _lowpass(_highpass(audio, rate, low_hz, order=order), rate, high_hz, order=order)


def _distort(audio: np.ndarray, drive_db: float) -> np.ndarray:
    drive = float(10.0 ** (drive_db / 20.0))
    return np.tanh(audio * drive).astype(np.float32, copy=False)


def _asymmetric_warmth(audio: np.ndarray, drive_db: float = 5.0) -> np.ndarray:
    """Warm even-harmonic tube/shellac saturation with DC offset removed."""
    drive = float(10.0 ** (drive_db / 20.0))
    x = np.asarray(audio, dtype=np.float32) * drive
    sat = np.tanh(x + 0.14 * (x * x))
    mean = np.mean(sat, axis=0, dtype=np.float64)
    return (sat - mean.astype(np.float32)).astype(np.float32, copy=False)


def _hard_clip(audio: np.ndarray, threshold_db: float) -> np.ndarray:
    thresh = float(10.0 ** (threshold_db / 20.0))
    return np.clip(audio, -thresh, thresh).astype(np.float32, copy=False)


def _bitcrush(audio: np.ndarray, bits: int) -> np.ndarray:
    levels = float(2 ** max(bits, 2))
    return (np.round(audio * levels) / levels).astype(np.float32, copy=False)


def _resample_crunch(audio: np.ndarray, rate: int, target_rate: int) -> np.ndarray:
    if rate <= target_rate or audio.size < 16:
        return audio
    down = pcm.resample_audio(audio, rate, target_rate)
    up = pcm.resample_audio(down, target_rate, rate)
    if len(up) > len(audio):
        return up[: len(audio)]
    if len(up) < len(audio):
        pad = ((0, len(audio) - len(up)), (0, 0)) if up.ndim == 2 else (0, len(audio) - len(up))
        return np.pad(up, pad).astype(np.float32, copy=False)
    return up


def _soft_compress(
    audio: np.ndarray,
    rate: int,
    threshold_db: float = -20.0,
    ratio: float = 4.0,
    attack_ms: float = 8.0,
    release_ms: float = 100.0,
) -> np.ndarray:
    """Fast frame-based RMS vocal compressor for SciPy fallback parity."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0 or rate <= 0 or ratio <= 1.0:
        return arr
    step_s = 0.005
    step = max(1, int(rate * step_s))
    rms = pcm.frame_rms_envelope(arr, rate, step_s)
    if not rms.size:
        return arr
    level_db = 20.0 * np.log10(np.maximum(rms.astype(np.float64), 1e-8))
    over = np.maximum(0.0, level_db - threshold_db)
    target_gr_db = -over * (1.0 - 1.0 / ratio)
    atk = float(np.exp(-step_s / max(attack_ms / 1000.0, 1e-4)))
    rel = float(np.exp(-step_s / max(release_ms / 1000.0, 1e-4)))
    gr_db = np.empty_like(target_gr_db)
    cur = 0.0
    for i, tgt in enumerate(target_gr_db):
        cur = tgt + (cur - tgt) * (atk if tgt < cur else rel)
        gr_db[i] = cur
    gains = 10.0 ** (gr_db / 20.0)
    centers = (np.arange(len(gains)) + 0.5) * step
    env = np.interp(np.arange(len(arr)), centers, gains).astype(np.float32)
    return (arr * pcm.along_frames(env, arr)).astype(np.float32, copy=False)


def _delay(audio: np.ndarray, rate: int, delay_seconds: float, feedback: float, mix: float) -> np.ndarray:
    delay_samples = max(1, int(round(delay_seconds * rate)))
    if delay_samples >= len(audio):
        return audio
    wet = np.zeros_like(audio)
    cur = audio.copy()
    gain = 1.0
    for tap in range(1, 6):
        offset = tap * delay_samples
        if offset >= len(audio):
            break
        wet[offset:] += cur[:-offset] * gain
        gain *= feedback
    return ((1.0 - mix) * audio + mix * wet).astype(np.float32, copy=False)


def _stereo_slapback(
    audio: np.ndarray,
    rate: int,
    left_s: float,
    right_s: float,
    *,
    feedback: float = 0.22,
    mix: float = 0.18,
    lowpass_hz: float = 3200.0,
    highpass_hz: float = 250.0,
    ping_pong: bool = False,
) -> np.ndarray:
    """Band-limited stereo dual-tap or ping-pong echo that decays cleanly across padded tails."""
    st = _as_2ch(audio)
    n = len(st)
    if n == 0 or rate <= 0:
        return st
    d_l = max(1, int(round(left_s * rate)))
    d_r = max(1, int(round(right_s * rate)))
    src = _bandpass(st, rate, highpass_hz, lowpass_hz) if lowpass_hz > highpass_hz else st
    # Each bounce traverses the opposite delay line in ping-pong mode.
    # Allocate through the last audible tap, including the final syllable.
    taps = []
    off_l = off_r = 0
    gain = 1.0
    for bounce in range(6):
        if gain < 0.015:
            break
        if ping_pong:
            off_l, off_r = off_r, off_l
        off_l += d_l
        off_r += d_r
        taps.append((off_l, off_r, gain * mix))
        gain *= feedback
    out = _pad_tail(st, max(off_l, off_r))
    for left, right, level in taps:
        out[left:left + n, 0] += src[:, 0] * level
        out[right:right + n, 1] += src[:, 1] * level
        if ping_pong:
            src = src[:, ::-1]
    return out


def _stereo_halo(audio: np.ndarray, rate: int, delay_s: float, amount: float) -> np.ndarray:
    """Add delayed side energy without pre-echo or comb filtering the mono sum."""
    st = _as_2ch(audio).copy()
    delay = max(1, round(delay_s * rate))
    if delay < len(st):
        side = _highpass(_to_mono(st[:-delay]), rate, 180.0) * amount
        st[delay:, 0] += side
        st[delay:, 1] -= side
    return st


def _cavity_resonator(audio: np.ndarray, rate: int) -> np.ndarray:
    """Multi-mode metallic visor cavity (3 short inharmonic reflections with subtle stereo spread)."""
    st = _as_2ch(audio)
    n = len(st)
    taps = ((0.0043, 0.0048, 0.34), (0.0071, 0.0079, -0.26), (0.0117, 0.0128, 0.20), (0.0173, 0.0185, -0.13))
    wet = np.zeros_like(st)
    for dl_s, dr_s, gain in taps:
        dl, dr = max(1, int(round(dl_s * rate))), max(1, int(round(dr_s * rate)))
        if dl < n:
            wet[dl:, 0] += st[:-dl, 0] * gain
        if dr < n:
            wet[dr:, 1] += st[:-dr, 1] * gain
    wet = _lowpass(wet, rate, 3600.0)
    return (0.78 * st + 0.34 * wet).astype(np.float32, copy=False)


def _dual_comb_metallic(audio: np.ndarray, rate: int) -> np.ndarray:
    """Tight dual-tuned comb resonator (5.5 ms + 8.3 ms) for sleek synthetic robotic character."""
    out = _delay(audio, rate, 0.0055, 0.34, 0.22)
    return _delay(out, rate, 0.0083, 0.28, 0.18)


def _ring_mod(audio: np.ndarray, rate: int, freq_hz: float, mix: float, *, harmonic: float = 0.0) -> np.ndarray:
    n = len(audio)
    t = np.arange(n, dtype=np.float32) / float(rate)
    mod = np.sin(2.0 * np.pi * freq_hz * t, dtype=np.float32)
    if harmonic > 0.0:
        mod = (mod + np.float32(harmonic) * np.sin(4.0 * np.pi * freq_hz * t, dtype=np.float32)) / np.float32(1.0 + harmonic)
    shaped = pcm.along_frames(mod, audio)
    return ((1.0 - mix) * audio + mix * (audio * shaped)).astype(np.float32, copy=False)


def _wow_flutter(audio: np.ndarray, rate: int) -> np.ndarray:
    """Authentic analog turntable/tape pitch wow (0.55 Hz) and gentle flutter (5.5 Hz)."""
    arr = np.asarray(audio, dtype=np.float32)
    n = len(arr)
    if n < 32 or rate <= 0:
        return arr
    t = np.arange(n, dtype=np.float64) / float(rate)
    # Integrated pitch deviation -> time-varying fractional delay (~1.8 ms peak-to-peak).
    delay_s = 0.002 + 0.0009 * np.sin(2.0 * np.pi * 0.55 * t) + 0.00012 * np.sin(2.0 * np.pi * 5.5 * t)
    pos = np.clip(np.arange(n, dtype=np.float64) - delay_s * rate, 0.0, n - 1.0)
    idx = np.arange(n, dtype=np.float64)
    if arr.ndim == 2:
        return np.stack([np.interp(pos, idx, arr[:, c]) for c in range(arr.shape[1])], axis=1).astype(np.float32)
    return np.interp(pos, idx, arr).astype(np.float32)


def _add_comms_texture(
    audio: np.ndarray,
    rate: int,
    *,
    kind: str,
    rel_db: float,
    band_hz: tuple[float, float],
    squelch_tail: bool = False,
    crackle: bool = False,
) -> np.ndarray:
    """Add speech-gated band-limited noise/crackle/squelch so silences stay clean."""
    arr = np.asarray(audio, dtype=np.float32)
    n = len(arr)
    if n < 64 or rate <= 0:
        return arr
    mono = _to_mono(arr)
    active_lvl = pcm.active_level_db(mono, rate)
    if active_lvl is None:
        return arr
    rng = np.random.default_rng(_audio_seed(mono, kind))
    noise = _bandpass(rng.standard_normal(n).astype(np.float32), rate, band_hz[0], band_hz[1])
    noise_rms = float(np.sqrt(np.mean(noise.astype(np.float64) ** 2)))
    if noise_rms <= 1e-9:
        return arr
    target_rms = float(10.0 ** ((active_lvl + rel_db) / 20.0))
    texture = noise * np.float32(target_rms / noise_rms)
    if crackle:
        # Sparse soft shellac pops (~4/sec), filtered so they sound vintage rather than harsh.
        pop_count = max(1, int(round(4.0 * n / rate)))
        pops = np.zeros(n, dtype=np.float32)
        positions = rng.integers(0, n, size=pop_count)
        pops[positions] = rng.uniform(0.35, 1.0, size=pop_count) * rng.choice([-1.0, 1.0], size=pop_count)
        pops = _bandpass(pops, rate, 900.0, min(4200.0, 0.45 * rate))
        pops_peak = float(np.max(np.abs(pops)))
        if pops_peak > 1e-9:
            texture = texture + pops * np.float32((target_rms * 3.2) / pops_peak)
    gate = _voiced_gate(mono, rate, hold_s=0.07, release_s=0.05)
    bed = texture * gate
    if squelch_tail:
        # Brief 30 ms VHF squelch chirp right after the last voiced frame.
        silent = pcm.silent_frames(mono, rate)
        if silent.size and not silent.all():
            last_voiced = int(np.flatnonzero(~silent)[-1])
            frame = max(1, int(rate * pcm.FRAME_SECONDS))
            sq_start = min(n - 1, (last_voiced + 1) * frame)
            sq_len = min(int(0.032 * rate), n - sq_start)
            if sq_len > 16:
                burst = _bandpass(rng.standard_normal(sq_len).astype(np.float32), rate, 1200.0, min(3200.0, 0.45 * rate))
                b_rms = float(np.sqrt(np.mean(burst.astype(np.float64) ** 2))) or 1.0
                env = np.sin(np.linspace(0.0, np.pi, sq_len, dtype=np.float32))
                bed[sq_start:sq_start + sq_len] += burst * np.float32((target_rms * 2.2) / b_rms) * env
    return (arr + pcm.along_frames(bed, arr)).astype(np.float32, copy=False)


def _apply_bad_signal_dropouts(audio: np.ndarray, rate: int, dry_len: int) -> np.ndarray:
    """Deterministic, intelligible RF micro-dropouts + brief narrowband static bursts."""
    arr = np.asarray(audio, dtype=np.float32).copy()
    usable = min(len(arr), dry_len)
    if usable < int(0.45 * rate) or rate <= 0:
        return arr
    mono = _to_mono(arr[:usable])
    active_lvl = pcm.active_level_db(mono, rate)
    if active_lvl is None:
        return arr
    silent = pcm.silent_frames(mono, rate)
    if silent.size and not silent.all():
        frame = max(1, int(rate * pcm.FRAME_SECONDS))
        usable = min(usable, (int(np.flatnonzero(~silent)[-1]) + 1) * frame)
    rng = np.random.default_rng(_audio_seed(mono[:usable], "bad_signal"))
    margin = int(0.12 * rate)
    span = usable - 2 * margin
    if span <= int(0.15 * rate):
        return arr
    num_dips = max(1, min(6, int(round((usable / rate) * 0.75))))
    static = _bandpass(rng.standard_normal(usable).astype(np.float32), rate, 700.0, min(2800.0, 0.45 * rate))
    s_rms = float(np.sqrt(np.mean(static.astype(np.float64) ** 2))) or 1.0
    burst_scale = float(10.0 ** ((active_lvl - 24.0) / 20.0)) / s_rms
    slot = span // num_dips
    ramp = max(8, int(0.005 * rate))
    for idx in range(num_dips):
        center = margin + idx * slot + int(rng.uniform(0.25, 0.75) * slot)
        dur = int(rng.uniform(0.044, 0.072) * rate)
        start = max(margin, min(usable - margin - dur, center - dur // 2))
        if dur < 2 * ramp + 8 or start + dur >= usable:
            continue
        depth = float(10.0 ** (-rng.uniform(18.0, 26.0) / 20.0))
        win = np.ones(dur, dtype=np.float32)
        edge = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, ramp, dtype=np.float32))
        win[:ramp] = edge
        win[-ramp:] = edge[::-1]
        gain = (1.0 - (1.0 - depth) * win).astype(np.float32)
        arr[start:start + dur] *= pcm.along_frames(gain, arr)
        burst = static[start:start + dur] * np.float32(burst_scale) * win
        arr[start:start + dur] += pcm.along_frames(burst, arr)
    return arr


def _reverb(audio: np.ndarray, rate: int, room_size: float, wet_level: float, dry_level: float,
            space_ir: str = "", space_send: float = 1.0) -> np.ndarray:
    """Apply a procedural stereo convolution space (or lightweight fallback taps if no IR is named)."""
    from .rooms import EFFECT_SPACES, effect_space_wet

    if space_ir and space_ir in EFFECT_SPACES:
        st = _as_2ch(audio)
        wet = effect_space_wet(st, rate, space_ir, send=space_send)
        out = np.zeros((max(len(st), len(wet)), 2), dtype=np.float32)
        out[: len(st)] += st * np.float32(dry_level)
        out[: len(wet)] += wet
        return out
    taps_ms = (23.0, 41.0, 67.0, 97.0, 139.0)
    scale = max(0.2, min(room_size, 1.0))
    wet = np.zeros_like(audio)
    for idx, tap_ms in enumerate(taps_ms):
        offset = max(1, int(round((tap_ms * scale / 1000.0) * rate)))
        if offset < len(audio):
            decay = (0.65 * scale) ** (idx + 1)
            wet[offset:] += audio[:-offset] * decay
    return (dry_level * audio + wet_level * wet).astype(np.float32, copy=False)


def _wsola_stretch(audio: np.ndarray, length: int, window: int = 1024) -> np.ndarray:
    """Time-stretch ``audio`` to ``length`` samples without changing pitch (WSOLA).

    Each 50%-overlapped Hann frame is taken near its nominal input position, at the
    offset that best continues the previous frame, so waveforms join in phase.
    """
    source = np.asarray(audio, dtype=np.float32).reshape(-1)
    if length <= 0:
        return np.zeros(0, dtype=np.float32)
    if source.size < 2 * window:  # too short to overlap frames: plain resampling
        positions = np.linspace(0, max(source.size - 1, 0), num=length)
        return np.interp(positions, np.arange(source.size), source).astype(np.float32)
    hop = window // 2
    tolerance = hop // 2
    padded = np.concatenate([source, np.zeros(window + 2 * tolerance, dtype=np.float32)])
    last_start = padded.size - window
    hann = np.hanning(window + 1)[:-1].astype(np.float32)  # periodic: 50% overlaps sum to one
    frames = -(-length // hop) + 1
    out = np.zeros(frames * hop + window, dtype=np.float32)
    norm = np.zeros_like(out)
    step = source.size / float(length)
    previous = 0
    for frame in range(frames):
        nominal = min(int(round(frame * hop * step)), source.size - 1)
        if frame == 0:
            start = nominal
        else:
            natural = min(previous + hop, last_start)
            low, high = max(0, nominal - tolerance), min(last_start, nominal + tolerance)
            reference = padded[natural:natural + window]
            score = np.correlate(padded[low:high + window], reference, mode="valid")
            start = low + int(np.argmax(score))
        out[frame * hop:frame * hop + window] += padded[start:start + window] * hann
        norm[frame * hop:frame * hop + window] += hann
        previous = start
    return (out[:length] / np.maximum(norm[:length], 1e-3)).astype(np.float32)


def _pitch_shift_preserve_len(audio: np.ndarray, semitones: float) -> np.ndarray:
    """Shift pitch by resampling, then time-stretch back to the original length."""
    if abs(semitones) < 1e-3 or len(audio) < 16:
        return audio
    from fractions import Fraction
    from scipy import signal

    arr = np.asarray(audio, dtype=np.float32)
    ratio = Fraction(2.0 ** (-semitones / 12.0)).limit_denominator(200)  # output/input length
    if arr.ndim == 2:
        return np.stack([
            _wsola_stretch(signal.resample_poly(arr[:, c], ratio.numerator, ratio.denominator), len(arr))
            for c in range(arr.shape[1])
        ], axis=1)
    resampled = signal.resample_poly(arr, ratio.numerator, ratio.denominator)
    return _wsola_stretch(resampled, arr.size)


def _run_board(board, audio: np.ndarray, rate: int) -> np.ndarray:
    """Execute a Pedalboard on either 1D mono ``(N,)`` or 2D stereo ``(N, 2)`` arrays."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 2:
        # Pedalboard expects (channels, samples) for multichannel audio.
        out = np.asarray(board(np.ascontiguousarray(arr.T), rate), dtype=np.float32)
        return out.T if out.ndim == 2 else _as_2ch(out)
    return np.asarray(board(arr, rate), dtype=np.float32).reshape(-1)


def _last_space_index(effects: Sequence[str], in_room: bool) -> int | None:
    """Only the final spatial effect supplies ambience outside an explicit room."""
    if in_room:
        return None
    return next((i for i in reversed(range(len(effects))) if effects[i] in SPACE_EFFECTS), None)


def _underwater_voice(direct: np.ndarray, submerged: np.ndarray) -> np.ndarray:
    """Keep consonants in the direct path while the modulated low band supplies the water texture."""
    return direct * np.float32(0.56) + submerged * np.float32(0.44)


def _try_apply_pedalboard(
    audio: np.ndarray,
    rate: int,
    effects: list[str],
    in_room: bool = False,
    dry_len: int | None = None,
    speech: bool = True,
) -> np.ndarray | None:
    try:
        from pedalboard import (  # type: ignore[import-not-found]
            Bitcrush,
            Chain,
            Chorus,
            Clipping,
            Compressor,
            Distortion,
            GSMFullRateCompressor,
            Gain,
            HighShelfFilter,
            HighpassFilter,
            LadderFilter,
            Limiter,
            LowShelfFilter,
            LowpassFilter,
            MP3Compressor,
            Mix,
            PeakFilter,
            Pedalboard,
            Phaser,
            PitchShift,
            Resample,
        )
    except Exception:
        return None

    nyq = 0.5 * rate
    lp = lambda hz: LowpassFilter(cutoff_frequency_hz=min(hz, nyq * 0.94))  # noqa: E731
    hp = lambda hz: HighpassFilter(cutoff_frequency_hz=min(hz, nyq * 0.90))  # noqa: E731
    pk = lambda hz, db, q=1.2: PeakFilter(cutoff_frequency_hz=min(hz, nyq * 0.92), gain_db=db, q=q)  # noqa: E731
    hs = lambda hz, db, q=0.707: HighShelfFilter(cutoff_frequency_hz=min(hz, nyq * 0.92), gain_db=db, q=q)  # noqa: E731
    ls = lambda hz, db, q=0.707: LowShelfFilter(cutoff_frequency_hz=min(hz, nyq * 0.90), gain_db=db, q=q)  # noqa: E731

    # Build only requested plugins, with fresh state for each occurrence.
    presets = {
        "phone_call": lambda: [
            hp(320), hp(320),
            pk(1400, 3.0, 1.8),
            lp(3300),
            GSMFullRateCompressor(),
            Distortion(drive_db=4.0),
            Compressor(threshold_db=-20, ratio=6, attack_ms=5.0, release_ms=60.0),
        ],
        "radio_broadcast": lambda: [
            hp(110),
            ls(180, 2.5),
            pk(2800, 3.0, 1.2),
            lp(6500),
            Distortion(drive_db=4.0),
            Compressor(threshold_db=-22, ratio=6, attack_ms=8.0, release_ms=120.0),
            Limiter(threshold_db=-2.0, release_ms=80.0),
        ],
        "walkie_talkie": lambda: [
            hp(480), hp(480),
            lp(2600), lp(2600),
            pk(1700, 5.0, 2.2),
            Resample(target_sample_rate=min(7500.0, rate * 0.85)),
            Distortion(drive_db=10.0),
            Clipping(threshold_db=-8.0),
            Compressor(threshold_db=-24, ratio=8, attack_ms=3.0, release_ms=70.0),
        ],
        "bad_signal": lambda: [
            hp(500), hp(500),
            lp(2600), lp(2600),
            Resample(target_sample_rate=min(6500.0, rate * 0.85)),
            MP3Compressor(vbr_quality=9.5),
            Distortion(drive_db=7.0),
            Compressor(threshold_db=-22, ratio=6, attack_ms=4.0, release_ms=80.0),
        ],
        "megaphone": lambda: [
            hp(550),
            lp(3600),
            pk(1600, 5.5, 2.2),
            pk(2900, 3.0, 2.5),
            Distortion(drive_db=11.0),
            Clipping(threshold_db=-4.0),
            Compressor(threshold_db=-18, ratio=5, attack_ms=4.0, release_ms=90.0),
        ],
        "old_gramophone": lambda: [
            hp(420), hp(420),
            lp(3100),
            pk(1250, 5.5, 2.4),
            pk(650, -3.0, 1.4),
            Compressor(threshold_db=-20, ratio=4, attack_ms=10.0, release_ms=110.0),
        ],
        "metallic_helmet": lambda: [
            hp(220),
            lp(3600),
            pk(850, 4.5, 3.5),
            pk(2100, 3.0, 4.0),
            Compressor(threshold_db=-18, ratio=4, attack_ms=5.0, release_ms=90.0),
        ],
        "stadium_announcement": lambda: [
            hp(320),
            lp(4600),
            pk(1900, 4.0, 1.6),
            Distortion(drive_db=5.0),
            Compressor(threshold_db=-18, ratio=4, attack_ms=6.0, release_ms=100.0),
        ],
        "dream_sequence": lambda: [
            lp(5500),
            hs(3500, -2.5),
            Chorus(rate_hz=0.5, depth=0.18, centre_delay_ms=9.0, feedback=0.1, mix=0.22),
        ],
        "underwater": lambda: [
            LadderFilter(mode=LadderFilter.Mode.LPF24, cutoff_hz=min(850.0, nyq * 0.8), resonance=0.18, drive=1.0),
            pk(320, 3.0, 1.2),
            Phaser(rate_hz=0.65, depth=0.45, centre_frequency_hz=600.0, feedback=0.2, mix=0.35),
            Chorus(rate_hz=0.5, depth=0.3, centre_delay_ms=10.0, feedback=0.1, mix=0.25),
        ],
        "robotic_voice": lambda: [
            hp(180),
            pk(2400, 3.0, 1.3),
            Resample(target_sample_rate=min(14000.0, rate * 0.9)),
            Bitcrush(bit_depth=11),
            Compressor(threshold_db=-18, ratio=4, attack_ms=4.0, release_ms=80.0),
        ],
        "monster_voice": lambda: [
            Mix([
                Chain([PitchShift(semitones=-4.5), Distortion(drive_db=9.0), pk(2400, 4.5, 1.1)]),
                Chain([PitchShift(semitones=-9.5), lp(320), Distortion(drive_db=12.0), Gain(gain_db=-7.0)]),
            ]),
            hp(65),
            lp(4800),
            Compressor(threshold_db=-18, ratio=4, attack_ms=6.0, release_ms=90.0),
        ],
        "intimate_whisper": lambda: [
            hp(90),
            ls(200, 3.5),
            pk(800, -2.0, 1.0),
            Compressor(threshold_db=-24, ratio=4, attack_ms=12.0, release_ms=140.0),
            hs(7500, 3.5),
            pk(6200, -2.0, 2.5),
        ],
        "ghost_spirit": lambda: [
            Mix([
                Chain([hp(240), hs(4500, 2.5), Chorus(rate_hz=0.9, depth=0.35, feedback=0.15, mix=0.30)]),
                Chain([PitchShift(semitones=7.0), hp(900), lp(5000), Gain(gain_db=-10.0)]),
            ]),
        ],
        "giant_titan": lambda: [
            Mix([
                Chain([PitchShift(semitones=-5.0), ls(130, 5.5), pk(2200, 4.0, 1.0), Distortion(drive_db=3.5)]),
                Chain([PitchShift(semitones=-10.0), hp(45), lp(180), Gain(gain_db=-8.0)]),
            ]),
            lp(4800),
            Compressor(threshold_db=-16, ratio=4, attack_ms=8.0, release_ms=110.0),
        ],
        "fairy_tiny": lambda: [
            PitchShift(semitones=5.0),
            hp(320),
            pk(3800, 2.5, 1.2),
            hs(7000, 2.5),
            Chorus(rate_hz=1.6, depth=0.18, centre_delay_ms=6.0, feedback=0.05, mix=0.22),
        ],
        "alien_voice": lambda: [
            Mix([
                Chain([
                    PitchShift(semitones=-1.5),
                    hp(220),
                    Phaser(rate_hz=1.8, depth=0.5, centre_frequency_hz=1100.0, feedback=0.35, mix=0.35),
                ]),
                Chain([PitchShift(semitones=2.5), hp(300), Gain(gain_db=-6.0)]),
            ]),
            Compressor(threshold_db=-18, ratio=3.5, attack_ms=6.0, release_ms=90.0),
        ],
        "ancient_god": lambda: [
            Mix([
                Chain([PitchShift(semitones=-2.0), ls(150, 4.0), pk(2500, 3.5, 1.0)]),
                Chain([PitchShift(semitones=-7.0), hp(55), lp(1200), Gain(gain_db=-6.5)]),
                Chain([Chorus(rate_hz=0.45, depth=0.28, centre_delay_ms=11.0, feedback=0.1, mix=0.5), Gain(gain_db=-10.0)]),
            ]),
            Compressor(threshold_db=-18, ratio=4, attack_ms=8.0, release_ms=120.0),
        ],
    }

    # Only promote to stereo before Pedalboard for effects whose Pedalboard chain itself generates
    # stereo modulation without duplicating expensive mono PitchShift work across identical channels.
    _STEREO_BEFORE_BOARD = frozenset({"dream_sequence", "underwater"})
    last_space = _last_space_index(effects, in_room)
    out = np.asarray(audio, dtype=np.float32)
    base_len = len(out) if dry_len is None else dry_len
    for index, name in enumerate(effects):
        spec = EFFECT_SPECS.get(name)
        if spec is None:
            continue
        if name in _STEREO_BEFORE_BOARD and out.ndim == 1:
            out = _as_2ch(out)
        factory = presets.get(name)
        if factory:
            try:
                rendered = _run_board(Pedalboard(factory()), out, rate)
                if rendered.shape != out.shape or not np.isfinite(rendered).all():
                    raise ValueError("invalid output shape or non-finite samples")
            except (RuntimeError, ValueError, OSError, TypeError) as exc:
                logger.warning("Pedalboard failed for %s at %d Hz, using SciPy: %s", name, rate, exc)
                return None
            out = _underwater_voice(out, rendered) if speech and name == "underwater" else rendered
        out = _apply_post_effect_stage(out, rate, name, dry_len=base_len, apply_space=(index == last_space))
    return out


def _apply_post_effect_stage(
    audio: np.ndarray,
    rate: int,
    effect_name: str,
    *,
    dry_len: int,
    apply_space: bool,
) -> np.ndarray:
    """Shared deterministic post-stages (modulation, cavity, slapback, texture, stereo space IR)."""
    out = audio
    spec = EFFECT_SPECS[effect_name]
    if effect_name == "phone_call":
        out = _add_comms_texture(out, rate, kind="phone", rel_db=-42.0, band_hz=(350.0, 3200.0))
    elif effect_name == "walkie_talkie":
        out = _add_comms_texture(out, rate, kind="walkie", rel_db=-30.0, band_hz=(500.0, 2600.0), squelch_tail=True)
    elif effect_name == "bad_signal":
        out = _apply_bad_signal_dropouts(out, rate, dry_len)
        out = _add_comms_texture(out, rate, kind="bad_sig", rel_db=-32.0, band_hz=(550.0, 2600.0))
    elif effect_name == "megaphone":
        out = _stereo_slapback(out, rate, 0.075, 0.095, feedback=0.14, mix=0.16, lowpass_hz=2800.0)
    elif effect_name == "old_gramophone":
        out = _wow_flutter(out, rate)
        out = _asymmetric_warmth(out, drive_db=5.5)
        out = _add_comms_texture(out, rate, kind="gramophone", rel_db=-36.0, band_hz=(450.0, 3200.0), crackle=True)
    elif effect_name == "metallic_helmet":
        out = _cavity_resonator(out, rate)
    elif effect_name == "robotic_voice":
        out = _dual_comb_metallic(out, rate)
        out = _ring_mod(out, rate, *RING_MODS["robotic_voice"], harmonic=0.35)
    elif effect_name == "alien_voice":
        st = _as_2ch(out)
        st = _ring_mod(st, rate, *RING_MODS["alien_voice"])
        st = _stereo_halo(st, rate, 0.007, 0.28)
        out = _stereo_slapback(st, rate, 0.015, 0.025, feedback=0.22, mix=0.22, lowpass_hz=4800.0, ping_pong=True)
    elif effect_name == "stadium_announcement":
        out = _stereo_slapback(out, rate, 0.195, 0.235, feedback=0.22, mix=0.20, lowpass_hz=3200.0)
    elif effect_name == "dream_sequence":
        out = _stereo_slapback(out, rate, 0.24, 0.34, feedback=0.28, mix=0.20, lowpass_hz=3500.0, ping_pong=True)
    elif effect_name == "ghost_spirit":
        out = _stereo_slapback(out, rate, 0.14, 0.21, feedback=0.18, mix=0.16, lowpass_hz=4200.0, ping_pong=True)
    elif effect_name == "ancient_god":
        st = _stereo_halo(out, rate, 0.009, 0.22)
        out = _stereo_slapback(st, rate, 0.13, 0.175, feedback=0.14, mix=0.14, lowpass_hz=3600.0)

    if apply_space and spec.space_ir:
        out = _reverb(out, rate, 0.7, 0.25, 0.92, spec.space_ir, spec.space_send)
    return out.astype(np.float32, copy=False)


def _apply_scipy_effect(
    audio: np.ndarray,
    rate: int,
    effect_name: str,
    in_room: bool = False,
    *,
    dry_len: int | None = None,
    speech: bool = True,
) -> np.ndarray:
    """SciPy fallback path achieving close acoustic and dynamic parity with Pedalboard."""
    out = np.asarray(audio, dtype=np.float32)
    spec = EFFECT_SPECS.get(effect_name)
    if spec is None:
        return out
    base_len = len(out) if dry_len is None else dry_len
    apply_space = (not in_room) and spec.has_own_space

    if effect_name == "phone_call":
        out = _bandpass(out, rate, 320, 3300, order=2)
        out = _biquad(out, pcm.biquad_peak(1400, 3.0, rate, 1.8))
        out = _resample_crunch(out, rate, 8000)
        out = _soft_compress(_distort(out, 4.5), rate, -20.0, 6.0, 5.0, 60.0)
    elif effect_name == "radio_broadcast":
        out = _bandpass(out, rate, 110, 6500)
        out = _biquad(out, pcm.biquad_low_shelf(180, 2.5, rate))
        out = _biquad(out, pcm.biquad_peak(2800, 3.0, rate, 1.2))
        out = _soft_compress(_distort(out, 4.0), rate, -22.0, 6.0, 8.0, 120.0)
    elif effect_name == "walkie_talkie":
        out = _bandpass(out, rate, 480, 2600, order=2)
        out = _biquad(out, pcm.biquad_peak(1700, 5.0, rate, 2.2))
        out = _resample_crunch(out, rate, 7500)
        out = _soft_compress(_hard_clip(_distort(out, 10.0), -8.0), rate, -24.0, 8.0, 3.0, 70.0)
    elif effect_name == "bad_signal":
        out = _bandpass(out, rate, 500, 2600, order=2)
        out = _bitcrush(_resample_crunch(out, rate, 6500), 9)
        out = _soft_compress(_distort(out, 7.0), rate, -22.0, 6.0, 4.0, 80.0)
    elif effect_name == "megaphone":
        out = _bandpass(out, rate, 550, 3600)
        out = _biquad(out, pcm.biquad_peak(1600, 5.5, rate, 2.2))
        out = _biquad(out, pcm.biquad_peak(2900, 3.0, rate, 2.5))
        out = _soft_compress(_hard_clip(_distort(out, 11.0), -4.0), rate, -18.0, 5.0, 4.0, 90.0)
    elif effect_name == "old_gramophone":
        out = _bandpass(out, rate, 420, 3100, order=2)
        out = _biquad(out, pcm.biquad_peak(1250, 5.5, rate, 2.4))
        out = _biquad(out, pcm.biquad_peak(650, -3.0, rate, 1.4))
        out = _soft_compress(out, rate, -20.0, 4.0, 10.0, 110.0)
    elif effect_name == "metallic_helmet":
        out = _bandpass(out, rate, 220, 3600)
        out = _biquad(out, pcm.biquad_peak(850, 4.5, rate, 3.5))
        out = _biquad(out, pcm.biquad_peak(2100, 3.0, rate, 4.0))
        out = _soft_compress(out, rate, -18.0, 4.0, 5.0, 90.0)
    elif effect_name == "stadium_announcement":
        out = _bandpass(out, rate, 320, 4600)
        out = _biquad(out, pcm.biquad_peak(1900, 4.0, rate, 1.6))
        out = _soft_compress(_distort(out, 5.0), rate, -18.0, 4.0, 6.0, 100.0)
    elif effect_name == "dream_sequence":
        out = _biquad(_lowpass(out, rate, 5500), pcm.biquad_high_shelf(3500, -2.5, rate))
        out = _wow_flutter(out, rate)
    elif effect_name == "underwater":
        direct = out
        out = _lowpass(out, rate, 850, order=4)
        out = _biquad(out, pcm.biquad_peak(320, 3.0, rate, 1.2))
        out = _wow_flutter(out, rate)
        if speech:
            out = _underwater_voice(direct, out)
    elif effect_name == "robotic_voice":
        out = _biquad(_highpass(out, rate, 180), pcm.biquad_peak(2400, 3.0, rate, 1.3))
        out = _soft_compress(_bitcrush(_resample_crunch(out, rate, 14000), 11), rate, -18.0, 4.0, 4.0, 80.0)
    elif effect_name == "monster_voice":
        main = _biquad(_distort(_pitch_shift_preserve_len(out, -4.5), 9.0), pcm.biquad_peak(2400, 4.5, rate, 1.1))
        sub = _distort(_lowpass(_pitch_shift_preserve_len(out, -9.5), rate, 320), 12.0) * np.float32(0.45)
        out = _soft_compress(_bandpass(main + sub, rate, 65, 4800), rate, -18.0, 4.0, 6.0, 90.0)
    elif effect_name == "intimate_whisper":
        out = _highpass(out, rate, 90)
        out = _biquad(out, pcm.biquad_low_shelf(200, 3.5, rate))
        out = _biquad(out, pcm.biquad_peak(800, -2.0, rate, 1.0))
        out = _soft_compress(out, rate, -24.0, 4.0, 12.0, 140.0)
        out = _biquad(out, pcm.biquad_high_shelf(7500, 3.5, rate))
        out = _biquad(out, pcm.biquad_peak(6200, -2.0, rate, 2.5))
    elif effect_name == "ghost_spirit":
        core = _biquad(_highpass(out, rate, 240), pcm.biquad_high_shelf(4500, 2.5, rate))
        shimmer = _bandpass(_pitch_shift_preserve_len(out, 7.0), rate, 900, 5000) * np.float32(0.32)
        out = core + shimmer
    elif effect_name == "giant_titan":
        main = _biquad(_pitch_shift_preserve_len(out, -5.0), pcm.biquad_low_shelf(130, 5.5, rate))
        main = _distort(_biquad(main, pcm.biquad_peak(2200, 4.0, rate, 1.0)), 3.5)
        sub = _bandpass(_pitch_shift_preserve_len(out, -10.0), rate, 45, 180) * np.float32(0.40)
        out = _soft_compress(_lowpass(main + sub, rate, 4800), rate, -16.0, 4.0, 8.0, 110.0)
    elif effect_name == "fairy_tiny":
        out = _highpass(_pitch_shift_preserve_len(out, 5.0), rate, 320)
        out = _biquad(out, pcm.biquad_peak(3800, 2.5, rate, 1.2))
        out = _biquad(out, pcm.biquad_high_shelf(7000, 2.5, rate))
    elif effect_name == "alien_voice":
        layer_a = _highpass(_pitch_shift_preserve_len(out, -1.5), rate, 220)
        layer_b = _highpass(_pitch_shift_preserve_len(out, 2.5), rate, 300) * np.float32(0.50)
        out = _soft_compress(layer_a + layer_b, rate, -18.0, 3.5, 6.0, 90.0)
    elif effect_name == "ancient_god":
        main = _biquad(_pitch_shift_preserve_len(out, -2.0), pcm.biquad_low_shelf(150, 4.0, rate))
        main = _biquad(main, pcm.biquad_peak(2500, 3.5, rate, 1.0))
        sub = _bandpass(_pitch_shift_preserve_len(out, -7.0), rate, 55, 1200) * np.float32(0.47)
        out = _soft_compress(main + sub, rate, -18.0, 4.0, 8.0, 120.0)

    return _apply_post_effect_stage(out, rate, effect_name, dry_len=base_len, apply_space=apply_space)


def render_speaker_effects(
    samples: np.ndarray,
    rate: int,
    effects: Sequence[str],
    *,
    in_room: bool = False,
    speech: bool = True,
) -> EffectRender:
    """Apply chained vocal DSP effects while preserving stereo width and natural decay tails.

    Returns an ``EffectRender(audio, advance, stereo)`` where ``advance`` is the dry voice's
    original sample count (so timeline/subtitle sync stays exact) and samples beyond ``advance``
    carry delay/reverb tails that ring smoothly into gaps and next turns with zero hard cuts.
    """
    from .rooms import room_wet

    arr = np.asarray(samples, dtype=np.float32)
    is_input_stereo = arr.ndim == 2 and arr.shape[1] >= 2
    dry = arr[:, :2] if is_input_stereo else arr.reshape(-1)
    advance = len(dry)
    active = [str(name).lower() for name in effects if name and str(name).lower() in SPEAKER_EFFECTS]
    if not active or advance == 0 or rate <= 0:
        return EffectRender(dry, advance, is_input_stereo)

    if not np.isfinite(dry).all():
        dry = np.where(np.isfinite(dry), dry, 0.0)
    if not np.any(dry):
        # Lossy codecs can synthesize a noise floor even from digital silence.
        stereo = is_input_stereo or any(EFFECT_SPECS[name].stereo for name in active)
        return EffectRender(_as_2ch(dry) if stereo else dry, advance, stereo)

    has_room_tag = any(name in ROOM_EFFECT_ROOMS for name in active)
    effective_in_room = in_room or has_room_tag

    # Leave room for filter decay, modulation and device noise after the last syllable.
    non_room_tail_s = max(
        (EFFECT_SPECS[name].tail_seconds for name in active if name not in ROOM_EFFECT_ROOMS and not EFFECT_SPECS[name].space_ir),
        default=0.0,
    )
    # Slapback and convolution allocate their own exact decay lengths.
    out = _pad_tail(dry, int(round(non_room_tail_s * rate)))

    pending: list[str] = []
    # Effects run strictly in their written order: e.g. <reverb_large_hall><phone_call> puts
    # the room inside the phone transmission rather than putting the phone inside a stereo hall.
    for position, effect_name in enumerate([*active, None]):
        if effect_name is not None and effect_name not in ROOM_EFFECT_ROOMS:
            pending.append(effect_name)
            continue
        if pending:
            # Native Pedalboard access violations terminate the Windows Workshop
            # process before Python can fall back. Use SciPy directly there.
            processed = None
            if not (sys.platform == "win32" and is_cpu_only()):
                processed = _try_apply_pedalboard(out, rate, pending, effective_in_room, advance, speech)
            if processed is None:
                processed = out.copy()
                last_space = _last_space_index(pending, effective_in_room)
                for index, name in enumerate(pending):
                    processed = _apply_scipy_effect(processed, rate, name, index != last_space,
                                                    dry_len=advance, speech=speech)
            out, pending = processed, []
        if effect_name is not None:
            wet = room_wet(_to_mono(out), rate, ROOM_EFFECT_ROOMS[effect_name])
            target_len = max(len(out), len(wet))
            # Keep mono if a mono-only device (e.g. phone_call) follows this room in written order.
            remaining_after = active[position + 1:]
            keep_mono = bool(remaining_after) and all(not EFFECT_SPECS[n].stereo for n in remaining_after)
            if out.ndim == 2 or not keep_mono:
                base_2ch = _as_2ch(out)
                combined = np.zeros((target_len, 2), dtype=np.float32)
                combined[: len(base_2ch)] += base_2ch
                combined[: len(wet)] += wet
                out = combined
            else:
                combined = np.zeros(target_len, dtype=np.float32)
                combined[: len(out)] += out
                combined[: len(wet)] += wet.mean(axis=1)
                out = combined

    target_offset = sum(EFFECT_LEVEL_DB.get(name, 0.0) for name in active)
    out = _match_level(dry, out, rate, target_offset)
    out = _soft_peak_guard(out)
    out = _trim_quiet_tail(out, advance, rate)
    return EffectRender(out.astype(np.float32, copy=False), advance, out.ndim == 2)


def apply_speaker_effects(
    samples: np.ndarray,
    rate: int,
    effects: Sequence[str],
    *,
    in_room: bool = False,
) -> np.ndarray:
    """Apply chained vocal DSP effects to 1D float32 audio samples, keeping the original length.

    For stereo width and natural decay tails past the take boundary, Soundstage's mixer calls
    :func:`render_speaker_effects` instead. Distance tags are placement, not effects, and are skipped.
    """
    dry = np.asarray(samples, dtype=np.float32).reshape(-1)
    rendered = render_speaker_effects(dry, rate, effects, in_room=in_room)
    mono = _to_mono(rendered.audio)
    if len(mono) > len(dry):
        mono = mono[: len(dry)].copy()
        # Guard against a boundary click if a long tail was clipped to dry length.
        fade = min(int(0.012 * rate), len(mono) // 8)
        if fade > 0 and float(np.max(np.abs(mono[-fade:]))) > 0.01:
            mono[-fade:] *= np.cos(np.linspace(0.0, np.pi / 2.0, fade, dtype=np.float32)) ** 2
    return mono.astype(np.float32, copy=False)
