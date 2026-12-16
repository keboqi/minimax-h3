"""Dialogue turn-gap joining, room acoustics, and parallel scene mixing for Soundstage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from h3_app.audio.pcm import (
    DUCK_ATTACK_SECONDS,
    DUCK_DEPTH_DB,
    DUCK_FRAME_SECONDS,
    DUCK_HOLD_SECONDS,
    DUCK_LOOKAHEAD_SECONDS,
    DUCK_RELEASE_SECONDS,
    EDGE_BELOW_PEAK_DB,
    EDGE_FADE_SECONDS,
    EDGE_PAD_SECONDS,
    FITTED_AUDIO_RATE,
    FRAME_SECONDS,
    KEPT_GAP,
    LEVEL_CHUNK_STEPS,
    LIMITER_BLOCK_SECONDS,
    LIMITER_LOOKAHEAD_SECONDS,
    LIMITER_RELEASE_SECONDS,
    LOOP_CROSSFADE_SECONDS,
    LOOP_SEARCH_SECONDS,
    MAX_INTERNAL_GAP,
    MAX_LOUDNESS_GAIN_DB,
    PEAK_CEILING_DBFS,
    SILENCE_DBFS,
    TARGET_LUFS,
    TARGET_LUFS_MONO,
    TakeCheck,
    active_level_db,
    active_rms,
    along_frames,
    as_stereo,
    biquad_high_shelf,
    biquad_low_shelf,
    check_take,
    check_take_transcript,
    condition_speech_take,
    decode_wav,
    encode_mp3_from_wav,
    encode_wav,
    frame_rms_envelope,
    frame_runs,
    integrated_loudness,
    k_weighted_active_db,
    limit_peaks,
    load_audio_file,
    loop_end,
    loop_to_length,
    master,
    resample_audio,
    save_mp3,
    shorten_pauses,
    silent_frames,
    spectral_duck,
    speech_duck_gain,
    speech_duck_gain_from_rms,
    tidy_take,
    write_wav_streamed,
)
from h3_app.drama3.serving.rooms import SPEED_OF_SOUND
from h3_app.errors import H3Error
from h3_app.processes import run_media_process
from h3_app.soundstage.results import is_narrator as _is_narrator_label

_silent_frames = silent_frames
_runs = frame_runs
_along = along_frames

TURN_GAP = 0.3  # between speakers
SAME_SPEAKER_GAP = 0.06  # between consecutive chunks of one speaker (combined with 2x edge pads -> ~0.22 s)
# After a line cut off with a dash the next speaker barges in over its last word: a negative gap,
# which also covers the two takes' edge padding. Narration never barges in over a character.
CUT_OFF_GAP = -0.3
NARRATOR_CUT_GAP = 0.08
HEATED_GAP = 0.12  # in a heated exchange the reply comes in hard
QUICK_REPLY_GAP = 0.22  # an answer to a question or exclamation comes quickly
WEIGHTED_GAP = 0.6  # before a line that opens slow, sad or hushed


MIN_LINE_PAUSE = 0.12  # a shorter silence inside a take is a breath, not the end of a line
PAUSE_BONUS = 2.0  # seconds of drift from the estimate a pause one second longer outweighs


def line_bounds(samples: np.ndarray, rate: int, weights: list[float]) -> list[tuple[int, int]]:
    """(start, end) samples of each script line inside one tidied take.

    ``weights`` estimate each line's share of the take. Lines are cut at pauses in the
    take, picking in order the pauses that are long and close to where the estimate puts
    each cut; a take with too few pauses is cut by the estimate alone.
    """
    length = len(samples)
    if len(weights) <= 1 or length == 0:
        return [(0, length)] * len(weights)
    total = sum(weights) or 1.0
    expected, running = [], 0.0
    for weight in weights[:-1]:
        running += weight
        expected.append(length * running / total)
    size = max(1, int(rate * FRAME_SECONDS))
    silent = _silent_frames(samples, rate)
    pauses = [(start * size, end * size) for start, end in _runs(silent)
              if start > 0 and end < len(silent) and (end - start) * FRAME_SECONDS >= MIN_LINE_PAUSE]
    cuts = len(expected)
    if len(pauses) < cuts:
        bounds = [(int(cut), int(cut)) for cut in expected]
    else:
        # cost[k][j]: the best cost of cuts 0..k with cut k at pause j, in seconds.
        def cost(k, j):
            start, end = pauses[j]
            return abs((start + end) / 2 - expected[k]) / rate - PAUSE_BONUS * (end - start) / rate
        best = [[cost(0, j) for j in range(len(pauses))]]
        back = [[-1] * len(pauses)]
        for k in range(1, cuts):
            row, links = [float("inf")] * len(pauses), [-1] * len(pauses)
            for j in range(k, len(pauses)):
                previous = min(range(k - 1, j), key=lambda i: best[-1][i])
                row[j], links[j] = best[-1][previous] + cost(k, j), previous
            best.append(row)
            back.append(links)
        j = min(range(cuts - 1, len(pauses)), key=lambda i: best[-1][i])
        chosen = []
        for k in range(cuts - 1, -1, -1):
            chosen.append(j)
            j = back[k][j]
        bounds = [pauses[j] for j in reversed(chosen)]
    starts = [0, *(end for _start, end in bounds)]
    ends = [*(start for start, _end in bounds), length]
    return list(zip(starts, ends))


_TRAILING_MARKUP = re.compile(r"(?:\s*(?:\[[^\[\]]*\]|<[^<>]*>))+\s*$")
_LEADING_MARKUP = re.compile(r"^(?:\s*<[^<>]*>)+\s*")
_CLOSING_QUOTES = "\"'”’」』）)"
_WEIGHTED_CUE = re.compile(r"\[[^\]]*\b(?:sad|sadly|soft|softly|slow|slowly|quiet|quietly|hush|hushed|hesitant|"
                           r"hesitantly|gentle|gently|tired|weary|grief|grieving|whisper|whispering|whispers|"
                           r"reluctant|reluctantly|heavy|somber|sombre|mournful|tearful)\b[^\]]*\]|<(?:slow|soft|whisper)>",
                           re.IGNORECASE)
_HEATED_CUE = re.compile(r"\[[^\]]*\b(?:angry|angrily|furious|furiously|enraged|shouting|shouts|yelling|yells|"
                         r"screaming|screams|snapping|snaps|urgent|urgently|panicked|panicking|panic|frantic|"
                         r"frantically|desperate|desperately|heated|accusing|outraged|fierce|fiercely)\b[^\]]*\]"
                         r"|<(?:fast|forceful)>", re.IGNORECASE)


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?。！？;；])\s*(?![^\[]*\])")


def _closing_sentence(text: str) -> str:
    """The final sentence of ``text``, whose delivery sets the hand-off to the next speaker."""
    parts = [part.strip() for part in _SENTENCE_SPLIT.split(str(text or "")) if part.strip()]
    return parts[-1] if parts else str(text or "")


def turn_gap(previous_text: str, next_text: str, same_speaker: bool, *,
             narrator_turn: bool = False) -> float:
    """Silence before ``next_text``, shaped by how ``previous_text`` ends and how the next line opens.

    A line cut off with a dash is barged in on (a negative gap: the takes overlap) unless
    narration is speaking before or after it; a line opening slow, sad or hushed gets a
    longer breath before it; a heated line or a reply to one comes in hard; and a question
    or exclamation is answered quickly.
    """
    if same_speaker:
        return SAME_SPEAKER_GAP
    ending = _TRAILING_MARKUP.sub("", str(previous_text or "")).rstrip().rstrip(_CLOSING_QUOTES).rstrip()
    if ending.endswith(("—", "–", "-", "~")):
        return NARRATOR_CUT_GAP if narrator_turn else CUT_OFF_GAP
    opening = _LEADING_MARKUP.sub("", str(next_text or ""))
    # A cue shapes the words after it, so only the line's first words set its entry.
    if _WEIGHTED_CUE.search(opening[:80]):
        return WEIGHTED_GAP
    closing = _closing_sentence(previous_text)
    if _HEATED_CUE.search(opening[:80]) or (
        _HEATED_CUE.search(closing) and not _WEIGHTED_CUE.search(closing)
    ):
        return HEATED_GAP
    if ending.endswith(("?", "!", "？", "！")):
        return QUICK_REPLY_GAP
    return TURN_GAP


CUT_OFF_TAIL_DB = 9.0  # a barged-in-on line's tail sinks this far under the interruption


def yield_tail(samples: np.ndarray, start: int, fade: int) -> None:
    """Sink ``samples`` in place from frame ``start``: a quarter-cosine over ``fade`` frames
    down to ``CUT_OFF_TAIL_DB`` under, held there to the end (a reverb tail rings on quietly).

    The interrupted voice gives way under the one barging in instead of both playing at full
    level, which is what made an overlap sound like two clips laid on top of each other.
    """
    start = max(0, start)
    if start >= len(samples):
        return
    floor = 10 ** (-CUT_OFF_TAIL_DB / 20)
    fade = max(0, min(fade, len(samples) - start))
    curve = np.cos(np.linspace(0.0, np.pi / 2, fade, dtype=np.float32))
    samples[start:start + fade] *= _along((floor + (1.0 - floor) * curve).astype(np.float32), samples)
    samples[start + fade:] *= np.float32(floor)


def join_takes(takes: list[tuple], rate: int,
               spans: list[tuple[int, int]] | None = None,
               lines: list[list[tuple[int, int]]] | None = None) -> np.ndarray:
    """Join (speaker, samples[, text]) in order with short gaps; a negative gap overlaps the takes.

    With texts the gap follows the lines (see ``turn_gap``); without, it is the plain turn
    or same-speaker gap. An overlap never reaches past half of either take, nor, with each
    take's ``lines`` (start, end) inside it, past half of the previous take's last line,
    and across it the earlier take's tail sinks ``CUT_OFF_TAIL_DB`` under the later one.
    ``spans``, when given, receives each take's (start, end) sample offsets in the result.
    """
    placed, previous, cursor = [], None, 0
    for index, (speaker, samples, *text) in enumerate(takes):
        text = text[0] if text else None
        samples = samples.astype(np.float32)
        if previous is not None:
            previous_speaker, previous_text, previous_reach = previous
            same = speaker == previous_speaker
            narrator = _is_narrator_label(previous_speaker) or _is_narrator_label(speaker)
            gap = (turn_gap(previous_text, text, same, narrator_turn=narrator)
                   if text is not None and previous_text is not None
                   else SAME_SPEAKER_GAP if same else TURN_GAP)
            cursor += max(int(rate * gap), -min(previous_reach, len(samples) // 2))
            overlap = placed[-1][0] + len(placed[-1][1]) - cursor
            if overlap > 0:
                yield_tail(placed[-1][1], len(placed[-1][1]) - overlap, overlap)
        placed.append((cursor, samples))
        if spans is not None:
            spans.append((cursor, cursor + len(samples)))
        cursor += len(samples)
        # How far the next take may reach back into this one: half of it, or of its last line.
        reach = len(samples) // 2
        own = lines[index] if lines is not None and index < len(lines) else None
        if own:
            first, last = own[-1]
            reach = min(reach, max(0, len(samples) - (first + (last - first) // 2)))
        previous = (speaker, text, reach)
    if not placed:
        return np.zeros(0, dtype=np.float32)
    out = np.zeros((max(start + len(samples) for start, samples in placed), *np.shape(placed[0][1])[1:]),
                   dtype=np.float32)
    for start, samples in placed:
        out[start:start + len(samples)] += samples
    return out


def pan_gains(position) -> tuple:
    """Constant-power (left, right) gains for ``position`` from -1 (left) to 1 (right)."""
    angle = (np.clip(position, -1.0, 1.0) + 1.0) * np.pi / 4.0
    return np.cos(angle), np.sin(angle)


HEAD_RADIUS = 0.0875  # metres


def interaural_delay(position) -> np.ndarray:
    """Seconds the far ear hears a source at ``position`` (-1 left .. 1 right) after the near one.

    Woodworth's spherical-head estimate, with the position as an azimuth of up to 90°:
    about 0.66 ms for a sound hard to one side, nothing at the centre.
    """
    azimuth = np.abs(np.clip(np.asarray(position, dtype=np.float64), -1.0, 1.0)) * np.pi / 2
    return HEAD_RADIUS / SPEED_OF_SOUND * (azimuth + np.sin(azimuth))


HEAD_SHADOW_HZ = 1100.0
HEAD_SHADOW_MAX_DB = 10.0  # KEMAR-style far-ear HF shadow at +/-90° azimuth


def _cubic_interp_lag(samples: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Vectorized 4-point Catmull-Rom cubic fractional delay (avoids linear-interp HF shimmer)."""
    n = len(samples)
    pos = np.asarray(positions, dtype=np.float64)
    out = np.zeros(len(pos), dtype=np.float32)
    valid = (pos >= 0.0) & (pos < n - 1.0)
    if not valid.any():
        return out
    p = pos[valid]
    idx = np.floor(p).astype(np.int64)
    t = p - idx
    i0 = np.clip(idx - 1, 0, n - 1)
    i1 = np.clip(idx, 0, n - 1)
    i2 = np.clip(idx + 1, 0, n - 1)
    i3 = np.clip(idx + 2, 0, n - 1)
    y0 = samples[i0].astype(np.float64)
    y1 = samples[i1].astype(np.float64)
    y2 = samples[i2].astype(np.float64)
    y3 = samples[i3].astype(np.float64)
    c0 = y1
    c1 = 0.5 * (y2 - y0)
    c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3
    c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2)
    out[valid] = (((c3 * t + c2) * t + c1) * t + c0).astype(np.float32)
    return out


def delay_far_ear(stereo: np.ndarray, position, rate: int) -> np.ndarray:
    """``stereo`` with the ear away from ``position`` heard later and gently head-shadowed.

    The interaural time difference joins constant-power level panning and a realistic high-shelf
    head shadow on the far ear, reducing mono-collapse comb notches while anchoring stereo
    imaging. Moving sources use 4-point cubic fractional delay to avoid HF shimmer.
    """
    from scipy import signal

    out = np.array(stereo, dtype=np.float32)
    if out.ndim != 2 or not len(out) or rate <= 0:
        return out
    position = np.asarray(position, dtype=np.float64)
    delay = interaural_delay(position) * rate
    frames = None
    energy_before = float(np.sum(out.astype(np.float64) ** 2)) if position.ndim == 0 else 0.0
    shadowed = False
    for channel, far in ((0, position > 0), (1, position < 0)):  # the left ear is far from a right source
        if position.ndim == 0:
            if far:
                mag = float(abs(float(position)))
                if mag > 0.02:
                    shadow_db = -HEAD_SHADOW_MAX_DB * (mag ** 0.65)
                    sos = biquad_high_shelf(HEAD_SHADOW_HZ, shadow_db, rate, q=0.65)
                    if sos is not None:
                        out[:, channel] = signal.sosfilt(sos, out[:, channel]).astype(np.float32)
                        shadowed = True
                shift = int(round(float(delay)))
                if 0 < shift < len(out):
                    out[:, channel] = np.concatenate([np.zeros(shift, np.float32), out[:-shift, channel]])
        elif far.any():
            frames = np.arange(len(out), dtype=np.float64) if frames is None else frames
            lag = np.where(far, delay, 0.0)
            out[:, channel] = _cubic_interp_lag(out[:, channel], frames - lag)
    if shadowed and energy_before > 1e-12:
        energy_after = float(np.sum(out.astype(np.float64) ** 2))
        if energy_after > 1e-12:
            out *= np.float32(np.sqrt(energy_before / energy_after))
    return out


def pan_mono(samples: np.ndarray, position: float, rate: int | None = None) -> np.ndarray:
    """A mono voice placed at ``position``; its loudness is the same anywhere.

    With ``rate`` the far ear also hears it a fraction of a millisecond later with subtle
    head-shadow attenuation (``delay_far_ear``).
    """
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    left, right = pan_gains(float(position))
    out = np.stack([samples * left, samples * right], axis=1).astype(np.float32)
    return delay_far_ear(out, float(position), rate) if rate else out


def pan_stereo(stereo: np.ndarray, position: float, rate: int | None = None) -> np.ndarray:
    """Place an already-stereo voice (e.g. stereo chorus/reverb effect) at ``position`` preserving width."""
    arr = as_stereo(stereo)
    pos = float(np.clip(position, -1.0, 1.0))
    if abs(pos) < 1e-4 or not len(arr):
        return arr.astype(np.float32, copy=False)
    mono = arr.mean(axis=1)
    width = 1.0 - abs(pos) * 0.75  # keep stereo halo alive even off-center
    left, right = pan_gains(pos)
    out = np.stack([
        arr[:, 0] * width + mono * (1.0 - width) * left * np.sqrt(2.0),
        arr[:, 1] * width + mono * (1.0 - width) * right * np.sqrt(2.0),
    ], axis=1).astype(np.float32)
    return delay_far_ear(out, pos, rate) if rate else out


FAR_LOWPASS_HZ = 2500.0
FAR_REFLECTIONS = ((0.031, 0.35), (0.057, 0.25), (0.089, 0.18), (0.131, 0.12))  # (seconds, gain)
# Applied with a sound's volume, after it is leveled to the speech, which would otherwise undo it.
DISTANCE_GAINS = {"far": 0.4, "near": 1.25}  # about -8 dB and +2 dB


def distance_gain(distance: str) -> float:
    """The level change ``distance`` ("near" or "far") makes, applied with the sound's volume."""
    return DISTANCE_GAINS.get(distance, 1.0)


def place_sound(samples: np.ndarray, rate: int, pan: tuple[float, float] | None = None,
                distance: str = "") -> np.ndarray:
    """A stereo sound moved to ``pan`` (start, end positions) and given the tone of ``distance``.

    A far sound loses its highs and gains a few room reflections; its quieter level is
    ``distance_gain``, applied with the sound's volume. A panned stereo sound narrows
    toward mono as it moves to the side, so its image follows, and its far ear hears it
    a little later (``delay_far_ear``).
    """
    out = as_stereo(samples).copy()
    if distance == "far" and len(out):
        from scipy import signal

        sos = signal.butter(2, min(FAR_LOWPASS_HZ / (0.5 * rate), 0.99), btype="lowpass", output="sos")
        dry = signal.sosfilt(sos, out, axis=0).astype(np.float32)
        wet = dry.copy()
        for index, (seconds, gain) in enumerate(FAR_REFLECTIONS):
            offset = int(seconds * rate)
            if offset < len(dry):
                # Alternate sides so the reflections widen the sound instead of doubling it.
                wet[offset:] += dry[:-offset][:, ::-1 if index % 2 else 1] * gain
        out = wet
    if pan is not None and len(out):
        start, end = (float(np.clip(value, -1.0, 1.0)) for value in pan)
        positions = np.linspace(start, end, len(out), dtype=np.float32) if start != end else np.full(len(out), start, np.float32)
        mono = out.mean(axis=1)
        width = 1.0 - np.abs(positions)  # a sound at the far side is a point source
        left, right = pan_gains(positions)
        out = np.stack([out[:, 0] * width + mono * (1 - width) * left * np.sqrt(2),
                        out[:, 1] * width + mono * (1 - width) * right * np.sqrt(2)], axis=1)
        out = delay_far_ear(out, start if start == end else positions, rate)
    return out.astype(np.float32, copy=False)


ONSET_PREROLL_SECONDS = 0.01
MAX_ONSET_TRIM_SECONDS = 0.5


def trim_onset(samples: np.ndarray, rate: int) -> np.ndarray:
    """A one-shot clip from just before its first sound, so it lands on its cue.

    Generated clips often open with a little dead air; at most ``MAX_ONSET_TRIM_SECONDS``
    of it goes, so a sound that deliberately starts late is not cut into. A 3 ms micro-fade
    prevents onset clicks whenever leading samples were removed.
    """
    level = np.abs(np.asarray(samples, dtype=np.float32))
    level = level.max(axis=1) if level.ndim == 2 else level
    if not level.size or float(level.max()) <= 0.0:
        return samples
    first = int(np.argmax(level > float(level.max()) * 10 ** (-40 / 20)))
    cut = max(0, min(first - int(ONSET_PREROLL_SECONDS * rate), int(MAX_ONSET_TRIM_SECONDS * rate)))
    if cut <= 0:
        return samples
    trimmed = np.array(samples[cut:], dtype=np.float32, copy=True)
    fade = min(int(0.003 * rate), len(trimmed) // 4)
    if fade > 0:
        ramp = np.sin(np.linspace(0.0, np.pi / 2.0, fade, dtype=np.float32)) ** 2
        trimmed[:fade] *= _along(ramp, trimmed)
    return trimmed


ROOM_TONE_BELOW_DB = 50.0  # room tone sits this far under the mix's loudness: felt in silences, never heard over speech
ROOM_TONE_BAND_HZ = (60.0, 2000.0)
ROOM_TONE_WARMTH_HZ = 350.0  # rolls off highs (-6 dB/oct) so the tone is warm room air, not hiss
ROOM_TONE_TILE_SECONDS = 10.0  # seamless crossfaded tile avoids generating noise across hour-long mixes


def _room_tone_tile(rate: int) -> np.ndarray:
    """10-second seamless stereo room-tone tile with correlated warm lows and airy stereo highs."""
    from scipy import signal

    rng = np.random.default_rng(20261029)
    nyq = 0.5 * rate
    band = signal.butter(2, [ROOM_TONE_BAND_HZ[0] / nyq, min(ROOM_TONE_BAND_HZ[1] / nyq, 0.99)],
                         btype="bandpass", output="sos")
    warm = signal.butter(1, min(ROOM_TONE_WARMTH_HZ / nyq, 0.99), btype="lowpass", output="sos")
    sos = np.vstack([band, warm])
    tile_len = max(1024, int(ROOM_TONE_TILE_SECONDS * rate))
    xfade = min(int(0.5 * rate), tile_len // 4)
    # Generate extra settle + crossfade length so the tile loops seamlessly with zero jump.
    settle = min(int(0.25 * rate), tile_len // 4)
    raw = rng.standard_normal((settle + tile_len + xfade, 3))
    # Correlated center core (0.78) + gentle stereo air (0.62) avoids unnatural sub-bass head-wrapping.
    stereo_raw = np.stack([0.78 * raw[:, 0] + 0.62 * raw[:, 1], 0.78 * raw[:, 0] + 0.62 * raw[:, 2]], axis=1)
    filtered = signal.sosfilt(sos, stereo_raw, axis=0)[settle:]
    tile = filtered[:tile_len].copy()
    if xfade > 0:
        theta = np.linspace(0.0, np.pi / 2.0, xfade, dtype=np.float64)[:, None]
        tile[:xfade] = tile[:xfade] * np.sin(theta) + filtered[tile_len:tile_len + xfade] * np.cos(theta)
    rms = max(float(np.sqrt(np.mean(tile ** 2))), 1e-6)
    return (tile / rms).astype(np.float32)


def add_room_tone(
    samples: np.ndarray,
    rate: int,
    *,
    loudness: float | None = None,
    inplace: bool = False,
) -> np.ndarray:
    """``samples`` (frames, 2) over a faint, steady room tone, so no gap drops to digital silence."""
    if np.ndim(samples) != 2 or not len(samples) or rate <= 0:
        return samples
    measured = integrated_loudness(samples, rate) if loudness is None else loudness
    if measured is None:
        return samples
    gain = np.float32(10.0 ** ((measured - ROOM_TONE_BELOW_DB) / 20.0))
    tile = _room_tone_tile(rate) * gain
    out = samples if (inplace and isinstance(samples, np.ndarray) and samples.dtype == np.float32 and samples.flags.writeable) else np.array(samples, dtype=np.float32)
    step = len(tile)
    fade = min(int(0.05 * rate), len(out) // 4)
    for start in range(0, len(out), step):
        stop = min(start + step, len(out))
        piece = tile[: stop - start]
        if fade > 0 and (start < fade or stop > len(out) - fade):
            piece = piece.copy()
            if start < fade:
                f_end = min(fade, stop) - start
                ramp = np.sin(np.linspace(start / fade, (start + f_end) / fade, f_end, dtype=np.float32) * (np.pi / 2.0)) ** 2
                piece[:f_end] *= ramp[:, None]
            if stop > len(out) - fade:
                tail_start = max(start, len(out) - fade)
                offset = tail_start - start
                f_len = stop - tail_start
                t0 = (tail_start - (len(out) - fade)) / fade
                t1 = (stop - (len(out) - fade)) / fade
                ramp = np.cos(np.linspace(t0, t1, f_len, dtype=np.float32) * (np.pi / 2.0)) ** 2
                piece[offset:] *= ramp[:, None]
        out[start:stop] += piece
    return out


FAR_VOICE_LOWPASS_HZ = 3500.0  # gentler than a far sound's, so far speech stays intelligible
FAR_VOICE_HIGHPASS_HZ = 150.0  # distant speech loses close-mic chest proximity too
NEAR_VOICE_WARMTH_HZ = 200.0
NEAR_VOICE_AIR_HZ = 5000.0


def voice_distance(samples: np.ndarray, rate: int, distance: str, *, in_room: bool) -> np.ndarray:
    """What reaches the listener directly from a voice ``distance`` ("far" or "near") away.

    A far voice loses its highs and close chest bass and drops about 8 dB. In a room the
    room's level stays, so the voice sounds further away inside it; outside one it gets the
    few reflections a far sound gets. A near voice is about 2 dB closer with phase-clean
    biquad close-mic chest warmth and breath air. Accepts mono or stereo arrays.
    """
    from scipy import signal

    arr = np.asarray(samples, dtype=np.float32)
    arr = arr if arr.ndim == 2 else arr.reshape(-1)
    if distance not in DISTANCE_GAINS or not arr.size:
        return arr
    if distance == "far":
        nyq = 0.5 * rate
        out = arr
        if nyq > FAR_VOICE_HIGHPASS_HZ * 1.2:
            hp = signal.butter(2, min(FAR_VOICE_HIGHPASS_HZ / nyq, 0.99), btype="highpass", output="sos")
            out = signal.sosfilt(hp, out, axis=0).astype(np.float32)
        sos = signal.butter(2, min(FAR_VOICE_LOWPASS_HZ / nyq, 0.99), btype="lowpass", output="sos")
        out = signal.sosfilt(sos, out, axis=0).astype(np.float32)
        if not in_room:
            dry = out.copy()
            for index, (seconds, gain) in enumerate(FAR_REFLECTIONS):
                offset = int(seconds * rate)
                if offset < len(dry):
                    if dry.ndim == 2:
                        out[offset:] += dry[:-offset][:, ::-1 if index % 2 else 1] * gain
                    else:
                        out[offset:] += dry[:-offset] * gain
        arr = out
    elif distance == "near" and rate > 2 * NEAR_VOICE_WARMTH_HZ:
        shaped = arr
        low_sos = biquad_low_shelf(NEAR_VOICE_WARMTH_HZ, 3.8, rate, q=0.7)
        if low_sos is not None:
            shaped = signal.sosfilt(low_sos, shaped, axis=0).astype(np.float32)
        high_sos = biquad_high_shelf(NEAR_VOICE_AIR_HZ, 3.0, rate, q=0.7)
        if high_sos is not None:
            shaped = signal.sosfilt(high_sos, shaped, axis=0).astype(np.float32)
        shaped_rms = float(np.sqrt(np.mean(shaped.astype(np.float64) ** 2)))
        orig_rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
        if shaped_rms > 1e-9:
            arr = (shaped * (orig_rms / shaped_rms)).astype(np.float32)
    return (arr * DISTANCE_GAINS[distance]).astype(np.float32, copy=False)


LOOP_FADE_IN_SECONDS = 1.0  # beds rise instead of starting at full level ...
LOOP_TAIL_SECONDS = 1.0  # ... and fade out over this after the block's speech, under what follows
SCENE_LEAD_IN_SECONDS = 0.8  # a block with a bed is heard for this long before its speech


def continued_loop(samples: np.ndarray, length: int, rate: int, cursor: int = 0) -> np.ndarray:
    """Slice the same crossfaded stream, bounding allocation even for a long chapter cursor."""
    cursor = max(0, cursor)
    overlap = min(int(LOOP_CROSSFADE_SECONDS * rate), len(samples) // 4)
    end = loop_end(samples, overlap, rate) if overlap else len(samples)
    step = end - overlap
    if step > 0 and cursor >= end:
        cursor = step + (cursor - step) % step
    # Establish the loop seam even when this scene ends before the clip does, so a
    # later continuation sees the same stream as one uninterrupted long render.
    render_length = max(cursor + length, len(samples) + overlap + 1)
    return loop_to_length(samples, render_length, rate)[cursor:cursor + length]


def _prepare_bed(samples, track, rate, start, speech_end, speech_offset):
    relative_offset = speech_offset if track.get("speech_relative") else 0
    end = min(speech_end, int(track.get("end", speech_end - relative_offset)) + relative_offset)
    if end <= start:
        return samples[:0]
    tail = int(float(track.get("tail", LOOP_TAIL_SECONDS)) * rate)
    cursor = int(track.get("cursor", 0))
    fade = int(float(track.get("fade", LOOP_FADE_IN_SECONDS)) * rate)
    looped = continued_loop(samples, end - start + tail, rate, cursor)
    return _fade(looped, 0 if cursor else fade, tail)


def apply_gain_envelope(samples, points):
    """Apply semantic automation identically to sequential and parallel sounds."""
    if not points or not len(samples):
        return samples
    times, gains = zip(*points)
    envelope = np.interp(np.linspace(0, 1, len(samples)), times, gains).astype(np.float32)
    return samples * _along(envelope, samples)


@dataclass(frozen=True)
class Mix:
    audio: np.ndarray
    advance: int  # where the timeline moves on; sound tails beyond it overlap what follows
    speech_offset: int  # where the block's speech starts in ``audio``
    # Per track: how long a sound plays from the block's start (a bed loops to its tail); 0 for speech.
    sound_lengths: tuple[int, ...] = ()


def _fade(samples: np.ndarray, fade_in: int, fade_out: int) -> np.ndarray:
    fade_in, fade_out = min(fade_in, len(samples)), min(fade_out, len(samples))
    if fade_in > 0:
        samples[:fade_in] *= _along(np.sin(np.linspace(0.0, np.pi / 2, fade_in, dtype=np.float32)), samples)
    if fade_out > 0:
        samples[-fade_out:] *= _along(np.cos(np.linspace(0.0, np.pi / 2, fade_out, dtype=np.float32)), samples)
    return samples


DUCK_LOW_HZ = 200.0  # sub-bass warmth below this dips gently under speech instead of dropping out
DUCK_LOW_SHARE = 0.4  # of DUCK_DEPTH_DB: the lows dip about 5 dB
# A bed dips this much across the board under speech, and its presence band (where consonants
# live) dips further, to the full DUCK_DEPTH_DB, so music keeps its shimmer and air around the
# voice without masking it.
BED_DUCK_DB = 7.0
PRESENCE_BAND_HZ = (1000.0, 4000.0)
ONE_SHOT_FORMANT_HZ = (500.0, 3000.0)  # vocal formants carved slightly in a one-shot while speech is active
ONE_SHOT_DUCK_DB = 3.5


def _speech_rms(samples: np.ndarray, rate: int) -> float:
    """RMS of a speech track's voiced frames, so pauses and delayed entries do not lower its measured level."""
    arr = np.asarray(samples, dtype=np.float64)
    mono = arr.mean(axis=1) if arr.ndim == 2 else arr.reshape(-1)
    silent = _silent_frames(mono.astype(np.float32), rate)
    if silent.size and not silent.all():
        size = max(1, int(rate * FRAME_SECONDS))
        voiced = arr[: silent.size * size].reshape(silent.size, size, *arr.shape[1:])[~silent]
        return float(np.sqrt(np.mean(voiced ** 2)))
    return float(np.sqrt(np.mean(arr ** 2)))


def _duck_sound(arr: np.ndarray, duck_env: np.ndarray, rate: int, *, bed: bool) -> np.ndarray:
    """Apply phase-coherent LR4 multiband sidechain ducking to a looped bed or a one-shot sound track.

    ``duck_env`` is ``speech_duck_gain``'s envelope at ``DUCK_DEPTH_DB``. Beds dip
    ``BED_DUCK_DB`` overall and the full depth in the 1–4 kHz presence band, while low-end
    warmth (< 200 Hz) dips only gently. One-shot effects keep their full impact and
    transients, carving only the 500–3000 Hz vocal formant band slightly while speech is active.
    """
    return spectral_duck(
        arr, duck_env, rate,
        bed=bed,
        duck_depth_db=DUCK_DEPTH_DB,
        bed_duck_db=BED_DUCK_DB,
        low_hz=DUCK_LOW_HZ,
        low_share=DUCK_LOW_SHARE,
        presence_band_hz=PRESENCE_BAND_HZ,
        oneshot_band_hz=ONE_SHOT_FORMANT_HZ,
        oneshot_duck_db=ONE_SHOT_DUCK_DB,
    )


def _rms_from_sidechain_frames(rms_frames: np.ndarray) -> float:
    """Voiced RMS from a compact 100 Hz RMS envelope (matches ``_speech_rms`` without full audio)."""
    arr = np.asarray(rms_frames, dtype=np.float64)
    if not arr.size:
        return 0.0
    peak = float(arr.max())
    if peak <= 1e-9:
        return 0.0
    thresh = max(10.0 ** (-75.0 / 20.0), min(10.0 ** (SILENCE_DBFS / 20.0), peak * 10.0 ** (-30.0 / 20.0)))
    voiced = arr[arr >= thresh]
    return float(np.sqrt(np.mean((voiced if voiced.size else arr) ** 2)))


def mix_parallel(tracks: list[dict | tuple], rate: int, *, lead_in: float | None = None) -> Mix:
    """Mix a ``<parallel>`` block's speech and sound tracks.

    Sounds are leveled to the speech (one-shots by active-frame RMS, beds by clip RMS). A block
    with a looped bed opens with the bed alone for ``lead_in`` seconds (default
    ``SCENE_LEAD_IN_SECONDS``); beds fade in, loop to the end of the speech, dip under it with
    phase-coherent spectral presence ducking, and fade out over a track's ``tail`` (default
    ``LOOP_TAIL_SECONDS``). One-shot effects and stingers play out in full. The block advances
    the timeline at the end of its speech (a block without speech: its longest sound), so bed
    and effect tails overlap what follows. Levels are not limited here; the finished mix is
    mastered once.
    """
    from h3_app.audio import pcm as _pcm

    normalized: list[dict] = []
    for item in tracks:
        if isinstance(item, dict):
            normalized.append(item)
        elif isinstance(item, (tuple, list)) and len(item) >= 1:
            normalized.append({
                "audio": item[0],
                "is_sound": bool(item[1]) if len(item) > 1 else False,
                "loop": bool(item[2]) if len(item) > 2 else False,
                "volume": float(item[3]) if len(item) > 3 else 1.0,
            })
    valid = [t for t in normalized if t.get("audio") is not None and len(t["audio"]) > 0]
    if not valid:
        return Mix(np.zeros(0, dtype=np.float32), 0, 0, (0,) * len(normalized))
    # Mono tracks join a stereo block on both channels.
    stereo = any(np.ndim(t["audio"]) == 2 for t in valid)
    shape = lambda arr: as_stereo(arr) if stereo else np.asarray(arr, dtype=np.float32).reshape(-1)  # noqa: E731

    speech_tracks = [t for t in valid if not t.get("is_sound", False)]
    sound_tracks = [t for t in valid if t.get("is_sound", False)]
    has_bed = any(t.get("loop", False) and not t.get("speech_relative") and
                  (lead_in is not None or not t.get("cursor"))
                  for t in sound_tracks)
    lead = SCENE_LEAD_IN_SECONDS if lead_in is None else float(lead_in)
    offset = int(lead * rate) if speech_tracks and has_bed else 0
    speech_end = offset + max((int(t.get("advance", len(t["audio"]))) for t in speech_tracks), default=0)

    speech_rms_values = []
    for t in speech_tracks:
        if "dialogue_rms" in t and t["dialogue_rms"] is not None:
            speech_rms_values.append(_rms_from_sidechain_frames(t["dialogue_rms"]))
        else:
            speech_rms_values.append(_speech_rms(t.get("dialogue", t["audio"]), rate))
    avg_speech_rms = float(np.mean(speech_rms_values)) if speech_rms_values else 0.0

    sounds: list[tuple[np.ndarray, bool]] = []
    played: dict[int, int] = {}
    for track in sound_tracks:
        samples = shape(track["audio"]).copy()
        loop = bool(track.get("loop", False))
        start = max(0, int(track.get("offset", 0))) + (offset if track.get("speech_relative") else 0)
        if loop and speech_tracks:
            samples = _prepare_bed(samples, track, rate, start, speech_end, offset)
        if samples.size:
            current_rms = (
                float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
                if loop
                else active_rms(samples, rate)
            )
        else:
            current_rms = 0.0
        if avg_speech_rms > 0.0 and current_rms > 1e-7:
            samples = samples * float(min(avg_speech_rms * 0.7 / current_rms, 2.0))
        samples = samples * float(track.get("volume", 1.0))
        samples = apply_gain_envelope(samples, track.get("envelope", ()))
        if start:
            samples = np.concatenate((np.zeros((start, *samples.shape[1:]), dtype=np.float32), samples))
        sounds.append((samples.astype(np.float32, copy=False), loop))
        played[id(track)] = len(samples)

    length = max([offset + len(t["audio"]) for t in speech_tracks] + [len(arr) for arr, _bed in sounds])
    speech = np.zeros((length, 2) if stereo else length, dtype=np.float32)
    for track in speech_tracks:
        arr = shape(track["audio"])
        speech[offset:offset + len(arr)] += arr

    duck = None
    if speech_tracks and sounds:
        use_compact_rms = (
            speech_duck_gain is _pcm.speech_duck_gain
            and all(track.get("dialogue_rms") is not None for track in speech_tracks)
        )
        if use_compact_rms:
            frame = max(1, int(rate * DUCK_FRAME_SECONDS))
            total_frames = -(-length // frame)
            offset_frames = offset // frame
            sidechain_sq = np.zeros(total_frames, dtype=np.float64)
            for track in speech_tracks:
                rms_f = np.asarray(track["dialogue_rms"], dtype=np.float64)
                end_f = min(total_frames, offset_frames + len(rms_f))
                if end_f > offset_frames:
                    sidechain_sq[offset_frames:end_f] += rms_f[: end_f - offset_frames] ** 2
            duck = speech_duck_gain_from_rms(np.sqrt(sidechain_sq).astype(np.float32), rate, length)
        else:
            sidechain = np.zeros((length, 2) if stereo else length, dtype=np.float32)
            for track in speech_tracks:
                if track.get("dialogue") is not None:
                    dry = shape(track["dialogue"])
                elif track.get("dialogue_rms") is not None:
                    # Synthesize sample-rate magnitude proxy when speech_duck_gain is monkeypatched in tests.
                    frame = max(1, int(rate * DUCK_FRAME_SECONDS))
                    proxy = np.repeat(np.asarray(track["dialogue_rms"], dtype=np.float32), frame)[: len(track["audio"])]
                    dry = shape(proxy)
                else:
                    dry = shape(track["audio"])
                sidechain[offset:offset + len(dry)] += dry
            # Pass stereo power (or mono) so hard-panned/ITD voices never lose sidechain level.
            if stereo:
                sidechain_mono = np.sqrt(0.5 * (sidechain[:, 0].astype(np.float64) ** 2 + sidechain[:, 1].astype(np.float64) ** 2)).astype(np.float32)
                duck = speech_duck_gain(sidechain_mono, rate)
            else:
                duck = speech_duck_gain(sidechain, rate)

    mixed = speech.copy()
    for arr, bed in sounds:
        mixed[: len(arr)] += _duck_sound(arr, duck, rate, bed=bed) if duck is not None else arr
    advance = speech_end if speech_tracks else max(len(arr) for arr, _bed in sounds)
    return Mix(mixed, advance, offset, tuple(played.get(id(track), 0) for track in normalized))
