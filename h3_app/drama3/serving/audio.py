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
    DUCK_RELEASE_SECONDS,
    EDGE_BELOW_PEAK_DB,
    EDGE_FADE_SECONDS,
    EDGE_PAD_SECONDS,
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
    along_frames,
    as_stereo,
    check_take,
    check_take_transcript,
    decode_wav,
    encode_wav,
    frame_runs,
    integrated_loudness,
    limit_peaks,
    load_audio_file,
    loop_end,
    loop_to_length,
    master,
    resample_audio,
    save_mp3,
    shorten_pauses,
    silent_frames,
    speech_duck_gain,
    tidy_take,
)
from h3_app.drama3.serving.rooms import SPEED_OF_SOUND
from h3_app.errors import H3Error
from h3_app.processes import run_media_process

_silent_frames = silent_frames
_runs = frame_runs
_along = along_frames

TURN_GAP = 0.3  # between speakers
SAME_SPEAKER_GAP = 0.12  # between chunks of one speaker
# After a line cut off with a dash the next speaker barges in over its last word: a negative gap,
# which also covers the two takes' edge padding. Narration never barges in over a character.
CUT_OFF_GAP = -0.3
NARRATOR_CUT_GAP = 0.08
HEATED_GAP = 0.12  # in a heated exchange the reply comes in hard
QUICK_REPLY_GAP = 0.22  # an answer to a question or exclamation comes quickly
WEIGHTED_GAP = 0.6  # before a line that opens slow, sad or hushed
_NARRATOR_LABELS = frozenset({"narrator", "narration", "旁白", "storyteller", "story teller"})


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


def _is_narrator_label(speaker: object) -> bool:
    return isinstance(speaker, str) and " ".join(speaker.split()).casefold() in _NARRATOR_LABELS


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


def delay_far_ear(stereo: np.ndarray, position, rate: int) -> np.ndarray:
    """``stereo`` with the ear away from ``position`` (a number, or one per frame) heard later.

    The time difference joins the level difference ``pan_gains`` makes, so a placed sound
    sits more firmly where it is. A fixed position delays by whole samples, keeping the far
    ear's highs; a moving one follows its path with a fractional delay. The length stays.
    """
    out = np.array(stereo, dtype=np.float32)
    if out.ndim != 2 or not len(out) or rate <= 0:
        return out
    position = np.asarray(position, dtype=np.float64)
    delay = interaural_delay(position) * rate
    frames = None
    for channel, far in ((0, position > 0), (1, position < 0)):  # the left ear is far from a right source
        if position.ndim == 0:
            shift = int(round(float(delay))) if far else 0
            if 0 < shift < len(out):
                out[:, channel] = np.concatenate([np.zeros(shift, np.float32), out[:-shift, channel]])
        elif far.any():
            frames = np.arange(len(out), dtype=np.float64) if frames is None else frames
            lag = np.where(far, delay, 0.0)
            out[:, channel] = np.interp(frames - lag, frames, out[:, channel], left=0.0)
    return out


def pan_mono(samples: np.ndarray, position: float, rate: int | None = None) -> np.ndarray:
    """A mono voice placed at ``position``; its loudness is the same anywhere.

    With ``rate`` the far ear also hears it a fraction of a millisecond later (``delay_far_ear``).
    """
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    left, right = pan_gains(float(position))
    out = np.stack([samples * left, samples * right], axis=1).astype(np.float32)
    return delay_far_ear(out, float(position), rate) if rate else out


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
    of it goes, so a sound that deliberately starts late is not cut into.
    """
    level = np.abs(np.asarray(samples, dtype=np.float32))
    level = level.max(axis=1) if level.ndim == 2 else level
    if not level.size or float(level.max()) <= 0.0:
        return samples
    first = int(np.argmax(level > float(level.max()) * 10 ** (-40 / 20)))
    cut = max(0, min(first - int(ONSET_PREROLL_SECONDS * rate), int(MAX_ONSET_TRIM_SECONDS * rate)))
    return samples[cut:]


ROOM_TONE_BELOW_DB = 50.0  # room tone sits this far under the mix's loudness: felt in silences, never heard over speech
ROOM_TONE_BAND_HZ = (60.0, 2000.0)
ROOM_TONE_WARMTH_HZ = 350.0  # rolls off highs (-6 dB/oct) so the tone is warm room air, not hiss


def add_room_tone(samples: np.ndarray, rate: int) -> np.ndarray:
    """``samples`` (frames, 2) over a faint, steady room tone, so no gap drops to digital silence."""
    from scipy import signal

    if np.ndim(samples) != 2 or not len(samples):
        return samples
    loudness = integrated_loudness(samples, rate)
    if loudness is None:
        return samples
    rng = np.random.default_rng(20261029)
    nyq = 0.5 * rate
    band = signal.butter(2, [ROOM_TONE_BAND_HZ[0] / nyq, min(ROOM_TONE_BAND_HZ[1] / nyq, 0.99)],
                         btype="bandpass", output="sos")
    warm = signal.butter(1, min(ROOM_TONE_WARMTH_HZ / nyq, 0.99), btype="lowpass", output="sos")
    sos = np.vstack([band, warm])
    impulse = np.zeros(max(64, int(0.1 * rate)), dtype=np.float64)
    impulse[0] = 1.0
    band_rms = max(float(np.sqrt(np.sum(signal.sosfilt(sos, impulse) ** 2))), 1e-6)
    gain = 10 ** ((loudness - ROOM_TONE_BELOW_DB) / 20) / band_rms
    out = np.array(samples, dtype=np.float32)
    state = np.zeros((sos.shape[0], 2, 2))
    block = 10 * rate
    for start in range(0, len(out), block):
        noise = rng.standard_normal((min(block, len(out) - start), 2))
        filtered, state = signal.sosfilt(sos, noise, axis=0, zi=state)
        out[start:start + len(filtered)] += (filtered * gain).astype(np.float32)
    return out


FAR_VOICE_LOWPASS_HZ = 3500.0  # gentler than a far sound's, so far speech stays intelligible
NEAR_VOICE_WARMTH_HZ = 220.0
NEAR_VOICE_AIR_HZ = 4500.0


def voice_distance(samples: np.ndarray, rate: int, distance: str, *, in_room: bool) -> np.ndarray:
    """What reaches the listener directly from a mono voice ``distance`` ("far" or "near") away.

    A far voice loses its highs and drops about 8 dB. In a room the room's level stays,
    so the voice sounds further away inside it; outside one it gets the few reflections a
    far sound gets. A near voice is about 2 dB closer with close-mic chest warmth and air.
    """
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if distance not in DISTANCE_GAINS or not mono.size:
        return mono
    if distance == "far":
        from scipy import signal

        sos = signal.butter(2, min(FAR_VOICE_LOWPASS_HZ / (0.5 * rate), 0.99), btype="lowpass", output="sos")
        mono = signal.sosfilt(sos, mono).astype(np.float32)
        if not in_room:
            dry = mono.copy()
            for seconds, gain in FAR_REFLECTIONS:
                offset = int(seconds * rate)
                if offset < len(dry):
                    mono[offset:] += dry[:-offset] * gain
    elif distance == "near" and rate > 2 * NEAR_VOICE_WARMTH_HZ:
        from scipy import signal

        nyq = 0.5 * rate
        low = signal.sosfilt(signal.butter(2, min(NEAR_VOICE_WARMTH_HZ / nyq, 0.99), btype="lowpass", output="sos"),
                             mono)
        high = (signal.sosfilt(signal.butter(2, min(NEAR_VOICE_AIR_HZ / nyq, 0.99), btype="highpass", output="sos"),
                               mono) if nyq > NEAR_VOICE_AIR_HZ else 0.0)
        shaped = (mono + 0.45 * low + 0.3 * high).astype(np.float32)
        shaped_rms = float(np.sqrt(np.mean(shaped.astype(np.float64) ** 2)))
        orig_rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
        if shaped_rms > 1e-9:
            mono = (shaped * (orig_rms / shaped_rms)).astype(np.float32)
    return (mono * DISTANCE_GAINS[distance]).astype(np.float32, copy=False)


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
    """Apply frequency-aware sidechain ducking to a looped bed or a one-shot sound track.

    ``duck_env`` is ``speech_duck_gain``'s envelope at ``DUCK_DEPTH_DB``. Beds dip
    ``BED_DUCK_DB`` overall and the full depth in the 1–4 kHz presence band, while low-end
    warmth (< 200 Hz) dips only gently. One-shot effects keep their full impact and
    transients, carving only the 500–3000 Hz vocal formant band slightly while speech is active.
    """
    from scipy import signal

    nyq = 0.5 * rate
    env = duck_env[: len(arr)]
    if bed:
        broad = env ** (BED_DUCK_DB / DUCK_DEPTH_DB)
        scaled = arr * _along(broad, arr)
        if nyq > DUCK_LOW_HZ and len(arr) > 8:
            sos = signal.butter(2, min(DUCK_LOW_HZ / nyq, 0.99), btype="lowpass", output="sos")
            low = signal.sosfilt(sos, arr, axis=0).astype(np.float32)
            warmthlift = (env ** DUCK_LOW_SHARE - broad).astype(np.float32)
            scaled = scaled + low * _along(warmthlift, arr)
        if nyq > PRESENCE_BAND_HZ[1] and len(arr) > 8:
            sos = signal.butter(2, [PRESENCE_BAND_HZ[0] / nyq, PRESENCE_BAND_HZ[1] / nyq],
                                btype="bandpass", output="sos")
            # Causal, so nothing rings out ahead of a bed's entry; in phase at the band's centre.
            presence = signal.sosfilt(sos, arr, axis=0).astype(np.float32)
            scaled = scaled - presence * _along((broad - env).astype(np.float32), arr)
        return scaled
    if nyq > ONE_SHOT_FORMANT_HZ[1] and len(arr) > 8:
        sos = signal.butter(
            2, [ONE_SHOT_FORMANT_HZ[0] / nyq, min(ONE_SHOT_FORMANT_HZ[1] / nyq, 0.99)],
            btype="bandpass", output="sos",
        )
        formant = signal.sosfilt(sos, arr, axis=0).astype(np.float32)
        carve = (1.0 - env ** (ONE_SHOT_DUCK_DB / DUCK_DEPTH_DB)).astype(np.float32)
        return arr - formant * _along(carve, arr)
    return arr


def mix_parallel(tracks: list[dict | tuple], rate: int, *, lead_in: float | None = None) -> Mix:
    """Mix a ``<parallel>`` block's speech and sound tracks.

    Sounds are leveled to the speech. A block with a looped bed opens with the bed alone
    for ``lead_in`` seconds (default ``SCENE_LEAD_IN_SECONDS``); beds fade in, loop to the end
    of the speech, dip under it, and fade out over a track's ``tail`` (default
    ``LOOP_TAIL_SECONDS``). One-shot effects and stingers play out in full. The block
    advances the timeline at the end of its speech (a block without speech: its longest
    sound), so bed and effect tails overlap what follows. Levels are not limited
    here; the finished mix is mastered once.
    """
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

    speech_rms_values = [_speech_rms(t.get("dialogue", t["audio"]), rate) for t in speech_tracks]
    avg_speech_rms = float(np.mean(speech_rms_values)) if speech_rms_values else 0.0

    sounds: list[tuple[np.ndarray, bool]] = []
    played: dict[int, int] = {}
    for track in sound_tracks:
        samples = shape(track["audio"]).copy()
        loop = bool(track.get("loop", False))
        start = max(0, int(track.get("offset", 0))) + (offset if track.get("speech_relative") else 0)
        if loop and speech_tracks:
            samples = _prepare_bed(samples, track, rate, start, speech_end, offset)
        current_rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if samples.size else 0.0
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
    sidechain = np.zeros_like(speech)
    for track in speech_tracks:
        arr = shape(track["audio"])
        speech[offset:offset + len(arr)] += arr
        dry = shape(track.get("dialogue", track["audio"]))
        sidechain[offset:offset + len(dry)] += dry
    # Looped beds dip under speech while keeping low-end warmth; one-shot effects and
    # stingers stay in front, gently carving only the vocal formant band during speech.
    duck = speech_duck_gain(sidechain.mean(axis=1) if stereo else sidechain, rate) if speech_tracks else None
    mixed = speech.copy()
    for arr, bed in sounds:
        mixed[: len(arr)] += _duck_sound(arr, duck, rate, bed=bed) if duck is not None else arr
    advance = speech_end if speech_tracks else max(len(arr) for arr, _bed in sounds)
    return Mix(mixed, advance, offset, tuple(played.get(id(track), 0) for track in normalized))
