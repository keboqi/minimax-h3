"""Rooms a scene is heard in: generated stereo room responses, convolved beside the dry sound.

Each room's response is computed once in numpy: early reflections from a shoebox room
(image sources up to the third order, heard at two ears), with a diffuse indoor tail of
independent noise per channel that decays faster in the highs. Outdoors has only a
quiet ground reflection. Ordinary rooms keep the reflections short and subdued. The
direct sound is left out, so the response is only the room: it is mixed beside the dry
voice, whose level and position stay as they are, and its tail rings on past the take.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import zlib

import numpy as np

SPEED_OF_SOUND = 343.0
EAR_OFFSET = 0.09  # metres from the head's centre to each ear
MAX_ORDER = 3
LOW_SPLIT_HZ, HIGH_SPLIT_HZ = 300.0, 3000.0
LOW_DECAY, HIGH_DECAY = 1.1, 0.5  # each band's decay time as a share of the mid band's
MAX_SECONDS = 3.0


@dataclass(frozen=True)
class Room:
    size: tuple[float, float, float]  # width, depth and height in metres
    rt60: float  # seconds for the mid band to fall 60 dB
    send: float  # the room's level beside the dry sound
    source_distance: float = 1.5  # metres from the listener to the voice
    predelay: float = 0.0  # extra seconds before the first reflection
    open_air: bool = False  # outdoors: only the ground reflects, with no diffuse tail
    low_cut: float = 180.0  # the room's own lows and highs are rolled off so it never muddies speech
    high_cut: float = 7000.0
    early_share: float = 0.85  # ordinary dialogue gets mostly short reflections, very little tail


ROOMS = {
    # Dialogue-first levels: the room suggests the setting without washing out the words.
    "small_room": Room((3.8, 3.2, 2.5), 0.22, 0.055, source_distance=1.2,
                       high_cut=5500.0, early_share=0.92),
    "medium_room": Room((6.5, 5.0, 2.8), 0.38, 0.06, source_distance=1.8, predelay=0.004),
    "large_hall": Room((26.0, 18.0, 11.0), 1.5, 0.16, source_distance=4.0, predelay=0.02,
                       low_cut=180.0, high_cut=5500.0, early_share=0.45),
    "outdoors": Room((60.0, 60.0, 30.0), 0.35, 0.025, source_distance=2.0, open_air=True,
                     early_share=1.0),
}
# Places that are a sound of their own rather than a real room; their vocal effects make them.
STYLIZED_ROOMS = ("underwater", "dream_sequence")
SCENE_ROOMS = (*ROOMS, *STYLIZED_ROOMS)

# Procedural stereo spaces for vocal effects (kept out of ``ROOMS`` / ``SCENE_ROOMS`` so scene room
# selection and ``room_wet`` routing remain strictly for real architectural rooms).
EFFECT_SPACES = {
    "stadium": Room((46.0, 34.0, 18.0), 1.9, 0.28, source_distance=6.0, predelay=0.045,
                    low_cut=260.0, high_cut=4200.0, early_share=0.25),
    "cavern": Room((34.0, 24.0, 16.0), 2.1, 0.24, source_distance=5.0, predelay=0.032,
                   low_cut=110.0, high_cut=4500.0, early_share=0.35),
    "ethereal": Room((28.0, 22.0, 14.0), 2.2, 0.28, source_distance=3.8, predelay=0.028,
                     low_cut=220.0, high_cut=6500.0, early_share=0.22),
    "dark_short": Room((8.0, 6.0, 4.0), 0.65, 0.18, source_distance=2.0, predelay=0.010,
                       low_cut=120.0, high_cut=3200.0, early_share=0.65),
    "sparkle": Room((7.0, 5.0, 4.0), 0.55, 0.20, source_distance=1.6, predelay=0.012,
                    low_cut=320.0, high_cut=9000.0, early_share=0.55),
    "submerged": Room((12.0, 10.0, 6.0), 0.85, 0.26, source_distance=2.2, predelay=0.015,
                      low_cut=90.0, high_cut=950.0, early_share=0.35),
}

# Higher-order early reflections lose air/wall highs progressively (1st order stays crisp).
_EARLY_ORDER_LP_HZ = {2: 6500.0, 3: 3800.0}


def scene_room_name(value: str) -> str:
    """The scene room ``value`` names (``reverb_`` prefixes and spaces allowed), or "" for none."""
    name = "_".join(str(value or "").strip().lower().replace("-", " ").split())
    name = name.removeprefix("reverb_")
    return name if name in SCENE_ROOMS else ""


def _image(index: int, source: float, length: float) -> float:
    """The image of ``source`` after ``index`` reflections along a wall pair ``length`` apart."""
    return index * length + (source if index % 2 == 0 else length - source)


def _early(room: Room, rate: int, position: float = 0.0) -> tuple[np.ndarray, float]:
    """(early reflections at both ears, mixing time in seconds), times relative to the direct sound."""
    from scipy import signal

    width, depth, height = room.size
    listener = np.array([width / 2, depth * 0.35, min(1.6, height - 0.3)])
    lateral = float(np.clip(position, -1.0, 1.0)) * min(room.source_distance * 0.7, width * 0.35)
    source = np.array([float(np.clip(listener[0] + lateral, 0.25, width - 0.25)),
                       listener[1] + min(room.source_distance, depth * 0.6), listener[2]])
    volume = width * depth * height
    surface = 2 * (width * depth + width * height + depth * height)
    if room.open_air:
        order = 1
        walls, floor = 1.0, 0.75
    else:
        order = MAX_ORDER
        alpha = float(np.clip(0.161 * volume / (surface * room.rt60), 0.05, 0.95))  # Sabine
        walls = floor = float(np.sqrt(1 - alpha))
    direct = float(np.linalg.norm(source - listener))
    taps = []
    for nx in range(-order, order + 1):
        for ny in range(-order, order + 1):
            for nz in range(-order, order + 1):
                reflections = abs(nx) + abs(ny) + abs(nz)
                if not 0 < reflections <= order:
                    continue
                # Open air has a ground reflection, no imaginary walls or ceiling.
                if room.open_air and (nx != 0 or ny != 0 or nz != -1):
                    continue
                image = np.array([_image(nx, source[0], width), _image(ny, source[1], depth),
                                  _image(nz, source[2], height)])
                gain = walls ** (abs(nx) + abs(ny)) * floor ** abs(nz)
                taps.append((image, gain, reflections))
    longest = max(np.linalg.norm(image - listener) for image, _gain, _ord in taps) + EAR_OFFSET
    length = int((longest - direct) / SPEED_OF_SOUND * rate) + 4
    by_order = {ord_num: np.zeros((length, 2), dtype=np.float64) for ord_num in range(1, order + 1)}
    for image, gain, reflections in taps:
        toward = image - listener
        side = toward[0] / max(np.linalg.norm(toward), 1e-6)  # +1: from the right
        bucket = by_order[reflections]
        for channel, sign in ((0, -1.0), (1, 1.0)):
            ear = listener + np.array([sign * EAR_OFFSET, 0.0, 0.0])
            distance = float(np.linalg.norm(image - ear))
            # The head shadows a reflection arriving from the other side.
            shadow = 0.65 + 0.35 * (1 + sign * side) / 2
            amp = gain * shadow / max(distance, 0.5)
            delay = max(0, int(round((distance - direct) / SPEED_OF_SOUND * rate)))
            if delay < length:
                bucket[delay, channel] += amp
    early = by_order[1]
    nyq = 0.5 * rate
    for ord_num in range(2, order + 1):
        layer = by_order[ord_num]
        cutoff = _EARLY_ORDER_LP_HZ.get(ord_num)
        if cutoff is not None and nyq > cutoff:
            sos = signal.butter(1, min(cutoff / nyq, 0.99), btype="lowpass", output="sos")
            layer = signal.sosfilt(sos, layer, axis=0)
        early = early + layer
    mixing = float(np.clip(3 * 4 * volume / surface / SPEED_OF_SOUND, 0.012, 0.09))
    return early, mixing


@lru_cache(maxsize=64)
def _late_cached(room_rt60: float, rate: int, mixing_ms: int, length: int, seed: int) -> np.ndarray:
    """Position-independent diffuse tail cached by room acoustics and sample rate."""
    from scipy import signal

    rng = np.random.default_rng(seed)
    t = np.arange(length) / rate
    mixing = max(mixing_ms / 1000.0, 1e-3)
    low, high = LOW_SPLIT_HZ / (0.5 * rate), min(HIGH_SPLIT_HZ / (0.5 * rate), 0.99)
    # Each band is its own noise, so the bands never cancel where they meet.
    bands = ((signal.butter(4, low, btype="lowpass", output="sos"), LOW_DECAY),
             (signal.butter(2, [low, high], btype="bandpass", output="sos"), 1.0),
             (signal.butter(4, high, btype="highpass", output="sos"), HIGH_DECAY))
    onset = np.clip(t / mixing, 0.0, 1.0)
    build = 0.5 - 0.5 * np.cos(np.pi * onset)
    tail = np.zeros((length, 2), dtype=np.float64)
    for channel in range(2):
        for sos, share in bands:
            band = signal.sosfilt(sos, rng.standard_normal(length))
            tail[:, channel] += band * np.exp(-6.9078 * t / (room_rt60 * share))
        tail[:, channel] *= build
    tail.setflags(write=False)
    return tail


def _late(room: Room, rate: int, mixing: float, length: int, seed: int) -> np.ndarray:
    """A diffuse tail, independent per channel, building up until ``mixing`` seconds."""
    return _late_cached(room.rt60, rate, max(1, int(round(mixing * 1000.0))), length, seed)


def _build_response(room: Room, name: str, rate: int, position: float) -> np.ndarray:
    from scipy import signal

    early, mixing = _early(room, rate, position)
    # Leave the reflection's bandpass time to settle even when there is no diffuse tail.
    length = (len(early) + int(0.02 * rate) if room.open_air else
              min(int((mixing + 1.2 * room.rt60 * LOW_DECAY) * rate), int(MAX_SECONDS * rate)))
    length = max(length, len(early))
    late = (np.zeros((length, 2), dtype=np.float64) if room.open_air else
            _late(room, rate, mixing, length, zlib.crc32(name.encode())))
    early = np.pad(early, ((0, length - len(early)), (0, 0)))
    share = room.early_share

    def unit(part):
        energy = float(np.sum(part ** 2)) / 2
        return part / np.sqrt(energy) if energy > 0 else part

    response = np.sqrt(share) * unit(early) + np.sqrt(1 - share) * unit(late)
    nyq = 0.5 * rate
    low_norm = min(max(room.low_cut / nyq, 1e-4), 0.95)
    high_norm = min(max(room.high_cut / nyq, low_norm + 0.01), 0.99)
    band = signal.butter(2, [low_norm, high_norm], btype="bandpass", output="sos")
    response = unit(signal.sosfilt(band, response, axis=0))
    response = np.pad(response, ((int(room.predelay * rate), 0), (0, 0)))
    response = response.astype(np.float32)
    response.setflags(write=False)
    return response


@lru_cache(maxsize=256)
def room_response(name: str, rate: int, position: float = 0.0) -> np.ndarray:
    """``name``'s stereo response at ``rate``, (frames, 2) float32 with unit energy per channel."""
    return _build_response(ROOMS[name], name, rate, position)


@lru_cache(maxsize=64)
def effect_space_response(name: str, rate: int) -> np.ndarray:
    """Stereo convolution IR for a procedural vocal-effect space (see ``EFFECT_SPACES``)."""
    return _build_response(EFFECT_SPACES[name], f"fx:{name}", rate, 0.0)


def quantize_position(position: float) -> float:
    """Quantize stage position to 0.05 steps (41 slots) to avoid IR cache thrashing."""
    clamped = float(np.clip(position, -1.0, 1.0))
    return round(clamped * 20.0) / 20.0


def room_wet(samples: np.ndarray, rate: int, name: str, *, send: float = 1.0,
             position: float = 0.0) -> np.ndarray:
    """The room ``name`` adds to a mono sound: stereo, as long as the sound plus the room's tail.

    ``send`` scales the room's own level, as ``near`` voices take less of it; ``position``
    places the source across the room (-1 left to 1 right) so early reflections match its stage.
    """
    from scipy import signal

    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if not mono.size or name not in ROOMS:
        return np.zeros((len(mono), 2), dtype=np.float32)
    placed = quantize_position(position)
    response = room_response(name, rate, placed)
    wet = np.stack([signal.oaconvolve(mono, response[:, channel]) for channel in range(2)], axis=1)
    return (wet * (ROOMS[name].send * send)).astype(np.float32, copy=False)


def effect_space_wet(samples: np.ndarray, rate: int, space: str, *, send: float = 1.0) -> np.ndarray:
    """Convolve mono or stereo ``samples`` with a procedural effect space IR, returning stereo with tail."""
    from scipy import signal

    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0 or space not in EFFECT_SPACES or rate <= 0:
        frames = len(arr) if arr.ndim >= 1 else 0
        return np.zeros((frames, 2), dtype=np.float32)
    response = effect_space_response(space, rate)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        # True stereo feed (L->L, R->R with gentle cross-feed so spatial cues breathe smoothly).
        left_in = 0.8 * arr[:, 0] + 0.2 * arr[:, 1]
        right_in = 0.8 * arr[:, 1] + 0.2 * arr[:, 0]
        wet = np.stack([
            signal.oaconvolve(left_in, response[:, 0]),
            signal.oaconvolve(right_in, response[:, 1]),
        ], axis=1)
    else:
        mono = arr.reshape(-1)
        wet = np.stack([signal.oaconvolve(mono, response[:, channel]) for channel in range(2)], axis=1)
    return (wet * (EFFECT_SPACES[space].send * send)).astype(np.float32, copy=False)
