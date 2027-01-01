"""AST audio rendering, room/effect routing, cast leveling, and mastering for Soundstage.

Extracted from :mod:`.generate` so speech synthesis/orchestration stays separate from
CPU DSP mixing, spatialization, and export. All helpers remain importable via ``generate``
for backward compatibility.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
import uuid

import numpy as np

from h3_app.errors import H3Error
from h3_app.soundstage.results import CHARACTER_POSITIONS, dialogue_activity_path, is_narrator, lossless_master_path

from . import audio, rooms, speaker_effects
from .cue_timing import insert_holds, resolve_anchor
from .planner import Chunk, expected_seconds
from .speaker_effects import (
    DEVICE_EFFECTS,
    DISTANCE_TAGS,
    OWN_SPACE_EFFECTS,
    ROOM_EFFECT_ROOMS,
    SCENE_ROOM_EFFECTS,
    SPACE_EFFECTS,
    render_speaker_effects,
    room_send_scale,
)
from .tree import (
    ParallelNode,
    PauseNode,
    SequentialNode,
    SoundNode,
    SpeechNode,
    TreeNode,
    is_sound_only_node,
    iter_speech_nodes,
)

# Backward-compatible aliases derived from the single EffectSpec source of truth.
ROOM_EFFECTS = SCENE_ROOM_EFFECTS
NEAR_ROOM_SEND = 0.6
# Speakers' takes are brought this close to the cast's typical level, never by more.
MAX_SPEAKER_GAIN_DB = 6.0

# Where things play in a render, in samples: a chunk's (start, end, its lines' (start, end) inside
# the take) keyed by chunk index, and a sound cue's (start, end, metadata) keyed ("sound", id).
Spans = dict[int | tuple[str, int], tuple[int, int, list[tuple[int, int]] | dict]]


def tidied_take_samples(take) -> np.ndarray:
    """Return ``audio.tidy_take(take.samples, take.rate)``, cached in-memory on ``take``."""
    cached = getattr(take, "_tidied_samples", None)
    if cached is not None and getattr(take, "_tidied_source_id", None) == id(take.samples):
        return cached
    from h3_app.audio.zonos3_script import has_zonos3_pause_tags

    if getattr(take, "preserve_waveform", False):
        return take.samples
    chunk_text = getattr(getattr(take, "chunk", None), "text", "") or ""
    tidied = audio.tidy_take(
        take.samples,
        take.rate,
        shorten_internal_pauses=not has_zonos3_pause_tags(chunk_text),
    )
    try:
        take._tidied_samples = tidied
        take._tidied_source_id = id(take.samples)
    except Exception:
        pass
    return tidied


def _weighted_median(values: list[float], weights: list[float]) -> float:
    """Duration-weighted median so an isolated shout or whisper cannot skew a speaker's baseline."""
    order = np.argsort(values)
    sorted_vals = np.asarray(values, dtype=np.float64)[order]
    sorted_w = np.asarray(weights, dtype=np.float64)[order]
    total = float(sorted_w.sum())
    if total <= 0.0:
        return float(np.median(sorted_vals))
    cum = np.cumsum(sorted_w)
    idx = int(np.searchsorted(cum, 0.5 * total))
    return float(sorted_vals[min(idx, len(sorted_vals) - 1)])


def speaker_gains(takes: dict[int, Any]) -> dict[str, float]:
    """A gain per speaker that evens out how loud each voice clip makes its lines.

    Measures BS.1770 K-weighted active loudness on tidied takes and aggregates each speaker's
    baseline via a voiced-duration-weighted median (immune to isolated shouts, whispers, or
    leading silence), capped at ``MAX_SPEAKER_GAIN_DB``.
    """
    per_speaker: dict[str, tuple[list[float], list[float]]] = {}
    for take in takes.values():
        tidied = tidied_take_samples(take)
        level, voiced_samples = audio.k_weighted_active_db(tidied, take.rate)
        if level is not None and voiced_samples > 0:
            vals, weights = per_speaker.setdefault(take.chunk.speaker, ([], []))
            vals.append(level)
            weights.append(float(voiced_samples) / max(take.rate, 1))
    levels = {speaker: _weighted_median(vals, weights) for speaker, (vals, weights) in per_speaker.items()}
    if len(levels) < 2:
        return {}
    target = float(np.median(list(levels.values())))
    return {
        speaker: float(10.0 ** (np.clip(target - level, -MAX_SPEAKER_GAIN_DB, MAX_SPEAKER_GAIN_DB) / 20.0))
        for speaker, level in levels.items()
    }


def speaker_positions(chunks: list[Chunk]) -> dict[str, float]:
    """Where each speaker stands in the stereo image.

    The narrator is centred and close; with two or more characters they spread gently
    to both sides, alternating, so a conversation is heard across the scene. A lone
    voice or a single character stays centred.
    """
    characters = [speaker for speaker in dict.fromkeys(chunk.speaker for chunk in chunks)
                  if not is_narrator(speaker)]
    if len(characters) < 2:
        return {}
    return {speaker: CHARACTER_POSITIONS[index % len(CHARACTER_POSITIONS)]
            for index, speaker in enumerate(characters)}


def reference_speech_rms(takes: dict[int, Any], gains: dict[str, float]) -> float:
    """Typical leveled voiced speech RMS across takes, used to balance sequential sound cues."""
    values: list[float] = []
    for take in takes.values():
        tidied = tidied_take_samples(take)
        lvl = audio.active_level_db(tidied, take.rate)
        if lvl is not None:
            gain = gains.get(take.chunk.speaker, 1.0)
            values.append(float(10.0 ** (lvl / 20.0)) * gain)
    return float(np.median(values)) if values else 0.0


@dataclass
class RenderContext:
    node_chunks: dict[int, list[Chunk]]
    takes: dict[int, Any]
    sound_clips: dict[str, Path]
    rate: int
    decoded: dict[Path, np.ndarray]
    gains: dict[str, float]
    positions: dict[str, float]
    room: str | None = None        # enclosing scene's room or place effect, heard by its one-shot sounds
    scene_room: str | None = None  # enclosing scene's ``room``, heard by its in-world voices too
    placements: dict[int, float] = field(default_factory=dict)  # each chunk's stereo position, as mixed
    words: dict[int, list[list[tuple[str, int, int]]]] = field(default_factory=dict)  # samples inside the take
    dialogue_rms: dict[int, np.ndarray] = field(default_factory=dict)  # compact 100 Hz clean-speech RMS sidechain
    holds: tuple[tuple[int, str, float], ...] = ()
    held: set = field(default_factory=set)
    bed_cursors: dict[str, int] = field(default_factory=dict)
    ref_speech_rms: float = 0.0    # leveled voiced speech RMS so sequential SFX balance like parallel SFX


def _apply_effects_dispatch(samples: np.ndarray, rate: int, effects: tuple[str, ...], *, in_room: bool):
    """Use stereo/tailed ``render_speaker_effects``, while honoring test monkeypatches on ``generate.apply_speaker_effects``."""
    from . import generate

    patched = getattr(generate, "apply_speaker_effects", None)
    if patched is not None and patched is not speaker_effects.apply_speaker_effects:
        out = np.asarray(patched(samples, rate, effects, in_room=in_room), dtype=np.float32)
        return speaker_effects.EffectRender(out, len(out), out.ndim == 2)
    return render_speaker_effects(samples, rate, effects, in_room=in_room)


def _decoded_sound(clip_path: Path, rate: int, decoded: dict[Path, np.ndarray]) -> np.ndarray:
    """Decode each clip once per render; a cue repeated in the script reuses its samples."""
    if clip_path not in decoded:
        decoded[clip_path] = audio.load_audio_file(clip_path, rate, stereo=True)
    return decoded[clip_path]


def _sound_clip(node: SoundNode, sound_clips: dict[str, Path]) -> Path | None:
    name_key = (node.name or "").strip().casefold()
    desc_key = (node.description or "").strip().casefold()
    return sound_clips.get(name_key) or sound_clips.get(desc_key)


def placed_sound(node: SoundNode, ctx: RenderContext) -> np.ndarray:
    """A sound cue's stereo clip at its position, distance, and enclosing room acoustics."""
    clip_path = _sound_clip(node, ctx.sound_clips)
    if clip_path is None:
        raise H3Error(f'Missing sound clip for "{node.name or node.description}".')
    samples = _decoded_sound(clip_path, ctx.rate, ctx.decoded)
    if not node.loop:  # a one-shot starts on its first sound, not on the clip's dead air
        samples = audio.trim_onset(samples, ctx.rate)
    if node.pan is not None or node.distance:
        samples = audio.place_sound(samples, ctx.rate, node.pan, node.distance)
    # A one-shot happens in the scene's room, as its voices do; beds are that room already.
    in_world = node.perspective not in {"editorial", "subjective"}
    if ctx.room in rooms.ROOMS and not node.loop and in_world:
        sound_pos = sum(node.pan) / 2 if node.pan is not None else 0.0
        wet = rooms.room_wet(samples.mean(axis=1), ctx.rate, ctx.room, position=sound_pos)
        placed = np.zeros((len(wet), samples.shape[1]), dtype=np.float32)
        placed[: len(samples)] = samples
        samples = placed + wet  # the room rings on past the clip
    elif ctx.room and not node.loop and in_world:
        from . import generate

        patched = getattr(generate, "apply_speaker_effects", None)
        if patched is not None and patched is not speaker_effects.apply_speaker_effects:
            samples = np.stack([
                patched(samples[:, channel], ctx.rate, (ctx.room,))[: len(samples)]
                for channel in range(samples.shape[1])
            ], axis=1)
        else:
            fx = render_speaker_effects(samples, ctx.rate, (ctx.room,), speech=False)
            samples = audio.as_stereo(fx.audio)
    return samples


def scene_room(node: TreeNode, ctx: RenderContext) -> str | None:
    """The room of the scene ``node`` holds: its ``room``, else the one place its voices agree on."""
    if getattr(node, "room", ""):
        return node.room
    places = {
        ROOM_EFFECT_ROOMS.get(effect, effect)
        for speech in iter_speech_nodes(node)
        for chunk in ctx.node_chunks.get(id(speech), [])
        for effect in chunk.speaker_effects
        if effect in ROOM_EFFECTS
    }
    return places.pop() if len(places) == 1 else None


def _split_voice_effects_and_room(chunk: Chunk, ctx: RenderContext) -> tuple[tuple[str, ...], str | None, str]:
    """Resolve ``(dsp_effects, external_room, distance)`` honoring written room/device order.

    If a line places a real room *before* a remote/bypassing device (e.g.
    ``<reverb_large_hall><phone_call>``), the room stays inside ``dsp_effects`` so it is heard
    *through* the phone rather than putting the phone speaker inside a stereo hall. Otherwise an
    explicit room tag (or the enclosing scene room for an in-world voice) renders in stereo
    with its full tail beside the direct voice.
    """
    raw = tuple(str(e).lower() for e in chunk.speaker_effects)
    distance = next((e for e in raw if e in DISTANCE_TAGS), "")
    non_dist = [e for e in raw if e not in DISTANCE_TAGS]

    own_rooms = [(i, e) for i, e in enumerate(non_dist) if e in ROOM_EFFECT_ROOMS]
    bypass_devices = [i for i, e in enumerate(non_dist) if e in DEVICE_EFFECTS and e in OWN_SPACE_EFFECTS]

    if own_rooms:
        last_room_idx, last_room_tag = own_rooms[-1]
        if bypass_devices and max(bypass_devices) > last_room_idx:
            # Room before remote device: execute strictly in written order inside render_speaker_effects.
            return tuple(non_dist), None, distance
        dsp = tuple(e for e in non_dist if e not in ROOM_EFFECT_ROOMS)
        return dsp, ROOM_EFFECT_ROOMS[last_room_tag], distance

    # No explicit room tag on this line: inherit enclosing scene_room if in-world.
    dsp = tuple(non_dist)
    if ctx.scene_room is None or is_narrator(chunk.speaker) or any(e in OWN_SPACE_EFFECTS for e in non_dist):
        return dsp, None, distance
    if ctx.scene_room in rooms.STYLIZED_ROOMS:
        return tuple(dict.fromkeys((*dsp, ctx.scene_room))), None, distance
    return dsp, ctx.scene_room, distance


def voice_room(chunk: Chunk, ctx: RenderContext) -> str | None:
    """The external stereo room a line is heard in, or None if dry/internal/device."""
    _dsp, ext_room, _dist = _split_voice_effects_and_room(chunk, ctx)
    return ext_room


def _edge_texts(node: TreeNode, ctx: RenderContext) -> tuple[str, str, str, str] | None:
    """(first speaker, first text, last speaker, last text) of the speech in ``node``."""
    chunks = [chunk for speech in iter_speech_nodes(node) for chunk in ctx.node_chunks.get(id(speech), [])]
    if not chunks:
        return None
    return chunks[0].speaker, chunks[0].text, chunks[-1].speaker, chunks[-1].text


def _sound_span(node: SoundNode, length: int) -> tuple[tuple[str, int], tuple[int, int, dict]]:
    """A ``spans`` entry for a sound cue playing ``length`` samples from where its block starts."""
    gain = round(float(node.volume * audio.distance_gain(node.distance)), 3)
    info = {"name": node.name or node.description, "description": node.description, "loop": node.loop,
            **({"volume": gain} if gain != 1.0 else {})}
    return ("sound", id(node)), (0, length, info)


def _merge_rms_envelopes(placed_rms: list[tuple[int, np.ndarray]], total_samples: int, rate: int) -> np.ndarray:
    """Combine child 100 Hz RMS sidechains by power summation at sample offsets."""
    frame = max(1, int(rate * audio.DUCK_FRAME_SECONDS))
    total_frames = -(-total_samples // frame)
    if total_frames <= 0:
        return np.zeros(0, dtype=np.float32)
    sq = np.zeros(total_frames, dtype=np.float64)
    for start_sample, env in placed_rms:
        if env is None or not len(env):
            continue
        f0 = max(0, start_sample // frame)
        f1 = min(total_frames, f0 + len(env))
        if f1 > f0:
            sq[f0:f1] += np.asarray(env[: f1 - f0], dtype=np.float64) ** 2
    return np.sqrt(sq).astype(np.float32)


def _place_reactions(node: ParallelNode, tracks: list[dict], track_spans: list[Spans | None], rate: int) -> None:
    """Place short replies in a measured pause of the principal dialogue, keeping timing metadata synced."""
    principal_track = next(
        (t for child, t in zip(node.children, tracks)
         if not getattr(child, "reaction", False) and (t.get("dialogue_rms") is not None or not t.get("is_sound", False))),
        None,
    )
    if principal_track is None:
        return
    p_len = int(principal_track.get("advance", len(principal_track["audio"])))
    if p_len <= 0:
        return
    rms_env = principal_track.get("dialogue_rms")
    if rms_env is not None and len(rms_env):
        peak = float(np.max(rms_env))
        thresh = max(10.0 ** (-75.0 / 20.0), min(10.0 ** (audio.SILENCE_DBFS / 20.0), peak * 10.0 ** (-30.0 / 20.0)))
        silent = rms_env < thresh
        gaps = [(a, b) for a, b in audio._runs(silent) if a > 0 and b < len(silent)]
        gap = max(gaps, key=lambda ab: ab[1] - ab[0]) if gaps else None
        entry = int(gap[0] * audio.DUCK_FRAME_SECONDS * rate) if gap else int(p_len * 0.6)
        in_gap = gap is not None and (gap[1] - gap[0]) * audio.DUCK_FRAME_SECONDS >= 0.15
    else:
        arr = principal_track["audio"]
        mono = arr.mean(axis=1) if arr.ndim == 2 else arr
        silent = audio._silent_frames(mono, rate)
        gaps = [(a, b) for a, b in audio._runs(silent) if a > 0 and b < len(silent)]
        gap = max(gaps, key=lambda ab: ab[1] - ab[0]) if gaps else None
        entry = int(gap[0] * audio.FRAME_SECONDS * rate) if gap else int(p_len * 0.6)
        in_gap = gap is not None
    frame = max(1, int(rate * audio.DUCK_FRAME_SECONDS))
    entry_frames = entry // frame
    for child, track, own in zip(node.children, tracks, track_spans):
        if not getattr(child, "reaction", False):
            continue
        # Gently tuck an overlapping reaction when no true silence gap exists so both voices read clearly.
        scale = np.float32(1.0 if in_gap else 0.84)
        arr = track.get("audio")
        if arr is not None:
            shifted = arr * scale if scale != 1.0 else arr
            track["audio"] = np.concatenate((np.zeros((entry, *shifted.shape[1:]), dtype=np.float32), shifted))
        if track.get("dialogue_rms") is not None:
            r_env = np.asarray(track["dialogue_rms"], dtype=np.float32) * scale
            track["dialogue_rms"] = np.concatenate((np.zeros(entry_frames, dtype=np.float32), r_env))
        track["advance"] += entry
        if own:
            for key, (a, b, info) in list(own.items()):
                own[key] = (a + entry, b + entry, info)


def _render_speech(node: SpeechNode, ctx: RenderContext, spans: Spans | None) -> tuple[np.ndarray, int]:
    rate = ctx.rate
    chunks = ctx.node_chunks.get(id(node), [])
    rendered_turns: list[tuple[str, np.ndarray, str]] = []  # stereo, placed core speech (length = advance)
    line_offsets: list[list[tuple[int, int]]] = []
    take_tails: list[list[tuple[int, np.ndarray]]] = []  # per take: [(relative_offset, stereo_tail), ...]

    for chunk in chunks:
        take = ctx.takes[chunk.index]
        tidied = tidied_take_samples(take)
        tidied = audio.resample_audio(tidied, take.rate, rate)
        if not getattr(take, "preserve_waveform", False):
            tidied = audio.condition_speech_take(tidied, rate)
        gain = ctx.gains.get(chunk.speaker, 1.0)
        if gain != 1.0:
            tidied = (tidied * np.float32(gain)).astype(np.float32, copy=False)
        # Lines are found before effects, whose filtering can blur the pauses between them.
        lines = audio.line_bounds(tidied, rate, [max(expected_seconds(line), 0.3)
                                                 for line in chunk.lines or (chunk.text,)])
        if take.line_bounds is not None:
            lines = [(round(start * rate / take.rate), round(end * rate / take.rate))
                     for start, end in take.line_bounds]
        words = [[(text, round(start * rate), round(end * rate)) for text, start, end in line]
                 for line in take.line_words] if take.line_words is not None else None
        tidied, lines, words, inserted = insert_holds(
            tidied, rate, lines, words, chunk.lines or (chunk.text,), ctx.holds, ctx.held)
        take.alignment_holds = [(at / rate, duration / rate) for at, duration in inserted]
        held_length = len(tidied)

        effects, ext_room, distance = _split_voice_effects_and_room(chunk, ctx)
        fx_audio: np.ndarray = tidied
        fx_advance = len(tidied)
        fx_stereo = False
        if effects:
            dry_len = len(tidied)
            fx_res = _apply_effects_dispatch(tidied, rate, effects, in_room=ext_room is not None)
            fx_audio, fx_advance, fx_stereo = fx_res.audio, fx_res.advance, fx_res.stereo
            if dry_len and fx_advance != dry_len:
                lines = [(start * fx_advance // dry_len, end * fx_advance // dry_len) for start, end in lines]
                if words is not None:
                    words = [[(text, start * fx_advance // dry_len, end * fx_advance // dry_len)
                              for text, start, end in line] for line in words]
        if words is not None:
            ctx.words[chunk.index] = words
        take.alignment_scale = fx_advance / held_length if held_length else 1.0
        position = ctx.positions.get(chunk.speaker, 0.0)
        ctx.placements[chunk.index] = position

        core = fx_audio[:fx_advance]
        fx_tail = fx_audio[fx_advance:] if len(fx_audio) > fx_advance else None
        tails_here: list[tuple[int, np.ndarray]] = []

        # The room hears the voice at its stage position; distance & intimate_whisper scale the room send.
        if ext_room:
            send = room_send_scale(chunk.speaker_effects)
            room_input = fx_audio.mean(axis=1) if fx_stereo else fx_audio
            wet = rooms.room_wet(room_input, rate, ext_room, send=send, position=position)
            tails_here.append((0, wet))

        spaced = ext_room is not None or any(effect in SPACE_EFFECTS for effect in effects)
        if distance:
            # Apply distance EQ/gain; outside a room, give <far> voices stereo alternating air reflections.
            if distance == "far" and not spaced:
                placed_core = audio.pan_stereo(core, position, rate) if fx_stereo else audio.pan_mono(core, position, rate)
                placed_core = audio.voice_distance(placed_core, rate, distance, in_room=False)
            else:
                core_d = audio.voice_distance(core, rate, distance, in_room=spaced)
                placed_core = audio.pan_stereo(core_d, position, rate) if fx_stereo else audio.pan_mono(core_d, position, rate)
            if fx_tail is not None and len(fx_tail):
                tail_d = audio.voice_distance(fx_tail, rate, distance, in_room=True)
                placed_tail = audio.pan_stereo(tail_d, position, rate) if fx_stereo else audio.pan_mono(tail_d, position, rate)
                tails_here.append((fx_advance, placed_tail))
        else:
            placed_core = audio.pan_stereo(core, position, rate) if fx_stereo else audio.pan_mono(core, position, rate)
            if fx_tail is not None and len(fx_tail):
                placed_tail = audio.pan_stereo(fx_tail, position, rate) if fx_stereo else audio.pan_mono(fx_tail, position, rate)
                tails_here.append((fx_advance, placed_tail))

        rendered_turns.append((chunk.speaker, placed_core, chunk.text))
        line_offsets.append(lines)
        take_tails.append(tails_here)

    offsets: list[tuple[int, int]] = []
    joined = audio.join_takes(rendered_turns, rate, offsets, line_offsets)
    ctx.dialogue_rms[id(node)] = audio.frame_rms_envelope(joined, rate)
    advance = len(joined)

    # A barged-in-on take's room and effect tails sink smoothly alongside its voice.
    for (start, end), (barge_in, _next_end), tails_here in zip(offsets, offsets[1:], take_tails):
        if barge_in < end and tails_here:
            for rel_off, wet in tails_here:
                cut_at = barge_in - (start + rel_off)
                if cut_at < len(wet):
                    if cut_at >= 0:
                        audio.yield_tail(wet, cut_at, end - barge_in)
                    else:
                        # Tail begins after barge-in already started: hold at the yielded floor.
                        wet *= np.float32(10.0 ** (-audio.CUT_OFF_TAIL_DB / 20.0))

    all_tails = [(start + rel_off, wet) for (start, _end), tails_here in zip(offsets, take_tails) for rel_off, wet in tails_here]
    if all_tails:
        total_len = max(advance, *(t_start + len(wet) for t_start, wet in all_tails))
        out = np.zeros((total_len, 2), dtype=np.float32)
        out[:advance] = joined
        for t_start, wet in all_tails:
            out[t_start:t_start + len(wet)] += wet
        joined = out

    if spans is not None:
        spans.update((chunk.index, (*offset, lines))
                     for chunk, offset, lines in zip(chunks, offsets, line_offsets))
    return joined, advance


def _render_sound(node: SoundNode, ctx: RenderContext, spans: Spans | None) -> tuple[np.ndarray, int]:
    rate = ctx.rate
    samples = placed_sound(node, ctx)
    # Level sequential SFX against speech just like parallel SFX, so when="before" matches when="with".
    if ctx.ref_speech_rms > 0.0 and samples.size:
        cur_rms = (
            float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
            if node.loop
            else audio.active_rms(samples, rate)
        )
        if cur_rms > 1e-7:
            samples = (samples * np.float32(min(ctx.ref_speech_rms * 0.7 / cur_rms, 2.0))).astype(np.float32, copy=False)
    samples = audio.apply_gain_envelope(samples, node.envelope)
    volume = node.volume * audio.distance_gain(node.distance)
    if volume != 1.0:
        samples = (samples * np.float32(volume)).astype(np.float32, copy=False)
    sound_pos = rooms.quantize_position(sum(node.pan) / 2) if node.pan is not None else 0.0
    tail_extra = (
        len(rooms.room_response(ctx.room, rate, sound_pos)) - 1
        if ctx.room in rooms.ROOMS and not node.loop
        and node.perspective not in {"editorial", "subjective"} and len(samples)
        else 0
    )
    advance = max(0, len(samples) - tail_extra)
    if spans is not None:
        spans.update([_sound_span(node, advance)])
    return samples, advance


def _render_sequential(node: SequentialNode, ctx: RenderContext, spans: Spans | None) -> tuple[np.ndarray, int]:
    rate = ctx.rate
    placed: list[tuple[int, np.ndarray]] = []
    dry_rms_placed: list[tuple[int, np.ndarray]] = []
    cursor, previous = 0, None  # previous: last speech before this child, with no pause or sound between
    floor = 0  # earliest an overlap may start what follows
    spoken = None  # last speech-bearing child: (index in placed, start, spoken advance)
    for child in node.children:
        if isinstance(child, PauseNode) and child.seconds < 0:
            if placed:
                cursor = max(cursor + int(round(child.seconds * rate)), floor)
            previous = None
            continue
        child_spans: Spans = {}
        seg, advance = _render(child, ctx, child_spans)
        if seg.size == 0:
            continue
        edges = None if isinstance(child, PauseNode) or is_sound_only_node(child) else _edge_texts(child, ctx)
        if edges is not None and previous is not None:
            narrator = is_narrator(previous[0]) or is_narrator(edges[0])
            gap = int(rate * audio.turn_gap(previous[1], edges[1], previous[0] == edges[0],
                                            narrator_turn=narrator))
            cursor = max(cursor + gap, floor)
        if edges is not None and spoken is not None and cursor < spoken[1] + spoken[2]:
            # Barged in on: interrupted lines (including locally wrapped parallel speech) and room tails yield.
            index, start, length = spoken
            interrupted = placed[index][1].copy()
            audio.yield_tail(interrupted, cursor - start, start + length - cursor)
            placed[index] = (start, interrupted)
        child_has_speech = any(isinstance(k, int) for k in child_spans)
        spoken = (len(placed), cursor, advance) if child_has_speech else None
        placed.append((cursor, seg))
        child_rms = ctx.dialogue_rms.pop(id(child), None)
        if child_rms is not None:
            dry_rms_placed.append((cursor, child_rms))
        floor = cursor + advance // 2
        speech = [(start + lines[-1][0], start + lines[-1][1]) if lines else (start, end)
                  for key, (start, end, lines) in child_spans.items() if isinstance(key, int)]
        if speech:
            first, last = max(speech, key=lambda bounds: (bounds[1], bounds[0]))
            floor = cursor + first + (last - first) // 2
        if spans is not None:
            spans.update((index, (start + cursor, end + cursor, lines))
                         for index, (start, end, lines) in child_spans.items())
        cursor += advance
        previous = (edges[2], edges[3]) if edges is not None else None

    length = max([cursor] + [start + len(seg) for start, seg in placed]) if placed else cursor
    out = np.zeros((length, 2), dtype=np.float32)
    for start, seg in placed:
        out[start:start + len(seg)] += seg
    ctx.dialogue_rms[id(node)] = _merge_rms_envelopes(dry_rms_placed, length, rate)
    return out, cursor


def _render_parallel(node: ParallelNode, ctx: RenderContext, spans: Spans | None) -> tuple[np.ndarray, int]:
    rate = ctx.rate
    stage = {speaker: position for speaker, position in node.stage if not is_narrator(speaker)}
    ctx = replace(
        ctx,
        room=scene_room(node, ctx) or ctx.room,
        scene_room=node.room or ctx.scene_room,
        positions={**ctx.positions, **stage} if stage else ctx.positions,
        holds=(*ctx.holds, *((id(node), phrase, seconds) for phrase, seconds in node.holds)),
    )
    tracks: list[dict] = []
    track_spans: list[Spans | None] = []
    for child in node.children:
        if isinstance(child, SoundNode):
            tracks.append({
                "audio": placed_sound(child, ctx), "loop": child.loop, "is_sound": True,
                "volume": child.volume * audio.distance_gain(child.distance), "fade": child.fade,
                "envelope": child.envelope, **({"tail": node.tail} if node.tail else {}),
            })
            track_spans.append(None)
        else:
            child_spans: Spans = {}
            child_audio, advance = _render(child, ctx, child_spans)
            child_rms = ctx.dialogue_rms.pop(id(child), None)
            if child_rms is None:
                child_rms = np.zeros(0, dtype=np.float32)
            tracks.append({
                "audio": child_audio, "advance": advance, "loop": False,
                "is_sound": is_sound_only_node(child), "volume": 1.0,
                "dialogue_rms": child_rms,
            })
            track_spans.append(child_spans)

    _place_reactions(node, tracks, track_spans, rate)
    speech_spans = {k: v for own in track_spans if own for k, v in own.items() if isinstance(k, int)}
    anchor_words = sorted(
        ((text, a + start, b + start)
         for index, (start, _end, _lines) in speech_spans.items()
         for line in ctx.words.get(index, []) for text, a, b in line),
        key=lambda w: w[1],
    )
    anchor_lines = [
        (text, start + a, start + b)
        for index, (start, _end, bounds) in speech_spans.items()
        for text, (a, b) in zip(ctx.takes[index].chunk.lines or (ctx.takes[index].chunk.text,), bounds)
    ]
    for child, track in zip(node.children, tracks):
        if not isinstance(child, SoundNode):
            continue
        start = resolve_anchor(child.anchor, anchor_words, anchor_lines,
                               edge=child.edge, occurrence=child.occurrence) if child.anchor else 0
        if start is None:
            track["audio"] = track["audio"][:0]
            continue
        track["offset"] = start
        track["speech_relative"] = bool(child.anchor)
        if child.end_anchor:
            end = resolve_anchor(child.end_anchor, anchor_words, anchor_lines, occurrence=child.end_occurrence)
            if end is not None:
                track["end"] = max(track["offset"], end)
        if child.loop and child.resume:
            key = child.name or child.description
            track["cursor"] = ctx.bed_cursors.get(key, 0)
            end = min(track.get("end", float("inf")), max((t.get("advance", 0) for t in tracks), default=0))
            ctx.bed_cursors[key] = track["cursor"] + max(0, int(end) - track["offset"])

    mix = audio.mix_parallel(tracks, rate, lead_in=node.lead_in or None)
    dry_rms_placed = [
        (mix.speech_offset, track["dialogue_rms"])
        for track in tracks
        if not track.get("is_sound", False) and track.get("dialogue_rms") is not None
    ]
    ctx.dialogue_rms[id(node)] = _merge_rms_envelopes(dry_rms_placed, len(mix.audio), rate)

    if spans is not None:
        for child, track, own, length in zip(node.children, tracks, track_spans, mix.sound_lengths):
            if own is None:
                if length <= 0:
                    continue
                key, (_start, end, info) = _sound_span(child, length)
                start = int(track.get("offset", 0)) + (mix.speech_offset if track.get("speech_relative") else 0)
                spans[key] = (start, end, info)
                continue
            shift = 0 if track["is_sound"] else mix.speech_offset
            spans.update((key, (start + shift, end + shift, lines))
                         for key, (start, end, lines) in own.items())
    return mix.audio, mix.advance


def _render(node: TreeNode, ctx: RenderContext, spans: Spans | None) -> tuple[np.ndarray, int]:
    """(audio, advance): ``node`` rendered, and where the timeline moves on after it."""
    if isinstance(node, SpeechNode):
        return _render_speech(node, ctx, spans)
    if isinstance(node, PauseNode):
        silence = np.zeros((max(0, int(round(node.seconds * ctx.rate))), 2), dtype=np.float32)
        return silence, len(silence)
    if isinstance(node, SoundNode):
        return _render_sound(node, ctx, spans)
    if isinstance(node, SequentialNode):
        return _render_sequential(node, ctx, spans)
    if isinstance(node, ParallelNode):
        return _render_parallel(node, ctx, spans)
    return np.zeros((0, 2), dtype=np.float32), 0


def render_ast(
    node: TreeNode,
    node_chunks: dict[int, list[Chunk]],
    takes: dict[int, Any],
    sound_clips: dict[str, Path],
    rate: int,
    decoded: dict[Path, np.ndarray] | None = None,
    spans: Spans | None = None,
    gains: dict[str, float] | None = None,
    positions: dict[str, float] | None = None,
    placements: dict[int, float] | None = None,
    words: dict[int, list[list[tuple[str, int, int]]]] | None = None,
    dialogue_rms_out: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Recursively render a Drama 3 AST node into (frames, 2) float32 stereo audio at ``rate``."""
    resolved_gains = gains or {}
    ctx = RenderContext(
        node_chunks, takes, sound_clips, rate,
        {} if decoded is None else decoded,
        resolved_gains,
        positions or {},
        placements={} if placements is None else placements,
        words={} if words is None else words,
        ref_speech_rms=reference_speech_rms(takes, resolved_gains),
    )
    rendered = _render(node, ctx, spans)[0]
    root_rms = ctx.dialogue_rms.pop(id(node), None)
    if dialogue_rms_out is not None and root_rms is not None:
        dialogue_rms_out.append(root_rms)
    return rendered


def resolve_mix_rate(takes: list[Any], *, has_sounds: bool = False) -> int:
    """Choose the mix sample rate, preserving 44.1 kHz SFX/room air on 24 kHz TTS engines."""
    rates = [int(t.rate) for t in takes if getattr(t, "rate", 0) > 0]
    if not rates:
        return audio.FITTED_AUDIO_RATE
    max_rate = max(rates)
    if has_sounds and 22050 <= max_rate < audio.FITTED_AUDIO_RATE:
        return audio.FITTED_AUDIO_RATE
    return max_rate


def finalize_and_export_mix(
    samples: np.ndarray,
    rate: int,
    result_mp3: Path,
    *,
    dialogue_rms: np.ndarray | None = None,
) -> np.ndarray:
    """Master ``samples`` in-place (single LUFS pass + room tone + true-peak limiter) and export WAV+MP3."""
    loudness = audio.integrated_loudness(samples, rate)
    mixed = audio.add_room_tone(samples, rate, loudness=loudness, inplace=True)
    mastered = audio.master(mixed, rate, loudness=loudness, inplace=True)
    result_mp3 = Path(result_mp3)
    result_mp3.parent.mkdir(parents=True, exist_ok=True)
    master_wav = lossless_master_path(result_mp3)
    wrote_master = False
    try:
        audio.write_wav_streamed(mastered, rate, master_wav)
        wrote_master = True
    except OSError:
        wrote_master = False
    from h3_app.audio import pcm as _pcm

    if wrote_master and audio.save_mp3 is _pcm.save_mp3:
        audio.encode_mp3_from_wav(master_wav, result_mp3)
    else:
        audio.save_mp3(mastered, rate, result_mp3)
    if dialogue_rms is not None and len(dialogue_rms):
        try:
            act_path = dialogue_activity_path(result_mp3)
            act_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_act = act_path.with_name(f".{uuid.uuid4().hex}.npy")
            np.save(tmp_act, np.asarray(dialogue_rms, dtype=np.float32))
            tmp_act.replace(act_path)
        except OSError:
            pass
    return mastered
