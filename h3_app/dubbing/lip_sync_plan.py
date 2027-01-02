"""Lip-sync window planning, shot-cut detection, and Stage 1 face/speaker plan persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterator, Sequence
from uuid import uuid4

import numpy as np

from h3_app.errors import H3Error
from h3_app.generation.services import GenerationServices
from h3_app.llm import decisions
from h3_app.processes import run_media_process
from h3_app.workflows.lip_sync import (
    DEFAULT_CROP_SIZE,
    DEFAULT_LIP_SYNC_CROP_FACTOR,
    FPS,
    MAX_FRAMES,
    snap_h3_frames,
)

from .alignment import FITTED_AUDIO_RATE, open_alignment
from .lip_sync_match import (
    ActiveSpeakerScanner,
    FaceTrack,
    Shot,
    ShotSpeakerAssignment,
    SourceScan,
    TrackObservation,
    assign_speakers_to_shots,
    resolve_uncertain_with_gemini_decision,
    uncertain_assignments,
    video_fingerprint,
)
from .results import PLAYER_DIR, SCAN_CACHE_DIR, load_player, player_folder

_PTS_TIME_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")
DEFAULT_SHOT_THRESHOLD = 0.35
DEFAULT_CONTEXT_SECONDS = 0.25
DEFAULT_MAX_GAP_SECONDS = 0.8
DEFAULT_MAX_WINDOW_SECONDS = 12.0
DEFAULT_MIN_FACE_SIZE = 0.0
DEFAULT_MAX_FACE_SIZE = 1.0
LIP_SYNC_ENGINES = ("tbdub", "h3", "musetalk", "latentsync")
DEFAULT_LIP_SYNC_ENGINE = "tbdub"
DEFAULT_MUSETALK_BBOX_SHIFT = 0
DEFAULT_LATENTSYNC_STEPS = 20
DEFAULT_LATENTSYNC_GUIDANCE = 1.5
TBDUB_MODES = ("student", "teacher")
DEFAULT_TBDUB_MODE = "student"
_MIN_TURN_SECONDS = 1.0 / FPS
WINDOW_CACHE_DIR = "lip_sync_cache"
TAKES_DIR = "lip_sync_takes"
TAKES_FILE = "lip_sync_takes.json"
TAKE_ORIGINAL = "original"
REPORT_FILE = "lip_sync_report.json"
PLAN_FILE = "lip_sync_plan.json"
OVERRIDES_FILE = "lip_sync_overrides.json"
_NO_FACE_MARKERS = (
    "no detected face",
    "no face detected",
    "no faces detected",
    "face not detected",
    "no editable pixels",
)


def validate_lip_sync_engine(engine: str | None) -> str:
    """Validate and normalize a lip-sync rendering engine name."""
    normalized = DEFAULT_LIP_SYNC_ENGINE if engine is None else str(engine).strip().lower()
    if normalized not in LIP_SYNC_ENGINES:
        raise H3Error(f"Unsupported lip-sync engine: {engine!r}. Choose one of {', '.join(LIP_SYNC_ENGINES)}.")
    return normalized


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise H3Error(f"{name} must be a number.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise H3Error(f"{name} must be a number.") from exc
    if not math.isfinite(parsed):
        raise H3Error(f"{name} must be a finite number.")
    return parsed


def validate_lip_sync_options(
    *,
    bbox_shift: Any = None,
    inference_steps: Any = None,
    guidance_scale: Any = None,
    tbdub_mode: Any = None,
) -> dict[str, Any]:
    """Validate and clamp optional engine-specific lip-sync parameters."""
    options: dict[str, Any] = {}
    if bbox_shift is not None:
        options["bbox_shift"] = max(-15, min(15, int(round(_finite_number(bbox_shift, "Mouth box shift")))))
    if inference_steps is not None:
        options["inference_steps"] = max(5, min(50, int(round(_finite_number(inference_steps, "Diffusion steps")))))
    if guidance_scale is not None:
        options["guidance_scale"] = max(1.0, min(3.0, _finite_number(guidance_scale, "Guidance scale")))
    if tbdub_mode is not None:
        normalized = str(tbdub_mode).strip().lower()
        if normalized not in TBDUB_MODES:
            raise H3Error(f"Unsupported TBDub mode: {tbdub_mode!r}. Choose one of {', '.join(TBDUB_MODES)}.")
        options["tbdub_mode"] = normalized
    return options


@dataclass(frozen=True)
class LipSyncWindow:
    """One single-shot speaking window aligned to H3's 24 fps 17k+5 frame grid."""

    speaker: str
    start: float
    end: float
    active_start: float
    active_end: float
    first_frame: int
    source_frames: int
    render_frames: int
    active_start_frame: int
    active_end_frame: int
    face_target: tuple[int, int, int] | None = None
    shot_index: int = 0
    face_size: float | None = None
    manual: bool = False


def _parse_face_size_bound(value: float | int | None, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        raise H3Error("Face size bounds must be numbers between 0 and 1.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise H3Error("Face size bounds must be numbers between 0 and 1.") from exc
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise H3Error("Face size bounds must be between 0.0 and 1.0 (fraction of frame height).")
    return parsed


def validate_face_size_range(
    min_face_size: float | None,
    max_face_size: float | None,
) -> tuple[float, float]:
    """Validate normalized [0.0..1.0] face-height bounds for lip-sync window filtering."""
    low = _parse_face_size_bound(min_face_size, DEFAULT_MIN_FACE_SIZE)
    high = _parse_face_size_bound(max_face_size, DEFAULT_MAX_FACE_SIZE)
    if low > high:
        raise H3Error("Minimum face size cannot exceed maximum face size.")
    return low, high


def window_matches_face_size(
    window: LipSyncWindow,
    *,
    min_face_size: float = DEFAULT_MIN_FACE_SIZE,
    max_face_size: float = DEFAULT_MAX_FACE_SIZE,
) -> bool:
    """Return True when the window passes the face-size filter (manual selections always pass)."""
    if window.manual or window.face_size is None:
        return True
    return min_face_size - 1e-6 <= float(window.face_size) <= max_face_size + 1e-6


def filter_lip_sync_windows(
    windows: Sequence[LipSyncWindow],
    *,
    min_face_size: float | None = None,
    max_face_size: float | None = None,
) -> list[LipSyncWindow]:
    """Filter lip-sync windows to a face-size range while keeping all manual overrides."""
    low, high = validate_face_size_range(min_face_size, max_face_size)
    return [
        window for window in windows
        if window_matches_face_size(window, min_face_size=low, max_face_size=high)
    ]


def fitted_dialogue(video: Path, speaker: str, first_frame: int, frames: int, *,
                    allow_silence: bool = False) -> np.ndarray:
    """Rebuild only this speaker's fitted speech on a window of the dub timeline."""
    if first_frame < 0 or not 1 <= frames <= MAX_FRAMES:
        raise H3Error("Choose a valid lip-sync window on the 24 fps render timeline.")
    if video.suffix.lower() != ".mp4" or not video.is_file():
        raise H3Error("Choose a completed dubbed MP4.")
    samples_per_frame = Fraction(FITTED_AUDIO_RATE, FPS)
    first = round(first_frame * samples_per_frame)
    stop = round((first_frame + frames) * samples_per_frame)
    dialogue = np.zeros(stop - first, dtype=np.float32)
    try:
        with open_alignment(video) as (saved, clips):
            lines = saved["lines"]
            for key, (start, end) in saved["spoken"].items():
                index = int(key)
                if not 0 <= index < len(lines):
                    raise ValueError("Invalid fitted line index")
                if lines[index]["speaker"] != speaker:
                    continue
                if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                    raise ValueError("Invalid fitted line timing")
                clip_start, clip_stop = round(start * FITTED_AUDIO_RATE), round(end * FITTED_AUDIO_RATE)
                left, right = max(first, clip_start), min(stop, clip_stop)
                if left >= right:
                    continue
                clip = clips[key]
                if clip.ndim != 1 or len(clip) != clip_stop - clip_start or not np.isfinite(clip).all():
                    raise ValueError("Invalid fitted dialogue samples")
                dialogue[left - first:right - first] += clip[left - clip_start:right - clip_start]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise H3Error("Saved fitted dialogue is missing or unreadable. Generate this dub again.") from exc
    if not allow_silence and not dialogue.any():
        raise H3Error("This window contains no audible fitted dialogue for the selected speaker.")
    return dialogue


def detect_shot_cuts(video: Path, *, threshold: float = DEFAULT_SHOT_THRESHOLD, timeout: int = 120) -> list[float]:
    """Return sorted hard-cut timestamps (seconds) detected via FFmpeg's scene filter."""
    if not video.is_file():
        raise H3Error("Source video for shot detection does not exist.")
    if not 0.0 < threshold < 1.0:
        raise H3Error("Shot-cut threshold must be between 0 and 1.")
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "info", "-threads", "2", "-filter_threads", "2", "-i", str(video),
        "-vf", f"select='gt(scene,{threshold:.3f})',showinfo",
        "-f", "null", "-",
    ]
    proc = run_media_process(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise H3Error(f"Shot-cut detection failed: {proc.stderr.strip()[-300:]}")
    cuts: list[float] = []
    for match in _PTS_TIME_RE.finditer(proc.stderr or ""):
        ts = float(match.group(1))
        if ts > 0.05 and (not cuts or ts - cuts[-1] > 0.05):
            cuts.append(round(ts, 4))
    return cuts


@dataclass(frozen=True)
class _Turn:
    speaker: str
    start: float
    end: float
    shot_start: float
    shot_end: float
    shot_index: int = 0
    visual_hint: dict[str, Any] | None = None
    visual_hints: tuple[dict[str, Any], ...] = ()


def _merge_hints(first: Sequence[dict[str, Any]], second: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    merged: list[dict[str, Any]] = []
    seen: set[int] = set()
    for item in (*first, *second):
        marker = id(item)
        if marker not in seen:
            seen.add(marker)
            merged.append(item)
    return tuple(merged)


def _drop_cross_speaker_overlaps(turns: list[_Turn]) -> list[_Turn]:
    """Keep only intervals where a single speaker is talking, dropping ambiguous overlaps."""
    if len(turns) <= 1:
        return turns
    boundaries = sorted({t.start for t in turns} | {t.end for t in turns})
    clean: list[_Turn] = []
    for left, right in zip(boundaries, boundaries[1:]):
        if right - left < _MIN_TURN_SECONDS:
            continue
        active = [t for t in turns if t.start <= left + 1e-6 and t.end >= right - 1e-6]
        speakers = {t.speaker for t in active}
        if len(speakers) != 1:
            continue
        chosen = active[0]
        hint = next((t.visual_hint for t in active if t.visual_hint is not None), None)
        hints = _merge_hints((), [h for t in active for h in t.visual_hints])
        if (clean and clean[-1].speaker == chosen.speaker
                and clean[-1].shot_index == chosen.shot_index
                and abs(clean[-1].end - left) < 1e-4):
            prev = clean[-1]
            clean[-1] = _Turn(
                speaker=prev.speaker, start=prev.start, end=right,
                shot_start=prev.shot_start, shot_end=prev.shot_end,
                shot_index=prev.shot_index, visual_hint=prev.visual_hint or hint,
                visual_hints=_merge_hints(prev.visual_hints, hints),
            )
        else:
            clean.append(_Turn(
                speaker=chosen.speaker, start=left, end=right,
                shot_start=chosen.shot_start, shot_end=chosen.shot_end,
                shot_index=chosen.shot_index, visual_hint=hint, visual_hints=hints,
            ))
    return clean


def _center_to_face_target(center: tuple[float, float] | Sequence[float] | None, ref_time: float | None,
                           video_size: tuple[int, int] | None, first_frame: int,
                           active_start_frame: int, active_end_frame: int) -> tuple[int, int, int] | None:
    if center is None or video_size is None or len(center) != 2:
        return None
    width, height = video_size
    x = max(0, min(width - 1, round(float(center[0]) * width)))
    y = max(0, min(height - 1, round(float(center[1]) * height)))
    if isinstance(ref_time, (int, float)) and math.isfinite(ref_time):
        frame = round(float(ref_time) * FPS) - first_frame
        frame = max(active_start_frame, min(active_end_frame - 1, frame))
    else:
        frame = (active_start_frame + active_end_frame) // 2
    return (x, y, frame)


def _hint_to_face_target(hint: dict[str, Any] | None, video_size: tuple[int, int] | None,
                         first_frame: int, active_start_frame: int, active_end_frame: int) -> tuple[int, int, int] | None:
    if not hint or hint.get("visibility") != "on_screen":
        return None
    return _center_to_face_target(
        hint.get("face_center"), hint.get("time"), video_size, first_frame, active_start_frame, active_end_frame,
    )


def _line_visual_hints(
    line: dict[str, Any],
    speaker: str,
    start: float,
    end: float,
    visual_speakers: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any] | None, tuple[dict[str, Any], ...]]:
    collected: list[dict[str, Any]] = []
    hint = line.get("visual_speaker")
    if isinstance(hint, dict):
        collected.append(hint)
    if visual_speakers:
        line_start = float(line["start"]) if isinstance(line.get("start"), (int, float)) else float(start)
        line_end = float(line["end"]) if isinstance(line.get("end"), (int, float)) else float(end)
        for item in visual_speakers:
            if (isinstance(item, dict)
                    and item.get("speaker") == speaker
                    and isinstance(item.get("time"), (int, float))
                    and line_start - 0.1 <= float(item["time"]) <= line_end + 0.1):
                collected.append(item)
    if not collected:
        return None, ()
    primary = (
        hint if isinstance(hint, dict) else
        next((item for item in collected if item.get("visibility") == "on_screen" and item.get("face_center")),
             collected[0])
    )
    return primary, tuple(collected)


def _best_in_window_hint(
    hints: Sequence[dict[str, Any]],
    first_frame: int,
    last_frame: int,
    mid_time: float,
) -> dict[str, Any] | None:
    candidates = [
        item for item in hints
        if item.get("visibility") == "on_screen"
        and item.get("face_center")
        and isinstance(item.get("time"), (int, float))
        and math.isfinite(item["time"])
        and first_frame <= round(float(item["time"]) * FPS) < last_frame
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda item: abs(float(item["time"]) - mid_time))


def _subtract_intervals(
    start: float,
    end: float,
    blocked: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    pieces = [(start, end)]
    for b_start, b_end in blocked:
        next_pieces: list[tuple[float, float]] = []
        for left, right in pieces:
            if b_end <= left + 1e-6 or b_start >= right - 1e-6:
                next_pieces.append((left, right))
            else:
                if b_start - left >= _MIN_TURN_SECONDS:
                    next_pieces.append((left, b_start))
                if right - b_end >= _MIN_TURN_SECONDS:
                    next_pieces.append((b_end, right))
        pieces = next_pieces
        if not pieces:
            break
    return pieces


def resolve_lip_sync_crop_size(
    window: LipSyncWindow,
    video_size: tuple[int, int] | None,
    base_crop_size: int = DEFAULT_CROP_SIZE,
) -> int:
    """Scale H3 lip-sync crop canvas up for large close-ups unless a custom crop size was requested."""
    if (
        int(base_crop_size) != DEFAULT_CROP_SIZE
        or window.face_size is None
        or video_size is None
        or video_size[1] <= 0
    ):
        return int(base_crop_size)
    needed = float(window.face_size) * float(video_size[1]) * DEFAULT_LIP_SYNC_CROP_FACTOR
    if needed <= 640:
        return 640
    if needed <= 768:
        return 768
    return 960


def plan_lip_sync_windows(
    dub: Path,
    video_duration: float,
    *,
    video_size: tuple[int, int] | None = None,
    shot_cuts: Sequence[float] = (),
    speaker: str | None = None,
    assignments: dict[tuple[int, str], ShotSpeakerAssignment] | None = None,
    visual_speakers: Sequence[dict[str, Any]] | None = None,
    tracks: dict[tuple[int, int], FaceTrack] | None = None,
    require_assignment: bool = False,
    context_seconds: float = DEFAULT_CONTEXT_SECONDS,
    max_gap_seconds: float = DEFAULT_MAX_GAP_SECONDS,
    max_window_seconds: float = DEFAULT_MAX_WINDOW_SECONDS,
    use_visual_hints: bool = True,
) -> list[LipSyncWindow]:
    """Group fitted speaking turns into single-shot, H3-grid render windows."""
    if not math.isfinite(video_duration) or video_duration <= _MIN_TURN_SECONDS:
        raise H3Error("Dubbed video duration is too short for lip sync.")
    max_allowed = (MAX_FRAMES - 1) / FPS
    max_window = min(float(max_window_seconds), max_allowed)
    if max_window < 1.0:
        raise H3Error("max_window_seconds must be at least 1 second.")

    try:
        raw_turns: list[tuple[float, float, str, dict[str, Any] | None, tuple[dict[str, Any], ...]]] = []
        raw_silent: list[tuple[float, float, str, dict[str, Any] | None, tuple[dict[str, Any], ...]]] = []
        with open_alignment(dub) as (saved, clips):
            lines = saved["lines"]
            saved_hints = list(saved.get("visual_speakers") or ())
            effective_hints = saved_hints if saved_hints else list(visual_speakers or ())
            clip_keys = set(clips.files)
            for key, (start, end) in saved["spoken"].items():
                index = int(key)
                if key not in clip_keys or not 0 <= index < len(lines):
                    continue
                if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                    continue
                line = lines[index]
                line_speaker = line["speaker"]
                hint, all_hints = (
                    _line_visual_hints(line, line_speaker, start, end, effective_hints)
                    if use_visual_hints else (None, ())
                )
                hint_dict = hint if isinstance(hint, dict) else None
                clamped_start = max(0.0, float(start))
                clamped_end = min(float(video_duration), float(end))
                if clamped_end - clamped_start < _MIN_TURN_SECONDS:
                    continue
                raw_turns.append((
                    clamped_start, clamped_end, line_speaker,
                    hint_dict, all_hints,
                ))
                orig_start, orig_end = line.get("start"), line.get("end")
                if (
                    not isinstance(orig_start, bool) and not isinstance(orig_end, bool)
                    and isinstance(orig_start, (int, float)) and isinstance(orig_end, (int, float))
                    and math.isfinite(orig_start) and math.isfinite(orig_end)
                    and 0.0 <= float(orig_start) < float(orig_end)
                ):
                    o_start = max(0.0, float(orig_start))
                    o_end = min(float(video_duration), float(orig_end))
                    if clamped_start - o_start >= _MIN_TURN_SECONDS:
                        raw_silent.append((o_start, clamped_start, line_speaker, hint_dict, all_hints))
                    if o_end - clamped_end >= _MIN_TURN_SECONDS:
                        raw_silent.append((clamped_end, o_end, line_speaker, hint_dict, all_hints))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise H3Error("Saved fitted dialogue is missing or unreadable. Generate this dub again.") from exc

    if not raw_turns:
        return []

    cuts = sorted(c for c in shot_cuts if 0.0 < c < video_duration)
    shots = list(enumerate(zip([0.0, *cuts], [*cuts, float(video_duration)])))

    # Split every turn cleanly at shot boundaries, applying shot-level assignments when supplied.
    shot_turns: list[_Turn] = []
    for start, end, line_speaker, hint, all_hints in sorted(raw_turns, key=lambda item: (item[0], item[1])):
        for shot_index, (shot_start, shot_end) in shots:
            left = max(start, shot_start)
            right = min(end, shot_end)
            if right - left < _MIN_TURN_SECONDS:
                continue
            shot_turns.append(_Turn(
                speaker=line_speaker, start=left, end=right,
                shot_start=shot_start, shot_end=shot_end, shot_index=shot_index,
                visual_hint=hint, visual_hints=all_hints,
            ))

    shot_turns = _drop_cross_speaker_overlaps(shot_turns)
    if not shot_turns:
        return []

    # Cover silent original-speech leads/tails where nobody else is audibly speaking in the dub,
    # so the source mouth does not flap silently on translated lines that start late or finish early.
    if raw_silent:
        audible_spans = [(left, right) for left, right, _, _, _ in raw_turns]
        silent_turns: list[_Turn] = []
        for s_start, s_end, s_speaker, hint, all_hints in raw_silent:
            for left, right in _subtract_intervals(s_start, s_end, audible_spans):
                for shot_index, (shot_start, shot_end) in shots:
                    s_left = max(left, shot_start)
                    s_right = min(right, shot_end)
                    if s_right - s_left < _MIN_TURN_SECONDS:
                        continue
                    silent_turns.append(_Turn(
                        speaker=s_speaker, start=s_left, end=s_right,
                        shot_start=shot_start, shot_end=shot_end, shot_index=shot_index,
                        visual_hint=hint, visual_hints=all_hints,
                    ))
        silent_turns = _drop_cross_speaker_overlaps(silent_turns)
        if silent_turns:
            shot_turns = sorted([*shot_turns, *silent_turns], key=lambda item: (item.start, item.end, item.speaker))

    # Group consecutive turns of the same speaker within the same shot, then split overly long groups.
    grouped: list[_Turn] = []
    for turn in shot_turns:
        assigned = assignments.get((turn.shot_index, turn.speaker)) if assignments is not None else None
        if speaker is not None and turn.speaker != speaker:
            continue
        if require_assignment and assigned is None:
            continue
        if assigned and assigned.status in ("uncertain", "off_screen"):
            continue
        if (turn.visual_hint and turn.visual_hint.get("visibility") == "off_screen"
                and (assigned is None or assigned.status != "manual")):
            continue
        if (grouped and grouped[-1].speaker == turn.speaker
                and grouped[-1].shot_index == turn.shot_index
                and turn.start - grouped[-1].end <= max_gap_seconds
                and turn.end - grouped[-1].start <= max_window
                and not any(other != turn.speaker and left < turn.start and right > grouped[-1].end
                            for left, right, other, _, _ in raw_turns)):
            prev = grouped[-1]
            grouped[-1] = _Turn(
                speaker=prev.speaker, start=prev.start, end=max(prev.end, turn.end),
                shot_start=prev.shot_start, shot_end=prev.shot_end,
                shot_index=prev.shot_index, visual_hint=prev.visual_hint or turn.visual_hint,
                visual_hints=_merge_hints(prev.visual_hints, turn.visual_hints),
            )
        else:
            grouped.append(turn)

    chunks: list[_Turn] = []
    for turn in grouped:
        cursor = turn.start
        while turn.end - cursor > max_window + 1e-6:
            chunks.append(_Turn(
                speaker=turn.speaker, start=cursor, end=cursor + max_window,
                shot_start=turn.shot_start, shot_end=turn.shot_end,
                shot_index=turn.shot_index, visual_hint=turn.visual_hint,
                visual_hints=turn.visual_hints,
            ))
            cursor += max_window
        if turn.end - cursor >= _MIN_TURN_SECONDS:
            chunks.append(_Turn(
                speaker=turn.speaker, start=cursor, end=turn.end,
                shot_start=turn.shot_start, shot_end=turn.shot_end,
                shot_index=turn.shot_index, visual_hint=turn.visual_hint,
                visual_hints=turn.visual_hints,
            ))

    total_frames = max(1, math.ceil(video_duration * FPS))
    windows: list[LipSyncWindow] = []
    prev_last_frame = 0
    for idx, chunk in enumerate(chunks):
        next_active_start = chunks[idx + 1].start if idx + 1 < len(chunks) else video_duration
        win_start = max(chunk.shot_start, chunk.start - context_seconds)
        win_end = min(chunk.shot_end, chunk.end + context_seconds, next_active_start)
        if win_end - win_start > max_allowed:
            win_end = win_start + max_allowed

        first_frame = max(prev_last_frame, math.floor(win_start * FPS))
        last_frame = min(total_frames, max(first_frame + 1, math.ceil(win_end * FPS)))
        if last_frame - first_frame > MAX_FRAMES:
            last_frame = first_frame + MAX_FRAMES
        source_frames = last_frame - first_frame
        if source_frames <= 0:
            continue

        render_frames = snap_h3_frames(source_frames)
        active_start_frame = max(0, min(source_frames - 1, math.floor(chunk.start * FPS) - first_frame))
        active_end_frame = max(active_start_frame + 1, min(source_frames, math.ceil(chunk.end * FPS) - first_frame))
        mid = (chunk.start + chunk.end) / 2
        face_target = None
        face_size = None
        manual = False
        if assignments is not None:
            assigned = assignments.get((chunk.shot_index, chunk.speaker))
            manual = bool(assigned is not None and assigned.status == "manual")
            if assigned and assigned.track_id is not None and tracks is not None:
                track = tracks.get((chunk.shot_index, assigned.track_id))
                samples = [obs for obs in track.observations
                           if first_frame <= round(obs.time * FPS) < last_frame] if track else []
                observation = min(samples, key=lambda obs: abs(obs.time - mid), default=None)
                if observation is not None:
                    heights = sorted(obs.box[3] for obs in samples)
                    face_size = round(float(heights[len(heights) // 2]), 4)
                    face_target = _center_to_face_target(
                        observation.center, observation.time, video_size, first_frame, 0, source_frames,
                    )
                elif track and track.observations:
                    nearest = min(track.observations, key=lambda obs: abs(obs.time - mid))
                    gap = max(0.0, first_frame / FPS - nearest.time, nearest.time - last_frame / FPS)
                    if not manual and gap > 0.5:
                        continue
                    heights = sorted(obs.box[3] for obs in track.observations)
                    face_size = round(float(heights[len(heights) // 2]), 4)
                    face_target = _center_to_face_target(
                        nearest.center, None, video_size, first_frame, active_start_frame, active_end_frame,
                    )
                else:
                    continue
            elif assigned and assigned.face_center is not None:
                ref = assigned.reference_time
                if ref is not None and not first_frame <= round(ref * FPS) < last_frame:
                    in_window_hint = _best_in_window_hint(chunk.visual_hints, first_frame, last_frame, mid)
                    if in_window_hint is not None:
                        face_target = _hint_to_face_target(in_window_hint, video_size, first_frame, 0, source_frames)
                    else:
                        face_target = _center_to_face_target(
                            assigned.face_center, None, video_size, first_frame, active_start_frame, active_end_frame,
                        )
                else:
                    face_target = _center_to_face_target(
                        assigned.face_center, ref, video_size, first_frame, 0, source_frames,
                    )
        if face_target is None:
            in_window_hint = _best_in_window_hint(chunk.visual_hints, first_frame, last_frame, mid)
            face_target = _hint_to_face_target(
                in_window_hint or chunk.visual_hint, video_size, first_frame, active_start_frame, active_end_frame,
            )
        windows.append(LipSyncWindow(
            speaker=chunk.speaker,
            start=first_frame / FPS,
            end=min(float(video_duration), last_frame / FPS),
            active_start=chunk.start,
            active_end=chunk.end,
            first_frame=first_frame,
            source_frames=source_frames,
            render_frames=render_frames,
            active_start_frame=active_start_frame,
            active_end_frame=active_end_frame,
            face_target=face_target,
            shot_index=chunk.shot_index,
            face_size=face_size,
            manual=manual,
        ))
        prev_last_frame = last_frame
    return windows



def load_manual_overrides(dub: Path) -> dict[tuple[int, str], int | None]:
    """Read saved shot-speaker face overrides for a dub, if any."""
    path = player_folder(dub) / OVERRIDES_FILE
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    result: dict[tuple[int, str], int | None] = {}
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and "shot_index" in item and item.get("speaker"):
                track_id = item.get("track_id")
                result[(int(item["shot_index"]), str(item["speaker"]))] = (
                    None if track_id is None else int(track_id)
                )
    return result


def save_manual_overrides(dub: Path, overrides: dict[tuple[int, str], int | None]) -> None:
    """Persist shot-speaker face overrides beside the dub so later edits accumulate."""
    folder = player_folder(dub)
    if not folder.is_dir():
        return
    payload = [
        {"shot_index": shot_index, "speaker": speaker, "track_id": track_id}
        for (shot_index, speaker), track_id in sorted(overrides.items())
    ]
    destination = folder / OVERRIDES_FILE
    temporary = folder / f"{OVERRIDES_FILE}.{uuid4().hex}.tmp"
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, destination)
    except OSError:
        pass
    finally:
        temporary.unlink(missing_ok=True)



def _legacy_plan_matches_dub(data: dict[str, Any], dub: Path) -> bool:
    """Verify legacy mtime-only plans against video dimensions/duration and alignment turns."""
    width = data.get("width")
    height = data.get("height")
    duration = data.get("duration")
    if (
        isinstance(width, bool) or isinstance(height, bool) or isinstance(duration, bool)
        or not isinstance(width, (int, float)) or not isinstance(height, (int, float))
        or not isinstance(duration, (int, float))
        or width <= 0 or height <= 0 or not math.isfinite(duration) or duration <= 0
    ):
        return False
    try:
        from . import lip_sync as _ls
        meta = _ls.probe_video_metadata(dub)
    except (H3Error, OSError, ValueError):
        return False
    if meta.width != int(width) or meta.height != int(height) or abs(meta.duration - float(duration)) > 0.35:
        return False
    alignment_path = player_folder(dub) / "alignment.json"
    if alignment_path.is_file() and isinstance(data.get("turns"), list):
        try:
            saved = json.loads(alignment_path.read_text(encoding="utf-8"))
            lines = saved.get("lines") or ()
            spoken = saved.get("spoken") or {}
            expected_turns: list[tuple[float, float]] = []
            for key, span in spoken.items():
                try:
                    idx = int(key)
                    start, end = float(span[0]), float(span[1])
                except (ValueError, TypeError, IndexError):
                    continue
                if 0 <= idx < len(lines):
                    expected_turns.append((round(start, 3), round(end, 3)))
            expected_turns.sort()
            plan_turns = [
                (round(float(t["start"]), 3), round(float(t["end"]), 3))
                for t in data["turns"]
            ]
        except (OSError, ValueError, KeyError, TypeError):
            return False
        if plan_turns != expected_turns:
            return False
    return True


def load_lip_sync_plan(dub: Path) -> dict[str, Any] | None:
    """Read the saved Stage 1 face/speaker detection plan for a dubbed video, if present."""
    path = player_folder(dub) / PLAN_FILE
    if not path.is_file():
        return None
    try:
        raw = path.read_bytes()
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("video") != dub.name:
            return None
        stat = dub.stat()
        if "video_size" in data and data["video_size"] != stat.st_size:
            return None
        if "video_fingerprint" in data:
            if data["video_fingerprint"] != video_fingerprint(dub):
                return None
        elif "video_mtime_ns" in data and data["video_mtime_ns"] != stat.st_mtime_ns:
            if "video_size" not in data and not _legacy_plan_matches_dub(data, dub):
                return None
        if "revision" not in data:
            data["revision"] = hashlib.sha256(raw).hexdigest()
        if data.get("window_version") in (2, 3, 4):
            # Use the same window planner for review and render while retaining the saved revision.
            windows = _reviewed_windows(dub, data, _plan_assignments(data))
            data.update(window_version=5, windows_count=len(windows),
                        windows=[asdict(window) for window in windows])
        return data
    except (OSError, ValueError):
        return None


def _save_lip_sync_plan(dub: Path, plan: dict[str, Any]) -> None:
    folder = player_folder(dub)
    destination = folder / PLAN_FILE
    temporary = folder / f"{PLAN_FILE}.{uuid4().hex}.tmp"
    try:
        temporary.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, destination)
    except OSError as exc:
        raise H3Error("Could not save this dub's lip-sync plan.") from exc
    finally:
        temporary.unlink(missing_ok=True)


def build_lip_sync_plan_payload(
    *,
    dub: Path,
    scan: SourceScan,
    lines: Sequence[dict[str, Any]],
    spoken: dict[str, Any],
    assignments: dict[tuple[int, str], ShotSpeakerAssignment],
    windows: Sequence[LipSyncWindow],
) -> dict[str, Any]:
    """Serialize Stage 1 detection results for live video-overlay review in Step 4."""
    shots_out = []
    for shot in scan.shots:
        tracks_out = []
        for track in shot.tracks:
            rep = track.representative_box()
            tracks_out.append({
                "track_id": track.track_id,
                "box": [round(v, 4) for v in rep] if rep is not None else None,
                "obs": [
                    [round(o.time, 3), round(o.box[0], 4), round(o.box[1], 4),
                     round(o.box[2], 4), round(o.box[3], 4), round(o.score, 3)]
                    for o in track.observations
                ],
            })
        shots_out.append({
            "index": shot.index,
            "start": round(shot.start, 3),
            "end": round(shot.end, 3),
            "tracks": tracks_out,
        })
    turns_out = []
    for key, span in spoken.items():
        try:
            idx = int(key)
            start, end = float(span[0]), float(span[1])
        except (ValueError, TypeError, IndexError):
            continue
        if not 0 <= idx < len(lines):
            continue
        line = lines[idx]
        turns_out.append({
            "start": round(start, 3),
            "end": round(end, 3),
            "speaker": str(line.get("speaker") or ""),
            "text": str(line.get("translation") or line.get("source") or ""),
        })
    turns_out.sort(key=lambda item: (item["start"], item["end"]))
    stat = dub.stat()
    return {
        "video": dub.name,
        "video_mtime_ns": stat.st_mtime_ns,
        "video_size": stat.st_size,
        "video_fingerprint": video_fingerprint(dub),
        "revision": uuid4().hex,
        "backend": scan.backend,
        "duration": float(scan.duration),
        "cuts": list(scan.cuts),
        "width": int(scan.width),
        "height": int(scan.height),
        "fps": round(float(scan.fps), 3),
        "window_version": 5,
        "windows_count": len(windows),
        "windows": [asdict(window) for window in windows],
        "uncertain_count": len(uncertain_assignments(assignments)),
        "shots": shots_out,
        "assignments": [
            item.to_dict()
            for item in sorted(assignments.values(), key=lambda a: (a.shot_index, a.speaker))
        ],
        "turns": turns_out,
    }


def _assignment_from_dict(item: dict[str, Any]) -> ShotSpeakerAssignment:
    center = item.get("face_center")
    return ShotSpeakerAssignment(**{**item, "face_center": tuple(center) if center else None})


def _plan_assignments(plan: dict[str, Any]) -> dict[tuple[int, str], ShotSpeakerAssignment]:
    assignments = {}
    for item in plan["assignments"]:
        assignment = _assignment_from_dict(item)
        assignments[(assignment.shot_index, assignment.speaker)] = assignment
    return assignments


def _plan_cuts(plan: dict[str, Any]) -> Sequence[float]:
    # Plans saved before exact cut times were persisted still have shot boundaries.
    if "cuts" in plan:
        return plan["cuts"]
    return [shot["start"] for shot in plan["shots"][1:]]


def _plan_shots(plan):
    shots = []
    bounds = [0.0, *_plan_cuts(plan), plan["duration"]]
    for item in plan["shots"]:
        shot_index = item["index"]
        tracks = []
        for track in item["tracks"]:
            observations = tuple(
                TrackObservation(t, (x, y, w, h), score) for t, x, y, w, h, score in track["obs"]
            )
            if observations:
                tracks.append(FaceTrack(track["track_id"], shot_index, observations[0].time,
                                        observations[-1].time, observations))
        shots.append(Shot(shot_index, bounds[shot_index], bounds[shot_index + 1], tuple(tracks)))
    return shots


def revise_lip_sync_plan(
    dub: Path,
    plan: dict[str, Any],
    edits: dict[tuple[int, str], int | None],
    *,
    reset: set[tuple[int, str]],
    clear: bool = False,
    visual_speakers: Sequence[dict[str, Any]] | None = None,
) -> None:
    """Update only the affected shot-speaker pairs in the reviewed plan."""
    overrides = load_manual_overrides(dub)
    changed = set(edits) | reset
    if clear:
        changed.update(overrides)
        overrides.clear()
    for key in reset:
        overrides.pop(key, None)
    overrides.update(edits)

    assignments = _plan_assignments(plan)
    shots = _plan_shots(plan)
    tracks_by_shot = {shot.index: {track.track_id for track in shot.tracks} for shot in shots}
    for key, track_id in edits.items():
        if key not in assignments or (track_id is not None and track_id not in tracks_by_shot[key[0]]):
            raise H3Error("Choose a tracked face or mark a speaker off-screen in the current plan.")
    with open_alignment(dub) as (saved, _clips):
        lines = saved["lines"]
        spoken = saved["spoken"]
        hints = saved.get("visual_speakers") or visual_speakers
    scan = SourceScan("", plan["duration"], plan["width"], plan["height"], plan["fps"],
                      tuple(_plan_cuts(plan)), tuple(shots), plan["backend"])
    revised = assign_speakers_to_shots(scan, lines, spoken=spoken, visual_speakers=hints, manual_overrides=overrides)
    automatic = dict(plan.get("automatic_assignments", {}))
    for key in changed & assignments.keys():
        name = f"{key[0]}:{key[1]}"
        if key in edits and assignments[key].source != "manual":
            automatic[name] = assignments[key].to_dict()
        if key not in overrides and name in automatic:
            assignments[key] = _assignment_from_dict(automatic[name])
        elif key in revised:
            assignments[key] = revised[key]
    windows = _reviewed_windows(dub, plan, assignments, visual_speakers=hints)
    _save_lip_sync_plan(dub, {
        **plan, "revision": uuid4().hex, "automatic_assignments": automatic,
        "window_version": 5, "windows_count": len(windows),
        "windows": [asdict(window) for window in windows],
        "uncertain_count": len(uncertain_assignments(assignments)),
        "assignments": [item.to_dict() for item in assignments.values()],
    })
    save_manual_overrides(dub, overrides)


def _reviewed_windows(dub, plan, assignments, *, visual_speakers=None, speaker=None):
    return plan_lip_sync_windows(
        dub, plan["duration"], video_size=(plan["width"], plan["height"]), shot_cuts=_plan_cuts(plan),
        speaker=speaker, assignments=assignments, visual_speakers=visual_speakers,
        require_assignment=True, tracks={(s.index, t.track_id): t for s in _plan_shots(plan) for t in s.tracks},
    )


def detect_lip_sync_plan(
    *,
    dub: Path,
    services: GenerationServices | None = None,
    shot_threshold: float = DEFAULT_SHOT_THRESHOLD,
    scanner: ActiveSpeakerScanner | None = None,
    manual_overrides: dict[tuple[int, str], int | None] | None = None,
    visual_speakers: Sequence[dict[str, Any]] | None = None,
    scan_cache_dir: Path | None = None,
    gemini_api_key: str | None = None,
    source_video: Path | None = None,
    force_rescan: bool = False,
) -> Iterator[str | dict[str, Any]]:
    """Stage 1 only: detect shot cuts, track faces (YOLO + MediaPipe MAR), align speakers, save plan."""
    from . import lip_sync as _ls

    yield "Inspecting the dubbed video"
    _ls.check_cancelled()
    if dub.suffix.lower() != ".mp4" or not dub.is_file():
        raise H3Error("Choose a completed dubbed MP4.")
    if services is not None:
        ensure_keys = getattr(services.models, "ensure_model_keys", None)
        if callable(ensure_keys):
            ensure_keys(("face_yolov8m",))
    meta = _ls.probe_video_metadata(dub)
    yield "Detecting shot cuts"
    _ls.check_cancelled()
    source = source_video if source_video and source_video.is_file() else dub
    cuts = _ls.detect_shot_cuts(source, threshold=shot_threshold)

    yield "Tracking faces and scoring mouth motion"
    _ls.check_cancelled()
    effective_scan_cache = scan_cache_dir if scan_cache_dir is not None else (dub.parent / PLAYER_DIR / SCAN_CACHE_DIR)
    scan = _ls.get_or_scan_source(source, cuts, cache_dir=effective_scan_cache, scanner=scanner, force_rescan=force_rescan)
    try:
        with open_alignment(dub) as (saved, _clips):
            saved_lines = list(saved.get("lines") or ())
            saved_spoken = dict(saved.get("spoken") or {})
            saved_visual_speakers = list(saved.get("visual_speakers") or ())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise H3Error("Saved fitted dialogue is missing or unreadable. Generate this dub again.") from exc
    effective_visual_speakers = saved_visual_speakers if saved_visual_speakers else list(visual_speakers or ())

    merged_overrides = load_manual_overrides(dub)
    if manual_overrides:
        merged_overrides.update(manual_overrides)
        save_manual_overrides(dub, merged_overrides)

    yield "Aligning speakers to tracked faces"
    assignments = assign_speakers_to_shots(
        scan, saved_lines, spoken=saved_spoken, visual_speakers=effective_visual_speakers or None,
    )
    decision_summary: dict[str, Any] = {}
    if uncertain_assignments(assignments) and decisions.key_or_none(gemini_api_key):
        yield "Resolving uncertain speakers with Gemini Decision"
        _ls.check_cancelled()
        player = load_player(dub) if source == dub else None
        is_paid = decisions.processing_tier(gemini_api_key) == decisions.TIER_PAID
        max_batches = 12 if is_paid else 4
        batch_tokens = 160_000 if is_paid else 40_000
        assignments = resolve_uncertain_with_gemini_decision(
            video=source, scan=scan, lines=saved_lines, assignments=assignments,
            original_audio=player.original if player is not None else None,
            api_key=gemini_api_key, cache_dir=effective_scan_cache,
            max_tokens_per_batch=batch_tokens, max_batches=max_batches, stats_out=decision_summary,
        )
    automatic = {}
    if merged_overrides:
        manual = assign_speakers_to_shots(scan, saved_lines, spoken=saved_spoken, manual_overrides=merged_overrides)
        for key in merged_overrides.keys() & assignments.keys():
            automatic[f"{key[0]}:{key[1]}"] = assignments[key].to_dict()
            assignments[key] = manual[key]
    windows = plan_lip_sync_windows(
        dub, min(scan.duration, meta.duration), video_size=(meta.width, meta.height), shot_cuts=cuts,
        assignments=assignments, visual_speakers=effective_visual_speakers or None,
        require_assignment=True, tracks={(shot.index, t.track_id): t for shot in scan.shots for t in shot.tracks},
    )
    plan = build_lip_sync_plan_payload(
        dub=dub, scan=scan, lines=saved_lines, spoken=saved_spoken,
        assignments=assignments, windows=windows,
    )
    plan["automatic_assignments"] = automatic
    if decision_summary:
        plan["decision_summary"] = decision_summary
    _save_lip_sync_plan(dub, plan)
    yield plan

