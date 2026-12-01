"""FFmpeg 24 fps window slicing, full-video splicing, and per-shot preview clip assembly."""

from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
from typing import Any, Sequence
from uuid import uuid4

from h3_app.errors import H3Error
from h3_app.processes import run_media_process
from h3_app.provenance import copy_snapshot
from h3_app.workflows.lip_sync import FPS

from .lip_sync_plan import LipSyncWindow, load_lip_sync_plan
from .lip_sync_takes import (
    _plan_shot_bounds,
    _takes_dir,
    _window_cache_dir,
    load_lip_sync_takes,
    save_lip_sync_takes,
)

def _extract_window_slice(
    source: Path,
    window: LipSyncWindow,
    destination: Path,
    *,
    pad: bool = True,
    timeout: int = 180,
) -> Path:
    """Slice a single 24 fps CFR video window, optionally cloning trailing frames to H3's grid."""
    target_frames = window.render_frames if pad else window.source_frames
    duration = max(window.source_frames / FPS, window.end - window.start)
    # Fast-seek 2s before the window, then frame-accurately trim inside the filtergraph
    # so the slice aligns to the exact same frame as assemble_lip_sync_video.
    fast_seek = max(0.0, window.start - 2.0)
    trim_offset = max(0.0, window.start - fast_seek)
    # Give trim a tiny safety margin so fps=24 never starves on the last real frame when
    # resampling fractional-fps sources; trim=end_frame then clamps to source_frames so we
    # never bleed into the next shot, and tpad clones the final frame so -frames:v always
    # produces exactly target_frames even when the video stream ends slightly early.
    trim_duration = duration + (2.0 / FPS)
    filters = [
        f"trim=start={trim_offset:.6f}:duration={trim_duration:.6f}",
        "setpts=PTS-STARTPTS",
        f"fps={FPS}",
        f"trim=end_frame={window.source_frames}",
        "format=yuv420p",
        f"tpad=stop_mode=clone:stop={target_frames}",
    ]
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        *(["-ss", f"{fast_seek:.6f}"] if fast_seek > 0.0 else []),
        "-i", str(source),
        "-an", "-sn",
        "-vf", ",".join(filters),
        "-frames:v", str(target_frames),
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "14",
        "-pix_fmt", "yuv420p",
        str(destination),
    ]
    proc = run_media_process(cmd, capture_output=True, text=True, timeout=timeout, partial_outputs=(destination,))
    if proc.returncode != 0 or not destination.is_file():
        raise H3Error(f"Could not slice lip-sync window: {proc.stderr.strip()}")
    from . import lip_sync as _ls
    actual_frames = _ls.probe_video_metadata(destination).frame_count
    if actual_frames != target_frames:
        raise H3Error(
            f"Lip-sync window slice produced {actual_frames} frame(s), expected {target_frames} "
            f"(shot {window.shot_index + 1}, {window.start:.2f}s–{window.end:.2f}s)."
        )
    return destination


def _build_splice_filter_graph(
    dub: Path,
    rendered_windows: Sequence[tuple[LipSyncWindow, Path]],
    meta: Any,
    start_frame: int,
    end_frame: int,
) -> tuple[list[str], list[str], str]:
    """Build ffmpeg inputs and filter_complex graph splicing rendered windows onto [start_frame, end_frame)."""
    rate = Fraction(meta.fps).limit_denominator(100000)
    fps_str = f"{rate.numerator}/{rate.denominator}"
    time_base = f"{rate.denominator}/{rate.numerator}"
    # Cover rounding at the splice boundary, including a one-frame patch downsampled below 24 fps.
    patch_padding = max(1, math.ceil(FPS / rate))

    ordered = sorted(rendered_windows, key=lambda item: item[0].start)
    inputs = ["-i", str(dub)]
    filter_parts: list[str] = []
    concat_labels: list[str] = []
    cursor = start_frame
    seg_index = 0

    def add_source_segment(seg_start: int, seg_end: int) -> None:
        nonlocal seg_index
        if seg_end <= seg_start:
            return
        label = f"v{seg_index}"
        seg_index += 1
        filter_parts.append(
            f"[0:v]fps={fps_str}:start_time=0,"
            f"trim=start_frame={seg_start}:end_frame={seg_end},setpts=PTS-STARTPTS,format=yuv420p[{label}]"
        )
        concat_labels.append(f"[{label}]")

    for window, rendered_path in ordered:
        if not rendered_path.is_file():
            raise H3Error(f"Rendered lip-sync window is missing: {rendered_path.name}")
        patch_start = round(window.start * rate)
        win_start = max(cursor, patch_start)
        win_end = min(end_frame, round(window.end * rate))
        if win_end <= win_start:
            continue
        add_source_segment(cursor, win_start)
        input_idx = len(inputs) // 2
        inputs += ["-i", str(rendered_path)]
        label = f"v{seg_index}"
        seg_index += 1
        patch_offset = win_start - patch_start
        patch_end = patch_offset + win_end - win_start
        filter_parts.append(
            f"[{input_idx}:v]trim=end_frame={window.source_frames},setpts=PTS-STARTPTS,"
            f"tpad=stop_mode=clone:stop={patch_padding},fps={fps_str}:start_time=0,"
            f"trim=start_frame={patch_offset}:end_frame={patch_end},setpts=PTS-STARTPTS,"
            f"scale={meta.width}:{meta.height}:flags=lanczos,format=yuv420p[{label}]"
        )
        concat_labels.append(f"[{label}]")
        cursor = win_end

    add_source_segment(cursor, end_frame)
    if not concat_labels:
        raise H3Error("No video segments were produced for lip-sync assembly.")
    # Number every frame on the common output timeline so concat duration rounding cannot accumulate.
    filter_parts.append(
        f"{''.join(concat_labels)}concat=n={len(concat_labels)}:v=1:a=0,settb={time_base},setpts=N[vout]"
    )
    return inputs, filter_parts, fps_str


def assemble_lip_sync_video(
    dub: Path,
    rendered_windows: Sequence[tuple[LipSyncWindow, Path]],
    destination: Path,
    *,
    timeout: int = 600,
) -> Path:
    """Splice rendered lip-sync windows onto the full video and copy audio/subtitle tracks from dub."""
    if not rendered_windows:
        raise H3Error("No rendered lip-sync windows to assemble.")
    from . import lip_sync as _ls
    meta = _ls.probe_video_metadata(dub)
    rate = Fraction(meta.fps).limit_denominator(100000)
    total_frames = max(1, round(meta.duration * rate))
    inputs, filter_parts, fps_str = _build_splice_filter_graph(dub, rendered_windows, meta, 0, total_frames)
    encoder = "h264_nvenc" if _ls.has_encoder("h264_nvenc") else "libx264"
    video_args = (
        ["-c:v", encoder, "-preset", "p5", "-cq", "19"]
        if encoder == "h264_nvenc"
        else ["-c:v", encoder, "-preset", "medium", "-crf", "18"]
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix(destination.suffix + ".partial")
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        *inputs,
        "-filter_complex", ";".join(filter_parts),
        "-map", "[vout]",
        "-map", "0:a?",
        "-map", "0:s?",
        *video_args,
        "-r", fps_str,
        "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        "-disposition:a:0", "default",
        "-c:s", "copy",
        "-movflags", "+faststart",
        "-f", "mp4",
        str(pending),
    ]
    try:
        proc = run_media_process(cmd, capture_output=True, text=True, timeout=timeout, partial_outputs=(pending,))
        if proc.returncode != 0 or not pending.is_file():
            raise H3Error(f"Could not assemble lip-synced video: {proc.stderr.strip()}")
        _ls.check_cancelled()
        pending.replace(destination)
        copy_snapshot(dub, destination)
        return destination
    finally:
        pending.unlink(missing_ok=True)



def lip_sync_take_preview_path(dub: Path, shot_key: str, take_id: str, *, build_missing: bool = False) -> Path | None:
    """Return the validated local MP4 preview path for one shot take, optionally building it on demand."""
    registry = load_lip_sync_takes(dub)
    entry = registry.get("shots", {}).get(shot_key)
    if not isinstance(entry, dict):
        return None
    takes_root = _takes_dir(dub).resolve()
    cache_dir = _window_cache_dir(dub)
    for take in entry.get("takes") or ():
        if take.get("id") != take_id:
            continue
        name = take.get("preview_file")
        if name and "/" not in str(name) and "\\" not in str(name):
            candidate = (takes_root / str(name)).resolve()
            if candidate.parent == takes_root and candidate.is_file():
                return candidate
        if not build_missing:
            return None
        win_pairs: list[tuple[LipSyncWindow, Path]] = []
        for item in take.get("windows") or ():
            cache_name = item.get("cache_file") if isinstance(item, dict) else None
            win_data = item.get("window") if isinstance(item, dict) else None
            if not cache_name or not isinstance(win_data, dict):
                return None
            cpath = cache_dir / str(cache_name)
            if not cpath.is_file():
                return None
            win_pairs.append((LipSyncWindow(**win_data), cpath))
        if not win_pairs:
            return None
        plan = load_lip_sync_plan(dub)
        bounds = _plan_shot_bounds(plan).get(int(take.get("shot_index", 0))) if plan else None
        preview_name = f"shot_{int(take.get('shot_index', 0)):03d}_{take_id}_{uuid4().hex[:6]}.mp4"
        dest = _takes_dir(dub) / preview_name
        from . import lip_sync as _ls
        _ls.build_shot_preview_clip(
            dub, win_pairs, dest,
            shot_start=bounds[0] if bounds else None,
            shot_end=bounds[1] if bounds else None,
        )
        take["preview_file"] = preview_name
        save_lip_sync_takes(dub, registry)
        return dest
    return None


def build_shot_preview_clip(
    dub: Path,
    shot_windows: Sequence[tuple[LipSyncWindow, Path]],
    destination: Path,
    *,
    shot_start: float | None = None,
    shot_end: float | None = None,
    timeout: int = 180,
) -> Path:
    """Splice one shot's rendered window(s) onto that shot's clip range with dubbed audio."""
    if not shot_windows:
        raise H3Error("No rendered lip-sync windows for shot preview.")
    from . import lip_sync as _ls
    meta = _ls.probe_video_metadata(dub)
    rate = Fraction(meta.fps).limit_denominator(100000)
    total_frames = max(1, round(meta.duration * rate))

    win_min = min(w.start for w, _ in shot_windows)
    win_max = max(w.end for w, _ in shot_windows)
    clip_start = max(0.0, min(win_min, float(shot_start) if shot_start is not None else win_min))
    clip_end = min(meta.duration, max(win_max, float(shot_end) if shot_end is not None else win_max))
    start_frame = max(0, round(clip_start * rate))
    end_frame = min(total_frames, max(start_frame + 1, round(clip_end * rate)))
    actual_start = float(start_frame / rate)
    actual_dur = max(0.05, float((end_frame - start_frame) / rate))

    inputs, filter_parts, fps_str = _build_splice_filter_graph(dub, shot_windows, meta, start_frame, end_frame)
    audio_idx = len(inputs) // 2
    inputs += ["-ss", f"{actual_start:.6f}", "-t", f"{actual_dur:.6f}", "-i", str(dub)]
    encoders = (
        [("h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "21"]),
         ("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"])]
        if _ls.has_encoder("h264_nvenc")
        else [("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"])]
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix(destination.suffix + ".partial")
    last_error = ""
    try:
        for _enc_name, video_args in encoders:
            pending.unlink(missing_ok=True)
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                *inputs,
                "-filter_complex", ";".join(filter_parts),
                "-map", "[vout]",
                "-map", f"{audio_idx}:a?",
                *video_args,
                "-r", fps_str,
                "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k",
                "-shortest",
                "-movflags", "+faststart",
                "-f", "mp4",
                str(pending),
            ]
            proc = run_media_process(cmd, capture_output=True, text=True, timeout=timeout, partial_outputs=(pending,))
            if proc.returncode == 0 and pending.is_file():
                _ls.check_cancelled()
                pending.replace(destination)
                return destination
            last_error = (proc.stderr or "").strip()
        raise H3Error(f"Could not build shot preview clip: {last_error}")
    finally:
        pending.unlink(missing_ok=True)

