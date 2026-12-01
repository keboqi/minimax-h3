"""Window render cache, per-shot lip-sync take registry, and run report persistence."""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Sequence
from uuid import uuid4

import numpy as np

from h3_app.errors import H3Error

from .lip_sync_match import ShotSpeakerAssignment, uncertain_assignments, video_fingerprint
from .lip_sync_plan import (
    DEFAULT_LIP_SYNC_ENGINE,
    DEFAULT_MAX_FACE_SIZE,
    DEFAULT_MIN_FACE_SIZE,
    LipSyncWindow,
    REPORT_FILE,
    TAKE_ORIGINAL,
    TAKES_DIR,
    TAKES_FILE,
    WINDOW_CACHE_DIR,
    _NO_FACE_MARKERS,
)
from .results import player_folder

def window_cache_key(
    dub: Path,
    window: LipSyncWindow,
    dialogue: np.ndarray,
    *,
    crop_size: int,
    strength: float,
    seed: int,
    refinement: dict[str, Any],
    engine: str = DEFAULT_LIP_SYNC_ENGINE,
    engine_options: dict[str, Any] | None = None,
) -> str:
    """Deterministic key for caching one rendered window so retries/edits skip unchanged shots."""
    payload = {
        "version": {"h3": 7, "musetalk": 7}.get(engine, 5),
        "engine": str(engine),
        "dub": [dub.name, video_fingerprint(dub)],
        "window": [
            window.shot_index, window.speaker, window.first_frame, window.source_frames,
            window.render_frames, window.active_start_frame, window.active_end_frame,
            list(window.face_target) if window.face_target is not None else None,
        ],
        "render": [int(crop_size), round(float(strength), 4), int(seed)],
        "refinement": refinement,
        "dialogue_sha256": hashlib.sha256(np.ascontiguousarray(dialogue).tobytes()).hexdigest(),
    }
    if engine_options:
        payload["engine_options"] = engine_options
    raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


def _window_cache_dir(dub: Path) -> Path:
    return player_folder(dub) / WINDOW_CACHE_DIR


def _store_cached_window(source: Path, cache_path: Path) -> Path:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, cache_path)
        return cache_path
    finally:
        temporary.unlink(missing_ok=True)



def shot_key_str(shot_index: int, speaker: str) -> str:
    return f"{int(shot_index)}:{speaker}"


def parse_shot_key(raw: str | tuple[int, str]) -> tuple[int, str]:
    if isinstance(raw, tuple) and len(raw) == 2:
        return int(raw[0]), str(raw[1])
    text = str(raw or "")
    if ":" not in text:
        raise H3Error(f"Invalid shot key: {raw!r}. Expected '<shot_index>:<speaker>'.")
    idx_str, speaker = text.split(":", 1)
    try:
        idx = int(idx_str)
    except ValueError as exc:
        raise H3Error(f"Invalid shot index in shot key: {raw!r}.") from exc
    if not speaker:
        raise H3Error(f"Missing speaker in shot key: {raw!r}.")
    return idx, speaker


def _takes_dir(dub: Path) -> Path:
    return player_folder(dub) / TAKES_DIR


def _empty_takes_registry(dub: Path) -> dict[str, Any]:
    return {
        "version": 1,
        "dub": dub.name,
        "dub_fingerprint": video_fingerprint(dub) if dub.is_file() else None,
        "shots": {},
        "assembled": None,
    }


def load_lip_sync_takes(dub: Path) -> dict[str, Any]:
    """Read persisted per-shot lip-sync takes for a dub, pruning missing cache files."""
    base = _empty_takes_registry(dub)
    path = player_folder(dub) / TAKES_FILE
    if not path.is_file():
        return base
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return base
    if not isinstance(raw, dict):
        return base
    if raw.get("dub") != dub.name:
        return base
    fp = base["dub_fingerprint"]
    if fp and raw.get("dub_fingerprint") and raw.get("dub_fingerprint") != fp:
        return base

    cache_dir = _window_cache_dir(dub)
    takes_dir = _takes_dir(dub)
    cleaned_shots: dict[str, dict[str, Any]] = {}
    raw_shots = raw.get("shots")
    if isinstance(raw_shots, dict):
        for key, entry in raw_shots.items():
            if not isinstance(entry, dict):
                continue
            valid_takes: list[dict[str, Any]] = []
            for take in entry.get("takes") or ():
                if not isinstance(take, dict) or not take.get("id"):
                    continue
                win_entries = take.get("windows") or []
                if not isinstance(win_entries, list) or not win_entries:
                    continue
                all_present = True
                for item in win_entries:
                    cache_name = item.get("cache_file") if isinstance(item, dict) else None
                    if not cache_name or not (cache_dir / cache_name).is_file():
                        all_present = False
                        break
                if not all_present:
                    continue
                copied = dict(take)
                preview_name = copied.get("preview_file")
                if preview_name and not (takes_dir / preview_name).is_file():
                    copied["preview_file"] = None
                valid_takes.append(copied)
            active = str(entry.get("active_take_id") or TAKE_ORIGINAL)
            valid_ids = {tk["id"] for tk in valid_takes}
            if active != TAKE_ORIGINAL and active not in valid_ids:
                active = valid_takes[-1]["id"] if valid_takes else TAKE_ORIGINAL
            if valid_takes or active == TAKE_ORIGINAL:
                cleaned_shots[str(key)] = {
                    "active_take_id": active,
                    "takes": valid_takes,
                    "next_number": max(
                        int(entry.get("next_number") or 1),
                        max((int(tk.get("number") or 0) for tk in valid_takes), default=0) + 1,
                    ),
                }
    assembled = raw.get("assembled")
    if not isinstance(assembled, dict):
        assembled = None
    return {
        "version": 1,
        "dub": dub.name,
        "dub_fingerprint": fp,
        "shots": cleaned_shots,
        "assembled": assembled,
    }


def save_lip_sync_takes(dub: Path, registry: dict[str, Any]) -> bool:
    """Persist per-shot lip-sync takes atomically beside the dub."""
    folder = player_folder(dub)
    destination = folder / TAKES_FILE
    temporary = folder / f"{TAKES_FILE}.{uuid4().hex}.tmp"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        temporary.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, destination)
    except OSError:
        return False
    finally:
        temporary.unlink(missing_ok=True)
    return True



def _plan_shot_bounds(plan: dict[str, Any]) -> dict[int, tuple[float, float]]:
    return {
        int(s["index"]): (float(s["start"]), float(s["end"]))
        for s in (plan.get("shots") or ())
        if isinstance(s, dict) and "index" in s
    }


def _settings_snapshot(
    engine: str,
    *,
    strength: float,
    feather: int,
    bbox_shift: int,
    inference_steps: int,
    guidance_scale: float,
) -> dict[str, Any]:
    return {
        "strength": round(float(strength), 3) if engine == "h3" else None,
        "feather": int(feather),
        "bbox_shift": int(bbox_shift) if engine == "musetalk" else None,
        "inference_steps": int(inference_steps) if engine == "latentsync" else None,
        "guidance_scale": round(float(guidance_scale), 2) if engine == "latentsync" else None,
    }


def _record_shot_take(
    dub: Path,
    registry: dict[str, Any],
    *,
    shot_index: int,
    speaker: str,
    engine: str,
    settings: dict[str, Any],
    track_id: int | None,
    shot_windows: Sequence[tuple[LipSyncWindow, Path]],
    shot_start: float | None = None,
    shot_end: float | None = None,
    build_preview: bool = True,
    force_new: bool = False,
) -> dict[str, Any]:
    """Record a rendered shot take in the registry and optionally build its preview clip."""
    key = shot_key_str(shot_index, speaker)
    shots = registry.setdefault("shots", {})
    entry = shots.get(key)
    if not isinstance(entry, dict):
        entry = {"active_take_id": TAKE_ORIGINAL, "takes": [], "next_number": 1}
        shots[key] = entry
    takes: list[dict[str, Any]] = entry.setdefault("takes", [])
    cache_files = [path.name for _, path in shot_windows]
    if not force_new:
        for existing in reversed(takes):
            ex_files = [item.get("cache_file") for item in existing.get("windows") or ()]
            if ex_files == cache_files and existing.get("engine") == engine and existing.get("track_id") == track_id:
                if build_preview and not existing.get("preview_file"):
                    preview_name = f"shot_{shot_index:03d}_{existing['id']}_{uuid4().hex[:6]}.mp4"
                    try:
                        from . import lip_sync as _ls
                        _ls.build_shot_preview_clip(
                            dub, shot_windows, _takes_dir(dub) / preview_name,
                            shot_start=shot_start, shot_end=shot_end,
                        )
                        existing["preview_file"] = preview_name
                    except Exception:
                        pass
                entry["active_take_id"] = existing["id"]
                return existing

    number = max(
        int(entry.get("next_number") or 1),
        max((int(tk.get("number") or 0) for tk in takes), default=0) + 1,
    )
    take_id = f"t{number}"
    entry["next_number"] = number + 1
    preview_file: str | None = None
    if build_preview:
        preview_name = f"shot_{shot_index:03d}_{take_id}_{uuid4().hex[:6]}.mp4"
        try:
            from . import lip_sync as _ls
            _ls.build_shot_preview_clip(
                dub, shot_windows, _takes_dir(dub) / preview_name,
                shot_start=shot_start, shot_end=shot_end,
            )
            preview_file = preview_name
        except Exception:
            preview_file = None

    first_win = shot_windows[0][0]
    take_record = {
        "id": take_id,
        "number": number,
        "shot_index": int(shot_index),
        "speaker": str(speaker),
        "created_at": time.time(),
        "engine": str(engine),
        "settings": dict(settings),
        "track_id": track_id,
        "face_target": list(first_win.face_target) if first_win.face_target is not None else None,
        "preview_file": preview_file,
        "windows": [
            {"window": asdict(win), "cache_file": path.name}
            for win, path in shot_windows
        ],
    }
    takes.append(take_record)
    entry["active_take_id"] = take_id
    return take_record


def select_lip_sync_shot_take(dub: Path, shot_key: str, take_id: str) -> dict[str, Any]:
    """Choose which saved take (or 'original') is active for a shot."""
    parse_shot_key(shot_key)
    registry = load_lip_sync_takes(dub)
    shots = registry.setdefault("shots", {})
    entry = shots.get(shot_key)
    if take_id == TAKE_ORIGINAL:
        if not isinstance(entry, dict):
            entry = {"active_take_id": TAKE_ORIGINAL, "takes": [], "next_number": 1}
            shots[shot_key] = entry
        else:
            entry["active_take_id"] = TAKE_ORIGINAL
        save_lip_sync_takes(dub, registry)
        return registry
    if not isinstance(entry, dict) or not any(tk.get("id") == take_id for tk in entry.get("takes") or ()):
        raise H3Error(f"Take {take_id!r} was not found for shot {shot_key}.")
    entry["active_take_id"] = take_id
    save_lip_sync_takes(dub, registry)
    return registry


def delete_lip_sync_shot_take(dub: Path, shot_key: str, take_id: str) -> dict[str, Any]:
    """Delete one saved take for a shot and update the active take if needed."""
    parse_shot_key(shot_key)
    registry = load_lip_sync_takes(dub)
    entry = registry.get("shots", {}).get(shot_key)
    if not isinstance(entry, dict):
        raise H3Error(f"No takes found for shot {shot_key}.")
    takes = list(entry.get("takes") or ())
    removed = [tk for tk in takes if tk.get("id") == take_id]
    if not removed:
        raise H3Error(f"Take {take_id!r} was not found for shot {shot_key}.")
    remaining = [tk for tk in takes if tk.get("id") != take_id]
    entry["takes"] = remaining
    if entry.get("active_take_id") == take_id:
        entry["active_take_id"] = remaining[-1]["id"] if remaining else TAKE_ORIGINAL
    preview_name = removed[0].get("preview_file")
    if preview_name:
        try:
            (_takes_dir(dub) / str(preview_name)).unlink(missing_ok=True)
        except OSError:
            pass
    save_lip_sync_takes(dub, registry)
    return registry


def clear_lip_sync_history_takes(dub: Path) -> dict[str, Any]:
    """Remove non-active per-shot lip-sync takes, keeping only each shot's active take."""
    if dub.suffix.lower() != ".mp4" and dub.with_suffix(".mp4").is_file():
        dub = dub.with_suffix(".mp4")
    folder = player_folder(dub)
    if not folder.is_dir():
        return {"kept_takes": 0, "removed_takes": 0, "removed_files": 0, "freed_bytes": 0, "registry": None}

    registry = load_lip_sync_takes(dub)
    kept_takes = 0
    removed_takes = 0
    for entry in (registry.get("shots") or {}).values():
        if not isinstance(entry, dict):
            continue
        active_id = str(entry.get("active_take_id") or TAKE_ORIGINAL)
        takes = list(entry.get("takes") or ())
        kept = [] if active_id == TAKE_ORIGINAL else [tk for tk in takes if tk.get("id") == active_id]
        kept_takes += len(kept)
        removed_takes += len(takes) - len(kept)
        entry["takes"] = kept

    kept_previews = {
        str(tk["preview_file"])
        for entry in (registry.get("shots") or {}).values()
        if isinstance(entry, dict)
        for tk in (entry.get("takes") or ())
        if tk.get("preview_file")
    }
    kept_caches = {
        str(win["cache_file"])
        for entry in (registry.get("shots") or {}).values()
        if isinstance(entry, dict)
        for tk in (entry.get("takes") or ())
        for win in (tk.get("windows") or ())
        if isinstance(win, dict) and win.get("cache_file")
    }

    removed_files = 0
    freed_bytes = 0

    def prune_dir(directory: Path, keep_names: set[str]) -> None:
        nonlocal removed_files, freed_bytes
        if not directory.is_dir() or directory.is_symlink():
            return
        try:
            items = list(directory.iterdir())
        except OSError:
            return
        for item in items:
            try:
                if item.is_file() and not item.is_symlink() and item.name not in keep_names:
                    size = item.stat().st_size
                    item.unlink(missing_ok=True)
                    removed_files += 1
                    freed_bytes += size
            except OSError:
                continue

    prune_dir(_takes_dir(dub), kept_previews)
    prune_dir(_window_cache_dir(dub), kept_caches)

    if (folder / TAKES_FILE).is_file() or removed_takes > 0:
        save_lip_sync_takes(dub, registry)

    return {
        "kept_takes": kept_takes,
        "removed_takes": removed_takes,
        "removed_files": removed_files,
        "freed_bytes": freed_bytes,
        "registry": registry,
    }


def _is_no_face_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in _NO_FACE_MARKERS)


def _format_clock(seconds: float) -> str:
    s = max(0.0, float(seconds))
    minutes = int(s // 60)
    return f"{minutes}:{s - minutes * 60:04.1f}"


def _window_location(window: LipSyncWindow) -> str:
    return f"Shot {window.shot_index + 1}, {_format_clock(window.start)}–{_format_clock(window.end)}, {window.speaker}"


def _short_error(exc: Exception) -> str:
    text = " ".join(str(exc).split()).strip()
    return text[:240] if text else exc.__class__.__name__


def _save_lip_sync_report(
    dub: Path,
    *,
    output: Path,
    backend: str,
    engine: str = DEFAULT_LIP_SYNC_ENGINE,
    total_windows: int,
    cached_windows: int,
    skipped_windows: int,
    assignments: dict[tuple[int, str], ShotSpeakerAssignment],
    failed_windows: Sequence[dict[str, Any]] = (),
    filtered_windows: int = 0,
    face_size_range: tuple[float, float] = (DEFAULT_MIN_FACE_SIZE, DEFAULT_MAX_FACE_SIZE),
) -> None:
    folder = player_folder(dub)
    if not folder.is_dir():
        return
    failed_list = list(failed_windows)
    report = {
        "output": output.name,
        "backend": backend,
        "engine": engine,
        "total_windows": total_windows,
        "cached_windows": cached_windows,
        "rendered_windows": max(0, total_windows - cached_windows - skipped_windows - len(failed_list)),
        "skipped_windows": skipped_windows,
        "failed_windows": failed_list,
        "filtered_windows": filtered_windows,
        "face_size_range": [round(float(face_size_range[0]), 4), round(float(face_size_range[1]), 4)],
        "uncertain_count": len(uncertain_assignments(assignments)),
        "assignments": [
            item.to_dict()
            for item in sorted(assignments.values(), key=lambda a: (a.shot_index, a.speaker))
        ],
    }
    destination = folder / REPORT_FILE
    temporary = folder / f"{REPORT_FILE}.{uuid4().hex}.tmp"
    try:
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, destination)
    except OSError:
        pass
    finally:
        temporary.unlink(missing_ok=True)

