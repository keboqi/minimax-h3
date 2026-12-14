"""Shared saved background-music library used by both Soundstage and Podcast Studio.

Presets live beside the workspace database (outside public output directories),
following the same atomic manifest/clip layout as saved speakers and sounds.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any

from h3_app.audio.preset_files import (
    AUDIO_SUFFIXES,
    MAX_NAME_LENGTH,
    MAX_PRESETS,
    list_presets,
    normalize_preset_name,
    preset_folder,
    write_preset,
)
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.http_cache import file_version
from h3_app.media_tools import probe_audio_seconds

_LOCK = threading.Lock()
MAX_MUSIC_DESCRIPTION = 2000


@dataclass(frozen=True)
class MusicPreset:
    name: str
    audio: Path
    description: str = ""
    model: str = ""
    duration: float = 0.0
    source: str = "generated"
    saved: float = 0.0


def background_music_root(runtime: RuntimeConfig) -> Path:
    workspace = os.getenv("H3_WORKSPACE_DIR")
    outputs_dir = (
        getattr(runtime, "outputs_dir", None)
        or getattr(runtime, "output_dir", None)
        or getattr(runtime, "script_dir", Path("."))
    )
    base = Path(workspace) if workspace else Path(outputs_dir) / ".h3-workspace"
    return base.resolve() / "background_music"


def normalize_music_name(name: str) -> str:
    return normalize_preset_name(name, "background music")


def _folder(root: Path, name: str) -> Path:
    return preset_folder(root, name, "music")


def _read(folder: Path) -> MusicPreset | None:
    try:
        data = json.loads((folder / "music.json").read_text(encoding="utf-8"))
        audio = folder / str(data["audio"])
        if audio.parent != folder or not audio.is_file():
            return None
        try:
            duration = max(0.0, float(data.get("duration") or 0.0))
        except (TypeError, ValueError):
            duration = 0.0
        try:
            saved_at = float(data.get("saved") or 0.0)
        except (TypeError, ValueError):
            saved_at = 0.0
        return MusicPreset(
            name=str(data["name"]),
            audio=audio,
            description=str(data.get("description") or ""),
            model=str(data.get("model") or ""),
            duration=round(duration, 2),
            source=str(data.get("source") or "generated"),
            saved=saved_at,
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _resolve_duration(source: Path, explicit_duration: float | int | None) -> float:
    if explicit_duration is not None:
        try:
            val = float(explicit_duration)
            if val > 0:
                return round(val, 2)
        except (TypeError, ValueError):
            pass
    try:
        probed = probe_audio_seconds(source)
        if probed and float(probed) > 0:
            return round(float(probed), 2)
    except Exception:
        pass
    return 0.0


def list_background_music(runtime: RuntimeConfig) -> list[MusicPreset]:
    root = background_music_root(runtime)
    return list_presets(root, _read)


def background_music_names(runtime: RuntimeConfig) -> list[str]:
    return [preset.name for preset in list_background_music(runtime)]


def load_background_music(name: str, runtime: RuntimeConfig) -> MusicPreset:
    preset = _read(_folder(background_music_root(runtime), normalize_music_name(name)))
    if preset is None:
        raise H3Error(f'The saved background music "{name}" is no longer available.')
    return preset


def find_background_music(name: str, runtime: RuntimeConfig) -> MusicPreset | None:
    try:
        cleaned = normalize_music_name(name)
    except H3Error:
        return None
    return _read(_folder(background_music_root(runtime), cleaned))


def save_background_music(
    name: str,
    audio: str | Path,
    runtime: RuntimeConfig,
    *,
    description: str = "",
    model: str = "",
    duration: float | int | None = None,
    source: str = "generated",
) -> MusicPreset:
    """Create or replace a saved background music preset from a generated or uploaded audio file."""
    cleaned_name = normalize_music_name(name)
    cleaned_desc = str(description or "").strip()[:MAX_MUSIC_DESCRIPTION]
    cleaned_model = str(model or "").strip()[:40]
    cleaned_source = "uploaded" if str(source or "").strip().lower() == "uploaded" else "generated"
    src_path = Path(str(audio or ""))
    if not str(audio or "") or not src_path.is_file():
        raise H3Error("Upload or generate a music track before saving it to the library.")
    suffix = src_path.suffix.lower()
    if suffix not in AUDIO_SUFFIXES:
        raise H3Error("Save a WAV, FLAC, MP3, OGG, M4A, AAC, Opus or WebM audio track.")
    resolved_duration = _resolve_duration(src_path, duration)
    root = background_music_root(runtime)
    folder = _folder(root, cleaned_name)
    with _LOCK:
        if not folder.is_dir() and len(list_background_music(runtime)) >= MAX_PRESETS:
            raise H3Error(f"Delete a saved background music track first; at most {MAX_PRESETS} are kept.")
        write_preset(
            folder,
            src_path,
            f"music{suffix}",
            "music.json",
            {
                "name": cleaned_name,
                "description": cleaned_desc,
                "model": cleaned_model,
                "duration": resolved_duration,
                "source": cleaned_source,
            },
        )
    return load_background_music(cleaned_name, runtime)


def update_background_music(
    old_name: str,
    new_name: str,
    description: str,
    runtime: RuntimeConfig,
) -> MusicPreset:
    """Rename and/or edit the description of a saved background music preset."""
    old_clean = normalize_music_name(old_name)
    new_clean = normalize_music_name(new_name)
    cleaned_desc = str(description or "").strip()[:MAX_MUSIC_DESCRIPTION]
    root = background_music_root(runtime)
    old_folder = _folder(root, old_clean)
    new_folder = _folder(root, new_clean)
    with _LOCK:
        existing = _read(old_folder)
        if existing is None:
            raise H3Error(f'The saved background music "{old_name}" does not exist.')
        if new_folder != old_folder and new_folder.exists():
            raise H3Error(f'Background music "{new_clean}" already exists. Choose a different name.')
        suffix = existing.audio.suffix.lower()
        write_preset(
            new_folder,
            existing.audio,
            f"music{suffix}",
            "music.json",
            {
                "name": new_clean,
                "description": cleaned_desc,
                "model": existing.model,
                "duration": existing.duration,
                "source": existing.source,
            },
        )
        if new_folder != old_folder and old_folder.is_dir():
            shutil.rmtree(old_folder, ignore_errors=True)
    return load_background_music(new_clean, runtime)


def delete_background_music(name: str, runtime: RuntimeConfig) -> None:
    folder = _folder(background_music_root(runtime), normalize_music_name(name))
    with _LOCK:
        if not folder.is_dir():
            raise H3Error(f'The saved background music "{name}" does not exist.')
        shutil.rmtree(folder)


def serialize_background_music(preset: MusicPreset) -> dict[str, Any]:
    return {
        "name": preset.name,
        "description": preset.description,
        "model": preset.model,
        "duration": round(float(preset.duration or 0.0), 2),
        "source": preset.source,
        "suffix": preset.audio.suffix.lower(),
        "saved": preset.saved or time.time(),
        "audio_version": file_version(preset.audio),
    }


__all__ = [
    "AUDIO_SUFFIXES",
    "MAX_NAME_LENGTH",
    "MAX_PRESETS",
    "MusicPreset",
    "background_music_names",
    "background_music_root",
    "delete_background_music",
    "find_background_music",
    "list_background_music",
    "load_background_music",
    "normalize_music_name",
    "save_background_music",
    "serialize_background_music",
    "update_background_music",
]
