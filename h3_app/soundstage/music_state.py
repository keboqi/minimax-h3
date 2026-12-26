"""Soundstage project background-music configuration and mix identity helpers."""

from __future__ import annotations

from pathlib import Path

from h3_app.audio.music import MUSIC_MODEL_MUSIC3, normalize_music_model

MUSIC_FIELD = "background_music"
MUSIC_SETTINGS = {"music_volume": 18, "music_ducking": True}
APPLIED_MUSIC = "applied_music"
LOOP_SECONDS = 35


def music_track(data: dict) -> str:
    return data.get(MUSIC_FIELD) or ""


def music_model(data: dict) -> str:
    raw = str(data.get("music_model") or "").strip().lower()
    if raw == "upload":
        return "upload"
    return normalize_music_model(raw or MUSIC_MODEL_MUSIC3)


def music_settings(data: dict) -> dict:
    return {
        "music_enabled": data.get("music_enabled", bool(music_track(data))),
        **{key: data.get(key, default) for key, default in MUSIC_SETTINGS.items()},
    }


def desired_music(data: dict) -> dict:
    settings = music_settings(data)
    return {MUSIC_FIELD: music_track(data), **settings} if settings["music_enabled"] else {}


def applied_music(data: dict) -> dict:
    return data[APPLIED_MUSIC] if APPLIED_MUSIC in data else desired_music(data)


def remember_applied_music(data: dict) -> None:
    """Capture the settings of an older mix before its project settings are edited."""
    data.setdefault(APPLIED_MUSIC, desired_music(data))


def clear_project_music(data: dict) -> None:
    """Discard the cues of a replaced script while keeping the user's music preferences."""
    data.setdefault("music_enabled", bool(music_track(data)))
    data.pop(MUSIC_FIELD, None)
    data.pop(APPLIED_MUSIC, None)
    data.pop("music_auditions", None)
    data.pop("music_take_id", None)


def music_clip(clips: Path, data: dict) -> Path | None:
    track = music_track(data)
    path = clips / Path(track).name
    return path if track and path.is_file() else None


def needs_music_clip(clips: Path, data: dict) -> bool:
    settings = music_settings(data)
    return settings["music_enabled"] and settings["music_volume"] > 0 and music_clip(clips, data) is None


def music_mix_id(data: dict) -> str:
    track = music_track(data)
    settings = music_settings(data)
    volume = settings["music_volume"]
    return f"{track}:{volume}:{int(settings['music_ducking'])}" if settings["music_enabled"] and track and volume else ""
