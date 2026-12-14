"""Unified Voice & Sound Preset Library shared across Audio Studio, Soundstage, Dubbing, Storyboard, and H3.

Backed directly by the workspace speaker and sound stores so presets remain private
outside public HTTP output directories while every studio page shares a single catalog.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from h3_app.config import RuntimeConfig
from h3_app.http_cache import file_version
from h3_app.audio import background_music as bgm_store
from h3_app.audio import sounds as sound_store
from h3_app.audio import speakers as speaker_store
from h3_app.audio.background_music import MusicPreset
from h3_app.audio.speakers import SpeakerPreset
from h3_app.audio.sounds import SoundPreset


def list_voice_groups(runtime: RuntimeConfig) -> list[str]:
    return speaker_store.list_groups(runtime)


def create_voice_group(name: str, runtime: RuntimeConfig) -> str:
    return speaker_store.create_group(name, runtime)


def delete_voice_group(name: str, runtime: RuntimeConfig) -> list[SpeakerPreset]:
    return speaker_store.delete_group(name, runtime)


def list_voices(runtime: RuntimeConfig, group: str | None = None) -> list[SpeakerPreset]:
    """List saved voices in one group, or across every group when ``group`` is None."""
    if group is not None:
        return speaker_store.list_speakers(runtime, group)
    items: list[SpeakerPreset] = []
    for scope in list_voice_groups(runtime):
        items.extend(speaker_store.list_speakers(runtime, scope))
    return items


def voice_choices(runtime: RuntimeConfig) -> list[str | tuple[str, str]]:
    return speaker_store.speaker_names(runtime)


def load_voice(key: str, runtime: RuntimeConfig) -> SpeakerPreset:
    return speaker_store.load_speaker(key, runtime)


def match_voice(name: str, runtime: RuntimeConfig, group: str = "Global") -> SpeakerPreset | None:
    return speaker_store.match_speaker(name, runtime, group)


def save_voice(
    name: str,
    audio: str | Path,
    transcript: str,
    runtime: RuntimeConfig,
    *,
    description: str = "",
    group: str = "Global",
) -> SpeakerPreset:
    return speaker_store.save_speaker(name, audio, transcript, runtime, description, group)


def update_voice(
    key: str,
    name: str,
    transcript: str,
    description: str,
    runtime: RuntimeConfig,
) -> SpeakerPreset:
    return speaker_store.update_speaker(key, name, transcript, description, runtime)


def copy_voice(key: str, group: str, runtime: RuntimeConfig) -> SpeakerPreset:
    return speaker_store.copy_speaker(key, group, runtime)


def delete_voice(key: str, runtime: RuntimeConfig) -> None:
    speaker_store.delete_speaker(key, runtime)


def serialize_voice(preset: SpeakerPreset) -> dict[str, Any]:
    return {
        "key": preset.key,
        "name": preset.name,
        "group": preset.group,
        "transcript": preset.transcript,
        "description": preset.description,
        "suffix": preset.audio.suffix.lower(),
        "audio_version": file_version(preset.audio),
    }


def list_sound_presets(runtime: RuntimeConfig) -> list[SoundPreset]:
    return sound_store.list_sounds(runtime)


def load_sound_preset(name: str, runtime: RuntimeConfig) -> SoundPreset:
    return sound_store.load_sound(name, runtime)


def find_sound_preset(name: str, runtime: RuntimeConfig) -> SoundPreset | None:
    return sound_store.find_sound(name, runtime)


def save_sound_preset(
    name: str,
    audio: str | Path,
    description: str,
    duration: int | float,
    runtime: RuntimeConfig,
) -> SoundPreset:
    return sound_store.save_sound(name, audio, description, duration, runtime)


def delete_sound_preset(name: str, runtime: RuntimeConfig) -> None:
    sound_store.delete_sound(name, runtime)


def serialize_sound(preset: SoundPreset) -> dict[str, Any]:
    return {
        "name": preset.name,
        "description": preset.description,
        "duration": preset.duration,
        "suffix": preset.audio.suffix.lower(),
        "audio_version": file_version(preset.audio),
    }


def list_background_music(runtime: RuntimeConfig) -> list[MusicPreset]:
    return bgm_store.list_background_music(runtime)


def load_background_music(name: str, runtime: RuntimeConfig) -> MusicPreset:
    return bgm_store.load_background_music(name, runtime)


def find_background_music(name: str, runtime: RuntimeConfig) -> MusicPreset | None:
    return bgm_store.find_background_music(name, runtime)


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
    return bgm_store.save_background_music(
        name,
        audio,
        runtime,
        description=description,
        model=model,
        duration=duration,
        source=source,
    )


def update_background_music(
    old_name: str,
    new_name: str,
    description: str,
    runtime: RuntimeConfig,
) -> MusicPreset:
    return bgm_store.update_background_music(old_name, new_name, description, runtime)


def delete_background_music(name: str, runtime: RuntimeConfig) -> None:
    bgm_store.delete_background_music(name, runtime)


def serialize_background_music(preset: MusicPreset) -> dict[str, Any]:
    return bgm_store.serialize_background_music(preset)


__all__ = [
    "MusicPreset",
    "SoundPreset",
    "SpeakerPreset",
    "copy_voice",
    "create_voice_group",
    "delete_background_music",
    "delete_sound_preset",
    "delete_voice",
    "delete_voice_group",
    "find_background_music",
    "find_sound_preset",
    "list_background_music",
    "list_sound_presets",
    "list_voice_groups",
    "list_voices",
    "load_background_music",
    "load_sound_preset",
    "load_voice",
    "match_voice",
    "save_background_music",
    "save_sound_preset",
    "save_voice",
    "serialize_background_music",
    "serialize_sound",
    "serialize_voice",
    "update_background_music",
    "update_voice",
    "voice_choices",
]
