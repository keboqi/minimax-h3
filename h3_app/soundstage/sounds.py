"""Compatibility re-exports from `h3_app.audio.sounds`."""

from h3_app.audio.sounds import (
    AUDIO_SUFFIXES,
    MAX_NAME_LENGTH,
    MAX_PRESETS,
    SoundPreset,
    delete_sound,
    find_sound,
    list_sounds,
    load_sound,
    normalize_sound_name,
    save_sound,
    sound_names,
    sounds_root,
)

__all__ = [
    "AUDIO_SUFFIXES",
    "MAX_NAME_LENGTH",
    "MAX_PRESETS",
    "SoundPreset",
    "delete_sound",
    "find_sound",
    "list_sounds",
    "load_sound",
    "normalize_sound_name",
    "save_sound",
    "sound_names",
    "sounds_root",
]
