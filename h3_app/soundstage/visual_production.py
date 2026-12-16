"""Pure h3_app visual production helpers shared by Web UI, CLI sync, and batch producers."""

from __future__ import annotations

from typing import Any

from h3_app.soundstage import slots as soundstage_slots
from h3_app.soundstage import speakers as soundstage_speakers
from h3_app.soundstage.visual_timing import script_cues


def project_cast(data: dict[str, Any], runtime=None) -> dict[str, Any]:
    """Parser defaults shared by script preview, illustration cue planner, and headless CLI validation."""
    from h3_app.workflows.drama3 import resolve_speaker, speaker_label

    shown = max(1, min(int(data.get("shown_slots") or 1), soundstage_slots.SOUNDSTAGE_VOICE_SLOTS))
    names: dict[int, str] = {}
    voiced: list[int] = []
    for slot in range(shown):
        save_name = str(data.get(f"voice_{slot}_save_name") or "").strip()
        preset_key = str(data.get(f"voice_{slot}_preset") or "").strip()
        saved_name = ""
        ready = False
        if preset_key and preset_key != soundstage_slots.UPLOAD_VOICE:
            try:
                loaded = soundstage_speakers.load_speaker(preset_key, runtime)
                saved_name = loaded.name
                ready = True
            except Exception:
                _, saved_name = soundstage_speakers.split_key(preset_key)
        elif data.get(f"voice_{slot}_audio"):
            ready = True
        names[slot] = save_name or saved_name or f"Speaker {slot}"
        if ready or data.get(f"voice_{slot}_audio"):
            voiced.append(slot)
    configured = any(name != f"Speaker {slot}" for slot, name in names.items())
    default = speaker_label(voiced[0] if voiced else 0, names)
    return dict(
        default_speaker=default,
        resolve=lambda name: resolve_speaker(name, names) or (None if configured else " ".join(name.split())),
    )


def project_cues(data: dict[str, Any], runtime=None) -> list[dict[str, Any]]:
    """Use the same Cast labels for names, numeric tags, and unlabelled dialogue."""
    text = data.get("text") or ""
    if (data.get("script_mode") or "Basic") == "Basic":
        from h3_app.drama3.serving.tree import strip_drama3_sound_tags

        text = strip_drama3_sound_tags(text)
    return script_cues(text, **project_cast(data, runtime))
