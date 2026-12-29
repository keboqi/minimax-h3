"""One lock per saved Soundstage project, shared by every part of the page that changes it.

A project is saved whole: each change reads it, edits it and writes all of it back. Cast jobs
write clips into it from their own threads while the page saves settings, slots, the script or
the video choices, so every change takes the project's lock; otherwise a change that read the
project before a clip arrived would write it back without that clip.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from threading import Lock, RLock
from typing import Any, Callable, Iterator
from weakref import WeakValueDictionary

from h3_app.soundstage.slots import sound_slot_count
from h3_app.soundstage.projects import bump_revision

from .controls import SOUNDSTAGE_VOICE_SLOTS

_INTERNAL_NON_DRAFT_KEYS = frozenset({
    "protected_shots",
    "review_notes",
    "review_ignored",
    "review_approval",
    "draft_rev",
    "performance_rev",
    "render_rev",
    "_slot_versions",
    "_staged_outputs",
    "_performance_draft_rev",
    "applied_music",
    "video_effect_proposal",
    "subtitle_translations",
    "subtitle_overrides",
    "subtitle_refined_lines",
    "video_subtitle_translation_language",
    "video_subtitle_translation_display",
    "video_subtitle_bilingual_order",
    "video_subtitle_secondary_size",
    "video_subtitle_auto_split",
})

# Holders and waiters keep the same lock alive across a rename or deletion.
_LOCKS = WeakValueDictionary()
_GUARD = Lock()


def project_lock(name: str) -> RLock:
    """The lock for project ``name`` (re-entrant, so a change may make another change)."""
    with _GUARD:
        return _LOCKS.setdefault(str(name), RLock())


def slot_contents(data: dict) -> dict:
    """Index fields and visibility by slot, including empty slots and older project fields."""
    slots = {}
    for kind, count, shown_key in (("voice", SOUNDSTAGE_VOICE_SLOTS, "shown_slots"),
                                    ("sound", sound_slot_count(data), "shown_sound_slots")):
        shown = int(data.get(shown_key) or 1)
        for index in range(count):
            slots[f"{kind}:{index}"] = (index < shown, {})
    for field, value in data.items():
        parts = field.split("_", 2)
        if len(parts) == 3:
            slot = slots.get(f"{parts[0]}:{parts[1]}")
            if slot is not None:
                slot[1][parts[2]] = value
    return slots


@contextmanager
def editing(store, name: str, *, reset_result=False, bump: str | None = "draft") -> Iterator[dict]:
    """Hold the project's lock, yield its saved data to edit in place, then save it.

    Nothing is saved when the block raises. Automatically bumps ``draft_rev`` (or another specified
    layer token) when persisted fields actually change.
    """
    with project_lock(name):
        with store.edit_soundstage_project(name, reset_result=reset_result) as data:
            before_slots = deepcopy(slot_contents(data))
            before_draft = {k: deepcopy(v) for k, v in data.items() if k not in _INTERNAL_NON_DRAFT_KEYS}
            yield data
            after_slots = slot_contents(data)
            for key in before_slots.keys() | after_slots.keys():
                if before_slots.get(key) != after_slots.get(key):
                    versions = data.setdefault("_slot_versions", {})
                    versions[key] = versions.get(key, 0) + 1
            if bump == "draft":
                after_draft = {k: v for k, v in data.items() if k not in _INTERNAL_NON_DRAFT_KEYS}
                if after_draft != before_draft:
                    bump_revision(data, "draft")
            elif bump in ("performance", "render"):
                bump_revision(data, bump)


def edit_project(store, name: str, change: Callable[[dict], Any]) -> Any:
    """Read, change and save project ``name`` under its lock; returns what ``change`` returns."""
    with editing(store, name) as data:
        return change(data)
