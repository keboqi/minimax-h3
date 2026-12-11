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

from .controls import SOUNDSTAGE_VOICE_SLOTS, SOUNDSTAGE_SOUND_SLOTS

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
                                    ("sound", SOUNDSTAGE_SOUND_SLOTS, "shown_sound_slots")):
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
def editing(store, name: str, *, reset_result=False) -> Iterator[dict]:
    """Hold the project's lock, yield its saved data to edit in place, then save it.

    Nothing is saved when the block raises.
    """
    with project_lock(name):
        with store.edit_soundstage_project(name, reset_result=reset_result) as data:
            before = deepcopy(slot_contents(data))
            yield data
            for key, current in slot_contents(data).items():
                if before[key] != current:
                    versions = data.setdefault("_slot_versions", {})
                    versions[key] = versions.get(key, 0) + 1


def edit_project(store, name: str, change: Callable[[dict], Any]) -> Any:
    """Read, change and save project ``name`` under its lock; returns what ``change`` returns."""
    with editing(store, name) as data:
        return change(data)
