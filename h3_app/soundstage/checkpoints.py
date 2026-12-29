"""Named local snapshots. Restoration always imports into a separate project."""
from __future__ import annotations

import hashlib
import re
import time
import uuid

from h3_app.errors import H3Error


def _directory(store, name):
    store.soundstage_project(name)
    return store.database.parent / "soundstage-checkpoints" / hashlib.sha256(name.encode()).hexdigest()


def list_checkpoints(store, name):
    folder = _directory(store, name)
    return [{"id": f.name, "label": f.stem.split("_", 2)[-1], "bytes": f.stat().st_size,
             "created": f.stat().st_mtime} for f in sorted(folder.glob("*.zip"), reverse=True)
            if f.is_file() and not f.is_symlink()]


def restore_checkpoint(store, runtime, name, checkpoint_id, *, owner="imported"):
    from h3_app.project_transfer.service import import_project_archive

    if not any(item["id"] == checkpoint_id for item in list_checkpoints(store, name)):
        raise H3Error("Checkpoint not found.")
    archive = _directory(store, name) / checkpoint_id
    result = import_project_archive(archive, store=store, runtime=runtime, conflict="rename", owner=owner)
    return result["target_id"]


def save_checkpoint(store, runtime, name, label):
    from h3_app.project_transfer.service import export_project_archive

    label = re.sub(r"[^\w .-]+", "-", str(label or "")).strip(" .-")[:60]
    if not label:
        raise H3Error("Name this checkpoint.")
    folder = _directory(store, name)
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / f"{time.time_ns()}_{uuid.uuid4().hex[:8]}_{label}.zip"
    temp = archive.with_suffix(".part")
    try:
        export_project_archive("soundstage", name, temp, store=store, runtime=runtime)
        temp.replace(archive)
    finally:
        temp.unlink(missing_ok=True)
    return archive.name
