"""Portable Avatar video projects. GPU caches are local to the renderer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time

from h3_app.catalog import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from h3_app.errors import H3Error
from h3_app.take_cleanup import ensure_project_idle
from h3_app.vidu_s3 import projects

from .archive import (
    _StagingTransaction, _contained_path, _schedule_obsolete_deletes,
    _transfer_result, _unique_name,
)


def _map_media(data, convert):
    """Use the same traversal for export, cache validation and import."""
    for key in ("updated_at", "file_versions"):
        data.pop(key, None)
    for key, extensions in (("portrait", IMAGE_EXTENSIONS), ("audio", AUDIO_EXTENSIONS)):
        if data.get(key):
            data[key] = convert(data[key], extensions)
    for key in ("reference_timeline", "prompt_timeline", "takes"):
        if not isinstance(data.get(key), list) or not all(isinstance(x, dict) for x in data[key]):
            raise H3Error(f"Invalid Avatar {key}.")
    for event in data["reference_timeline"]:
        images = event.get("images", [])
        if not isinstance(images, list):
            raise H3Error("Invalid Avatar reference images.")
        event["images"] = [convert(image, IMAGE_EXTENSIONS) for image in images]
    take_ids = set()
    for take in data["takes"]:
        if not isinstance(take.get("id"), str) or not take["id"] or take["id"] in take_ids:
            raise H3Error("Invalid Avatar take ID.")
        take_ids.add(take["id"])
        for key in ("draft_latent", "kv_dir", "kv_checkpoints", "review"):
            take.pop(key, None)
        # New takes are prepended. A stable filename keeps older videos in place.
        video_key = hashlib.sha256(take["id"].encode()).hexdigest()[:24]
        take["video"] = convert(take.get("video"), VIDEO_EXTENSIONS, video_key)


def media_roots(root, runtime):
    roots = [root / "avatar", Path(runtime.output_dir), Path(runtime.outputs_dir)]
    if getattr(runtime, "input_dir", None):
        roots.append(Path(runtime.input_dir))
    return [p.resolve() for p in roots]


def portrait_source(value, roots):
    if not isinstance(value, str) or not value:
        return None
    try:
        path = Path(value).resolve()
        if path.suffix.lower() in IMAGE_EXTENSIONS and any(p in path.parents for p in roots) and path.is_file():
            return "image", path
    except (OSError, ValueError):
        pass
    return None


def portable_project(project_id, *, store, runtime):
    root = projects.workspace_root(runtime, store)
    data = projects.load_project(root, "imported", project_id)
    roots = media_roots(root, runtime)
    files = {}

    def pack(value, extensions, video_key=None):
        if not isinstance(value, str) or not value:
            raise H3Error("Invalid Avatar media path.")
        path = Path(value).resolve()
        if path.suffix.lower() not in extensions or not any(p in path.parents for p in roots):
            raise H3Error(f"Unsupported Avatar media: {path.name}")
        if path not in files:
            if not path.is_file():
                raise H3Error(f"Missing Avatar media: {path.name}")
            files[path] = f"media/{video_key or len(files)}{path.suffix.lower()}"
        return files[path]

    _map_media(data, pack)
    return data, files


def export_avatar(plan, project_id, *, store, runtime):
    data, files = portable_project(project_id, store=store, runtime=runtime)
    for path, arc in files.items():
        if not plan.add_file(path, arc):
            raise H3Error(f"Avatar media changed during export: {path.name}")
    plan.writestr("project.json", json.dumps(data, ensure_ascii=False, sort_keys=True))
    return data["name"]


def import_avatar(src, *, store, runtime, conflict, owner, source_id, source_name):
    if not source_id or projects._safe_id(source_id) != source_id:
        raise H3Error("Invalid Avatar project ID.")
    if not src.has_entry("project.json"):
        raise H3Error("Missing Avatar project metadata.")
    try:
        data = json.loads(src.read_bytes("project.json"))
    except ValueError as exc:
        raise H3Error("Invalid Avatar project metadata.") from exc
    if not isinstance(data, dict) or data.get("id") != source_id or data.get("name") != source_name:
        raise H3Error("Invalid Avatar project metadata.")
    root = projects.workspace_root(runtime, store)
    with projects.project_lock():
        pid, name, status = source_id, source_name, "imported"
        folder = projects.project_dir(root, owner, pid)
        if (folder / "project.json").is_file():
            if conflict == "skip":
                existing = projects.load_project(root, owner, pid)
                return _transfer_result("avatar", pid, name, pid, existing["name"], "skipped")
            if conflict == "overwrite":
                ensure_project_idle("avatar", pid)
                status = "overwritten"
            else:
                pid = projects.default_project()["id"]
                name = _unique_name(name, {p["name"] for p in projects.list_projects(root, owner)})
                folder = projects.project_dir(root, owner, pid)
                status = "renamed"
        if folder.exists() and status != "overwritten":
            raise H3Error("Avatar destination folder already exists.")
        media = _contained_path(folder, folder / "imported_media")
        meta = _contained_path(folder, folder / "project.json")
        expected = set()

        def unpack(arc, extensions, video_key=None):
            if not isinstance(arc, str) or not re.fullmatch(r"media/(?:[0-9]+|[0-9a-f]{24})\.[a-z0-9]+", arc):
                raise H3Error("Invalid Avatar media reference.")
            if video_key and Path(arc).stem != video_key and arc not in expected:
                raise H3Error("Invalid Avatar video reference.")
            if Path(arc).suffix not in extensions:
                raise H3Error("Invalid Avatar media type.")
            expected.add(arc)
            return str(_contained_path(media, media / Path(arc).name))

        _map_media(data, unpack)
        if not isinstance(data.get("duration"), (float, int)) or not isinstance(data.get("seed"), int):
            raise H3Error("Invalid Avatar render settings.")
        if expected != set(src.prefix_entries("media")):
            raise H3Error("Avatar archive media does not match the project.")
        data.update(id=pid, name=name, updated_at=time.time())
        with _StagingTransaction() as tx:
            _, targets = src.stage_prefix(tx, "media", media)
            if status == "overwritten":
                _schedule_obsolete_deletes(tx, media, set(targets.values()))
            tx.stage_file(meta).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            tx.commit()
    return _transfer_result("avatar", source_id, source_name, pid, name, status, src=src, tx=tx)
