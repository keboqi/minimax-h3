"""Persistent Avatar Studio projects and cross-workspace handoff inbox."""

from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any, Mapping
import uuid

from h3_app.errors import H3Error
from h3_app.vidu_s3 import policy

_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_LOCK = threading.RLock()
_INBOX: dict[str, dict[str, Any]] = {}


def workspace_root(runtime, store=None) -> Path:
    db = getattr(store, "database", None)
    if db is not None:
        return Path(db).parent
    return Path(os.getenv("H3_WORKSPACE_DIR") or Path(runtime.outputs_dir) / ".h3-workspace")


def project_lock():
    return _LOCK


def _safe_id(raw: str | None) -> str:
    cleaned = _SLUG_RE.sub("-", str(raw or "").strip()).strip("-.")
    return cleaned[:64] or f"avatar-{uuid.uuid4().hex[:10]}"


def _avatar_base_root(workspace_root: Path) -> Path:
    root = Path(workspace_root) / "avatar"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _projects_root(workspace_root: Path, owner: str) -> Path:
    safe_owner = _SLUG_RE.sub("_", str(owner or "default").strip())[:64] or "default"
    base = _avatar_base_root(workspace_root).resolve()
    root = base / safe_owner
    if root.resolve() != root or root.parent != base or safe_owner in {".", ".."}:
        raise H3Error("Invalid Avatar owner.")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _find_project_dir(workspace_root: Path, owner: str, project_id: str) -> Path | None:
    """Locate an existing Avatar project across owners so Workshop, Studio, and Agents share projects."""
    pid = _safe_id(project_id)
    if pid != project_id:
        raise H3Error("Invalid Avatar project ID.")
    own_root = _projects_root(workspace_root, owner).resolve()
    direct = (own_root / pid).resolve()
    if direct == own_root / pid and (direct / "project.json").is_file():
        return direct
    base = _avatar_base_root(workspace_root).resolve()
    for candidate in sorted(base.glob(f"*/{pid}/project.json")):
        folder = candidate.parent.resolve()
        if folder == candidate.parent and folder.parent.parent == base:
            return folder
    return None


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def default_project(name: str = "Untitled Avatar", *, project_id: str | None = None) -> dict[str, Any]:
    now = time.time()
    pid = _safe_id(project_id or f"avatar-{uuid.uuid4().hex[:10]}")
    return {
        "id": pid,
        "name": str(name or "Untitled Avatar").strip() or "Untitled Avatar",
        "created_at": now,
        "updated_at": now,
        "portrait": None,
        "audio": None,
        "audio_duration": None,
        "isolate_vocals": False,
        "source_kind": "upload",
        "source_label": "",
        "return_storyboard": None,
        "engine": "vidu_s3",
        "realita_mode": "refa2v",
        "realita_resolution": "544",
        "variant": policy.DEFAULT_VARIANT,
        "precision": "auto",
        "resolution": policy.DEFAULT_RESOLUTION,
        "duration": policy.DEFAULT_AVATAR_DURATION_S,
        "seed": 42,
        "direction_brief": "",
        "prompt_timeline": [
            {
                "time_range": [0.0, policy.DEFAULT_AVATAR_DURATION_S],
                "prompt": "",
            }
        ],
        "reference_timeline": [],
        "takes": [],
        "active_take": None,
    }


def _read_project(meta: Path) -> dict[str, Any]:
    try:
        data = json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise H3Error(f"Cannot read Avatar project {meta.parent.name}.") from exc
    if not isinstance(data, dict) or data.get("id", meta.parent.name) != meta.parent.name:
        raise H3Error("Invalid Avatar project metadata.")
    return data


@lru_cache(maxsize=512)
def _project_summary(meta: Path, mtime_ns: int, size: int, inode: int) -> dict[str, Any]:
    """Cache only small picker rows. Atomic replacement changes the file identity."""
    data = _read_project(meta)
    return {
        "id": meta.parent.name,
        "name": str(data.get("name") or meta.parent.name),
        "updated_at": float(data.get("updated_at") or 0.0),
        "engine": str(data.get("engine") or "vidu_s3"),
        "variant": str(data.get("variant") or policy.DEFAULT_VARIANT),
        "duration": float(data.get("duration") or policy.DEFAULT_AVATAR_DURATION_S),
        "has_portrait": bool(data.get("portrait")),
        "has_audio": bool(data.get("audio")),
        "take_count": len(data.get("takes") or []),
        "active_take": data.get("active_take"),
        "portrait": data.get("portrait"),
    }


def list_projects(workspace_root: Path, owner: str) -> list[dict[str, Any]]:
    """Prefer this owner's copy of a shared project, then the most recent copy."""
    base = Path(workspace_root) / "avatar"
    safe_owner = _SLUG_RE.sub("_", str(owner or "default").strip())[:64] or "default"
    rows = {}
    with _LOCK:
        for meta in base.glob("*/*/project.json"):
            try:
                st = meta.stat()
                row = _project_summary(meta, st.st_mtime_ns, st.st_size, st.st_ino)
            except (H3Error, OSError, TypeError, ValueError, OverflowError):
                continue
            priority = (meta.parent.parent.name == safe_owner, st.st_mtime_ns)
            pid = row["id"]
            if pid not in rows or priority > rows[pid][0]:
                rows[pid] = (priority, row.copy())
    return sorted((row for _, row in rows.values()), key=lambda row: row["updated_at"], reverse=True)


def project_dir(workspace_root: Path, owner: str, project_id: str) -> Path:
    existing = _find_project_dir(workspace_root, owner, project_id)
    if existing is not None:
        return existing
    root = _projects_root(workspace_root, owner)
    pid = _safe_id(project_id)
    folder = (root / pid).resolve()
    if folder != root / pid:
        raise H3Error("Invalid Avatar project ID.")
    return folder


def load_project(workspace_root: Path, owner: str, project_id: str) -> dict[str, Any]:
    with _LOCK:
        folder = _find_project_dir(workspace_root, owner, project_id)
        if folder is None:
            raise H3Error(f"Avatar project '{project_id}' was not found.")
        data = _read_project(folder / "project.json")
        return {**default_project(project_id=folder.name), **data}


def save_project(workspace_root: Path, owner: str, payload: Mapping[str, Any], *, editor=False) -> dict[str, Any]:
    pid = _safe_id(str(payload.get("id") or ""))
    with _LOCK:
        folder = project_dir(workspace_root, owner, pid)
        meta = folder / "project.json"
        exists = meta.is_file()
        if editor and not exists:
            raise H3Error("This Avatar project was removed. Reload the project list.")
        existing = default_project(project_id=pid)
        if exists:
            existing.update(_read_project(meta))
        fields = dict(payload)
        if editor:
            fields.pop("takes", None)
        if exists and fields.get("updated_at", existing["updated_at"]) != existing["updated_at"]:
            # A render or another editor committed after this snapshot was read.
            for key in ("takes", "active_take", "name"):
                fields.pop(key, None)
        merged = {**existing, **fields, "id": pid, "updated_at": time.time()}
        merged.pop("file_versions", None)
        merged["name"] = str(merged.get("name") or "Untitled Avatar").strip() or "Untitled Avatar"
        raw_engine = str(merged.get("engine") or "vidu_s3").strip().lower()
        merged["engine"] = raw_engine if raw_engine in {"vidu_s3", "sensenova_realita"} else "vidu_s3"
        raw_rmode = str(merged.get("realita_mode") or "refa2v").strip().lower()
        merged["realita_mode"] = raw_rmode if raw_rmode in {"refa2v", "refa2va", "ref2va"} else "refa2v"
        raw_rres = str(merged.get("realita_resolution") or "544").strip().lower().rstrip("p")
        merged["realita_resolution"] = raw_rres if raw_rres in {"544", "768"} else "544"
        merged["variant"] = policy.normalize_variant(merged.get("variant"))
        merged["resolution"] = policy.normalize_resolution(merged.get("resolution"))
        try:
            merged["duration"] = policy.normalize_avatar_duration(merged.get("duration"))
        except ValueError:
            merged["duration"] = policy.DEFAULT_AVATAR_DURATION_S
        merged["seed"] = int(merged.get("seed") if merged.get("seed") is not None else 42)
        _atomic_write_json(meta, merged)
        return merged


def save_editor_project(workspace_root: Path, owner: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Only the renderer and history manager own take records."""
    return save_project(workspace_root, owner, payload, editor=True)


def rename_project(workspace_root: Path, owner: str, project_id: str, name: str) -> dict[str, Any]:
    clean = str(name or "").strip()
    if not clean:
        raise H3Error("Enter a project name.")
    with _LOCK:
        data = load_project(workspace_root, owner, project_id)
        data["name"] = clean
        return save_project(workspace_root, owner, data)


def delete_project(workspace_root: Path, owner: str, project_id: str) -> None:
    with _LOCK:
        folder = _find_project_dir(workspace_root, owner, project_id)
        if folder is None:
            raise H3Error("Avatar project no longer exists.")
        shutil.rmtree(folder)


def adopt_project_file(workspace_root: Path, owner: str, project_id: str, src: Path | str, kind: str) -> Path:
    """Copy an uploaded or library file into the project's private assets folder."""
    source = Path(src)
    if not source.is_file():
        raise H3Error(f"File not found: {source.name}")
    folder = project_dir(workspace_root, owner, project_id) / "assets"
    folder.mkdir(parents=True, exist_ok=True)
    suffix = source.suffix.lower() or ".bin"
    dest = folder / f"{_safe_id(kind)}-{uuid.uuid4().hex[:10]}{suffix}"
    shutil.copy2(source, dest)
    return dest


def record_take(
    workspace_root: Path,
    owner: str,
    project_id: str,
    *,
    video_path: Path | str,
    variant: str,
    resolution: str,
    duration: float,
    seed: int,
    width: int,
    height: int,
    draft: bool = False,
    draft_latent: str | None = None,
    refined_from: str | None = None,
    kv_dir: str | None = None,
    kv_checkpoints: list[dict[str, Any]] | None = None,
    partial_label: str | None = None,
    engine: str = "vidu_s3",
    realita_mode: str | None = None,
) -> dict[str, Any]:
    take_id = f"take-{uuid.uuid4().hex[:8]}"
    entry: dict[str, Any] = {
        "id": take_id,
        "video": str(video_path),
        "created_at": time.time(),
        "engine": str(engine or "vidu_s3"),
        "variant": variant,
        "resolution": resolution,
        "duration": duration,
        "seed": seed,
        "width": width,
        "height": height,
        "draft": bool(draft),
    }
    if realita_mode:
        entry["realita_mode"] = str(realita_mode)
    if draft_latent:
        entry["draft_latent"] = str(draft_latent)
    if refined_from:
        entry["refined_from"] = str(refined_from)
    if kv_dir:
        entry["kv_dir"] = str(kv_dir)
    if kv_checkpoints:
        entry["kv_checkpoints"] = list(kv_checkpoints)
    if partial_label:
        entry["partial_label"] = str(partial_label)
    with _LOCK:
        data = load_project(workspace_root, owner, project_id)
        takes = list(data.get("takes") or [])
        takes.insert(0, entry)
        data["takes"] = takes
        data["active_take"] = take_id
        return save_project(workspace_root, owner, data)


# ---------------------------------------------------------------------------
# Cross-workspace handoff inbox (Soundstage, Podcast, Song, Storyboard, Media)
# ---------------------------------------------------------------------------

def receive_handoff(
    owner: str,
    *,
    audio: str | None = None,
    portrait: str | None = None,
    label: str = "",
    source_kind: str = "handoff",
    isolate_vocals: bool = False,
    direction_brief: str = "",
    return_storyboard: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Queue an incoming Avatar handoff for ``owner`` (collected when `/avatar/` boots or pulses)."""
    payload = {
        "audio": str(audio) if audio else None,
        "portrait": str(portrait) if portrait else None,
        "label": str(label or "").strip(),
        "source_kind": str(source_kind or "handoff").strip(),
        "isolate_vocals": bool(isolate_vocals),
        "direction_brief": str(direction_brief or "").strip(),
        "return_storyboard": dict(return_storyboard) if isinstance(return_storyboard, Mapping) else None,
        "received_at": time.time(),
    }
    with _LOCK:
        _INBOX[str(owner)] = payload
    return payload


def pop_handoff(owner: str) -> dict[str, Any] | None:
    with _LOCK:
        return _INBOX.pop(str(owner), None)
