"""Persistent Avatar Studio projects and cross-workspace handoff inbox."""

from __future__ import annotations

from dataclasses import dataclass
import json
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


def _safe_id(raw: str | None) -> str:
    cleaned = _SLUG_RE.sub("-", str(raw or "").strip()).strip("-.")
    return cleaned[:64] or f"avatar-{uuid.uuid4().hex[:10]}"


def _avatar_base_root(workspace_root: Path) -> Path:
    root = Path(workspace_root) / "avatar"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _projects_root(workspace_root: Path, owner: str) -> Path:
    safe_owner = _SLUG_RE.sub("_", str(owner or "default").strip())[:64] or "default"
    root = _avatar_base_root(workspace_root) / safe_owner
    root.mkdir(parents=True, exist_ok=True)
    return root


def _find_project_dir(workspace_root: Path, owner: str, project_id: str) -> Path | None:
    """Locate an existing Avatar project across owners so Workshop, Studio, and Agents share projects."""
    pid = _safe_id(project_id)
    own_root = _projects_root(workspace_root, owner).resolve()
    direct = (own_root / pid).resolve()
    if own_root in direct.parents and (direct / "project.json").is_file():
        return direct
    base = _avatar_base_root(workspace_root).resolve()
    for candidate in sorted(base.glob(f"*/{pid}/project.json")):
        folder = candidate.parent.resolve()
        if base in folder.parents:
            return folder
    return None


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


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


def list_projects(workspace_root: Path, owner: str) -> list[dict[str, Any]]:
    """List saved Avatar projects shared across the workspace (Workshop, Studio, and API agents)."""
    base = _avatar_base_root(workspace_root)
    safe_owner = _SLUG_RE.sub("_", str(owner or "default").strip())[:64] or "default"
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with _LOCK:
        metas = sorted(
            base.glob("*/*/project.json"),
            key=lambda p: (p.parent.parent.name != safe_owner, -(p.stat().st_mtime if p.is_file() else 0.0)),
        )
        for meta in metas:
            folder = meta.parent
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            pid = str(data.get("id") or folder.name)
            if pid in seen:
                continue
            seen.add(pid)
            takes = data.get("takes") or []
            rows.append({
                "id": pid,
                "name": str(data.get("name") or folder.name),
                "updated_at": float(data.get("updated_at") or 0.0),
                "engine": str(data.get("engine") or "vidu_s3"),
                "variant": str(data.get("variant") or policy.DEFAULT_VARIANT),
                "duration": float(data.get("duration") or policy.DEFAULT_AVATAR_DURATION_S),
                "has_portrait": bool(data.get("portrait")),
                "has_audio": bool(data.get("audio")),
                "take_count": len(takes),
                "active_take": data.get("active_take"),
                "portrait": data.get("portrait"),
            })
    rows.sort(key=lambda row: row["updated_at"], reverse=True)
    return rows


def project_dir(workspace_root: Path, owner: str, project_id: str) -> Path:
    existing = _find_project_dir(workspace_root, owner, project_id)
    if existing is not None:
        return existing
    root = _projects_root(workspace_root, owner)
    pid = _safe_id(project_id)
    folder = (root / pid).resolve()
    if root.resolve() not in folder.parents:
        raise H3Error("Invalid Avatar project ID.")
    return folder


def load_project(workspace_root: Path, owner: str, project_id: str) -> dict[str, Any]:
    folder = project_dir(workspace_root, owner, project_id)
    meta = folder / "project.json"
    if not meta.is_file():
        raise H3Error(f"Avatar project '{project_id}' was not found.")
    with _LOCK:
        data = json.loads(meta.read_text(encoding="utf-8"))
    base = default_project(data.get("name") or project_id, project_id=project_id)
    base.update(data)
    return base


def save_project(workspace_root: Path, owner: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    pid = _safe_id(str(payload.get("id") or ""))
    folder = project_dir(workspace_root, owner, pid)
    folder.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        existing = load_project(workspace_root, owner, pid) if (folder / "project.json").is_file() else default_project(project_id=pid)
        merged = {**existing, **dict(payload), "id": pid, "updated_at": time.time()}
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
        _atomic_write_json(folder / "project.json", merged)
        return merged


def rename_project(workspace_root: Path, owner: str, project_id: str, name: str) -> dict[str, Any]:
    clean = str(name or "").strip()
    if not clean:
        raise H3Error("Enter a project name.")
    data = load_project(workspace_root, owner, project_id)
    data["name"] = clean
    return save_project(workspace_root, owner, data)


def delete_project(workspace_root: Path, owner: str, project_id: str) -> None:
    folder = project_dir(workspace_root, owner, project_id)
    with _LOCK:
        if folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)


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
    data = load_project(workspace_root, owner, project_id)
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
