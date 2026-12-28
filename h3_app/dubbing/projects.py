"""Named dubbing projects shared by Workshop and Studio, independent of upload caches."""
import hashlib
import json
from pathlib import Path
import shutil
import threading
import time
import uuid

from h3_app.errors import H3Error
from h3_models import write_json_atomic
from . import session as sessions

_LOCK = threading.RLock()


def _root(runtime):
    return sessions.sessions_dir(runtime).parent / "dubbing-projects"


def project_path(runtime, name):
    name = str(name or "").strip()
    if not name:
        raise H3Error("Enter a project name.")
    return _root(runtime) / (hashlib.sha256(name.encode()).hexdigest() + ".json")


_path = project_path


def _entries(runtime):
    for path in _root(runtime).glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if (isinstance(data, dict) and isinstance(data.get("name"), str)
                    and isinstance(data.get("session"), str) and isinstance(data.get("settings"), dict)):
                yield path, data
        except (OSError, ValueError, KeyError, TypeError):
            continue


def names(runtime):
    found = [
        (max(path.stat().st_mtime_ns, _current_revision(path, data)[1]), data["name"])
        for path, data in _entries(runtime)
    ]
    return [name for _, name in sorted(found, reverse=True)]


def summaries(runtime) -> list[dict]:
    """Read lightweight metadata for all saved dubbing projects in a single pass."""
    sess_root = sessions.sessions_dir(runtime)
    items: list[dict] = []
    for path, data in _entries(runtime):
        try:
            current, published_ns = _current_revision(path, data)
            manifest = sess_root / current / sessions.MANIFEST
            sess_data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            continue
        if not isinstance(sess_data, dict):
            continue
        segments = sess_data.get("segments")
        segment_count = len(segments) if isinstance(segments, list) else 0
        settings = data.get("settings") if isinstance(data.get("settings"), dict) else {}
        updated = float(sess_data.get("updated") or sess_data.get("created") or 0)
        if published_ns > 0:
            updated = max(updated, published_ns / 1_000_000_000)
        items.append(
            {
                "name": data["name"],
                "session": current,
                "updated": updated,
                "segments": segment_count,
                "source_language": str(sess_data.get("source_language") or "").strip(),
                "target_language": str(
                    settings.get("target_language") or sess_data.get("target_language") or ""
                ).strip(),
                "video": bool(sess_data.get("video")),
                "source_file": str((sess_data.get("files") or {}).get("source") or ""),
                "last_output": str(sess_data.get("last_output") or ""),
            }
        )
    items.sort(key=lambda item: item["updated"], reverse=True)
    return items


def project_mtime_ns(runtime, name: str) -> tuple[int, int] | None:
    """Return ``(project_mtime_ns, session_mtime_ns)`` if ``name`` exists, else None."""
    try:
        path = _path(runtime, name)
        data = read_project(path)
        current, published_ns = _current_revision(path, data)
        manifest = sessions.sessions_dir(runtime) / current / sessions.MANIFEST
        return max(path.stat().st_mtime_ns, published_ns), manifest.stat().st_mtime_ns
    except (H3Error, OSError):
        return None


def save_imported(runtime, name: str, session_id: str, settings: dict) -> Path:
    """Atomically publish an imported dubbing project and clear any superseded revisions."""
    cleaned = str(name or "").strip()
    if not cleaned:
        raise H3Error("Enter a project name.")
    target = _path(runtime, cleaned)
    with _LOCK:
        write_json_atomic(
            target,
            {
                "name": cleaned,
                "session": str(session_id),
                "settings": dict(settings or {}),
                "generation": uuid.uuid4().hex,
            },
        )
        shutil.rmtree(target.with_suffix(""), ignore_errors=True)
    return target


def retained_sessions(runtime):
    """Only sessions still referenced by named projects are exempt from cleanup."""
    return {_current_session(path, data) for path, data in _entries(runtime)}


def project_lock():
    """Shared re-entrant lock serializing named dubbing project mutations."""
    return _LOCK


def session_used_by_other_projects(runtime, session_id: str, *, exclude_name: str) -> bool:
    """True when another named project besides ``exclude_name`` currently points to ``session_id``."""
    return any(
        _current_session(path, data) == session_id
        for path, data in _entries(runtime)
        if data.get("name") != exclude_name
    )


def read_project(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(data, dict) or not isinstance(data.get("session"), str)
                or not isinstance(data.get("settings"), dict)):
            raise ValueError("Invalid dubbing project")
    except (OSError, ValueError) as exc:
        raise H3Error("Choose a saved dubbing project.") from exc
    return data


def _generation(data):
    # Old projects have no generation. Their starting session already identifies it.
    return data.get("generation") or data["session"]


def _revisions(path, data):
    return path.with_suffix("") / _generation(data)


def _current_revision(path, data):
    current = data["session"]
    published_at = 0
    children = {}
    for revision in _revisions(path, data).glob("*.json"):
        try:
            entry = json.loads(revision.read_text(encoding="utf-8"))
            parent = entry["previous"]
            published = entry["published"]
            if isinstance(parent, str) and type(published) is int:
                choice = (published, revision.stem)
                if parent not in children or choice < children[parent]:
                    children[parent] = choice
        except (OSError, ValueError, KeyError, TypeError):
            continue
    # Different containers can publish against the same parent before either sees
    # the other's commit. Take the first published successor consistently.
    visited = {current}
    while (revision := children.get(current)) is not None and revision[1] not in visited:
        published_at, current = revision
        visited.add(current)
    return current, published_at


def _current_session(path, data):
    return _current_revision(path, data)[0]


def load(runtime, name):
    path = _path(runtime, name)
    data = read_project(path)
    current = _current_session(path, data)
    return {**data, "session": current}, sessions.load(runtime, current)


def analysis_target(runtime, selection, source):
    """Capture the selected project, or identify its exact private source copy."""
    if isinstance(selection, dict) and selection.get("name"):
        name = str(selection["name"]).strip()
        target = {"name": name, "session": selection.get("session") or "", "generation": ""}
        try:
            path = _path(runtime, name)
            data = read_project(path)
        except H3Error:
            return target
        if _current_session(path, data) == target["session"]:
            target["generation"] = _generation(data)
        return target

    chosen = Path(source).resolve()
    sess_root = sessions.sessions_dir(runtime).resolve()
    if not chosen.is_relative_to(sess_root):
        return None
    chosen_session = chosen.parent.name
    matches = []
    for path, data in _entries(runtime):
        current_id = _current_session(path, data)
        if current_id != chosen_session:
            continue
        try:
            current = sessions.load(runtime, current_id)
        except H3Error:
            continue
        original = current.path("source")
        if original is not None and original.resolve() == chosen:
            matches.append({"name": data["name"], "session": current.id, "generation": _generation(data)})
    return matches[0] if len(matches) == 1 else None


def _same_source(session, chosen):
    source = session.path("source")
    if source.resolve() == chosen.resolve():
        return True
    # Gradio returns a cached copy of a File output on the next save. Compare bytes
    # so saving that copy preserves the analyzed lines, takes and result pointer.
    if not chosen.is_file() or source.stat().st_size != chosen.stat().st_size:
        return False
    digest = hashlib.sha256()
    with chosen.open("rb") as reader:
        for block in iter(lambda: reader.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest() == session.data.get("source_hash")


def save(runtime, name, session_id, source, settings, *, expected_session=None):
    """Keep source bytes before Studio analyzes them; retain analyzed sessions and their takes."""
    target = _path(runtime, name)
    with _LOCK:
        previous = read_project(target) if target.is_file() else None
        current = _current_session(target, previous) if previous is not None else None
        if expected_session is not None and current != expected_session:
            raise H3Error("This dubbing project changed. Load it again before saving.")
        session = sessions.load(runtime, session_id) if session_id else None
        chosen = Path(source) if source else None
        if session is None or (chosen and not _same_source(session, chosen)):
            if chosen is None:
                raise H3Error("Upload a source or choose one from Media before saving.")
            from h3_app.catalog import VIDEO_EXTENSIONS
            session = sessions.create(runtime, chosen, video=chosen.suffix.lower() in VIDEO_EXTENSIONS | {".m4v"})
        if current == session.id:
            data = {**previous, "settings": settings}
            old_revs = None
        else:
            old_revs = _revisions(target, previous) if previous is not None else None
            data = {"name": str(name).strip(), "session": session.id, "settings": settings,
                    "generation": uuid.uuid4().hex}
        write_json_atomic(target, data)
        if old_revs is not None and old_revs.is_dir():
            shutil.rmtree(old_revs, ignore_errors=True)
        return session


def save_settings(runtime, name, settings, *, expected_session=None):
    """Update only the saved settings of an existing named project without touching its source or session."""
    target = _path(runtime, name)
    with _LOCK:
        previous = read_project(target)
        current = _current_session(target, previous)
        if expected_session is not None and current != expected_session:
            raise H3Error("This dubbing project changed. Load it again before saving.")
        updated = dict(settings or {})
        write_json_atomic(target, {**previous, "settings": updated})
        return {"name": previous["name"], "session": current}, updated


def attach(runtime, name, session_id, *, expected_session=None, expected_generation=None):
    """Attach completed analysis to the project captured when the job started.

    A project saved by another browser while analysis runs keeps its newer session.
    """
    if not name or not session_id:
        return False
    with _LOCK:
        path = _path(runtime, name)
        try:
            data = read_project(path)
            previous = sessions.load(runtime, _current_session(path, data))
        except H3Error:
            return False
        if expected_generation is not None and _generation(data) != expected_generation:
            return False
        if session_id == previous.id:
            return True
        if expected_session is not None and previous.id != expected_session:
            return False
        session = sessions.load(runtime, session_id)
        if session.data.get("source_hash") == previous.data.get("source_hash"):
            sessions.modify(session, lambda current: current.data.update(name=previous.data["name"]))
        revision = _revisions(path, data) / f"{session.id}.json"
        if revision.exists():
            return False
        write_json_atomic(revision, {"previous": previous.id, "published": time.time_ns()})
        return True


def rename(runtime, old_name, new_name):
    """Rename a saved dubbing project and relocate its revision metadata folder."""
    new_name = str(new_name or "").strip()
    if not new_name:
        raise H3Error("Enter a project name.")
    with _LOCK:
        src = _path(runtime, old_name)
        data = read_project(src)
        if new_name == data["name"]:
            return new_name
        dst = _path(runtime, new_name)
        if dst != src and dst.exists():
            raise H3Error(f'A Dubbing project named "{new_name}" already exists.')
        src_revs = src.with_suffix("")
        dst_revs = dst.with_suffix("")
        copied_revs = False
        if dst != src and src_revs.is_dir():
            shutil.rmtree(dst_revs, ignore_errors=True)
            shutil.copytree(src_revs, dst_revs)
            copied_revs = True
        try:
            write_json_atomic(dst, {**data, "name": new_name})
        except BaseException:
            if copied_revs and dst_revs.is_dir():
                shutil.rmtree(dst_revs, ignore_errors=True)
            raise
        if dst != src:
            src.unlink(missing_ok=True)
            if src_revs.is_dir():
                shutil.rmtree(src_revs, ignore_errors=True)
        return new_name


def delete(runtime, name):
    """Delete a saved dubbing project and its revision metadata folder."""
    with _LOCK:
        path = _path(runtime, name)
        read_project(path)
        path.unlink(missing_ok=True)
        shutil.rmtree(path.with_suffix(""), ignore_errors=True)
