"""Local project listing, freshness stamps, rename/delete, and delta inspection."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import glob
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat as stat_mod
from typing import Any, Callable

from h3_app.errors import H3Error
from h3_app.provenance import snapshot_path
from h3_models import write_json_atomic

from .archive import (
    _DIGEST_CACHE,
    _LocalOverwriteState,
    _iter_scandir_files,
    _plural,
)
from .constants import (
    PROJECT_KINDS,
    _DUBBING_PLAYER_SKIP_DIRS,
    _DUBBING_SESSION_SKIP_DIRS,
    _DUBBING_SESSION_SKIP_FILES,
    _PROJECT_TRANSFER_LOCK,
    _STORYBOARD_LIST_MEDIA_KEYS,
    _STORYBOARD_SINGLE_MEDIA_KEYS,
    _STORYBOARD_TAKE_PATH_KEYS,
    normalize_storyboard_takes,
    serialize_project_transfer,
)
from .soundstage import _update_stills_record_file, _update_stills_source

def _soundstage_clips_dir(runtime) -> Path:
    return Path(runtime.output_dir) / "h3" / ".soundstage" / "clips"


def _soundstage_plan_audio(runtime, project_name: str) -> Path:
    digest = hashlib.sha256(project_name.encode()).hexdigest()
    return Path(runtime.output_dir) / ".soundstage" / "plans" / f"{digest}.wav"


def _latest_soundstage_video(audio_path: Path) -> Path | None:
    videos: list[tuple[int, Path]] = []
    for candidate in audio_path.parent.glob(f"{glob.escape(audio_path.stem)}_illustrated_*.mp4"):
        try:
            if candidate.is_file() and not candidate.is_symlink():
                videos.append((candidate.stat().st_mtime_ns, candidate))
        except OSError:
            continue
    return max(videos, key=lambda item: item[0])[1] if videos else None


def _list_soundstage(store, *, db=None) -> list[dict[str, Any]]:
    if store is None:
        return []
    if db is not None:
        rows = db.execute(
            "SELECT name, result, updated, payload FROM soundstage_projects ORDER BY updated DESC"
        ).fetchall()
    else:
        with store.connect() as conn:
            rows = conn.execute(
                "SELECT name, result, updated, payload FROM soundstage_projects ORDER BY updated DESC"
            ).fetchall()
    items: list[dict[str, Any]] = []
    for row in rows:
        try:
            payload = json.loads(row["payload"])
        except (TypeError, ValueError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        lines = sum(1 for line in str(payload.get("text") or "").splitlines() if line.strip())
        state = "Generated" if row["result"] else "Draft"
        items.append(
            {
                "kind": "soundstage",
                "id": str(row["name"]),
                "name": str(row["name"]),
                "updated": float(row["updated"] or 0),
                "summary": f"{state} · {_plural(lines, 'line')}",
            }
        )
    return items


def _list_storyboard(store, *, db=None) -> list[dict[str, Any]]:
    if store is None:
        return []
    sql = (
        "SELECT id, name, updated, "
        "CASE WHEN json_valid(payload) AND json_type(payload, '$.scenes') = 'array' "
        "THEN json_array_length(payload, '$.scenes') ELSE 0 END AS scenes, "
        "CASE WHEN json_valid(payload) AND json_type(payload, '$.takes') = 'object' "
        "THEN (SELECT COUNT(*) FROM json_each(payload, '$.takes')) ELSE 0 END AS takes "
        "FROM storyboards ORDER BY updated DESC"
    )
    if db is not None:
        rows = db.execute(sql).fetchall()
    else:
        with store.connect() as conn:
            rows = conn.execute(sql).fetchall()
    return [
        {
            "kind": "storyboard",
            "id": str(row["id"]),
            "name": str(row["name"]),
            "updated": float(row["updated"] or 0),
            "summary": f"{_plural(int(row['scenes'] or 0), 'scene')} · {_plural(int(row['takes'] or 0), 'take')}",
        }
        for row in rows
    ]


def _list_dubbing(runtime) -> list[dict[str, Any]]:
    from h3_app.dubbing import projects as dubbing_projects

    items: list[dict[str, Any]] = []
    for entry in dubbing_projects.summaries(runtime):
        segments = int(entry["segments"])
        src = entry["source_language"]
        tgt = entry["target_language"]
        if segments:
            lang = f"{src} → {tgt}" if src and tgt else tgt or src
            summary = f"{_plural(segments, 'line')} · {lang}" if lang else _plural(segments, "line")
        else:
            summary = "Source only"
        name = str(entry["name"])
        items.append(
            {
                "kind": "dubbing",
                "id": name,
                "name": name,
                "updated": float(entry["updated"] or 0),
                "summary": summary,
            }
        )
    return items


def _list_remake(runtime) -> list[dict[str, Any]]:
    from h3_app.remake.project import Projects as RemakeProjects

    items: list[dict[str, Any]] = []
    for project in RemakeProjects(runtime.output_dir).list():
        windows = project.get("windows") or []
        done = sum(1 for window in windows if isinstance(window, dict) and window.get("take"))
        key = str(project.get("key") or "")
        name = str(project.get("name") or Path(str(project.get("source") or key)).stem)
        items.append(
            {
                "kind": "remake",
                "id": key,
                "name": name,
                "updated": float(project.get("updated") or 0),
                "summary": f"{_plural(len(windows), 'window')} · {done} done",
            }
        )
    return items


def list_local_projects(store, runtime) -> list[dict[str, Any]]:
    """Return every local Soundstage, Storyboard, Dubbing, and Remake project, newest first."""
    from h3_app.dubbing import session as dub_sessions
    from h3_app.remake.project import FOLDER as REMAKE_FOLDER

    db_items: list[dict[str, Any]] = []
    if store is not None:
        with store.connect() as db:
            db_items.extend(_list_soundstage(store, db=db))
            db_items.extend(_list_storyboard(store, db=db))

    dub_root = dub_sessions.sessions_dir(runtime).parent / "dubbing-projects"
    remake_root = Path(runtime.output_dir) / REMAKE_FOLDER
    has_dub = dub_root.is_dir()
    has_remake = remake_root.is_dir()
    if has_dub and has_remake:
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="h3-project-list") as pool:
            dub_fut = pool.submit(_list_dubbing, runtime)
            rem_fut = pool.submit(_list_remake, runtime)
            fs_items = [*dub_fut.result(), *rem_fut.result()]
    else:
        fs_items = [
            *(_list_dubbing(runtime) if has_dub else ()),
            *(_list_remake(runtime) if has_remake else ()),
        ]

    items = [*db_items, *fs_items]
    items.sort(key=lambda item: item.get("updated") or 0, reverse=True)
    return items


def _stat_stamp(path: Path | None) -> str:
    if path is None:
        return "none"
    try:
        st = path.stat()
        return f"{st.st_mtime_ns}:{st.st_size}"
    except OSError:
        return "missing"


@serialize_project_transfer
def project_export_stamp(
    kind: str, project_id: str, *, store, runtime, storyboard_takes: str = "all"
) -> str:
    """Compute a fast freshness fingerprint for export caching, raising H3Error if missing."""
    if kind not in PROJECT_KINDS:
        raise H3Error(f"Unsupported project kind: {kind!r}")
    if kind == "soundstage":
        if store is None:
            raise H3Error("Workspace store is unavailable.")
        with store.connect() as db:
            row = db.execute(
                "SELECT updated, result FROM soundstage_projects WHERE name=?",
                (project_id,),
            ).fetchone()
        if row is None:
            raise H3Error(f'Soundstage project "{project_id}" no longer exists.')
        from h3_app.drama3 import visuals

        result = row["result"]
        result_path = Path(result) if result else None
        if result_path is not None and not result_path.is_file():
            output_dir = Path(runtime.output_dir)
            result_path = next(
                (
                    candidate
                    for candidate in (
                        output_dir / "drama3" / result_path.name,
                        output_dir / "h3" / result_path.name,
                    )
                    if candidate.is_file()
                ),
                None,
            )
        if result_path is not None:
            stills = visuals.stills_dir(result_path, runtime.output_dir)
            latest_vid = _latest_soundstage_video(result_path)
            parts = [
                str(row["updated"]),
                str(result_path),
                _stat_stamp(result_path),
                _stat_stamp(snapshot_path(result_path)),
                _stat_stamp(visuals.plan_path(result_path)),
                _stat_stamp(stills / visuals.STILLS_RECORD),
                _stat_stamp(latest_vid),
            ]
        else:
            plan_audio = _soundstage_plan_audio(runtime, project_id)
            stills = visuals.stills_dir(plan_audio, runtime.output_dir)
            parts = [
                str(row["updated"]),
                _stat_stamp(visuals.plan_path(plan_audio)),
                _stat_stamp(stills / visuals.STILLS_RECORD),
            ]
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]

    if kind == "storyboard":
        from h3_app.media_review import review_path

        if store is None:
            raise H3Error("Workspace store is unavailable.")
        with store.connect() as db:
            row = db.execute("SELECT updated, payload FROM storyboards WHERE id=?", (project_id,)).fetchone()
        if row is None:
            raise H3Error(f'Storyboard "{project_id}" no longer exists.')
        parts = [str(row["updated"])]
        if storyboard_takes != "none":
            output_dir = Path(runtime.output_dir)
            for take in (json.loads(row["payload"]).get("takes") or {}).values():
                if isinstance(take, dict) and take.get("video"):
                    parts.append(_stat_stamp(review_path(output_dir / str(take["video"]))))
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]

    if kind == "dubbing":
        from h3_app.dubbing import projects as dubbing_projects, results as dub_results
        from h3_app.dubbing.lip_sync import TAKES_FILE

        mtimes = dubbing_projects.project_mtime_ns(runtime, project_id)
        if mtimes is None:
            raise H3Error("Choose a saved dubbing project.")
        data, session = dubbing_projects.load(runtime, project_id)
        last_output = session.data.get("last_output")
        last_path = Path(last_output) if last_output else None
        player_dir = dub_results.player_folder(last_path) if last_path is not None else None
        parts = [
            f"{mtimes[0]}:{mtimes[1]}",
            json.dumps(data.get("settings") or {}, sort_keys=True, ensure_ascii=False),
            _stat_stamp(last_path),
            _stat_stamp(dub_results.lip_sync_output_path(last_path) if last_path else None),
            _stat_stamp(player_dir / dub_results.PLAYER_FILE if player_dir else None),
            _stat_stamp(player_dir / "lip_sync_plan.json" if player_dir else None),
            _stat_stamp(player_dir / TAKES_FILE if player_dir else None),
        ]
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]

    from h3_app.remake.project import Projects as RemakeProjects

    project = RemakeProjects(runtime.output_dir).load(None, project_id)
    if project is None:
        raise H3Error(f'Remake project "{project_id}" no longer exists.')
    take_stamps = [
        _stat_stamp(Path(str(win["take"])))
        for win in (project.get("windows") or ())
        if isinstance(win, dict) and win.get("take")
    ]
    raw = f"{project.get('updated')}|" + "|".join(take_stamps)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def rename_local_project(
    kind: str,
    project_id: str,
    new_name: str,
    *,
    store,
    runtime,
    on_changed: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Rename a local Soundstage, Storyboard, Dubbing, or Remake project."""
    if kind not in PROJECT_KINDS:
        raise H3Error(f"Unsupported project kind: {kind!r}")
    cleaned = str(new_name or "").strip()
    if not cleaned:
        raise H3Error("Enter a project name.")

    with _PROJECT_TRANSFER_LOCK:
        if kind == "soundstage":
            if store is None:
                raise H3Error("Workspace store is unavailable.")
            try:
                store.rename_soundstage_project(project_id, cleaned)
            except ValueError as exc:
                raise H3Error(str(exc)) from exc
            if cleaned != project_id:
                from h3_app.drama3 import visuals

                old_plan_audio = _soundstage_plan_audio(runtime, project_id)
                new_plan_audio = _soundstage_plan_audio(runtime, cleaned)
                old_plan = visuals.plan_path(old_plan_audio)
                new_plan = visuals.plan_path(new_plan_audio)
                if old_plan.is_file():
                    new_plan.parent.mkdir(parents=True, exist_ok=True)
                    old_plan.replace(new_plan)
                old_stills = visuals.stills_dir(old_plan_audio, runtime.output_dir)
                new_stills = visuals.stills_dir(new_plan_audio, runtime.output_dir)
                if old_stills.is_dir():
                    shutil.rmtree(new_stills, ignore_errors=True)
                    new_stills.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(old_stills, new_stills)
                    _update_stills_source(new_stills, new_plan_audio.name, visuals.STILLS_RECORD)
            outcome = {
                "kind": "soundstage",
                "old_id": project_id,
                "id": cleaned,
                "name": cleaned,
                "message": f'Renamed Soundstage "{project_id}" to "{cleaned}".',
            }
        elif kind == "storyboard":
            if store is None:
                raise H3Error("Workspace store is unavailable.")
            from h3_app.storyboard.service import StoryboardService

            try:
                existing = store.storyboard(None, project_id)
            except ValueError as exc:
                raise H3Error(str(exc)) from exc
            old_name = str(existing.get("name") or project_id)
            with store.connect() as db:
                row = db.execute("SELECT owner FROM storyboards WHERE id=?", (project_id,)).fetchone()
            sb_owner = str(row["owner"]) if row and row["owner"] else "local"
            board = StoryboardService(store, lambda: runtime).rename(sb_owner, project_id, cleaned)
            updated_name = str(board.get("name") or cleaned)
            outcome = {
                "kind": "storyboard",
                "old_id": project_id,
                "id": project_id,
                "name": updated_name,
                "message": f'Renamed Storyboard "{old_name}" to "{updated_name}".',
            }
        elif kind == "dubbing":
            from h3_app.dubbing import projects as dubbing_projects

            updated = dubbing_projects.rename(runtime, project_id, cleaned)
            outcome = {
                "kind": "dubbing",
                "old_id": project_id,
                "id": updated,
                "name": updated,
                "message": f'Renamed Dubbing "{project_id}" to "{updated}".',
            }
        else:
            from h3_app.remake.project import Projects as RemakeProjects

            projects = RemakeProjects(runtime.output_dir)
            project = projects.load(None, project_id)
            if project is None:
                raise H3Error(f'Remake project "{project_id}" no longer exists.')
            old_name = str(project.get("name") or project_id)
            projects.edit(project, lambda current: current.update(name=cleaned))
            outcome = {
                "kind": "remake",
                "old_id": project_id,
                "id": project_id,
                "name": cleaned,
                "message": f'Renamed Remake "{old_name}" to "{cleaned}".',
            }

        if on_changed is not None:
            on_changed()
        return outcome


def delete_local_project(
    kind: str,
    project_id: str,
    *,
    store,
    runtime,
    on_changed: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Remove a local Soundstage, Storyboard, Dubbing, or Remake project."""
    if kind not in PROJECT_KINDS:
        raise H3Error(f"Unsupported project kind: {kind!r}")

    with _PROJECT_TRANSFER_LOCK:
        if kind == "soundstage":
            if store is None:
                raise H3Error("Workspace store is unavailable.")
            try:
                store.delete_soundstage_project(project_id)
            except ValueError as exc:
                raise H3Error(str(exc)) from exc
            from h3_app.drama3 import visuals

            plan_audio = _soundstage_plan_audio(runtime, project_id)
            visuals.plan_path(plan_audio).unlink(missing_ok=True)
            shutil.rmtree(visuals.stills_dir(plan_audio, runtime.output_dir), ignore_errors=True)
            outcome = {
                "kind": "soundstage",
                "id": project_id,
                "name": project_id,
                "message": f'Removed Soundstage "{project_id}".',
            }
        elif kind == "storyboard":
            if store is None:
                raise H3Error("Workspace store is unavailable.")
            from h3_app.storyboard.service import StoryboardService

            try:
                existing = store.storyboard(None, project_id)
            except ValueError as exc:
                raise H3Error(str(exc)) from exc
            old_name = str(existing.get("name") or project_id)
            StoryboardService(store, lambda: runtime).delete(None, project_id)
            outcome = {
                "kind": "storyboard",
                "id": project_id,
                "name": old_name,
                "message": f'Removed Storyboard "{old_name}".',
            }
        elif kind == "dubbing":
            from h3_app.dubbing import projects as dubbing_projects

            dubbing_projects.delete(runtime, project_id)
            outcome = {
                "kind": "dubbing",
                "id": project_id,
                "name": project_id,
                "message": f'Removed Dubbing "{project_id}".',
            }
        else:
            from h3_app.remake.project import Projects as RemakeProjects

            projects = RemakeProjects(runtime.output_dir)
            project = projects.load(None, project_id)
            if project is None:
                raise H3Error(f'Remake project "{project_id}" no longer exists.')
            old_name = str(project.get("name") or project_id)
            projects.delete(project)
            outcome = {
                "kind": "remake",
                "id": project_id,
                "name": old_name,
                "message": f'Removed Remake "{old_name}".',
            }

        if on_changed is not None:
            on_changed()
        return outcome


def _build_local_lookup(
    kinds: set[str], *, store, runtime
) -> Callable[[str, str, str | None], tuple[str, str] | None]:
    """Preload a single local project index across ``kinds`` to resolve batch skip conflicts in O(1)."""
    ss_names: set[str] = set()
    sb_by_id: dict[str, dict[str, Any]] = {}
    sb_by_name: dict[str, dict[str, Any]] = {}
    remake_by_key: dict[str, tuple[str, str | None]] = {}
    remake_by_alias: dict[str, tuple[str, str | None]] = {}

    with _PROJECT_TRANSFER_LOCK:
        if store is not None and ("soundstage" in kinds or "storyboard" in kinds):
            with store.connect() as db:
                if "soundstage" in kinds:
                    ss_names = {
                        str(row["name"])
                        for row in db.execute("SELECT name FROM soundstage_projects").fetchall()
                    }
                if "storyboard" in kinds:
                    for row in db.execute("SELECT id, name FROM storyboards").fetchall():
                        entry = {"id": str(row["id"]), "name": str(row["name"])}
                        sb_by_id[entry["id"]] = entry
                        sb_by_name.setdefault(entry["name"], entry)
        if "remake" in kinds:
            from h3_app.remake.project import Projects as RemakeProjects

            for item in RemakeProjects(runtime.output_dir).list():
                key = str(item.get("key") or "")
                if not key:
                    continue
                pair = (key, str(item["name"]) if item.get("name") else None)
                remake_by_key[key] = pair
                for alias in item.get("aliases", ()):
                    if alias:
                        remake_by_alias.setdefault(str(alias), pair)

    def lookup(kind: str, project_id: str, remote_name: str | None) -> tuple[str, str] | None:
        if kind == "soundstage":
            return (project_id, project_id) if project_id in ss_names else None
        if kind == "storyboard":
            match = sb_by_id.get(project_id) or (sb_by_name.get(remote_name) if remote_name else None)
            return (match["id"], match["name"]) if match is not None else None
        if kind == "dubbing":
            from h3_app.dubbing import projects as dubbing_projects

            return (
                (project_id, project_id)
                if dubbing_projects.project_mtime_ns(runtime, project_id) is not None
                else None
            )
        if kind == "remake":
            found = remake_by_key.get(project_id) or remake_by_alias.get(project_id)
            if found is None:
                return None
            local_id, local_name = found
            return local_id, (local_name or remote_name or local_id)
        return None

    return lookup


def _find_existing_local_project(
    kind: str,
    project_id: str,
    remote_name: str | None,
    *,
    store,
    runtime,
    match_named_by_remote_name: bool = False,
) -> tuple[str, str] | None:
    """Locate an existing local project's ``(local_id, local_name)`` while holding ``_PROJECT_TRANSFER_LOCK``."""
    if kind == "soundstage":
        if store is None:
            return None
        existing = {name for name, _ in store.soundstage_projects()}
        if project_id in existing:
            return project_id, project_id
        if match_named_by_remote_name and remote_name and remote_name in existing:
            return remote_name, remote_name
        return None
    if kind == "storyboard":
        if store is None:
            return None
        rows = store.storyboards()
        by_id = {str(row["id"]): row for row in rows}
        by_name = {str(row["name"]): row for row in rows}
        match = by_id.get(project_id) or (by_name.get(remote_name) if remote_name else None)
        if match is None:
            return None
        return str(match["id"]), str(match["name"])
    if kind == "dubbing":
        from h3_app.dubbing import projects as dubbing_projects

        if dubbing_projects.project_mtime_ns(runtime, project_id) is not None:
            return project_id, project_id
        if (
            match_named_by_remote_name
            and remote_name
            and dubbing_projects.project_mtime_ns(runtime, remote_name) is not None
        ):
            return remote_name, remote_name
        return None
    if kind == "remake":
        from h3_app.remake.project import Projects as RemakeProjects

        existing_remake = RemakeProjects(runtime.output_dir).load(None, project_id)
        if existing_remake is None:
            return None
        local_id = str(existing_remake["key"])
        local_name = str(existing_remake.get("name") or remote_name or local_id)
        return local_id, local_name
    return None


def inspect_local_project_for_delta(
    kind: str,
    project_id: str,
    remote_name: str | None = None,
    *,
    store,
    runtime,
    storyboard_takes: str = "all",
) -> _LocalOverwriteState | None:
    """Collect local file digests and portable fingerprint when an overwrite target already exists locally."""
    if kind not in PROJECT_KINDS:
        return None
    takes_mode = normalize_storyboard_takes(storyboard_takes)

    extra_candidates: list[tuple[Path, int, int]] = []
    with _PROJECT_TRANSFER_LOCK:
        found = _find_existing_local_project(
            kind,
            project_id,
            remote_name,
            store=store,
            runtime=runtime,
            match_named_by_remote_name=True,
        )
        if found is None:
            return None
        local_id, local_name = found
        from .service import build_project_export_plan

        try:
            plan = build_project_export_plan(
                kind,
                local_id,
                store=store,
                runtime=runtime,
                compute_digests=False,
                storyboard_takes=takes_mode,
            )
        except H3Error:
            return None

        planned_paths = {entry.source for entry in plan.files}

        def add_extra_dir(folder: Path, limit: int = 1000) -> None:
            if not folder.is_dir():
                return
            scanned = 0
            for fpath, _rel in _iter_scandir_files(folder):
                if scanned >= limit:
                    break
                try:
                    resolved = fpath.resolve()
                    if resolved in planned_paths:
                        continue
                    st = os.lstat(resolved)
                    if stat_mod.S_ISREG(st.st_mode):
                        planned_paths.add(resolved)
                        extra_candidates.append((resolved, st.st_mtime_ns, st.st_size))
                        scanned += 1
                except OSError:
                    continue

        if kind == "storyboard" and store is not None:
            add_extra_dir(store.root / "storyboards" / local_id / "cast")
            add_extra_dir(Path(runtime.output_dir) / "h3" / ".storyboard" / local_id)
        elif kind == "soundstage":
            from h3_app.drama3.serving.takes import takes_root

            add_extra_dir(takes_root(runtime), limit=500)

    all_to_hash = [(entry.source, entry.mtime_ns, entry.size) for entry in plan.files] + extra_candidates
    digest_map = _DIGEST_CACHE.get_many(all_to_hash)
    try:
        plan.populate_digests(precomputed=digest_map)
    except H3Error:
        return None

    files_by_sha256: dict[str, list[Path]] = {}
    for entry in plan.files:
        if entry.sha256:
            files_by_sha256.setdefault(entry.sha256, []).append(entry.source)
    for extra_path, _mt, _sz in extra_candidates:
        sha = digest_map.get(extra_path)
        if sha:
            bucket = files_by_sha256.setdefault(sha, [])
            if extra_path not in bucket:
                bucket.append(extra_path)

    return _LocalOverwriteState(
        local_id=local_id,
        local_name=local_name or local_id,
        portable_digest=plan.portable_digest,
        files_by_sha256=files_by_sha256,
        content_file_count=plan.content_file_count,
        content_bytes=plan.content_bytes,
    )
