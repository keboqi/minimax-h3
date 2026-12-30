"""Local project listing, freshness stamps, rename/delete, and delta inspection."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat as stat_mod
from typing import Any, Callable

from h3_app.soundstage.results import latest_illustrated_video, planning_audio, resolve_result
from h3_app.errors import H3Error
from h3_app.vidu_s3 import projects as avatar
from h3_app.formatting import plural
from h3_app.provenance import snapshot_path
from h3_models import write_json_atomic

from .archive import (
    _DIGEST_CACHE,
    _LocalOverwriteState,
    _iter_scandir_files,
)
from .constants import (
    PROJECT_KINDS,
    _DUBBING_PLAYER_SKIP_DIRS,
    _DUBBING_SESSION_SKIP_DIRS,
    _DUBBING_SESSION_SKIP_FILES,
    PROJECT_TRANSFER_LOCK,
    _STORYBOARD_LIST_MEDIA_KEYS,
    _STORYBOARD_SINGLE_MEDIA_KEYS,
    _STORYBOARD_TAKE_PATH_KEYS,
    normalize_storyboard_takes,
    serialize_project_transfer,
)
from .soundstage import _update_stills_record_file, _update_stills_source
from .thumbnails import (
    find_dubbing_thumb,
    find_podcast_thumb,
    find_remake_thumb,
    find_soundstage_thumb,
    find_storyboard_thumb,
    find_virtual_host_thumb,
    parse_json_object,
    thumb_meta_from_source,
)


def _fetch_rows(store, sql: str, *, db=None):
    if db is not None:
        return db.execute(sql).fetchall()
    with store.connect() as conn:
        return conn.execute(sql).fetchall()


def _list_soundstage(store, runtime=None, *, db=None) -> list[dict[str, Any]]:
    if store is None:
        return []
    rows = _fetch_rows(
        store,
        "SELECT name, result, updated, payload FROM soundstage_projects ORDER BY updated DESC",
        db=db,
    )
    items: list[dict[str, Any]] = []
    for row in rows:
        payload = parse_json_object(row["payload"])
        lines = sum(1 for line in str(payload.get("text") or "").splitlines() if line.strip())
        state = "Generated" if row["result"] else "Draft"
        name = str(row["name"])
        thumb = thumb_meta_from_source(
            find_soundstage_thumb(name, row["result"], payload, runtime)
        ) if runtime is not None else {}
        items.append(
            {
                "kind": "soundstage",
                "id": name,
                "name": name,
                "updated": float(row["updated"] or 0),
                "summary": f"{state} · {plural(lines, 'line')}",
                **thumb,
            }
        )
    return items


def _list_storyboard(store, runtime=None, *, db=None) -> list[dict[str, Any]]:
    if store is None:
        return []
    if runtime is not None:
        sql = "SELECT id, name, updated, payload FROM storyboards ORDER BY updated DESC"
    else:
        sql = (
            "SELECT id, name, updated, "
            "CASE WHEN json_valid(payload) AND json_type(payload, '$.scenes') = 'array' "
            "THEN json_array_length(payload, '$.scenes') ELSE 0 END AS scenes, "
            "CASE WHEN json_valid(payload) AND json_type(payload, '$.takes') = 'object' "
            "THEN (SELECT COUNT(*) FROM json_each(payload, '$.takes')) ELSE 0 END AS takes "
            "FROM storyboards ORDER BY updated DESC"
        )
    rows = _fetch_rows(store, sql, db=db)
    items: list[dict[str, Any]] = []
    for row in rows:
        if runtime is not None:
            board = parse_json_object(row["payload"])
            scenes = board.get("scenes") if isinstance(board.get("scenes"), list) else []
            takes = board.get("takes") if isinstance(board.get("takes"), dict) else {}
            scene_count = len(scenes)
            take_count = len(takes)
            thumb = thumb_meta_from_source(find_storyboard_thumb(board, runtime))
        else:
            scene_count = int(row["scenes"] or 0)
            take_count = int(row["takes"] or 0)
            thumb = {}
        items.append(
            {
                "kind": "storyboard",
                "id": str(row["id"]),
                "name": str(row["name"]),
                "updated": float(row["updated"] or 0),
                "summary": f"{plural(scene_count, 'scene')} · {plural(take_count, 'take')}",
                **thumb,
            }
        )
    return items


def _list_dubbing(runtime) -> list[dict[str, Any]]:
    from h3_app.dubbing import projects as dubbing_projects, session as dub_sessions

    sess_root = dub_sessions.sessions_dir(runtime)
    items: list[dict[str, Any]] = []
    for entry in dubbing_projects.summaries(runtime):
        segments = int(entry["segments"])
        src = entry["source_language"]
        tgt = entry["target_language"]
        if segments:
            lang = f"{src} → {tgt}" if src and tgt else tgt or src
            summary = f"{plural(segments, 'line')} · {lang}" if lang else plural(segments, "line")
        else:
            summary = "Source only"
        name = str(entry["name"])
        sess_data = {
            "video": bool(entry.get("video")),
            "last_output": entry.get("last_output") or "",
            "files": {"source": entry.get("source_file") or ""} if entry.get("source_file") else {},
        }
        thumb = thumb_meta_from_source(
            find_dubbing_thumb(sess_root / str(entry["session"]), sess_data, runtime)
        )
        items.append(
            {
                "kind": "dubbing",
                "id": name,
                "name": name,
                "updated": float(entry["updated"] or 0),
                "summary": summary,
                **thumb,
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
        thumb = thumb_meta_from_source(find_remake_thumb(project, runtime))
        items.append(
            {
                "kind": "remake",
                "id": key,
                "name": name,
                "updated": float(project.get("updated") or 0),
                "summary": f"{plural(len(windows), 'window')} · {done} done",
                **thumb,
            }
        )
    return items


def _podcast_updated_ts(raw: Any, fallback_path: Path | None = None) -> float:
    text = str(raw or "").strip()
    if text:
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
        except ValueError:
            pass
    if fallback_path is not None:
        try:
            return fallback_path.stat().st_mtime
        except OSError:
            pass
    return 0.0


def _list_podcast(runtime) -> list[dict[str, Any]]:
    from h3_app.podcast import schema as podcast_schema

    st = podcast_schema.PodcastStore.for_runtime(runtime)
    items: list[dict[str, Any]] = []
    for entry in st.list_projects():
        pid = str(entry["project_id"])
        title = str(entry.get("title") or pid)
        scenes = int(entry.get("scene_count") or 0)
        rendered = int(entry.get("rendered_scenes") or 0)
        summary = f"{plural(scenes, 'chapter')} · {rendered} rendered" if scenes else "Draft"
        thumb = thumb_meta_from_source(
            find_podcast_thumb(entry.get("avatars") or (), runtime)
        )
        items.append(
            {
                "kind": "podcast",
                "id": pid,
                "name": title,
                "updated": _podcast_updated_ts(entry.get("updated_at"), st.json_path(pid)),
                "summary": summary,
                **thumb,
            }
        )
    return items


def _list_virtual_hosts(runtime) -> list[dict[str, Any]]:
    from h3_app.virtual_hosts import store as podcast_avatars

    st = podcast_avatars.VirtualHostStore.for_runtime(runtime)
    items: list[dict[str, Any]] = []
    for entry in st.list_custom_avatars():
        aid = str(entry["id"])
        name = str(entry.get("name") or aid)
        style = str(entry.get("style") or "custom")
        pkg = st.custom_dir / f"{aid}.bcpuppet"
        thumb = thumb_meta_from_source(find_virtual_host_thumb(aid, runtime, vh_store=st))
        items.append(
            {
                "kind": "virtual_host",
                "id": aid,
                "name": name,
                "updated": _podcast_updated_ts(entry.get("updated_at") or entry.get("created_at"), pkg),
                "summary": f"2D Puppet · {style}",
                **thumb,
            }
        )
    return items


def _list_avatars(root, runtime):
    from .avatar import media_roots, portrait_source

    roots = media_roots(root, runtime)
    return [
        {
            "kind": "avatar", "id": row["id"], "name": row["name"],
            "updated": row["updated_at"],
            **thumb_meta_from_source(portrait_source(row.get("portrait"), roots)),
            "summary": f"{row['engine']} · {plural(row['take_count'], 'take')}",
        }
        for row in avatar.list_projects(root, "imported")
    ]


def list_local_projects(store, runtime) -> list[dict[str, Any]]:
    """Return every local Soundstage, Storyboard, Dubbing, Remake, Avatar, Podcast, and Virtual Host item, newest first."""
    from h3_app.dubbing import session as dub_sessions
    from h3_app.remake.project import FOLDER as REMAKE_FOLDER

    db_items: list[dict[str, Any]] = []
    if store is not None:
        with store.connect() as db:
            db_items.extend(_list_soundstage(store, runtime, db=db))
            db_items.extend(_list_storyboard(store, runtime, db=db))

    dub_root = dub_sessions.sessions_dir(runtime).parent / "dubbing-projects"
    remake_root = Path(runtime.output_dir) / REMAKE_FOLDER
    workspace_env = os.getenv("H3_WORKSPACE_DIR")
    podcast_base = Path(workspace_env) if workspace_env else Path(runtime.outputs_dir) / ".h3-workspace"
    podcast_root = podcast_base.resolve() / "podcast_projects"
    from h3_app.virtual_hosts.paths import default_virtual_hosts_root, legacy_library

    vh_root = default_virtual_hosts_root(runtime)
    legacy_vh_root = legacy_library(vh_root)
    fs_tasks: list[Callable[[], list[dict[str, Any]]]] = []
    if dub_root.is_dir():
        fs_tasks.append(lambda: _list_dubbing(runtime))
    if remake_root.is_dir():
        fs_tasks.append(lambda: _list_remake(runtime))
    avatar_root = avatar.workspace_root(runtime, store)
    if (avatar_root / "avatar").is_dir():
        fs_tasks.append(lambda: _list_avatars(avatar_root, runtime))
    if podcast_root.is_dir():
        fs_tasks.append(lambda: _list_podcast(runtime))
    if vh_root.is_dir() or legacy_vh_root.is_dir():
        fs_tasks.append(lambda: _list_virtual_hosts(runtime))

    fs_items: list[dict[str, Any]] = []
    if len(fs_tasks) > 1:
        with ThreadPoolExecutor(max_workers=len(fs_tasks), thread_name_prefix="h3-project-list") as pool:
            futures = [pool.submit(fn) for fn in fs_tasks]
            for fut in futures:
                fs_items.extend(fut.result())
    elif fs_tasks:
        fs_items.extend(fs_tasks[0]())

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
        from h3_app.soundstage import visuals

        result = row["result"]
        result_path = resolve_result(result, runtime.output_dir)
        if result_path is not None:
            stills = visuals.stills_dir(result_path, runtime.output_dir)
            latest_vid = latest_illustrated_video(result_path)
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
            plan_audio = planning_audio(project_id, runtime.output_dir)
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

    if kind == "avatar":
        from .avatar import portable_project

        data, files = portable_project(project_id, store=store, runtime=runtime)
        stamp = hashlib.sha256(json.dumps(data, sort_keys=True).encode())
        for path in files:
            stamp.update(f"{path}:{_stat_stamp(path)}".encode())
        return stamp.hexdigest()[:24]

    if kind == "podcast":
        from h3_app.podcast import schema as podcast_schema

        st = podcast_schema.PodcastStore.for_runtime(runtime)
        try:
            proj = st.load(project_id)
        except H3Error as exc:
            raise H3Error(f'Podcast project "{project_id}" no longer exists.') from exc
        pdir = st.project_dir(project_id)
        parts = [_stat_stamp(st.json_path(project_id)), str(proj.get("updated_at") or "")]
        for folder in ("scenes", "music"):
            directory = pdir / folder
            if directory.is_dir():
                for path, rel in sorted(_iter_scandir_files(directory), key=lambda pair: pair[1]):
                    parts.append(f"{folder}/{rel}:{_stat_stamp(path)}")
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]

    if kind == "virtual_host":
        from h3_app.virtual_hosts import store as podcast_avatars

        st = podcast_avatars.VirtualHostStore.for_runtime(runtime)
        entry = st.get_custom_avatar(project_id)
        if entry is None:
            raise H3Error(f'Virtual Host "{project_id}" no longer exists.')
        pkg = st.custom_dir / f"{entry['id']}.bcpuppet"
        parts = [_stat_stamp(pkg), str(entry.get("name") or ""), str(entry.get("updated_at") or "")]
        for ext in (".webp", ".png", ".jpg"):
            cand = st.custom_dir / f"{entry['id']}{ext}"
            if cand.is_file():
                parts.append(f"thumb{ext}:{_stat_stamp(cand)}")
                break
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
    """Rename a local project."""
    if kind not in PROJECT_KINDS:
        raise H3Error(f"Unsupported project kind: {kind!r}")
    cleaned = str(new_name or "").strip()
    if not cleaned:
        raise H3Error("Enter a project name.")

    with PROJECT_TRANSFER_LOCK:
        if kind == "soundstage":
            if store is None:
                raise H3Error("Workspace store is unavailable.")
            try:
                store.rename_soundstage_project(project_id, cleaned)
            except ValueError as exc:
                raise H3Error(str(exc)) from exc
            if cleaned != project_id:
                from h3_app.soundstage import visuals

                old_plan_audio = planning_audio(project_id, runtime.output_dir)
                new_plan_audio = planning_audio(cleaned, runtime.output_dir)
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
        elif kind == "avatar":
            avatar.rename_project(avatar.workspace_root(runtime, store), "imported", project_id, cleaned)
            outcome = dict(kind=kind, old_id=project_id, id=project_id, name=cleaned,
                           message=f'Renamed Avatar project to "{cleaned}".')
        elif kind == "podcast":
            from h3_app.podcast import schema as podcast_schema

            st = podcast_schema.PodcastStore.for_runtime(runtime)
            try:
                existing = st.load(project_id)
            except H3Error as exc:
                raise H3Error(f'Podcast project "{project_id}" no longer exists.') from exc
            old_title = str(existing.get("title") or project_id)
            updated_proj = st.edit(project_id, lambda p: p.__setitem__("title", cleaned))
            new_title = str(updated_proj.get("title") or cleaned)
            outcome = {
                "kind": "podcast",
                "old_id": project_id,
                "id": project_id,
                "name": new_title,
                "message": f'Renamed Podcast "{old_title}" to "{new_title}".',
            }
        elif kind == "virtual_host":
            from h3_app.virtual_hosts import store as podcast_avatars

            st = podcast_avatars.VirtualHostStore.for_runtime(runtime)
            existing = st.get_custom_avatar(project_id)
            if existing is None:
                raise H3Error(f'Virtual Host "{project_id}" no longer exists.')
            old_name = str(existing.get("name") or project_id)
            updated_vh = st.rename_custom_avatar(project_id, cleaned)
            new_name = str(updated_vh.get("name") or cleaned)
            outcome = {
                "kind": "virtual_host",
                "old_id": project_id,
                "id": project_id,
                "name": new_name,
                "message": f'Renamed Virtual Host "{old_name}" to "{new_name}".',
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
    """Remove a local project."""
    if kind not in PROJECT_KINDS:
        raise H3Error(f"Unsupported project kind: {kind!r}")

    with PROJECT_TRANSFER_LOCK:
        if kind == "soundstage":
            if store is None:
                raise H3Error("Workspace store is unavailable.")
            try:
                store.delete_soundstage_project(project_id)
            except ValueError as exc:
                raise H3Error(str(exc)) from exc
            from h3_app.soundstage import visuals

            plan_audio = planning_audio(project_id, runtime.output_dir)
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
        elif kind == "avatar":
            from h3_app.take_cleanup import ensure_project_idle

            ensure_project_idle(kind, project_id)
            root = avatar.workspace_root(runtime, store)
            with avatar.project_lock():
                name = avatar.load_project(root, "imported", project_id)["name"]
                avatar.delete_project(root, "imported", project_id)
            outcome = dict(kind=kind, id=project_id, name=name, message=f'Removed Avatar "{name}".')
        elif kind == "podcast":
            from h3_app.podcast import schema as podcast_schema

            st = podcast_schema.PodcastStore.for_runtime(runtime)
            try:
                existing = st.load(project_id)
            except H3Error as exc:
                raise H3Error(f'Podcast project "{project_id}" no longer exists.') from exc
            old_title = str(existing.get("title") or project_id)
            st.delete(project_id)
            outcome = {
                "kind": "podcast",
                "id": project_id,
                "name": old_title,
                "message": f'Removed Podcast "{old_title}".',
            }
        elif kind == "virtual_host":
            from h3_app.virtual_hosts import store as podcast_avatars

            st = podcast_avatars.VirtualHostStore.for_runtime(runtime)
            existing = st.get_custom_avatar(project_id)
            if existing is None:
                raise H3Error(f'Virtual Host "{project_id}" no longer exists.')
            old_name = str(existing.get("name") or project_id)
            st.delete_custom_avatar(project_id)
            outcome = {
                "kind": "virtual_host",
                "id": project_id,
                "name": old_name,
                "message": f'Removed Virtual Host "{old_name}".',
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
    podcast_by_id: dict[str, tuple[str, str]] = {}
    podcast_by_title: dict[str, tuple[str, str]] = {}
    vh_by_id: dict[str, tuple[str, str]] = {}
    vh_by_name: dict[str, tuple[str, str]] = {}

    with PROJECT_TRANSFER_LOCK:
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
        avatars = {}
        if "avatar" in kinds:
            avatars = {row["id"]: (row["id"], row["name"])
                       for row in avatar.list_projects(avatar.workspace_root(runtime, store), "imported")}
        if "podcast" in kinds:
            from h3_app.podcast import schema as podcast_schema

            for item in podcast_schema.PodcastStore.for_runtime(runtime).list_projects():
                pid = str(item["project_id"])
                title = str(item.get("title") or pid)
                pair = (pid, title)
                podcast_by_id[pid] = pair
                podcast_by_title.setdefault(title, pair)
        if "virtual_host" in kinds:
            from h3_app.virtual_hosts import store as podcast_avatars

            for item in podcast_avatars.VirtualHostStore.for_runtime(runtime).list_custom_avatars():
                aid = str(item["id"])
                name = str(item.get("name") or aid)
                pair = (aid, name)
                vh_by_id[aid] = pair
                vh_by_name.setdefault(name, pair)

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
        if kind == "avatar":
            return avatars.get(project_id)
        if kind == "podcast":
            return podcast_by_id.get(project_id) or (podcast_by_title.get(remote_name) if remote_name else None)
        if kind == "virtual_host":
            return vh_by_id.get(project_id) or (vh_by_name.get(remote_name) if remote_name else None)
        return None

    return lookup


def find_existing_local_project(
    kind: str,
    project_id: str,
    remote_name: str | None,
    *,
    store,
    runtime,
    match_named_by_remote_name: bool = False,
) -> tuple[str, str] | None:
    """Locate an existing local project's ``(local_id, local_name)`` while holding ``PROJECT_TRANSFER_LOCK``."""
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
    if kind == "avatar":
        try:
            data = avatar.load_project(avatar.workspace_root(runtime, store), "imported", project_id)
        except H3Error:
            return None
        return data["id"], data["name"]
    if kind == "podcast":
        from h3_app.podcast import schema as podcast_schema

        items = podcast_schema.PodcastStore.for_runtime(runtime).list_projects()
        by_id = {str(item["project_id"]): item for item in items}
        by_title = {str(item.get("title") or item["project_id"]): item for item in items}
        match = by_id.get(project_id) or (by_title.get(remote_name) if remote_name else None)
        if match is None:
            return None
        return str(match["project_id"]), str(match.get("title") or match["project_id"])
    if kind == "virtual_host":
        from h3_app.virtual_hosts import store as podcast_avatars

        items = podcast_avatars.VirtualHostStore.for_runtime(runtime).list_custom_avatars()
        by_id = {str(item["id"]): item for item in items}
        by_name = {str(item.get("name") or item["id"]): item for item in items}
        match = by_id.get(project_id) or (by_name.get(remote_name) if remote_name else None)
        if match is None:
            return None
        return str(match["id"]), str(match.get("name") or match["id"])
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
    with PROJECT_TRANSFER_LOCK:
        found = find_existing_local_project(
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
