"""Fast project thumbnail discovery (no FFmpeg/PIL/ZIP) and on-demand materialization."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

from h3_app.catalog import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
from h3_app.errors import H3Error
from h3_app.gallery_store import (
    gallery_image_thumbnail,
    gallery_thumbnail,
    gallery_thumbnail_path,
)
from h3_app.http_cache import file_version
from h3_app.soundstage.results import latest_illustrated_video, planning_audio, resolve_result

from .constants import PROJECT_KINDS

_THUMB_EXTS = (".webp", ".png", ".jpg")
_RASTER_IMAGE_EXTS = frozenset({".webp", ".png", ".jpg", ".jpeg"})
_MIME_BY_EXT = {
    ".webp": "image/webp",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


def _mime_for(path: Path) -> str:
    return _MIME_BY_EXT.get(path.suffix.lower(), "application/octet-stream")


def _ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _is_regular_file(path: Path | None) -> bool:
    if path is None:
        return False
    try:
        return path.is_file() and not path.is_symlink()
    except OSError:
        return False


def _resolve_under(raw: Any, base_dir: Path) -> Path | None:
    if not raw or not isinstance(raw, (str, Path)):
        return None
    text = str(raw).strip()
    if not text:
        return None
    candidate = Path(text)
    path = candidate if candidate.is_absolute() else (base_dir / candidate)
    return path if _is_regular_file(path) else None


def _can_thumb_video(video: Path | None, runtime) -> bool:
    if video is None or not _is_regular_file(video):
        return False
    if video.suffix.lower() not in (VIDEO_EXTENSIONS | {".m4v"}):
        return False
    try:
        video_mtime = video.stat().st_mtime
        thumb_dir = getattr(runtime, "gallery_thumbnails_dir", None)
        if thumb_dir is not None:
            cached = gallery_thumbnail_path(video, runtime=runtime)
            if cached.is_file() and cached.stat().st_mtime >= video_mtime:
                return True
    except OSError:
        return False
    return _ffmpeg_available()


def _is_raster_image(path: Path | None) -> bool:
    if path is None or not _is_regular_file(path):
        return False
    suffix = path.suffix.lower()
    return suffix in _RASTER_IMAGE_EXTS and suffix in IMAGE_EXTENSIONS


def _local_virtual_host_thumb(
    avatar_id: str,
    runtime,
    *,
    vh_store=None,
    allow_builtin: bool = False,
) -> tuple[str, Path] | None:
    from h3_app.virtual_hosts import store as vh_mod

    aid = vh_mod.normalize_avatar_id(avatar_id)
    if not aid:
        return None
    st = vh_store if vh_store is not None else vh_mod.VirtualHostStore.for_runtime(runtime)
    if aid in vh_mod.BUILTIN_BY_ID:
        if not allow_builtin:
            return None
        target = st.baocut_dir / f"{aid}.webp"
        try:
            if target.is_file() and not target.is_symlink() and target.stat().st_size > 0:
                return ("image_direct", target)
        except OSError:
            return None
        return None
    for ext in _THUMB_EXTS:
        cand = st.custom_dir / f"{aid}{ext}"
        try:
            if cand.is_file() and not cand.is_symlink() and cand.stat().st_size > 0:
                return ("image_direct", cand)
        except OSError:
            continue
    pkg = st.custom_dir / f"{aid}.bcpuppet"
    try:
        if pkg.is_file() and not pkg.is_symlink() and pkg.stat().st_size > 0:
            return ("virtual_host_pkg", pkg)
    except OSError:
        return None
    return None


def thumb_meta_from_source(source: tuple[str, Path] | None) -> dict[str, Any]:
    """Return compact listing metadata for a discovered thumbnail source, or ``{}``."""
    if source is None:
        return {}
    source_kind, source_path = source
    ver = file_version(source_path)
    return {
        "has_thumbnail": True,
        "thumb_version": ver,
        "thumb_fit": "portrait" if source_kind in ("image_direct", "virtual_host_pkg") else "cover",
    }


def find_virtual_host_thumb(avatar_id: str, runtime, *, vh_store=None) -> tuple[str, Path] | None:
    return _local_virtual_host_thumb(avatar_id, runtime, vh_store=vh_store, allow_builtin=False)


def find_storyboard_thumb(board: Mapping[str, Any], runtime) -> tuple[str, Path] | None:
    if not isinstance(board, Mapping) or runtime is None:
        return None
    output_dir = Path(runtime.output_dir)
    scenes = board.get("scenes") if isinstance(board.get("scenes"), list) else []
    takes = board.get("takes") if isinstance(board.get("takes"), Mapping) else {}

    # 1. First scene's active take video
    for scene in scenes:
        if not isinstance(scene, Mapping):
            continue
        in_use = scene.get("in_use")
        if in_use:
            take = takes.get(str(in_use))
            if isinstance(take, Mapping):
                video = _resolve_under(take.get("video"), output_dir)
                if _can_thumb_video(video, runtime):
                    return ("video", video)

    # 2. First scene's own video (Media scene)
    for scene in scenes:
        if not isinstance(scene, Mapping):
            continue
        video = _resolve_under(scene.get("video"), output_dir)
        if _can_thumb_video(video, runtime):
            return ("video", video)

    # 3. First scene image (first_image, last_image, ref_images)
    for scene in scenes:
        if not isinstance(scene, Mapping):
            continue
        refs = scene.get("ref_images") if isinstance(scene.get("ref_images"), list) else ()
        for raw_img in (scene.get("first_image"), scene.get("last_image"), *refs):
            img = _resolve_under(raw_img, output_dir)
            if _is_raster_image(img):
                return ("image", img)

    # 4. First cast member image
    cast = board.get("cast") if isinstance(board.get("cast"), list) else ()
    for member in cast:
        if not isinstance(member, Mapping):
            continue
        img = _resolve_under(member.get("image"), output_dir)
        if _is_raster_image(img):
            return ("image", img)

    # 5. Any take video
    for take in takes.values():
        if not isinstance(take, Mapping):
            continue
        video = _resolve_under(take.get("video"), output_dir)
        if _can_thumb_video(video, runtime):
            return ("video", video)

    return None


def _soundstage_stills_thumb(folder: Path, visuals_mod) -> tuple[str, Path] | None:
    record_path = folder / visuals_mod.STILLS_RECORD
    if not _is_regular_file(record_path):
        return None
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, Mapping):
        return None
    folder_resolved = folder.resolve()
    for shot in record.get("shots") or ():
        if not isinstance(shot, Mapping):
            continue
        img_name = str(shot.get("image") or "").strip()
        if not img_name:
            continue
        try:
            cand = (folder_resolved / img_name).resolve()
        except OSError:
            continue
        if cand.is_relative_to(folder_resolved) and _is_raster_image(cand):
            return ("image", cand)
    portraits = record.get("portraits")
    if isinstance(portraits, Mapping):
        for item in portraits.values():
            if not isinstance(item, Mapping):
                continue
            img_name = str(item.get("image") or "").strip()
            if not img_name:
                continue
            try:
                cand = (folder_resolved / img_name).resolve()
            except OSError:
                continue
            if cand.is_relative_to(folder_resolved) and _is_raster_image(cand):
                return ("image", cand)
    return None


def find_soundstage_thumb(
    name: str,
    result: Any,
    payload: Mapping[str, Any],
    runtime,
) -> tuple[str, Path] | None:
    if runtime is None:
        return None
    from h3_app.soundstage import visuals
    from h3_app.soundstage.slots import SOUNDSTAGE_VOICE_SLOTS

    output_dir = Path(runtime.output_dir)
    result_path = resolve_result(result, output_dir) if result else None
    audio_anchor = result_path if result_path is not None else planning_audio(name, output_dir)

    stills_folder = visuals.stills_dir(audio_anchor, output_dir)
    still_source = _soundstage_stills_thumb(stills_folder, visuals)
    if still_source is not None:
        return still_source

    if result_path is not None:
        latest_vid = latest_illustrated_video(result_path)
        if _can_thumb_video(latest_vid, runtime):
            return ("video", latest_vid)

    if isinstance(payload, Mapping):
        vh_store = None
        for slot in range(SOUNDSTAGE_VOICE_SLOTS):
            if not payload.get(f"voice_{slot}_avatar_enabled"):
                continue
            aid = str(payload.get(f"voice_{slot}_avatar_id") or "").strip()
            if not aid:
                continue
            if vh_store is None:
                from h3_app.virtual_hosts import store as vh_mod

                vh_store = vh_mod.VirtualHostStore.for_runtime(runtime)
            found = _local_virtual_host_thumb(aid, runtime, vh_store=vh_store, allow_builtin=True)
            if found is not None:
                return found

    return None


def find_dubbing_thumb(
    session_root: Path,
    sess_data: Mapping[str, Any],
    runtime,
) -> tuple[str, Path] | None:
    if runtime is None or not isinstance(sess_data, Mapping):
        return None
    from h3_app.dubbing import results as dub_results

    last_output = str(sess_data.get("last_output") or "").strip()
    if last_output:
        last_path = Path(last_output)
        for cand in (dub_results.lip_sync_output_path(last_path), last_path.with_suffix(".mp4")):
            if _can_thumb_video(cand, runtime):
                return ("video", cand)

    files = sess_data.get("files") if isinstance(sess_data.get("files"), Mapping) else {}
    source_name = str(files.get("source") or "").strip()
    if sess_data.get("video") and source_name:
        try:
            root_resolved = session_root.resolve()
            cand = (root_resolved / source_name).resolve()
            if cand.is_relative_to(root_resolved) and _can_thumb_video(cand, runtime):
                return ("video", cand)
        except OSError:
            pass
    return None


def find_remake_thumb(project: Mapping[str, Any], runtime) -> tuple[str, Path] | None:
    if not isinstance(project, Mapping) or runtime is None:
        return None
    folder = Path(str(project["folder"])) if project.get("folder") else Path(runtime.output_dir)
    windows = project.get("windows") if isinstance(project.get("windows"), list) else ()

    # 1. First window take video
    for window in windows:
        if not isinstance(window, Mapping):
            continue
        take = _resolve_under(window.get("take"), folder)
        if _can_thumb_video(take, runtime):
            return ("video", take)

    # 2. First window image (pictures, carried, before[*].path)
    for window in windows:
        if not isinstance(window, Mapping):
            continue
        pictures = window.get("pictures") if isinstance(window.get("pictures"), list) else ()
        before = window.get("before") if isinstance(window.get("before"), list) else ()
        before_paths = [
            item.get("path") for item in before if isinstance(item, Mapping) and item.get("path")
        ]
        for raw_img in (*pictures, window.get("carried"), *before_paths):
            img = _resolve_under(raw_img, folder)
            if _is_raster_image(img):
                return ("image", img)

    # 3. Project source video
    source_video = _resolve_under(project.get("source"), folder)
    if _can_thumb_video(source_video, runtime):
        return ("video", source_video)

    return None


def find_podcast_thumb(avatar_ids: Sequence[str], runtime) -> tuple[str, Path] | None:
    if not avatar_ids or runtime is None:
        return None
    from h3_app.virtual_hosts import store as vh_mod

    vh_store = vh_mod.VirtualHostStore.for_runtime(runtime)
    for aid in avatar_ids:
        found = _local_virtual_host_thumb(str(aid), runtime, vh_store=vh_store, allow_builtin=False)
        if found is not None:
            return found
    for aid in avatar_ids:
        found = _local_virtual_host_thumb(str(aid), runtime, vh_store=vh_store, allow_builtin=True)
        if found is not None:
            return found
    return None


def _podcast_avatar_ids(project: Mapping[str, Any]) -> list[str]:
    speakers = project.get("speakers") if isinstance(project.get("speakers"), Mapping) else {}
    ids: list[str] = []
    for role in ("host_a", "host_b"):
        host = speakers.get(role) if isinstance(speakers.get(role), Mapping) else {}
        avatar = host.get("avatar") if isinstance(host.get("avatar"), Mapping) else {}
        if avatar.get("enabled", True) and avatar.get("avatar_id"):
            ids.append(str(avatar["avatar_id"]))
    return ids


def _materialize_source(source: tuple[str, Path], runtime) -> tuple[Path, str, str] | None:
    source_kind, source_path = source
    source_ver = file_version(source_path)
    if source_kind == "image_direct":
        if not _is_regular_file(source_path):
            return None
        return (source_path, _mime_for(source_path), source_ver)
    if source_kind == "virtual_host_pkg":
        from h3_app.virtual_hosts import store as vh_mod

        st = vh_mod.VirtualHostStore.for_runtime(runtime)
        try:
            thumb_path, mime = st.resolve_thumbnail_path(source_path.stem)
        except (H3Error, OSError):
            return None
        return (thumb_path, mime, source_ver)
    if source_kind == "image":
        if not _is_regular_file(source_path):
            return None
        thumb = gallery_image_thumbnail(source_path, runtime=runtime)
        if thumb is not None and thumb.is_file():
            return (thumb, _mime_for(thumb), source_ver)
        if source_path.suffix.lower() in _MIME_BY_EXT:
            return (source_path, _mime_for(source_path), source_ver)
        return None
    if source_kind == "video":
        poster = gallery_thumbnail(source_path, runtime=runtime)
        if poster is not None and poster.is_file():
            return (poster, "image/jpeg", source_ver)
        return None
    return None


def resolve_project_thumbnail(
    kind: str,
    project_id: str,
    *,
    store,
    runtime,
) -> tuple[Path, str, str] | None:
    """Resolve and materialize a single project's thumbnail as ``(path, mime_type, source_version)``."""
    if kind not in PROJECT_KINDS or not project_id or runtime is None:
        return None

    if kind == "virtual_host":
        from h3_app.virtual_hosts import store as vh_mod

        st = vh_mod.VirtualHostStore.for_runtime(runtime)
        entry = st.get_custom_avatar(project_id)
        if entry is None:
            return None
        source = find_virtual_host_thumb(str(entry["id"]), runtime, vh_store=st)
        if source is None:
            return None
        source_ver = file_version(source[1])
        try:
            thumb_path, mime = st.resolve_thumbnail_path(str(entry["id"]))
        except (H3Error, OSError):
            return None
        return (thumb_path, mime, source_ver)

    if kind == "storyboard":
        if store is None:
            return None
        with store.connect() as db:
            row = db.execute("SELECT payload FROM storyboards WHERE id=?", (project_id,)).fetchone()
        if row is None:
            return None
        try:
            board = json.loads(row["payload"])
        except (TypeError, ValueError):
            return None
        source = find_storyboard_thumb(board, runtime)
        return _materialize_source(source, runtime) if source is not None else None

    if kind == "soundstage":
        if store is None:
            return None
        with store.connect() as db:
            row = db.execute(
                "SELECT result, payload FROM soundstage_projects WHERE name=?",
                (project_id,),
            ).fetchone()
        if row is None:
            return None
        try:
            payload = json.loads(row["payload"])
        except (TypeError, ValueError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        source = find_soundstage_thumb(project_id, row["result"], payload, runtime)
        return _materialize_source(source, runtime) if source is not None else None

    if kind == "dubbing":
        from h3_app.dubbing import projects as dubbing_projects

        try:
            _data, session = dubbing_projects.load(runtime, project_id)
        except H3Error:
            return None
        source = find_dubbing_thumb(session.root, session.data, runtime)
        return _materialize_source(source, runtime) if source is not None else None

    if kind == "remake":
        from h3_app.remake.project import Projects as RemakeProjects

        project = RemakeProjects(runtime.output_dir).load(None, project_id)
        if project is None:
            return None
        source = find_remake_thumb(project, runtime)
        return _materialize_source(source, runtime) if source is not None else None

    if kind == "podcast":
        from h3_app.podcast import schema as podcast_schema

        try:
            project = podcast_schema.PodcastStore.for_runtime(runtime).load(project_id)
        except H3Error:
            return None
        source = find_podcast_thumb(_podcast_avatar_ids(project), runtime)
        return _materialize_source(source, runtime) if source is not None else None

    return None
