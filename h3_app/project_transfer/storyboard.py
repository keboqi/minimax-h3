"""Storyboard project export, partial overwrite merge, and import adapter."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import time
from typing import Any, Sequence
import uuid

from h3_app.errors import H3Error
from h3_app.formatting import plural
from h3_app.provenance import snapshot_path

from .archive import (
    _ArchiveSource,
    _ExportPlan,
    _StagingTransaction,
    _contained_path,
    _is_media_already_cataloged,
    _register_imported_media_batch,
    _schedule_obsolete_deletes,
    _transfer_result,
    _unique_name,
    _update_snapshot_file,
)
from .constants import (
    _MEDIA_PREPARE_WORKERS,
    _STORYBOARD_LIST_MEDIA_KEYS,
    _STORYBOARD_SINGLE_MEDIA_KEYS,
    _STORYBOARD_TAKE_PATH_KEYS,
    normalize_storyboard_takes,
)

def _resolve_storyboard_posters(
    videos: Sequence[tuple[Path, str]], *, runtime
) -> list[tuple[Path, str]]:
    """Return ``(poster_path, archive_name)`` pairs for exported storyboard videos.

    Uses already-cached posters from ``runtime.gallery_thumbnails_dir`` first, and generates
    any missing posters via ``gallery_thumbnail`` when FFmpeg is available (e.g. on Studio).
    """
    thumb_dir = getattr(runtime, "gallery_thumbnails_dir", None)
    if not videos or thumb_dir is None:
        return []
    from h3_app.gallery_store import gallery_thumbnail, gallery_thumbnail_path

    ready: dict[str, Path] = {}
    uncached: list[tuple[Path, str]] = []
    for video_path, video_arc in videos:
        try:
            video_mtime = video_path.stat().st_mtime
            cached = gallery_thumbnail_path(video_path, runtime=runtime)
            if cached.is_file() and cached.stat().st_mtime >= video_mtime:
                ready[video_arc] = cached
                continue
        except OSError:
            continue
        uncached.append((video_path, video_arc))

    if uncached:
        if len(uncached) == 1 or shutil.which("ffmpeg") is None:
            for video_path, video_arc in uncached:
                poster = gallery_thumbnail(video_path, runtime=runtime)
                if poster is not None and poster.is_file():
                    ready[video_arc] = poster
        else:
            workers = min(_MEDIA_PREPARE_WORKERS, len(uncached))
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="h3-transfer-poster") as pool:
                posters = list(pool.map(lambda item: gallery_thumbnail(item[0], runtime=runtime), uncached))
            for (_video_path, video_arc), poster in zip(uncached, posters):
                if poster is not None and poster.is_file():
                    ready[video_arc] = poster

    return [
        (ready[video_arc], f"posters/{video_arc}.jpg")
        for _video_path, video_arc in videos
        if video_arc in ready
    ]


def _storyboard_continuation_take_ids(board: dict[str, Any]) -> set[str]:
    """Return active take IDs of DONE scenes immediately preceding a pending flow scene."""
    from h3_app.storyboard import model as sb_model

    orig_takes = board.get("takes") or {}
    states = sb_model.scene_states(board)
    scenes_list = board.get("scenes") or []
    continuation_ids: set[str] = set()
    for idx, scene in enumerate(scenes_list):
        if idx + 1 >= len(scenes_list):
            continue
        if (
            states[idx] == sb_model.DONE
            and sb_model.flows_from_previous(board, idx + 1)
            and states[idx + 1] != sb_model.DONE
        ):
            in_use_id = scene.get("in_use")
            if in_use_id and str(in_use_id) in orig_takes:
                continuation_ids.add(str(in_use_id))
    return continuation_ids


def _export_storyboard(
    plan_out: _ExportPlan,
    project_id: str,
    *,
    store,
    runtime,
    storyboard_takes: str = "all",
) -> str:
    from h3_app.catalog import VIDEO_EXTENSIONS
    from h3_app.media_review import review_path

    takes_mode = normalize_storyboard_takes(storyboard_takes)

    try:
        board = copy.deepcopy(store.storyboard(None, project_id))
    except ValueError as exc:
        raise H3Error(f'Storyboard "{project_id}" no longer exists.') from exc

    orig_versions = board.get("versions") or []
    orig_takes = board.get("takes") or {}
    prev_partial = board.get("_partial_takes") if isinstance(board.get("_partial_takes"), dict) else {}
    prev_omitted_takes = {str(tid) for tid in (prev_partial.get("omitted_takes") or ()) if tid}
    prev_omitted_versions = bool(prev_partial.get("omitted_versions"))
    in_use_ids = {
        str(scene["in_use"])
        for scene in (board.get("scenes") or [])
        if isinstance(scene, dict) and scene.get("in_use") and str(scene["in_use"]) in orig_takes
    }

    # Compute scene states BEFORE rewriting paths so scene_inputs() matches stored take inputs.
    continuation_only_ids = _storyboard_continuation_take_ids(board) if takes_mode == "none" else set()

    output_dir = Path(runtime.output_dir)
    used_cast_names: set[str] = set()
    used_media_names: set[str] = set()
    cast_map: dict[Path, str] = {}
    media_map: dict[Path, str] = {}
    raw_to_arc: dict[str, str] = {}
    cast_name_by_member: dict[str, tuple[str, str]] = {}
    used_take_names: set[str] = set()
    take_map: dict[Path, str] = {}
    exported_videos: list[tuple[Path, str]] = []
    seen_video_arcs: set[str] = set()

    def record_exported_video(resolved: Path, arc: str) -> None:
        if arc not in seen_video_arcs and resolved.suffix.lower() in VIDEO_EXTENSIONS:
            seen_video_arcs.add(arc)
            exported_videos.append((resolved, arc))

    def resolve_path(raw: Any) -> Path | None:
        if not raw:
            return None
        path = Path(str(raw))
        return path if path.is_absolute() else (output_dir / path)

    def archive_asset(raw: Any, prefix: str, used_names: set[str], cache: dict[Path, str]) -> str | None:
        if not raw:
            return None
        raw_str = str(raw)
        path = resolve_path(raw_str)
        if path is None or not path.is_file() or path.is_symlink():
            return None
        resolved = path.resolve()
        if resolved in cache:
            raw_to_arc[raw_str] = cache[resolved]
            return cache[resolved]
        filename = path.name
        idx = 2
        while filename in used_names:
            filename = f"{path.stem}_{idx}{path.suffix}"
            idx += 1
        used_names.add(filename)
        arc = f"{prefix}/{filename}"
        plan_out.add_file(resolved, arc)
        cache[resolved] = arc
        raw_to_arc[raw_str] = arc
        return arc

    def resolve_archived_media(raw: Any) -> Any:
        if not raw:
            return raw
        raw_str = str(raw)
        if raw_str in raw_to_arc:
            return raw_to_arc[raw_str]
        path = resolve_path(raw_str)
        if path is not None:
            try:
                resolved = path.resolve()
            except OSError:
                resolved = None
            if resolved is not None and resolved in media_map:
                return media_map[resolved]
        return raw

    def rewrite_snapshot_lists(snapshot: dict[str, Any], *, record_active_cast: bool = False) -> None:
        for member in snapshot.get("cast") or []:
            if isinstance(member, dict) and member.get("image"):
                original_name = PurePosixPath(str(member["image"]).replace("\\", "/")).name
                archived = archive_asset(member["image"], "cast", used_cast_names, cast_map)
                if archived is not None:
                    member["image"] = archived
                    if record_active_cast and member.get("name"):
                        cast_name_by_member[str(member["name"])] = (original_name, PurePosixPath(archived).name)
        for scene in snapshot.get("scenes") or []:
            if not isinstance(scene, dict):
                continue
            for key in _STORYBOARD_SINGLE_MEDIA_KEYS:
                if scene.get(key):
                    scene[key] = archive_asset(scene[key], "media", used_media_names, media_map)
            for key in _STORYBOARD_LIST_MEDIA_KEYS:
                if scene.get(key):
                    items = [archive_asset(item, "media", used_media_names, media_map) for item in scene[key]]
                    scene[key] = [item for item in items if item is not None]

    original_videos = {str(s["in_use"]): PurePosixPath(str(s["video"]).replace("\\", "/")).name
                       for s in board.get("scenes") or [] if s.get("in_use") and s.get("video")}
    rewrite_snapshot_lists(board, record_active_cast=True)
    if takes_mode == "all":
        for version in board.get("versions") or []:
            if isinstance(version, dict):
                rewrite_snapshot_lists(version)
    else:
        board["versions"] = []
    for resolved_media, media_arc in media_map.items():
        record_exported_video(resolved_media, media_arc)

    scene_media_video_by_take: dict[str, str] = {}
    for scene in board.get("scenes") or []:
        if isinstance(scene, dict) and scene.get("in_use") and scene.get("video"):
            scene_media_video_by_take[str(scene["in_use"])] = PurePosixPath(str(scene["video"])).name

    if takes_mode in {"in_use", "none"}:
        dropped_ids = {str(tid) for tid in orig_takes} - in_use_ids
        board["takes"] = {
            tid: take for tid, take in orig_takes.items() if str(tid) in in_use_ids
        }
        for scene in board.get("scenes") or []:
            if isinstance(scene, dict):
                scene["takes"] = [tid for tid in (scene.get("takes") or []) if str(tid) in in_use_ids]
        all_omitted = sorted(prev_omitted_takes | dropped_ids)
        omitted_versions = prev_omitted_versions or bool(orig_versions)
    else:
        all_omitted = sorted(prev_omitted_takes)
        omitted_versions = prev_omitted_versions

    for take_id, take in (board.get("takes") or {}).items():
        if not isinstance(take, dict):
            continue
        if takes_mode == "none":
            take["video"] = None
            keep_continuation = str(take_id) in continuation_only_ids
            path_keys = ("latent", "stage_latent", "tail") if keep_continuation else ()
            if not keep_continuation:
                for key in ("latent", "stage_latent", "tail"):
                    take[key] = None
            take["omitted"] = True
        else:
            path_keys = _STORYBOARD_TAKE_PATH_KEYS

        for key in path_keys:
            val = take.get(key)
            if not val:
                continue
            path = resolve_path(val)
            if path is None or not path.is_file() or path.is_symlink():
                take[key] = None
                continue
            resolved = path.resolve()
            if resolved in take_map:
                take[key] = take_map[resolved]
                if key == "video":
                    record_exported_video(resolved, take_map[resolved])
                continue
            filename = path.name
            idx = 2
            while filename in used_take_names:
                filename = f"{path.stem}_{idx}{path.suffix}"
                idx += 1
            used_take_names.add(filename)
            arc = f"takes/{filename}"
            plan_out.add_file(resolved, arc)
            if key == "video":
                record_exported_video(resolved, arc)
                snap = snapshot_path(resolved)
                if snap.is_file():
                    plan_out.add_file(snap, f"takes/{filename}.settings.json")
                plan_out.add_file(review_path(resolved), review_path(arc).as_posix())
            take_map[resolved] = arc
            take[key] = arc
        inputs = take.get("inputs")
        if isinstance(inputs, dict):
            for key in ("first_image", "last_image"):
                if inputs.get(key):
                    inputs[key] = resolve_archived_media(inputs[key])
            for key in _STORYBOARD_LIST_MEDIA_KEYS:
                if isinstance(inputs.get(key), list):
                    inputs[key] = [resolve_archived_media(item) for item in inputs[key]]
            if isinstance(inputs.get("cast"), list):
                for pair in inputs["cast"]:
                    if (
                        isinstance(pair, list)
                        and len(pair) == 2
                        and isinstance(pair[0], str)
                        and pair[0] in cast_name_by_member
                        and pair[1] == cast_name_by_member[pair[0]][0]
                    ):
                        pair[1] = cast_name_by_member[pair[0]][1]
            if (inputs.get("kind") == "media" and str(take_id) in scene_media_video_by_take
                    and inputs.get("video") == original_videos.get(str(take_id))):
                inputs["video"] = scene_media_video_by_take[str(take_id)]

    if takes_mode == "none":
        if in_use_ids or all_omitted or omitted_versions:
            board["_partial_takes"] = {
                "mode": "none",
                "omitted_takes": all_omitted,
                "omitted_versions": omitted_versions,
            }
        else:
            board.pop("_partial_takes", None)
    elif takes_mode == "in_use":
        if all_omitted or omitted_versions or any(
            isinstance(t, dict) and t.get("omitted") for t in (board.get("takes") or {}).values()
        ):
            board["_partial_takes"] = {
                "mode": "in_use",
                "omitted_takes": all_omitted,
                "omitted_versions": omitted_versions,
            }
        else:
            board.pop("_partial_takes", None)

    for poster_path, poster_arc in _resolve_storyboard_posters(exported_videos, runtime=runtime):
        plan_out.add_file(poster_path, poster_arc)

    plan_out.writestr("board.json", json.dumps({"id": project_id, "board": board}, ensure_ascii=False, indent=2))
    return str(board.get("name") or project_id)


def _append_result_notes(base_message: str, notes: Sequence[str]) -> str:
    """Append extra transfer details cleanly inside existing trailing parentheses when present."""
    if not notes:
        return base_message
    joined = ", ".join(notes)
    if base_message.endswith(")."):
        return f"{base_message[:-2]}, {joined})."
    if base_message.endswith("."):
        return f"{base_message[:-1]} ({joined})."
    return f"{base_message} ({joined})"


def _merge_partial_storyboard_overwrite(
    board: dict[str, Any],
    existing_board: dict[str, Any],
    *,
    output_root: Path,
    cast_dir: Path,
    takes_dir: Path,
) -> tuple[set[Path], set[Path], int]:
    """Restore local takes, versions, and protected file paths when overwriting with a partial board."""
    from h3_app.media_review import review_path
    from h3_app.storyboard import model

    preserved_cast: set[Path] = set()
    preserved_takes_dir_files: set[Path] = set()
    preserved_takes_count = 0
    cast_dir_resolved = cast_dir.resolve()
    takes_dir_resolved = takes_dir.resolve()

    def protect_take_files(take_dict: dict[str, Any]) -> None:
        for key in _STORYBOARD_TAKE_PATH_KEYS:
            val = take_dict.get(key)
            if not val:
                continue
            path = Path(str(val))
            candidate = path if path.is_absolute() else (output_root / path)
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            if resolved.is_relative_to(takes_dir_resolved):
                preserved_takes_dir_files.add(resolved)
                if key == "video":
                    for sidecar in (snapshot_path(resolved), review_path(resolved)):
                        try:
                            if sidecar.is_file() and sidecar.resolve().is_relative_to(takes_dir_resolved):
                                preserved_takes_dir_files.add(sidecar.resolve())
                        except OSError:
                            pass

    def protect_snapshot_files(snapshot: dict[str, Any]) -> None:
        for member in snapshot.get("cast") or ():
            if isinstance(member, dict) and member.get("image"):
                try:
                    resolved = Path(str(member["image"])).resolve()
                except OSError:
                    continue
                if resolved.is_relative_to(cast_dir_resolved):
                    preserved_cast.add(resolved)
        for scene in snapshot.get("scenes") or ():
            if isinstance(scene, dict):
                for raw_media in model.media_paths(scene):
                    path = Path(str(raw_media))
                    candidate = path if path.is_absolute() else (output_root / path)
                    try:
                        resolved = candidate.resolve()
                    except OSError:
                        continue
                    if resolved.is_relative_to(takes_dir_resolved):
                        preserved_takes_dir_files.add(resolved)

    raw_partial = board.get("_partial_takes")
    partial_info = raw_partial if isinstance(raw_partial, dict) else {}
    local_takes = existing_board.get("takes") if isinstance(existing_board.get("takes"), dict) else {}
    board_takes = board.setdefault("takes", {})

    for tid, take in list(board_takes.items()):
        if not isinstance(take, dict) or not take.get("omitted"):
            continue
        local_take = local_takes.get(tid)
        if isinstance(local_take, dict) and (not local_take.get("omitted") or local_take.get("video")):
            restored = copy.deepcopy(local_take)
            board_takes[tid] = restored
            protect_take_files(restored)
            preserved_takes_count += 1

    omitted_ids = {str(tid) for tid in (partial_info.get("omitted_takes") or ()) if tid}
    restored_omitted_ids: set[str] = set()
    still_omitted_ids: set[str] = set()
    for tid in sorted(omitted_ids):
        if tid in board_takes:
            continue
        local_take = local_takes.get(tid)
        if isinstance(local_take, dict):
            restored = copy.deepcopy(local_take)
            board_takes[tid] = restored
            protect_take_files(restored)
            restored_omitted_ids.add(tid)
            preserved_takes_count += 1
        else:
            still_omitted_ids.add(tid)

    if restored_omitted_ids:
        local_scenes_by_id = {
            str(s["id"]): s
            for s in (existing_board.get("scenes") or ())
            if isinstance(s, dict) and s.get("id")
        }
        for scene in board.get("scenes") or ():
            if not isinstance(scene, dict):
                continue
            sid = str(scene.get("id") or "")
            local_scene = local_scenes_by_id.get(sid)
            if local_scene is None:
                continue
            incoming_list = list(scene.get("takes") or ())
            incoming_set = set(incoming_list)
            merged_takes: list[str] = []
            seen_takes: set[str] = set()
            for tid in local_scene.get("takes") or ():
                if (tid in incoming_set or tid in restored_omitted_ids) and tid not in seen_takes:
                    merged_takes.append(tid)
                    seen_takes.add(tid)
            for tid in incoming_list:
                if tid not in seen_takes:
                    merged_takes.append(tid)
                    seen_takes.add(tid)
            scene["takes"] = merged_takes

    still_omitted_versions = False
    if partial_info.get("omitted_versions"):
        local_versions = (
            existing_board.get("versions") if isinstance(existing_board.get("versions"), list) else []
        )
        if not local_versions:
            still_omitted_versions = True
        else:
            incoming_versions = board.get("versions") if isinstance(board.get("versions"), list) else []
            seen_ver_ids: set[str] = set()
            merged_versions: list[dict[str, Any]] = []
            for ver in local_versions:
                if not isinstance(ver, dict):
                    continue
                vid = str(ver.get("id") or "")
                if vid:
                    seen_ver_ids.add(vid)
                ver_copy = copy.deepcopy(ver)
                protect_snapshot_files(ver_copy)
                for vscene in ver_copy.get("scenes") or ():
                    if not isinstance(vscene, dict):
                        continue
                    for vtid in (*(vscene.get("takes") or ()), vscene.get("in_use")):
                        if not vtid:
                            continue
                        vtid_str = str(vtid)
                        if vtid_str not in board_takes and isinstance(local_takes.get(vtid_str), dict):
                            board_takes[vtid_str] = copy.deepcopy(local_takes[vtid_str])
                            preserved_takes_count += 1
                        if isinstance(board_takes.get(vtid_str), dict):
                            protect_take_files(board_takes[vtid_str])
                merged_versions.append(ver_copy)
            for ver in incoming_versions:
                if not isinstance(ver, dict):
                    continue
                vid = str(ver.get("id") or "")
                if vid and vid in seen_ver_ids:
                    continue
                merged_versions.append(ver)
            board["versions"] = merged_versions

    if still_omitted_ids or still_omitted_versions or any(
        isinstance(t, dict) and t.get("omitted") for t in board_takes.values()
    ):
        board["_partial_takes"] = {
            "mode": str(partial_info.get("mode") or "none"),
            "omitted_takes": sorted(still_omitted_ids),
            "omitted_versions": still_omitted_versions,
        }
    else:
        board.pop("_partial_takes", None)

    return preserved_cast, preserved_takes_dir_files, preserved_takes_count


def _files_used_by_other_storyboards(
    store,
    exclude_id: str,
    *,
    output_root: Path,
    roots: Sequence[Path],
) -> set[Path]:
    """Return files under ``roots`` that storyboards other than ``exclude_id`` still reference.

    Branches deep-copy their parent's takes, scenes and cast, so their paths point into the
    parent's folders. An overwrite import must keep those files, the same way
    ``StoryboardService.delete`` keeps anything another storyboard uses.
    """
    from h3_app.media_review import review_path
    from h3_app.storyboard import model

    resolved_roots = [root.resolve() for root in roots]
    used: set[Path] = set()

    def keep(raw: Any, *, sidecars: bool = False) -> None:
        if not raw or not isinstance(raw, (str, os.PathLike)):
            return
        path = Path(str(raw))
        candidate = path if path.is_absolute() else output_root / path
        try:
            resolved = candidate.resolve()
        except (OSError, ValueError):
            return
        if not any(resolved.is_relative_to(root) for root in resolved_roots):
            return
        used.add(resolved)
        if sidecars:
            for sidecar in (snapshot_path(resolved), review_path(resolved)):
                try:
                    used.add(Path(sidecar).resolve())
                except (OSError, ValueError):
                    pass

    for row in store.storyboards():
        other_id = str(row["id"])
        if other_id == exclude_id:
            continue
        try:
            other = store.storyboard(None, other_id)
        except ValueError:
            continue
        if not isinstance(other, dict):
            continue
        for take in (other.get("takes") or {}).values():
            if isinstance(take, dict):
                for key in _STORYBOARD_TAKE_PATH_KEYS:
                    keep(take.get(key), sidecars=key == "video")
        snapshots = [other, *(v for v in (other.get("versions") or ()) if isinstance(v, dict))]
        for snapshot in snapshots:
            for member in snapshot.get("cast") or ():
                if isinstance(member, dict):
                    keep(member.get("image"))
            for scene in snapshot.get("scenes") or ():
                if isinstance(scene, dict):
                    for raw_media in model.media_paths(scene):
                        keep(raw_media)
    return used


def _import_storyboard(
    src: _ArchiveSource,
    *,
    store,
    runtime,
    conflict: str,
    owner: str,
    source_id: str,
    source_name: str,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from h3_app.storyboard import model

    payload = json.loads(src.read_bytes("board.json"))
    orig_id = str(payload.get("id") or source_id)
    board = payload["board"]
    orig_name = str(board.get("name") or source_name or "Untitled storyboard")

    existing = store.storyboards()
    by_id = {str(row["id"]): row for row in existing}
    by_name = {str(row["name"]): row for row in existing}
    existing_names = set(by_name)
    match = by_id.get(orig_id) or by_name.get(orig_name)
    if match is not None:
        if conflict == "skip":
            return _transfer_result(
                "storyboard", orig_id, orig_name, str(match["id"]), str(match["name"]), "skipped"
            )
        if conflict == "overwrite":
            target_id = str(match["id"])
            target_name = orig_name
            status = "overwritten"
        else:
            target_id = uuid.uuid4().hex
            while target_id in by_id:
                target_id = uuid.uuid4().hex
            target_name = _unique_name(orig_name, existing_names)
            status = "renamed"
    else:
        target_id = orig_id if re.fullmatch(r"[A-Za-z0-9_-]+", orig_id) else uuid.uuid4().hex
        target_name = orig_name
        status = "imported"

    existing_board: dict[str, Any] | None = None
    if status == "overwritten":
        try:
            existing_board = copy.deepcopy(store.storyboard(None, target_id))
        except ValueError:
            existing_board = None

    board_meta_dir = _contained_path(store.root, store.root / "storyboards" / target_id)
    cast_dir = _contained_path(board_meta_dir, board_meta_dir / "cast")
    output_root = Path(runtime.output_dir)
    takes_dir = _contained_path(output_root, output_root / "h3" / ".storyboard" / target_id)
    media_dir = _contained_path(takes_dir, takes_dir / "media")

    preserved_takes_count = 0

    with _StagingTransaction() as tx:
        cast_is_new = not cast_dir.exists()
        takes_is_new = not takes_dir.exists()
        if cast_is_new:
            tx.track_created_dir(board_meta_dir if not board_meta_dir.exists() else cast_dir)
        if takes_is_new:
            tx.track_created_dir(takes_dir)

        _work_cast, extracted_cast = src.stage_prefix(tx, "cast", cast_dir, direct_into_new_dir=cast_is_new)
        _work_media, extracted_media = src.stage_prefix(tx, "media", media_dir, direct_into_new_dir=takes_is_new)
        work_takes, extracted_takes = src.stage_prefix(tx, "takes", takes_dir, direct_into_new_dir=takes_is_new)

        imported_posters: list[tuple[Path, Path]] = []
        thumb_dir = getattr(runtime, "gallery_thumbnails_dir", None)
        if thumb_dir is not None:
            from h3_app.gallery_store import gallery_thumbnail_path

            thumb_root = Path(thumb_dir)
            video_targets = {**extracted_media, **extracted_takes}
            seen_posters: set[Path] = set()
            for poster_arc in src.prefix_entries("posters"):
                if not poster_arc.endswith(".jpg"):
                    continue
                video_arc = poster_arc[len("posters/") : -len(".jpg")]
                target_video = video_targets.get(video_arc)
                if target_video is None:
                    continue
                dest_poster = _contained_path(
                    thumb_root,
                    gallery_thumbnail_path(target_video, runtime=runtime),
                )
                if dest_poster in seen_posters:
                    continue
                seen_posters.add(dest_poster)
                src.stage_entry(tx, poster_arc, dest_poster)
                imported_posters.append((dest_poster, target_video))

        for arc, staged_path in work_takes.items():
            final_path = extracted_takes[arc]
            if final_path.name.endswith(".settings.json"):
                media_name = final_path.name[: -len(".settings.json")]
                _update_snapshot_file(
                    staged_path,
                    output_name=media_name,
                    target_media=final_path.with_name(media_name),
                )

        arc_to_abs = {
            **{k: str(v) for k, v in extracted_cast.items()},
            **{k: str(v) for k, v in extracted_media.items()},
        }
        take_abs = {k: str(v) for k, v in extracted_takes.items()}
        take_rel = {k: f"h3/.storyboard/{target_id}/{v.name}" for k, v in extracted_takes.items()}

        # Media paths must name a file extracted from this archive. Anything else (an absolute
        # or ``..`` path, or a source-server path whose file was not exported) is dropped, so a
        # crafted board.json cannot point later deletes or previews at arbitrary local files.
        def rewrite_snapshot_lists(snapshot: dict[str, Any]) -> None:
            cast = snapshot.get("cast")
            if isinstance(cast, list):
                kept_cast = []
                for member in cast:
                    if isinstance(member, dict) and member.get("image"):
                        image = arc_to_abs.get(str(member["image"]))
                        if image is None:
                            continue
                        member["image"] = image
                    kept_cast.append(member)
                snapshot["cast"] = kept_cast
            for scene in snapshot.get("scenes") or []:
                if not isinstance(scene, dict):
                    continue
                for key in _STORYBOARD_SINGLE_MEDIA_KEYS:
                    if scene.get(key):
                        scene[key] = arc_to_abs.get(str(scene[key]))
                for key in _STORYBOARD_LIST_MEDIA_KEYS:
                    if scene.get(key):
                        items = scene[key] if isinstance(scene[key], list) else [scene[key]]
                        scene[key] = [arc_to_abs[str(item)] for item in items if str(item) in arc_to_abs]

        rewrite_snapshot_lists(board)
        for version in board.get("versions") or []:
            if isinstance(version, dict):
                rewrite_snapshot_lists(version)

        for take in (board.get("takes") or {}).values():
            if not isinstance(take, dict):
                continue
            for key in ("video", "tail"):
                if take.get(key):
                    take[key] = take_abs.get(str(take[key]))
            for key in ("latent", "stage_latent"):
                if take.get(key):
                    take[key] = take_rel.get(str(take[key]))
            inputs = take.get("inputs")
            if isinstance(inputs, dict):
                for key in ("first_image", "last_image"):
                    if inputs.get(key):
                        inputs[key] = arc_to_abs.get(str(inputs[key]), inputs[key])
                for key in _STORYBOARD_LIST_MEDIA_KEYS:
                    if isinstance(inputs.get(key), list):
                        inputs[key] = [arc_to_abs.get(str(item), item) for item in inputs[key]]

        preserved_cast: set[Path] = set()
        preserved_takes_dir_files: set[Path] = set()
        raw_partial = board.get("_partial_takes")
        has_partial = isinstance(raw_partial, dict) or any(
            isinstance(t, dict) and t.get("omitted") for t in (board.get("takes") or {}).values()
        )
        if status == "overwritten" and existing_board is not None and has_partial:
            preserved_cast, preserved_takes_dir_files, preserved_takes_count = (
                _merge_partial_storyboard_overwrite(
                    board,
                    existing_board,
                    output_root=output_root,
                    cast_dir=cast_dir,
                    takes_dir=takes_dir,
                )
            )

        shared_with_other_boards: set[Path] = set()
        if not cast_is_new or not takes_is_new:
            shared_with_other_boards = _files_used_by_other_storyboards(
                store, target_id, output_root=output_root, roots=(cast_dir, takes_dir)
            )
        if not cast_is_new:
            _schedule_obsolete_deletes(
                tx, cast_dir, set(extracted_cast.values()) | preserved_cast | shared_with_other_boards
            )
        if not takes_is_new:
            _schedule_obsolete_deletes(
                tx,
                takes_dir,
                set(extracted_media.values())
                | set(extracted_takes.values())
                | preserved_takes_dir_files
                | shared_with_other_boards,
            )

        board["name"] = target_name
        for scene in board.get("scenes") or []:
            model.validate_scene(scene)

        tx.commit(lambda: store.save_storyboard(owner, target_id, board))

    for dest_poster, target_video in imported_posters:
        try:
            if dest_poster.is_file() and target_video.is_file():
                video_mtime_ns = target_video.stat().st_mtime_ns
                if dest_poster.stat().st_mtime_ns < video_mtime_ns:
                    target_ns = max(time.time_ns(), video_mtime_ns)
                    os.utime(dest_poster, ns=(target_ns, target_ns))
        except OSError:
            pass

    takes_mode = str((manifest or {}).get("storyboard_takes") or "all")
    extra: dict[str, Any] | None = None
    message: str | None = None
    if takes_mode in {"in_use", "none"} or preserved_takes_count > 0:
        extra = {"storyboard_takes": takes_mode}
        if preserved_takes_count > 0:
            extra["preserved_local_takes"] = preserved_takes_count
        base_res = _transfer_result(
            "storyboard", orig_id, orig_name, target_id, target_name, status, src=src, tx=tx
        )
        notes: list[str] = []
        if takes_mode == "in_use":
            notes.append("takes in use only")
        elif takes_mode == "none":
            notes.append("without takes")
        if preserved_takes_count > 0:
            notes.append(f"kept {plural(preserved_takes_count, 'local take')}")
        message = _append_result_notes(str(base_res["message"]), notes)

    return _transfer_result(
        "storyboard",
        orig_id,
        orig_name,
        target_id,
        target_name,
        status,
        message=message,
        src=src,
        tx=tx,
        extra=extra,
    )
