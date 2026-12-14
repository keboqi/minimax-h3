"""Dubbing project export and import adapter."""

from __future__ import annotations

import copy
import glob
import json
from pathlib import Path, PurePosixPath
import re
import time
from typing import Any
import uuid

from h3_app.errors import H3Error
from h3_app.provenance import read_snapshot, snapshot_path
from h3_models import write_json_atomic

from .archive import (
    _ArchiveSource,
    _ExportPlan,
    _StagingTransaction,
    _archive_filename,
    _collect_referenced_speakers,
    _contained_path,
    _is_media_already_cataloged,
    _register_imported_media_batch,
    _resolve_named_conflict,
    _restore_referenced_speakers,
    _schedule_obsolete_deletes,
    _transfer_result,
    _unique_name,
    _update_snapshot_file,
    _validate_arc_entry_name,
)
from .constants import (
    _DUBBING_PLAYER_SKIP_DIRS,
    _DUBBING_SESSION_SKIP_DIRS,
    _DUBBING_SESSION_SKIP_FILES,
)

def _skip_dubbing_session_rel(rel: PurePosixPath) -> bool:
    parts = rel.parts
    if not parts:
        return False
    if len(parts) == 1 and parts[0] in _DUBBING_SESSION_SKIP_FILES:
        return True
    return parts[0] in _DUBBING_SESSION_SKIP_DIRS or parts[0].startswith("dub-words-")


def _skip_dubbing_player_rel(rel: PurePosixPath) -> bool:
    parts = rel.parts
    return bool(parts and parts[0] in _DUBBING_PLAYER_SKIP_DIRS)


def _export_dubbing(plan_out: _ExportPlan, project_id: str, *, runtime) -> str:
    from h3_app.dubbing import projects as dubbing_projects, results as dub_results
    from h3_app.dubbing.lip_sync import WINDOW_CACHE_DIR, load_lip_sync_takes

    data, session = dubbing_projects.load(runtime, project_id)
    plan_out.add_dir(session.root, "session", skip_rel=_skip_dubbing_session_rel)

    speaker_keys = [
        entry.get("voice")
        for entry in (session.data.get("speaker_settings") or {}).values()
        if isinstance(entry, dict) and entry.get("voice")
    ]
    for seg in session.segments:
        lv = seg.get("voice")
        if isinstance(lv, dict) and lv.get("kind") == "library" and lv.get("key"):
            speaker_keys.append(lv["key"])
    referenced_speakers, speaker_files = _collect_referenced_speakers(speaker_keys, runtime)
    for src, arc in speaker_files:
        plan_out.add_file(src, arc)

    from h3_app.drama3.serving.takes import takes_root
    from h3_app.take_cleanup import session_active_drama3_take_keys

    takes_dir = takes_root(runtime)
    if takes_dir.is_dir():
        existing_stems = {p.stem for p in takes_dir.glob("*.wav") if p.is_file()}
        active_take_keys = session_active_drama3_take_keys(
            session.root, session.data, runtime, existing_stems=existing_stems
        )
        for take_key in sorted(active_take_keys):
            if re.fullmatch(r"[A-Za-z0-9_-]+", str(take_key)):
                plan_out.add_file(takes_dir / f"{take_key}.wav", f"takes/{take_key}.wav")

    last_output = session.data.get("last_output")
    last_output_name: str | None = None
    last_output_stem: str | None = None
    result = dub_results.load_result(last_output) if last_output else None
    if result is not None and last_output:
        last_path = Path(last_output)
        last_output_name = last_path.name
        last_output_stem = last_path.stem
        candidates = [result.audio, result.video, result.lip_sync, *result.subtitles]
        take_windows = set()
        if result.video is not None:
            take_windows = {
                window["cache_file"]
                for shot in load_lip_sync_takes(result.video)["shots"].values()
                for take in shot["takes"]
                for window in take["windows"]
            }
        for file_path in candidates:
            if file_path is None:
                continue
            plan_out.add_file(file_path, f"result/{file_path.name}")
            snap = snapshot_path(file_path)
            plan_out.add_file(snap, f"result/{snap.name}")
        def skip_player_file(rel: PurePosixPath) -> bool:
            if not _skip_dubbing_player_rel(rel):
                return False
            if rel == PurePosixPath(WINDOW_CACHE_DIR):
                return not take_windows
            return rel.parent != PurePosixPath(WINDOW_CACHE_DIR) or rel.name not in take_windows

        plan_out.add_dir(dub_results.player_folder(last_path), "result_player", skip_rel=skip_player_file)

    plan_out.writestr(
        "project.json",
        json.dumps(
            {
                "name": project_id,
                "settings": data["settings"],
                "session_id": session.id,
                "last_output_name": last_output_name,
                "last_output_stem": last_output_stem,
                "referenced_speakers": referenced_speakers,
            },
            ensure_ascii=False,
            indent=2,
        ),
    )
    return project_id


def _validate_session_files(session_data: dict[str, Any]) -> None:
    """Require every session work file to be a relative name inside the session folder.

    ``Session.path`` joins these names onto the session root, so an absolute or ``..`` name
    from an archive would point at arbitrary files on the importing machine.
    """
    files = session_data.get("files")
    if files is None:
        return
    if not isinstance(files, dict):
        raise H3Error("Imported dubbing session.json has an invalid file list.")
    for key, name in files.items():
        if name in (None, ""):
            continue
        if not isinstance(name, str):
            raise H3Error(f"Imported dubbing session file {key!r} is not a valid path.")
        _validate_arc_entry_name(name)


def _import_dubbing(
    src: _ArchiveSource,
    *,
    store,
    runtime,
    conflict: str,
    source_id: str,
    source_name: str,
    deferred_media: list[tuple[Path, dict[str, Any] | None]] | None = None,
) -> dict[str, Any]:
    from h3_app.dubbing import projects as dubbing_projects, results as dub_results, session as sessions

    data = json.loads(src.read_bytes("project.json"))
    orig_name = str(data.get("name") or source_name or source_id)
    existing = set(dubbing_projects.names(runtime))
    target_name, status, skipped = _resolve_named_conflict("dubbing", source_id, orig_name, existing, conflict)
    if skipped is not None:
        return skipped

    last_output_name = data.get("last_output_name")
    if last_output_name:
        _archive_filename(last_output_name)
    orig_stem = data.get("last_output_stem")
    if orig_stem is not None:
        _archive_filename(orig_stem)
        if not last_output_name or orig_stem != Path(last_output_name).stem:
            raise H3Error("Inconsistent dubbing output filename and stem.")
    elif last_output_name:
        orig_stem = _archive_filename(Path(last_output_name).stem)
    if orig_stem and orig_stem.casefold() == dub_results.SCAN_CACHE_DIR.casefold():
        raise H3Error("Reserved dubbing output stem.")
    _restore_referenced_speakers(data.get("referenced_speakers") or [], src, runtime)

    existing_session = None
    reuse_session_in_place = False
    if status == "overwritten":
        from h3_app.take_cleanup import ensure_project_idle

        ensure_project_idle("dubbing", target_name)
        try:
            _existing_proj_data, existing_session = dubbing_projects.load(runtime, target_name)
        except H3Error:
            existing_session = None
        if existing_session is not None and existing_session.root.is_dir():
            reuse_session_in_place = not dubbing_projects.session_used_by_other_projects(
                runtime,
                existing_session.id,
                exclude_name=target_name,
            )

    if reuse_session_in_place and existing_session is not None:
        active_session_id = existing_session.id
        session_root = _contained_path(sessions.sessions_dir(runtime), existing_session.root)
    else:
        active_session_id = uuid.uuid4().hex
        session_root = (sessions.sessions_dir(runtime) / active_session_id).resolve()

    media_to_register: list[tuple[Path, dict[str, Any] | None]] = []

    with _StagingTransaction() as tx:
        if reuse_session_in_place:
            work_session, final_session = src.stage_prefix(tx, "session", session_root, direct_into_new_dir=False)
            manifest_arc = f"session/{sessions.MANIFEST}"
            manifest_work_path = work_session.get(manifest_arc)
            if manifest_work_path is None:
                raise H3Error("Imported dubbing archive is missing a valid session.json.")
            _schedule_obsolete_deletes(tx, session_root, set(final_session.values()), skip_rel=_skip_dubbing_session_rel)
        else:
            tx.track_created_dir(session_root)
            src.stage_prefix(tx, "session", session_root, direct_into_new_dir=True)
            manifest_work_path = session_root / sessions.MANIFEST

        try:
            session_data = json.loads(manifest_work_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise H3Error("Imported dubbing archive is missing a valid session.json.") from exc
        if not isinstance(session_data, dict):
            raise H3Error("Imported dubbing archive is missing a valid session.json.")
        _validate_session_files(session_data)
        session_data["id"] = active_session_id
        session_data["updated"] = time.time()

        result_entries = src.prefix_entries("result")
        stale_lipsync: Path | None = None
        written_media: list[tuple[Path, bool]] = []
        snapshots_by_media: dict[Path, dict[str, Any]] = {}

        if last_output_name and result_entries:
            dub_out_dir = _contained_path(Path(runtime.outputs_dir), Path(runtime.outputs_dir) / "dubbing")
            dub_out_dir.mkdir(parents=True, exist_ok=True)
            target_stem = orig_stem
            if conflict == "rename" and any(
                (dub_out_dir / candidate).exists()
                for candidate in (last_output_name, f"{orig_stem}.mp3", f"{orig_stem}.mp4", f"{orig_stem}.lipsync.mp4")
            ):
                used_stems = {p.stem for p in dub_out_dir.iterdir() if p.is_file()}
                used_stems |= {p.name.removesuffix(".lipsync.mp4") for p in dub_out_dir.glob("*.lipsync.mp4") if p.is_file()}
                target_stem = _unique_name(orig_stem, used_stems, style="stem")

            for arc_name in result_entries:
                fname = arc_name[len("result/") :]
                if not fname or "/" in fname or "\\" in fname or fname in {".", ".."}:
                    raise H3Error(f"Unsafe archive path: {arc_name!r}")
                if target_stem != orig_stem and fname.startswith(orig_stem):
                    target_fname = target_stem + fname[len(orig_stem) :]
                else:
                    target_fname = fname
                dest = _contained_path(dub_out_dir, dub_out_dir / _archive_filename(target_fname))
                if dest.name.endswith(".settings.json"):
                    staged, _ = src.stage_entry(tx, arc_name, dest, allow_in_place=False)
                    media_name = dest.name[: -len(".settings.json")]
                    target_media = dub_out_dir / media_name
                    snap_data = _update_snapshot_file(
                        staged,
                        output_name=media_name,
                        target_media=target_media,
                        session_id=active_session_id,
                    )
                    if snap_data is not None:
                        snapshots_by_media[target_media] = snap_data
                else:
                    _staged, media_reused = src.stage_entry(tx, arc_name, dest)
                    written_media.append((dest, media_reused))

            if status == "overwritten":
                written_dest_set = {dest for dest, _reused in written_media}
                subtitles = [dub_out_dir / f"{target_stem}.srt", *dub_out_dir.glob(f"{glob.escape(target_stem)}.*.srt")]
                for subtitle in subtitles:
                    if subtitle.is_file() and subtitle not in written_dest_set and not subtitle.is_symlink():
                        tx.stage_delete_file(subtitle)
                        sidecar = snapshot_path(subtitle)
                        if sidecar.is_file() and not sidecar.is_symlink():
                            tx.stage_delete_file(sidecar)
                candidate_lipsync = _contained_path(dub_out_dir, dub_out_dir / f"{target_stem}.lipsync.mp4")
                if candidate_lipsync not in written_dest_set and candidate_lipsync.is_file():
                    stale_lipsync = candidate_lipsync
                    tx.stage_delete_file(stale_lipsync)
                    stale_snap = snapshot_path(stale_lipsync)
                    if stale_snap.is_file() and not stale_snap.is_symlink():
                        tx.stage_delete_file(stale_snap)

            player_dir = _contained_path(dub_out_dir, dub_out_dir / dub_results.PLAYER_DIR / target_stem)
            has_player = bool(src.prefix_entries("result_player"))
            if has_player or player_dir.exists():
                player_is_new = not player_dir.exists()
                if player_is_new and has_player:
                    tx.track_created_dir(player_dir)
                work_player, final_player = src.stage_prefix(
                    tx, "result_player", player_dir, direct_into_new_dir=player_is_new and has_player
                )
                if has_player and target_stem != orig_stem:
                    for meta_name in (dub_results.PLAYER_FILE, "alignment.json"):
                        meta_path = work_player.get(f"result_player/{meta_name}")
                        if meta_path is None or not meta_path.is_file():
                            continue
                        try:
                            meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            continue
                        if isinstance(meta, dict):
                            container = (
                                meta.get("player")
                                if meta_name == "alignment.json" and isinstance(meta.get("player"), dict)
                                else meta
                            )
                            for field_name in ("video", "dub"):
                                val = container.get(field_name)
                                if isinstance(val, str) and Path(val.replace("\\", "/")).name.startswith(orig_stem):
                                    fname = Path(val.replace("\\", "/")).name
                                    container[field_name] = str(
                                        dub_out_dir / (target_stem + fname[len(orig_stem) :])
                                    )
                            write_json_atomic(meta_path, meta)

                    from h3_app.dubbing.lip_sync import PLAN_FILE, REPORT_FILE, TAKES_FILE

                    plan_path = work_player.get(f"result_player/{PLAN_FILE}")
                    if plan_path:
                        try:
                            plan = json.loads(plan_path.read_text(encoding="utf-8"))
                        except (ValueError, OSError):
                            plan = None
                        if isinstance(plan, dict) and plan.get("video") == f"{orig_stem}.mp4":
                            plan["video"] = f"{target_stem}.mp4"
                            write_json_atomic(plan_path, plan)


                    takes_path = work_player.get(f"result_player/{TAKES_FILE}")
                    if takes_path:
                        try:
                            takes = json.loads(takes_path.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            takes = None
                        if isinstance(takes, dict) and takes.get("dub") == f"{orig_stem}.mp4":
                            takes["dub"] = f"{target_stem}.mp4"
                            assembled = takes.get("assembled")
                            if isinstance(assembled, dict) and assembled.get("output") == f"{orig_stem}.lipsync.mp4":
                                assembled["output"] = f"{target_stem}.lipsync.mp4"
                            write_json_atomic(takes_path, takes)

                    report_path = work_player.get(f"result_player/{REPORT_FILE}")
                    if report_path is not None and report_path.is_file():
                        try:
                            report = json.loads(report_path.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            report = None
                        if (
                            isinstance(report, dict)
                            and isinstance(report.get("output"), str)
                            and report["output"].startswith(orig_stem)
                        ):
                            report["output"] = target_stem + report["output"][len(orig_stem) :]
                            write_json_atomic(report_path, report)

                if not player_is_new:
                    _schedule_obsolete_deletes(
                        tx,
                        player_dir,
                        set(final_player.values()),
                        skip_rel=_skip_dubbing_player_rel,
                        remove_root_if_empty=not has_player,
                    )

            target_last_name = (
                target_stem + last_output_name[len(orig_stem) :]
                if target_stem != orig_stem and last_output_name.startswith(orig_stem)
                else last_output_name
            )
            session_data["last_output"] = str(dub_out_dir / target_last_name)
        else:
            session_data.pop("last_output", None)

        from h3_app.drama3.serving.takes import takes_root

        src.extract_prefix_shared("takes", takes_root(runtime), overwrite=False)
        write_json_atomic(manifest_work_path, session_data)
        tx.commit(
            lambda: dubbing_projects.save_imported(
                runtime, target_name, active_session_id, data.get("settings") or {}
            )
        )

    if store is not None and stale_lipsync is not None and stale_lipsync in tx.deleted_paths:
        store.forget_asset(stale_lipsync)

    for media_path, media_reused in written_media:
        if media_reused and _is_media_already_cataloged(media_path, store):
            continue
        snap = snapshots_by_media.get(media_path) or read_snapshot(media_path) or {"family": dub_results.DUB_FAMILY}
        media_to_register.append((media_path, snap))
    if media_to_register:
        if deferred_media is not None:
            deferred_media.extend(media_to_register)
        else:
            _register_imported_media_batch(media_to_register, store=store, runtime=runtime)

    return _transfer_result("dubbing", source_id, orig_name, target_name, target_name, status, src=src, tx=tx)
