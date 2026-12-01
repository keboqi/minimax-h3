"""Soundstage project export and import adapter."""

from __future__ import annotations

import copy
import glob
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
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
    _is_transient_fs_name,
    _register_imported_media_batch,
    _resolve_named_conflict,
    _restore_referenced_speakers,
    _schedule_obsolete_deletes,
    _transfer_result,
    _unique_name,
    _update_snapshot_file,
    _validate_arc_entry_name,
)


def _soundstage_clips_dir(runtime) -> Path:
    return Path(runtime.output_dir) / "h3" / ".soundstage" / "clips"


def _soundstage_plan_audio(runtime, project_name: str) -> Path:
    import hashlib

    digest = hashlib.sha256(project_name.encode()).hexdigest()
    return Path(runtime.output_dir) / ".soundstage" / "plans" / f"{digest}.wav"


def _latest_soundstage_video(audio_path: Path) -> Path | None:
    import glob

    videos: list[tuple[int, Path]] = []
    for candidate in audio_path.parent.glob(f"{glob.escape(audio_path.stem)}_illustrated_*.mp4"):
        try:
            if candidate.is_file() and not candidate.is_symlink():
                videos.append((candidate.stat().st_mtime_ns, candidate))
        except OSError:
            continue
    return max(videos, key=lambda item: item[0])[1] if videos else None


def _update_stills_record_file(stills_record: Path, source_name: str) -> None:
    if not stills_record.is_file():
        return
    try:
        rec = json.loads(stills_record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(rec, dict):
        rec["source"] = source_name
        write_json_atomic(stills_record, rec)


def _update_stills_source(stills_dir: Path, source_name: str, record_filename: str) -> None:
    _update_stills_record_file(stills_dir / record_filename, source_name)


def _write_canonical_effect_manifests(
    plan_out: _ExportPlan,
    stills_folder: Path,
    *,
    audio_path: Path,
    output_dir: Path,
    duration: float,
    payload: dict[str, Any],
) -> None:
    """Emit current-key SAM 3.1 manifests during export so older servers also recognize them."""
    if not stills_folder.is_dir() or duration <= 0:
        return
    from h3_app.drama3 import effect_regions, visual_plan, visuals

    saved_plan = visuals.read_plan(audio_path)
    record = visuals.read_stills(audio_path, output_dir)
    if not saved_plan or not record:
        return
    style = payload.get("video_style")
    if style is None:
        style = visuals.STYLE_PRESETS[visuals.DEFAULT_STYLE]
    orientation = visuals.orientation_of(payload.get("video_orientation"))
    try:
        shots = visuals.plan_shots_for(saved_plan, duration, style, orientation)
        plan = saved_plan["plan"]
        subjects_map = {
            key: {"kind": kind, "anchor": anchor}
            for key, (kind, anchor) in visual_plan.subjects(plan).items()
        }
        keys = visual_plan.mentions(plan)
    except H3Error:
        return
    for shot, still, row, mentioned in zip(shots, visuals.match_stills(shots, record), plan["shots"], keys):
        if still is None or not still.get("image"):
            continue
        image_name = str(still["image"])
        labels = effect_regions.concepts(
            {"prompt": row["prompt"], "beat": shot.beat, "subjects": list(mentioned)},
            subjects_map,
        )
        exact_name = effect_regions.manifest_path(stills_folder, image_name, labels).name
        arc_name = f"stills/{effect_regions.MASK_FOLDER}/{exact_name}"
        if arc_name in plan_out.added:
            continue
        regions = effect_regions.read_regions(stills_folder, image_name, labels)
        if regions is not None:
            plan_out.writestr(arc_name, json.dumps(regions, ensure_ascii=False))


def _export_soundstage(plan_out: _ExportPlan, project_id: str, *, store, runtime) -> str:
    from h3_app.audio import sounds as drama3_sounds
    from h3_app.drama3 import visuals
    from h3_app.drama3.results import result_settings
    from h3_app.drama3.serving.takes import takes_root
    from h3_app.drama3.slots import DRAMA3_SOUND_SLOTS, DRAMA3_VOICE_SLOTS, UPLOAD_SOUND, UPLOAD_VOICE

    try:
        raw_payload, result = store.soundstage_project(project_id)
    except ValueError as exc:
        raise H3Error(f'Soundstage project "{project_id}" no longer exists.') from exc

    payload = copy.deepcopy(raw_payload)
    clips_dir = _soundstage_clips_dir(runtime)
    clip_map: dict[Path, str] = {}
    used_clip_names: set[str] = set()

    def archive_clip(raw_value: Any) -> str | None:
        if not raw_value:
            return None
        name = Path(str(raw_value)).name
        candidate = clips_dir / name
        if not candidate.is_file():
            fallback = Path(str(raw_value))
            if fallback.is_file():
                candidate = fallback
            else:
                return str(raw_value)
        resolved = candidate.resolve()
        if resolved in clip_map:
            return clip_map[resolved]
        stored_name = name
        idx = 2
        while stored_name in used_clip_names:
            stored_name = f"{candidate.stem}_{idx}{candidate.suffix.lower()}"
            idx += 1
        used_clip_names.add(stored_name)
        plan_out.add_file(resolved, f"clips/{stored_name}")
        clip_map[resolved] = stored_name
        return stored_name

    speaker_keys: list[str] = []
    for slot in range(DRAMA3_VOICE_SLOTS):
        field_name = f"voice_{slot}_audio"
        if payload.get(field_name):
            payload[field_name] = archive_clip(payload[field_name])
        preset = payload.get(f"voice_{slot}_preset")
        if preset and preset != UPLOAD_VOICE:
            speaker_keys.append(str(preset))
    referenced_speakers, speaker_files = _collect_referenced_speakers(speaker_keys, runtime)
    for src, arc in speaker_files:
        plan_out.add_file(src, arc)

    referenced_sounds: list[dict[str, Any]] = []
    seen_sounds: set[str] = set()
    for slot in range(DRAMA3_SOUND_SLOTS):
        field_name = f"sound_{slot}_audio"
        if payload.get(field_name):
            payload[field_name] = archive_clip(payload[field_name])
        preset = payload.get(f"sound_{slot}_preset")
        if not preset or preset == UPLOAD_SOUND:
            continue
        sound_name = str(preset)
        if sound_name in seen_sounds:
            continue
        seen_sounds.add(sound_name)
        try:
            saved = drama3_sounds.load_sound(sound_name, runtime)
        except H3Error:
            continue
        if not saved.audio.is_file():
            continue
        arc_name = f"sounds/{len(referenced_sounds)}{saved.audio.suffix.lower()}"
        plan_out.add_file(saved.audio, arc_name)
        referenced_sounds.append(
            {
                "name": saved.name,
                "description": saved.description,
                "duration": int(saved.duration),
                "audio_file": arc_name,
            }
        )

    if payload.get("background_music"):
        payload["background_music"] = archive_clip(payload["background_music"])
    if isinstance(payload.get("applied_music"), dict) and payload["applied_music"].get("background_music"):
        payload["applied_music"]["background_music"] = archive_clip(payload["applied_music"]["background_music"])

    result_name: str | None = None
    illustrated_video_name: str | None = None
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
        result_name = result_path.name
        plan_out.add_file(result_path, f"result/{result_name}")
        snap = snapshot_path(result_path)
        plan_out.add_file(snap, f"result/{snap.name}")
        plan = visuals.plan_path(result_path)
        plan_out.add_file(plan, f"result/{plan.name}")
        latest_video = _latest_soundstage_video(result_path)
        if latest_video is not None:
            illustrated_video_name = latest_video.name
            plan_out.add_file(latest_video, f"result/{illustrated_video_name}")
            vsnap = snapshot_path(latest_video)
            plan_out.add_file(vsnap, f"result/{vsnap.name}")
        stills_folder = visuals.stills_dir(result_path, runtime.output_dir)
        plan_out.add_dir(stills_folder, "stills")
        settings = result_settings(result_path)
        _write_canonical_effect_manifests(
            plan_out,
            stills_folder,
            audio_path=result_path,
            output_dir=Path(runtime.output_dir),
            duration=float(settings.get("duration") or 0),
            payload=payload,
        )
        takes_dir = takes_root(runtime)
        for chunk in settings.get("chunks") or []:
            take_key = chunk.get("take")
            if take_key and re.fullmatch(r"[A-Za-z0-9_-]+", str(take_key)):
                plan_out.add_file(takes_dir / f"{take_key}.wav", f"takes/{take_key}.wav")
    else:
        plan_audio = _soundstage_plan_audio(runtime, project_id)
        plan_out.add_file(visuals.plan_path(plan_audio), "plan/visual_plan.json")
        plan_out.add_dir(visuals.stills_dir(plan_audio, runtime.output_dir), "plan_stills")

    project_record: dict[str, Any] = {
        "name": project_id,
        "payload": payload,
        "result_name": result_name,
        "referenced_speakers": referenced_speakers,
        "referenced_sounds": referenced_sounds,
    }
    if illustrated_video_name is not None:
        project_record["illustrated_video_name"] = illustrated_video_name
    plan_out.writestr("project.json", json.dumps(project_record, ensure_ascii=False, indent=2))
    return project_id


def _stage_soundstage_clips(
    tx: _StagingTransaction,
    src: _ArchiveSource,
    clips_dir: Path,
    payload: dict[str, Any],
    *,
    conflict: str,
) -> None:
    """Stage clips for the shared Soundstage folder without clobbering unrelated projects."""
    from h3_app.drama3.slots import DRAMA3_SOUND_SLOTS, DRAMA3_VOICE_SLOTS

    clips_root = clips_dir.resolve()
    clip_renames: dict[str, str] = {}
    used_names: set[str] | None = None

    for arc_name in src.prefix_entries("clips"):
        rel = arc_name[len("clips/") :]
        posix_rel = _validate_arc_entry_name(rel)
        target = _contained_path(clips_root, clips_root.joinpath(*posix_rel.parts))

        same, size = src.matches_existing(arc_name, target)
        if same:
            src._record_reuse(arc_name, size)
            continue

        if conflict != "overwrite" and len(posix_rel.parts) == 1 and (
            target.exists() or (used_names is not None and posix_rel.name in used_names)
        ):
            if used_names is None:
                used_names = (
                    {entry.name for entry in clips_root.iterdir() if not _is_transient_fs_name(entry.name)}
                    if clips_root.is_dir()
                    else set()
                )
            orig_file = posix_rel.name
            stem = Path(orig_file).stem
            suffix = Path(orig_file).suffix
            new_stem = _unique_name(
                stem, {Path(n).stem for n in used_names if Path(n).suffix == suffix}, style="stem"
            )
            new_file = f"{new_stem}{suffix}"
            used_names.add(new_file)
            clip_renames[orig_file] = new_file
            target = clips_root / new_file

        src.stage_entry(tx, arc_name, target, allow_in_place=False)

    if clip_renames:
        for slot in range(DRAMA3_VOICE_SLOTS):
            field_name = f"voice_{slot}_audio"
            val = payload.get(field_name)
            if isinstance(val, str) and val in clip_renames:
                payload[field_name] = clip_renames[val]
        for slot in range(DRAMA3_SOUND_SLOTS):
            field_name = f"sound_{slot}_audio"
            val = payload.get(field_name)
            if isinstance(val, str) and val in clip_renames:
                payload[field_name] = clip_renames[val]
        bgm = payload.get("background_music")
        if isinstance(bgm, str) and bgm in clip_renames:
            payload["background_music"] = clip_renames[bgm]
        applied = payload.get("applied_music")
        if isinstance(applied, dict):
            abgm = applied.get("background_music")
            if isinstance(abgm, str) and abgm in clip_renames:
                applied["background_music"] = clip_renames[abgm]


def _restore_referenced_sounds(entries: list[dict[str, Any]], src: _ArchiveSource, runtime) -> None:
    if not entries:
        return
    from h3_app.audio import sounds as drama3_sounds

    pending: list[dict[str, Any]] = []
    for entry in entries:
        sound_name = str(entry.get("name") or "")
        audio_file = str(entry.get("audio_file") or "")
        if not sound_name or not src.has_entry(audio_file):
            continue
        if drama3_sounds.find_sound(sound_name, runtime) is not None:
            continue
        pending.append(entry)
    if not pending:
        return
    with TemporaryDirectory(prefix="h3-import-sounds-") as tmp:
        tmp_root = Path(tmp)
        for index, entry in enumerate(pending):
            audio_file = str(entry.get("audio_file") or "")
            suffix = Path(audio_file).suffix.lower() or ".wav"
            clip = tmp_root / f"sound_{index}{suffix}"
            try:
                src.materialize_direct(audio_file, clip)
                drama3_sounds.save_sound(
                    str(entry.get("name") or ""),
                    clip,
                    str(entry.get("description") or ""),
                    int(entry.get("duration") or 5),
                    runtime,
                )
            except (H3Error, KeyError, OSError, ValueError):
                continue
            finally:
                clip.unlink(missing_ok=True)


def _import_soundstage(
    src: _ArchiveSource,
    *,
    store,
    runtime,
    conflict: str,
    source_id: str,
    source_name: str,
    deferred_media: list[tuple[Path, dict[str, Any] | None]] | None = None,
) -> dict[str, Any]:
    from h3_app.drama3 import visuals
    from h3_app.drama3.serving.takes import takes_root

    data = json.loads(src.read_bytes("project.json"))
    orig_name = str(data.get("name") or source_name or source_id)
    payload = data["payload"]
    result_name = data.get("result_name")
    illustrated_name = data.get("illustrated_video_name")
    for filename in (result_name, illustrated_name):
        if filename:
            _archive_filename(filename)

    existing = {name for name, _ in store.soundstage_projects()}
    target_name, status, skipped = _resolve_named_conflict("soundstage", source_id, orig_name, existing, conflict)
    if skipped is not None:
        return skipped

    media_to_register: list[tuple[Path, dict[str, Any] | None]] = []
    target_result: Path | None = None

    with _StagingTransaction() as tx:
        output_dir = Path(runtime.output_dir)
        clips_dir = _contained_path(output_dir, _soundstage_clips_dir(runtime))
        _stage_soundstage_clips(tx, src, clips_dir, payload, conflict=conflict)
        if result_name and src.has_entry(f"result/{result_name}"):
            h3_dir = _contained_path(output_dir, output_dir / "h3")
            h3_dir.mkdir(parents=True, exist_ok=True)
            result_path_obj = Path(result_name)
            orig_stem = _archive_filename(result_path_obj.stem)
            target_stem = orig_stem
            target_result_name = result_name
            drama3_dir = output_dir / "drama3"
            stills_root = output_dir / ".soundstage" / "stills"
            if conflict == "rename" and (
                (h3_dir / result_name).exists()
                or (drama3_dir / result_name).exists()
                or visuals.stills_dir(h3_dir / result_name, runtime.output_dir).exists()
            ):
                used_stems = {p.stem for p in h3_dir.iterdir() if p.is_file()}
                if drama3_dir.is_dir():
                    used_stems.update(p.stem for p in drama3_dir.iterdir() if p.is_file())
                if stills_root.is_dir():
                    used_stems.update(p.name for p in stills_root.iterdir() if p.is_dir())
                target_stem = _unique_name(orig_stem, used_stems, style="stem")
                target_result_name = f"{target_stem}{result_path_obj.suffix}"
            target_result = h3_dir / target_result_name
            _staged_result, result_reused = src.stage_entry(tx, f"result/{result_name}", target_result)

            snap_data = None
            snap_arc = f"result/{result_name}.settings.json"
            if src.has_entry(snap_arc):
                target_snap = snapshot_path(target_result)
                staged_snap, _ = src.stage_entry(tx, snap_arc, target_snap, allow_in_place=False)
                snap_data = _update_snapshot_file(
                    staged_snap, output_name=target_result.name, target_media=target_result
                )
            if not (result_reused and _is_media_already_cataloged(target_result, store)):
                media_to_register.append((target_result, snap_data or {"family": "Drama 3"}))

            target_vid = None
            if illustrated_name and src.has_entry(f"result/{illustrated_name}"):
                target_vid_name = (
                    target_stem + illustrated_name[len(orig_stem) :]
                    if target_stem != orig_stem and illustrated_name.startswith(orig_stem)
                    else illustrated_name
                )
                target_vid = _contained_path(h3_dir, h3_dir / target_vid_name)
                _staged_vid, vid_reused = src.stage_entry(tx, f"result/{illustrated_name}", target_vid)
                vsnap_data = None
                vsnap_arc = f"result/{illustrated_name}.settings.json"
                if src.has_entry(vsnap_arc):
                    target_vsnap = snapshot_path(target_vid)
                    staged_vsnap, _ = src.stage_entry(tx, vsnap_arc, target_vsnap, allow_in_place=False)
                    vsnap_data = _update_snapshot_file(
                        staged_vsnap,
                        output_name=target_vid.name,
                        target_media=target_vid,
                        source_name=target_result.name,
                    )
                if not (vid_reused and _is_media_already_cataloged(target_vid, store)):
                    media_to_register.append(
                        (target_vid, vsnap_data or {"family": "Sound Stage illustrated video"})
                    )

            if status == "overwritten":
                for old in h3_dir.glob(f"{glob.escape(target_stem)}_illustrated_*.mp4"):
                    if old != target_vid and old.is_file() and not old.is_symlink():
                        tx.stage_delete_file(old)
                        sidecar = snapshot_path(old)
                        if sidecar.is_file() and not sidecar.is_symlink():
                            tx.stage_delete_file(sidecar)

            plan_arc = f"result/.{orig_stem}.visual_plan.json"
            target_plan_path = visuals.plan_path(target_result)
            if src.has_entry(plan_arc):
                src.stage_entry(tx, plan_arc, target_plan_path, allow_in_place=False)
            elif status == "overwritten" and target_plan_path.is_file():
                tx.stage_delete_file(target_plan_path)

            stills_dir = _contained_path(output_dir, visuals.stills_dir(target_result, output_dir))
            stills_entries = src.prefix_entries("stills")
            has_stills = bool(stills_entries)
            if has_stills or stills_dir.exists():
                stills_new = not stills_dir.exists()
                if stills_new and has_stills:
                    tx.track_created_dir(stills_dir)
                work_stills, final_stills = src.stage_prefix(
                    tx, "stills", stills_dir, direct_into_new_dir=stills_new and has_stills
                )
                if has_stills and target_result.name != result_name:
                    rec_arc = f"stills/{visuals.STILLS_RECORD}"
                    if rec_arc in work_stills:
                        _update_stills_record_file(work_stills[rec_arc], target_result.name)
                if not stills_new:
                    _schedule_obsolete_deletes(
                        tx, stills_dir, set(final_stills.values()), remove_root_if_empty=not has_stills
                    )

            if status == "overwritten":
                draft_plan_audio = _soundstage_plan_audio(runtime, target_name)
                draft_plan_file = visuals.plan_path(draft_plan_audio)
                if draft_plan_file.is_file():
                    tx.stage_delete_file(draft_plan_file)
                draft_stills_dir = _contained_path(output_dir, visuals.stills_dir(draft_plan_audio, output_dir))
                if draft_stills_dir.is_dir():
                    _schedule_obsolete_deletes(tx, draft_stills_dir, set(), remove_root_if_empty=True)
        else:
            plan_audio = _soundstage_plan_audio(runtime, target_name)
            draft_plan_path = visuals.plan_path(plan_audio)
            if src.has_entry("plan/visual_plan.json"):
                src.stage_entry(tx, "plan/visual_plan.json", draft_plan_path, allow_in_place=False)
            elif status == "overwritten" and draft_plan_path.is_file():
                tx.stage_delete_file(draft_plan_path)
            plan_stills_dir = _contained_path(output_dir, visuals.stills_dir(plan_audio, output_dir))
            has_plan_stills = bool(src.prefix_entries("plan_stills"))
            if has_plan_stills or (status == "overwritten" and plan_stills_dir.exists()):
                pstills_new = not plan_stills_dir.exists()
                if pstills_new and has_plan_stills:
                    tx.track_created_dir(plan_stills_dir)
                work_pstills, final_pstills = src.stage_prefix(
                    tx, "plan_stills", plan_stills_dir, direct_into_new_dir=pstills_new and has_plan_stills
                )
                if has_plan_stills:
                    rec_arc = f"plan_stills/{visuals.STILLS_RECORD}"
                    if rec_arc in work_pstills:
                        _update_stills_record_file(work_pstills[rec_arc], plan_audio.name)
                if not pstills_new:
                    _schedule_obsolete_deletes(
                        tx, plan_stills_dir, set(final_pstills.values()), remove_root_if_empty=not has_plan_stills
                    )

        _restore_referenced_speakers(data.get("referenced_speakers") or [], src, runtime)
        _restore_referenced_sounds(data.get("referenced_sounds") or [], src, runtime)
        src.extract_prefix_shared("takes", takes_root(runtime), overwrite=False)

        def finalize_soundstage() -> None:
            store.save_soundstage_project(target_name, payload)
            if target_result is not None:
                store.mark_soundstage_generated(target_name, str(target_result))
            elif status == "overwritten":
                with store.connect() as db:
                    db.execute("UPDATE soundstage_projects SET result=NULL WHERE name=?", (target_name,))

        tx.commit(finalize_soundstage)

    if media_to_register:
        if deferred_media is not None:
            deferred_media.extend(media_to_register)
        else:
            _register_imported_media_batch(media_to_register, store=store, runtime=runtime)

    for removed in tx.deleted_paths:
        if target_result and removed.parent == target_result.parent and removed.suffix.lower() == ".mp4":
            store.forget_asset(removed)
    return _transfer_result("soundstage", source_id, orig_name, target_name, target_name, status, src=src, tx=tx)
