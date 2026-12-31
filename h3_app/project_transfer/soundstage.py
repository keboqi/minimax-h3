"""Soundstage project export and import adapter."""

from __future__ import annotations

import copy
import glob
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Any

from h3_app.soundstage.results import clips_dir as soundstage_clips_dir
from h3_app.soundstage.results import latest_illustrated_video, planning_audio, resolve_result
from h3_app.errors import H3Error
from h3_app.provenance import snapshot_path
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


_SHOT_VIDEO_EXTENSIONS = frozenset({".mp4", ".webm", ".mov", ".m4v"})
_SHOT_MODEL3D_EXTENSIONS = frozenset({".glb"})
_VIRTUAL_HOST_THUMB_EXTS = (".webp", ".png", ".jpg")


def _iter_plan_shots(plan_container: Any):
    if not isinstance(plan_container, dict):
        return
    plan = plan_container.get("plan") if isinstance(plan_container.get("plan"), dict) else plan_container
    shots = plan.get("shots") if isinstance(plan, dict) else None
    if not isinstance(shots, list):
        return
    for shot in shots:
        if isinstance(shot, dict):
            yield shot


def _collect_media_shot_videos(
    plan_out: _ExportPlan,
    payload: dict[str, Any],
    plan_file: Path | None,
    output_dir: Path,
) -> dict[str, str]:
    """Bundle any shot video slots referencing Media Library clips (origin='media')."""
    base = output_dir.resolve()
    plan_sources: list[Any] = [payload.get("visual_plan")]
    if plan_file is not None and plan_file.is_file():
        try:
            plan_sources.append(json.loads(plan_file.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass

    media_map: dict[str, str] = {}
    used_names: set[str] = set()
    for source in plan_sources:
        for shot in _iter_plan_shots(source):
            video = shot.get("video")
            if not isinstance(video, dict) or video.get("origin") != "media":
                continue
            raw_rel = str(video.get("media_file") or "").strip()
            if not raw_rel or raw_rel in media_map or ".." in Path(raw_rel).parts:
                continue
            try:
                candidate = (base / raw_rel).resolve()
            except OSError:
                continue
            if not candidate.is_relative_to(base):
                continue
            if candidate.suffix.lower() not in _SHOT_VIDEO_EXTENSIONS or not candidate.is_file():
                continue
            stored = candidate.name
            idx = 2
            while stored in used_names:
                stored = f"{candidate.stem}_{idx}{candidate.suffix.lower()}"
                idx += 1
            used_names.add(stored)
            plan_out.add_file(candidate, f"media_clips/{stored}")
            media_map[raw_rel] = stored
    return media_map


def _rewrite_media_video_slots(plan_container: Any, promoted: dict[str, str]) -> bool:
    """Rewrite bundled origin='media' slots to project-owned clips so imported projects are self-contained."""
    if not promoted:
        return False
    changed = False
    for shot in _iter_plan_shots(plan_container):
        video = shot.get("video")
        if not isinstance(video, dict) or video.get("origin") != "media":
            continue
        raw_rel = str(video.get("media_file") or "").strip()
        if raw_rel in promoted:
            video["origin"] = "project"
            video["media_file"] = promoted[raw_rel]
            video["state"] = "ready"
            changed = True
    return changed


def _collect_media_shot_models3d(
    plan_out: _ExportPlan,
    payload: dict[str, Any],
    plan_file: Path | None,
    output_dir: Path,
) -> dict[str, str]:
    """Bundle any shot 3D object slots referencing Media Library .glb assets (origin='media')."""
    base = output_dir.resolve()
    plan_sources: list[Any] = [payload.get("visual_plan")]
    if plan_file is not None and plan_file.is_file():
        try:
            plan_sources.append(json.loads(plan_file.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass

    media_map: dict[str, str] = {}
    used_names: set[str] = set()
    for source in plan_sources:
        for shot in _iter_plan_shots(source):
            m3d = shot.get("model3d")
            if not isinstance(m3d, dict) or m3d.get("origin") != "media":
                continue
            raw_rel = str(m3d.get("media_file") or "").strip()
            if not raw_rel or raw_rel in media_map or ".." in Path(raw_rel).parts:
                continue
            try:
                candidate = (base / raw_rel).resolve()
            except OSError:
                continue
            if not candidate.is_relative_to(base):
                continue
            if candidate.suffix.lower() not in _SHOT_MODEL3D_EXTENSIONS or not candidate.is_file():
                continue
            stored = candidate.name
            idx = 2
            while stored in used_names:
                stored = f"{candidate.stem}_{idx}{candidate.suffix.lower()}"
                idx += 1
            used_names.add(stored)
            plan_out.add_file(candidate, f"media_models3d/{stored}")
            media_map[raw_rel] = stored
    return media_map


def _rewrite_media_model3d_slots(plan_container: Any, promoted: dict[str, str]) -> bool:
    """Rewrite bundled origin='media' 3D slots to project-owned GLBs so imported projects are self-contained."""
    if not promoted:
        return False
    changed = False
    for shot in _iter_plan_shots(plan_container):
        m3d = shot.get("model3d")
        if not isinstance(m3d, dict) or m3d.get("origin") != "media":
            continue
        raw_rel = str(m3d.get("media_file") or "").strip()
        if raw_rel in promoted:
            m3d["origin"] = "project"
            m3d["media_file"] = promoted[raw_rel]
            m3d["state"] = "ready"
            changed = True
    return changed


def _collect_referenced_virtual_hosts(
    plan_out: _ExportPlan,
    payload: dict[str, Any],
    *,
    runtime,
    voice_slots: int,
) -> list[dict[str, Any]]:
    """Record bound custom .bcpuppet virtual hosts and bundle their packages for single-pass sync."""
    from h3_app.virtual_hosts import store as vh_store

    ids: list[str] = []
    seen: set[str] = set()
    for slot in range(voice_slots):
        aid = str(payload.get(f"voice_{slot}_avatar_id") or "").strip()
        if not aid or not aid.startswith("custom-") or aid in seen:
            continue
        seen.add(aid)
        ids.append(aid)
    if not ids:
        return []

    vhost_store = vh_store.VirtualHostStore.for_runtime(runtime)
    bundled: list[dict[str, Any]] = []
    for aid in ids:
        entry = vhost_store.get_custom_avatar(aid)
        pkg = vhost_store.custom_dir / f"{aid}.bcpuppet"
        meta: dict[str, Any] = {
            "id": aid,
            "name": str((entry or {}).get("name") or aid),
            "style": str((entry or {}).get("style") or "custom"),
            "gender": str((entry or {}).get("gender") or ""),
            "look": str((entry or {}).get("look") or "Custom .bcpuppet package"),
            "default_voice_key": str((entry or {}).get("default_voice_key") or ""),
            "source_prompt": str((entry or {}).get("source_prompt") or ""),
            "source_ref_ext": "",
            "thumb_ext": "",
            "bundled": False,
        }
        if pkg.is_file():
            plan_out.add_file(pkg, f"virtual_hosts/{aid}.bcpuppet")
            meta["bundled"] = True
            for ext in _VIRTUAL_HOST_THUMB_EXTS:
                cand = vhost_store.custom_dir / f"{aid}{ext}"
                if cand.is_file() and cand.stat().st_size > 0:
                    plan_out.add_file(cand, f"virtual_hosts/{aid}{ext}")
                    meta["thumb_ext"] = ext
                    break
            resolved_ref = vhost_store.resolve_source_ref_path(aid)
            if resolved_ref is not None:
                ref_path, _ = resolved_ref
                ref_ext = ref_path.suffix.lower()
                plan_out.add_file(ref_path, f"virtual_hosts/{aid}.ref{ref_ext}")
                meta["source_ref_ext"] = ref_ext
        bundled.append(meta)
    return bundled


def _restore_referenced_virtual_hosts(entries: list[dict[str, Any]], src: _ArchiveSource, runtime) -> None:
    """Install any bundled custom .bcpuppet virtual hosts missing from the destination runtime."""
    if not entries:
        return
    from datetime import datetime, timezone
    from h3_app.virtual_hosts import store as vh_store

    vhost_store = vh_store.VirtualHostStore.for_runtime(runtime)
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        aid = vh_store.normalize_avatar_id(entry.get("id") or "")
        if not aid or not aid.startswith("custom-"):
            continue
        arc_pkg = f"virtual_hosts/{aid}.bcpuppet"
        if not src.has_entry(arc_pkg):
            continue
        target_pkg = vhost_store.custom_dir / f"{aid}.bcpuppet"
        if target_pkg.is_file() and vhost_store.get_custom_avatar(aid) is not None:
            continue
        try:
            raw_bytes = src.read_bytes(arc_pkg)
            model = vh_store.validate_bcpuppet_bytes(raw_bytes)
        except (H3Error, KeyError, OSError, ValueError):
            continue
        target_pkg.parent.mkdir(parents=True, exist_ok=True)
        tmp = target_pkg.with_suffix(".bcpuppet.tmp")
        try:
            tmp.write_bytes(raw_bytes)
            tmp.replace(target_pkg)
        finally:
            tmp.unlink(missing_ok=True)
        thumb_ext = str(entry.get("thumb_ext") or "")
        if thumb_ext in _VIRTUAL_HOST_THUMB_EXTS:
            arc_thumb = f"virtual_hosts/{aid}{thumb_ext}"
            if src.has_entry(arc_thumb):
                try:
                    src.materialize_direct(arc_thumb, vhost_store.custom_dir / f"{aid}{thumb_ext}")
                except (H3Error, KeyError, OSError):
                    pass
        source_ref_ext = str(entry.get("source_ref_ext") or "").strip().lower()
        if source_ref_ext in (".png", ".webp", ".jpg", ".jpeg"):
            arc_ref = f"virtual_hosts/{aid}.ref{source_ref_ext}"
            if src.has_entry(arc_ref):
                try:
                    src.materialize_direct(arc_ref, vhost_store.custom_dir / f"{aid}.ref{source_ref_ext}")
                except (H3Error, KeyError, OSError):
                    pass
        rig_type = (
            "mesh_webgl2"
            if (model.get("rig_type") == "mesh_webgl2" or model.get("version") in (2, "2"))
            else "baocut_v1"
        )
        pipeline = str((model.get("rig") or {}).get("pipeline") or ("nextgen" if rig_type == "mesh_webgl2" else "classic"))
        vhost_entry = {
            "id": aid,
            "name": str(entry.get("name") or model.get("name") or aid)[:60],
            "style": str(entry.get("style") or (model.get("profile") or {}).get("id") or "custom")[:32],
            "gender": str(entry.get("gender") or ""),
            "look": str(entry.get("look") or "Custom .bcpuppet package"),
            "rig_type": rig_type,
            "pipeline": pipeline,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        if str(entry.get("default_voice_key") or "").strip():
            vhost_entry["default_voice_key"] = str(entry.get("default_voice_key") or "").strip()
        if str(entry.get("source_prompt") or "").strip():
            vhost_entry["source_prompt"] = str(entry.get("source_prompt") or "").strip()
        if source_ref_ext in (".png", ".webp", ".jpg", ".jpeg") and (vhost_store.custom_dir / f"{aid}.ref{source_ref_ext}").is_file():
            vhost_entry["source_ref"] = f"{aid}.ref{source_ref_ext}"
        vhost_store.upsert_custom_avatar_entry(vhost_entry)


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
    from h3_app.soundstage import effect_regions, visual_plan, visuals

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
    from h3_app.audio import sounds as soundstage_sounds
    from h3_app.soundstage import visuals
    from h3_app.soundstage.results import result_settings, take_keys
    from h3_app.drama3.serving.takes import takes_root
    from h3_app.soundstage.slots import sound_slot_count, SOUNDSTAGE_VOICE_SLOTS, UPLOAD_SOUND, UPLOAD_VOICE

    try:
        raw_payload, result = store.soundstage_project(project_id)
    except ValueError as exc:
        raise H3Error(f'Soundstage project "{project_id}" no longer exists.') from exc

    payload = copy.deepcopy(raw_payload)
    clips_dir = soundstage_clips_dir(runtime.output_dir)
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
    for slot in range(SOUNDSTAGE_VOICE_SLOTS):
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
    for slot in range(sound_slot_count(payload)):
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
            saved = soundstage_sounds.load_sound(sound_name, runtime)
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

    for row in _audition_clips(payload):
        row["audio"] = archive_clip(Path(row["audio"]).name)
    if payload.get("background_music"):
        payload["background_music"] = archive_clip(payload["background_music"])
    if isinstance(payload.get("applied_music"), dict) and payload["applied_music"].get("background_music"):
        payload["applied_music"]["background_music"] = archive_clip(payload["applied_music"]["background_music"])

    result_name: str | None = None
    illustrated_video_name: str | None = None
    active_plan_file: Path | None = None
    result_path = resolve_result(result, runtime.output_dir)
    if result_path is not None:
        result_name = result_path.name
        plan_out.add_file(result_path, f"result/{result_name}")
        snap = snapshot_path(result_path)
        plan_out.add_file(snap, f"result/{snap.name}")
        plan = visuals.plan_path(result_path)
        active_plan_file = plan
        plan_out.add_file(plan, f"result/{plan.name}")
        latest_video = latest_illustrated_video(result_path)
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
        for take_key in sorted(take_keys(settings)):
            if re.fullmatch(r"[A-Za-z0-9_-]+", take_key):
                plan_out.add_file(takes_dir / f"{take_key}.wav", f"takes/{take_key}.wav")
    else:
        plan_audio = planning_audio(project_id, runtime.output_dir)
        active_plan_file = visuals.plan_path(plan_audio)
        plan_out.add_file(active_plan_file, "plan/visual_plan.json")
        plan_out.add_dir(visuals.stills_dir(plan_audio, runtime.output_dir), "plan_stills")

    referenced_media_clips = _collect_media_shot_videos(plan_out, payload, active_plan_file, Path(runtime.output_dir))
    referenced_media_models3d = _collect_media_shot_models3d(plan_out, payload, active_plan_file, Path(runtime.output_dir))
    referenced_virtual_hosts = _collect_referenced_virtual_hosts(
        plan_out, payload, runtime=runtime, voice_slots=SOUNDSTAGE_VOICE_SLOTS
    )

    project_record: dict[str, Any] = {
        "name": project_id,
        "payload": payload,
        "result_name": result_name,
        "referenced_speakers": referenced_speakers,
        "referenced_sounds": referenced_sounds,
    }
    if referenced_media_clips:
        project_record["referenced_media_clips"] = referenced_media_clips
    if referenced_media_models3d:
        project_record["referenced_media_models3d"] = referenced_media_models3d
    if referenced_virtual_hosts:
        project_record["referenced_virtual_hosts"] = referenced_virtual_hosts
    if illustrated_video_name is not None:
        project_record["illustrated_video_name"] = illustrated_video_name
    plan_out.writestr("project.json", json.dumps(project_record, ensure_ascii=False, indent=2))
    return project_id


def _audition_clips(payload):
    for key, rows in payload.items():
        if key.endswith("_auditions") and isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict) and isinstance(row.get("audio"), str):
                    yield row


def _stage_soundstage_clips(
    tx: _StagingTransaction,
    src: _ArchiveSource,
    clips_dir: Path,
    payload: dict[str, Any],
    *,
    conflict: str,
) -> None:
    """Stage clips for the shared Soundstage folder without clobbering unrelated projects."""
    from h3_app.soundstage.slots import sound_slot_count, SOUNDSTAGE_VOICE_SLOTS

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
        for row in _audition_clips(payload):
            row["audio"] = clip_renames.get(row["audio"], row["audio"])
        for slot in range(SOUNDSTAGE_VOICE_SLOTS):
            field_name = f"voice_{slot}_audio"
            val = payload.get(field_name)
            if isinstance(val, str) and val in clip_renames:
                payload[field_name] = clip_renames[val]
        for slot in range(sound_slot_count(payload)):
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
    from h3_app.audio import sounds as soundstage_sounds

    pending: list[dict[str, Any]] = []
    for entry in entries:
        sound_name = str(entry.get("name") or "")
        audio_file = str(entry.get("audio_file") or "")
        if not sound_name or not src.has_entry(audio_file):
            continue
        if soundstage_sounds.find_sound(sound_name, runtime) is not None:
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
                soundstage_sounds.save_sound(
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
    from h3_app.soundstage import visuals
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
        clips_dir = _contained_path(output_dir, soundstage_clips_dir(runtime.output_dir))
        _stage_soundstage_clips(tx, src, clips_dir, payload, conflict=conflict)
        active_stills_dir: Path | None = None
        staged_plan_file: Path | None = None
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
                staged_plan_file, _ = src.stage_entry(tx, plan_arc, target_plan_path, allow_in_place=False)
            elif status == "overwritten" and target_plan_path.is_file():
                tx.stage_delete_file(target_plan_path)

            stills_dir = _contained_path(output_dir, visuals.stills_dir(target_result, output_dir))
            active_stills_dir = stills_dir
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
                draft_plan_audio = planning_audio(target_name, runtime.output_dir)
                draft_plan_file = visuals.plan_path(draft_plan_audio)
                if draft_plan_file.is_file():
                    tx.stage_delete_file(draft_plan_file)
                draft_stills_dir = _contained_path(output_dir, visuals.stills_dir(draft_plan_audio, output_dir))
                if draft_stills_dir.is_dir():
                    _schedule_obsolete_deletes(tx, draft_stills_dir, set(), remove_root_if_empty=True)
        else:
            plan_audio = planning_audio(target_name, runtime.output_dir)
            draft_plan_path = visuals.plan_path(plan_audio)
            if src.has_entry("plan/visual_plan.json"):
                staged_plan_file, _ = src.stage_entry(tx, "plan/visual_plan.json", draft_plan_path, allow_in_place=False)
            elif status == "overwritten" and draft_plan_path.is_file():
                tx.stage_delete_file(draft_plan_path)
            plan_stills_dir = _contained_path(output_dir, visuals.stills_dir(plan_audio, output_dir))
            active_stills_dir = plan_stills_dir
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

        media_clips_manifest = data.get("referenced_media_clips")
        if isinstance(media_clips_manifest, dict) and media_clips_manifest and active_stills_dir is not None:
            videos_dir = _contained_path(output_dir, active_stills_dir / "videos")
            used_video_names = (
                {p.name for p in videos_dir.iterdir() if not _is_transient_fs_name(p.name)}
                if videos_dir.is_dir()
                else set()
            )
            promoted_clips: dict[str, str] = {}
            for orig_rel, stored_name in media_clips_manifest.items():
                arc_entry = f"media_clips/{stored_name}"
                if not src.has_entry(arc_entry):
                    continue
                safe_name = _archive_filename(str(stored_name))
                final_name = safe_name
                if final_name in used_video_names:
                    stem = Path(safe_name).stem
                    suffix = Path(safe_name).suffix
                    new_stem = _unique_name(
                        stem, {Path(n).stem for n in used_video_names if Path(n).suffix == suffix}, style="stem"
                    )
                    final_name = f"{new_stem}{suffix}"
                used_video_names.add(final_name)
                target_clip = _contained_path(videos_dir, videos_dir / final_name)
                src.stage_entry(tx, arc_entry, target_clip, allow_in_place=False)
                promoted_clips[str(orig_rel)] = final_name
            if promoted_clips:
                _rewrite_media_video_slots(payload.get("visual_plan"), promoted_clips)
                if staged_plan_file is not None and staged_plan_file.is_file():
                    try:
                        plan_json = json.loads(staged_plan_file.read_text(encoding="utf-8"))
                        if _rewrite_media_video_slots(plan_json, promoted_clips):
                            write_json_atomic(staged_plan_file, plan_json)
                    except (OSError, ValueError):
                        pass

        media_models3d_manifest = data.get("referenced_media_models3d")
        if isinstance(media_models3d_manifest, dict) and media_models3d_manifest and active_stills_dir is not None:
            models_dir = _contained_path(output_dir, active_stills_dir / "models3d")
            used_m3d_names = (
                {p.name for p in models_dir.iterdir() if not _is_transient_fs_name(p.name)}
                if models_dir.is_dir()
                else set()
            )
            promoted_m3d: dict[str, str] = {}
            for orig_rel, stored_name in media_models3d_manifest.items():
                arc_entry = f"media_models3d/{stored_name}"
                if not src.has_entry(arc_entry):
                    continue
                safe_name = _archive_filename(str(stored_name))
                final_name = safe_name
                if final_name in used_m3d_names:
                    stem = Path(safe_name).stem
                    suffix = Path(safe_name).suffix
                    new_stem = _unique_name(
                        stem, {Path(n).stem for n in used_m3d_names if Path(n).suffix == suffix}, style="stem"
                    )
                    final_name = f"{new_stem}{suffix}"
                used_m3d_names.add(final_name)
                target_glb = _contained_path(models_dir, models_dir / final_name)
                src.stage_entry(tx, arc_entry, target_glb, allow_in_place=False)
                promoted_m3d[str(orig_rel)] = final_name
            if promoted_m3d:
                _rewrite_media_model3d_slots(payload.get("visual_plan"), promoted_m3d)
                if staged_plan_file is not None and staged_plan_file.is_file():
                    try:
                        plan_json = json.loads(staged_plan_file.read_text(encoding="utf-8"))
                        if _rewrite_media_model3d_slots(plan_json, promoted_m3d):
                            write_json_atomic(staged_plan_file, plan_json)
                    except (OSError, ValueError):
                        pass

        _restore_referenced_speakers(data.get("referenced_speakers") or [], src, runtime)
        _restore_referenced_sounds(data.get("referenced_sounds") or [], src, runtime)
        _restore_referenced_virtual_hosts(data.get("referenced_virtual_hosts") or [], src, runtime)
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
