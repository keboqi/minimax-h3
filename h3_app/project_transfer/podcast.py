"""Podcast project export and import adapter."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import uuid

from h3_app.errors import H3Error
from h3_models import write_json_atomic

from .archive import (
    _ArchiveSource,
    _ExportPlan,
    _StagingTransaction,
    _collect_referenced_speakers,
    _contained_path,
    _restore_referenced_speakers,
    _schedule_obsolete_deletes,
    _transfer_result,
    _unique_name,
)


def _export_podcast(plan_out: _ExportPlan, project_id: str, *, runtime) -> str:
    from h3_app.podcast import schema as podcast_schema

    st = podcast_schema.PodcastStore.for_runtime(runtime)
    try:
        project = st.load(project_id)
    except H3Error as exc:
        raise H3Error(f'Podcast project "{project_id}" no longer exists.') from exc

    pdir = st.project_dir(project_id)
    scenes_dir = pdir / "scenes"
    if scenes_dir.is_dir():
        # Skip derived `export/` WAVs/bundles and `.mp3_cache/` (all rebuildable on CPU).
        plan_out.add_dir(scenes_dir, "scenes")
    music_dir = pdir / "music"
    if music_dir.is_dir():
        plan_out.add_dir(music_dir, "music")

    speaker_keys = [
        str((project.get("speakers") or {}).get(role, {}).get("preset_id") or "").strip()
        for role in ("host_a", "host_b")
    ]
    referenced_speakers, speaker_files = _collect_referenced_speakers(
        [key for key in speaker_keys if key],
        runtime,
    )
    for src, arc in speaker_files:
        plan_out.add_file(src, arc)

    portable_project = copy.deepcopy(project)
    # Strip volatile timestamp so identical projects match portable_digest on delta push/pull.
    portable_project.pop("updated_at", None)

    record = {
        "project_id": project["project_id"],
        "title": project["title"],
        "project": portable_project,
        "referenced_speakers": referenced_speakers,
    }
    plan_out.writestr("project.json", json.dumps(record, ensure_ascii=False, indent=2))
    return str(project.get("title") or project_id)


def _new_podcast_id(orig_id: str, existing_ids: set[str]) -> str:
    prefix = orig_id[:48].rstrip("_-") or "pod"
    candidate = f"{prefix}_{uuid.uuid4().hex[:6]}"
    while candidate in existing_ids:
        candidate = f"{prefix}_{uuid.uuid4().hex[:6]}"
    return candidate


def _import_podcast(
    src: _ArchiveSource,
    *,
    runtime,
    conflict: str,
    source_id: str,
    source_name: str,
) -> dict[str, Any]:
    from h3_app.podcast import schema as podcast_schema

    raw_record = json.loads(src.read_bytes("project.json"))
    if not isinstance(raw_record, dict) or not isinstance(raw_record.get("project"), dict):
        raise H3Error("Invalid Podcast project archive metadata.")

    raw_project = copy.deepcopy(raw_record["project"])
    orig_id = str(raw_record.get("project_id") or raw_project.get("project_id") or source_id).strip()
    raw_project["project_id"] = orig_id
    normalized = podcast_schema.normalize_project(raw_project)
    orig_id = normalized["project_id"]
    orig_title = str(raw_record.get("title") or normalized.get("title") or source_name or orig_id).strip() or orig_id

    st = podcast_schema.PodcastStore.for_runtime(runtime)
    with st._lock:
        existing_list = st.list_projects()
        existing_ids = {str(item["project_id"]) for item in existing_list}
        existing_titles = {str(item["title"]) for item in existing_list}
        existing = next((item for item in existing_list if item["project_id"] == orig_id), None)
        if existing is None:
            existing = next((item for item in existing_list if item["title"] == orig_title), None)

        if existing is not None:
            if conflict == "skip":
                return _transfer_result(
                    "podcast",
                    orig_id,
                    orig_title,
                    str(existing["project_id"]),
                    str(existing["title"]),
                    "skipped",
                )
            if conflict == "overwrite":
                from h3_app.take_cleanup import ensure_project_idle

                target_id = str(existing["project_id"])
                ensure_project_idle("podcast", target_id)
                target_title = orig_title
                status = "overwritten"
            else:
                target_id = _new_podcast_id(orig_id, existing_ids)
                target_title = _unique_name(orig_title, existing_titles)
                status = "renamed"
        else:
            target_id = orig_id
            if conflict == "rename" and orig_title in existing_titles:
                target_title = _unique_name(orig_title, existing_titles)
                status = "renamed"
            else:
                target_title = orig_title
                status = "imported"

        _restore_referenced_speakers(raw_record.get("referenced_speakers") or [], src, runtime)

        target_folder = st.project_dir(target_id)
        if target_folder != _contained_path(st.root, target_folder):
            raise H3Error("Unsafe Podcast project directory.")
        scenes_final = _contained_path(target_folder, target_folder / "scenes")
        music_final = _contained_path(target_folder, target_folder / "music")

        normalized["project_id"] = target_id
        normalized["title"] = target_title
        normalized["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        normalized = podcast_schema.normalize_project(normalized)

        with _StagingTransaction() as tx:
            folder_is_new = not target_folder.exists()
            if folder_is_new:
                tx.track_created_dir(target_folder)

            _work_scenes, extracted_scenes = src.stage_prefix(
                tx, "scenes", scenes_final, direct_into_new_dir=folder_is_new
            )
            _work_music, extracted_music = src.stage_prefix(
                tx, "music", music_final, direct_into_new_dir=folder_is_new
            )

            project_json_dest = _contained_path(target_folder, target_folder / "podcast_project.json")
            project_json_text = json.dumps(normalized, ensure_ascii=False, indent=2)
            if folder_is_new:
                target_folder.mkdir(parents=True, exist_ok=True)
                write_json_atomic(project_json_dest, normalized)
            else:
                staged_json = tx.stage_file(project_json_dest)
                staged_json.write_text(project_json_text, encoding="utf-8")
                # Also prune obsolete stems, stale `export/` mixdowns, and stale `.mp3_cache/`.
                _schedule_obsolete_deletes(
                    tx,
                    target_folder,
                    {project_json_dest} | set(extracted_scenes.values()) | set(extracted_music.values()),
                )
            tx.commit()

    return _transfer_result("podcast", orig_id, orig_title, target_id, target_title, status, src=src, tx=tx)
