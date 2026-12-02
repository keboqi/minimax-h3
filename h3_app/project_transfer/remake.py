"""Remake project export and import adapter."""

from __future__ import annotations

import copy
from itertools import count
import json
from pathlib import Path, PureWindowsPath
import re
from typing import Any
import uuid

from h3_app.errors import H3Error
from h3_app.provenance import snapshot_path
from h3_models import write_json_atomic

from .archive import (
    _ArchiveSource,
    _ExportPlan,
    _StagingTransaction,
    _archive_filename,
    _contained_path,
    _iter_scandir_files,
    _schedule_obsolete_deletes,
    _transfer_result,
    _unique_name,
    _update_snapshot_file,
)

def _export_remake(plan_out: _ExportPlan, project_id: str, *, runtime) -> str:
    from h3_app.remake.project import Projects as RemakeProjects

    project = RemakeProjects(runtime.output_dir).load(None, project_id)
    if project is None:
        raise H3Error(f'Remake project "{project_id}" no longer exists.')
    project = copy.deepcopy(project)
    folder = Path(project["folder"]).resolve()
    skip_files: set[Path] = set()
    used_take_names: set[str] = set()
    extra_counter = count(1)

    for index, window in enumerate(project.get("windows") or []):
        take = window.get("take")
        if not take:
            continue
        take_path = Path(take)
        if not take_path.is_file() or take_path.is_symlink():
            window["take"] = None
            continue
        resolved = take_path.resolve()
        skip_files.add(resolved)
        snap = snapshot_path(resolved)
        if snap.is_file():
            skip_files.add(snap.resolve())
        prefix_tag = f"w{index}_"
        base_stem = resolved.stem if resolved.name.startswith(prefix_tag) else f"{prefix_tag}{resolved.stem}"
        arc_name = f"{base_stem}{resolved.suffix}"
        suffix_idx = 2
        while arc_name in used_take_names:
            arc_name = f"{base_stem}_{suffix_idx}{resolved.suffix}"
            suffix_idx += 1
        used_take_names.add(arc_name)
        plan_out.add_file(resolved, f"takes/{arc_name}")
        if snap.is_file():
            plan_out.add_file(snap, f"takes/{arc_name}.settings.json")
        window["take"] = f"takes/{arc_name}"

    if folder.is_dir():
        for path, rel in _iter_scandir_files(folder):
            if path.name == "project.json" or path.resolve() in skip_files:
                continue
            plan_out.add_file(path, f"folder/{rel}")

    def archive_folder_ref(raw: Any, default_prefix: str) -> Any:
        if not raw:
            return raw
        path = Path(str(raw))
        if not path.is_file() or path.is_symlink():
            return raw
        resolved = path.resolve()
        if resolved.is_relative_to(folder):
            return f"folder/{resolved.relative_to(folder).as_posix()}"
        arc = f"{default_prefix}/{next(extra_counter)}_{path.name}"
        plan_out.add_file(resolved, arc)
        return arc

    if project.get("source"):
        project["source"] = archive_folder_ref(project["source"], "folder")
    for window in project.get("windows") or []:
        if window.get("pictures"):
            window["pictures"] = [archive_folder_ref(pic, "folder/pictures") for pic in window["pictures"]]
        if window.get("before"):
            rewritten_before = []
            for item in window["before"]:
                if isinstance(item, dict) and item.get("path"):
                    rewritten_before.append({**item, "path": archive_folder_ref(item["path"], "folder/pictures")})
                else:
                    rewritten_before.append(None)
            window["before"] = rewritten_before
        if window.get("carried"):
            window["carried"] = archive_folder_ref(window["carried"], "folder/pictures")
        if window.get("takes"):
            active = window.get("take")
            rewritten_takes = []
            for item in window["takes"]:
                if not item:
                    continue
                if Path(str(item)).is_file() and not Path(str(item)).is_symlink():
                    resolved = Path(str(item)).resolve()
                    if resolved in skip_files and active:
                        rewritten_takes.append(active)
                    else:
                        rewritten_takes.append(archive_folder_ref(item, "folder"))
            if active and active not in rewritten_takes:
                rewritten_takes.append(active)
            window["takes"] = rewritten_takes

    cleaned = {k: v for k, v in project.items() if k not in {"folder", "updated"}}
    plan_out.writestr("project.json", json.dumps(cleaned, ensure_ascii=False, indent=2))
    return str(cleaned.get("name") or project_id)


def _missing_source_name(raw: str) -> str:
    """A safe in-folder placeholder name for a source video the archive did not include."""
    name = PureWindowsPath(raw).name  # Handles both / and \ separators.
    try:
        return _archive_filename(name)
    except H3Error:
        return "source-missing"


def _import_remake(
    src: _ArchiveSource, *, runtime, conflict: str, owner: str, source_id: str, source_name: str
) -> dict[str, Any]:
    from h3_app.remake.project import Projects as RemakeProjects

    project = json.loads(src.read_bytes("project.json"))
    orig_key = str(project.get("key") or source_id)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", orig_key):
        raise H3Error("Invalid Remake project key.")
    _archive_filename(orig_key)
    orig_name = str(project.get("name") or source_name or orig_key)

    projects = RemakeProjects(runtime.output_dir)
    existing_list = projects.list()
    existing_keys = {str(item.get("key") or "") for item in existing_list}
    existing_names = {str(item.get("name") or "") for item in existing_list}
    existing = next((item for item in existing_list if item.get("key") == orig_key), None)
    if existing is None:
        existing = next((item for item in existing_list if orig_key in item.get("aliases", ())), None)

    if existing is not None:
        if conflict == "skip":
            return _transfer_result(
                "remake", orig_key, orig_name, str(existing["key"]), str(existing.get("name") or orig_name), "skipped"
            )
        if conflict == "overwrite":
            target_key = str(existing["key"])
            target_name = orig_name
            target_owner = str(existing.get("owner") or owner)
            target_folder = Path(existing["folder"]).resolve()
            status = "overwritten"
        else:
            target_key = f"{orig_key[:12]}-{uuid.uuid4().hex[:8]}"
            while target_key in existing_keys:
                target_key = f"{orig_key[:12]}-{uuid.uuid4().hex[:8]}"
            target_name = _unique_name(orig_name, existing_names)
            target_owner = owner
            target_folder = projects.folder(target_owner, target_key).resolve()
            project.pop("aliases", None)
            status = "renamed"
    else:
        target_key = orig_key
        if conflict == "rename" and orig_name in existing_names:
            target_name = _unique_name(orig_name, existing_names)
            status = "renamed"
        else:
            target_name = orig_name
            status = "imported"
        target_owner = owner
        target_folder = projects.folder(target_owner, target_key).resolve()

    expected_folder = projects.folder(target_owner, target_key)
    if target_folder != _contained_path(Path(runtime.output_dir), expected_folder):
        raise H3Error("Unsafe Remake project directory.")
    takes_final = _contained_path(target_folder, target_folder / "takes")
    with _StagingTransaction() as tx:
        folder_is_new = not target_folder.exists()
        if folder_is_new:
            tx.track_created_dir(target_folder)

        _work_folder, extracted_folder = src.stage_prefix(
            tx, "folder", target_folder, direct_into_new_dir=folder_is_new
        )
        work_takes, extracted_takes = src.stage_prefix(
            tx, "takes", takes_final, direct_into_new_dir=folder_is_new
        )
        arc_map = {
            **{k: str(v) for k, v in extracted_folder.items()},
            **{k: str(v) for k, v in extracted_takes.items()},
        }

        for arc, staged_path in work_takes.items():
            final_path = extracted_takes[arc]
            if final_path.name.endswith(".settings.json"):
                media_name = final_path.name[: -len(".settings.json")]
                _update_snapshot_file(
                    staged_path,
                    output_name=media_name,
                    target_media=final_path.with_name(media_name),
                )

        project["key"] = target_key
        project["name"] = target_name
        project["owner"] = target_owner
        project["folder"] = str(target_folder)
        # Paths must name a file extracted from this archive; anything else (an absolute or
        # ``..`` path, or a source-server file that was not exported) never points outside the
        # project, so regenerating or deleting it cannot touch arbitrary local files.
        if project.get("source"):
            raw_source = str(project["source"])
            project["source"] = arc_map.get(raw_source) or str(
                target_folder / ".missing" / _missing_source_name(raw_source)
            )
        for window in project.get("windows") or []:
            if window.get("pictures"):
                pictures = window["pictures"] if isinstance(window["pictures"], list) else [window["pictures"]]
                window["pictures"] = [arc_map[str(pic)] for pic in pictures if str(pic) in arc_map]
            if window.get("before"):
                items = window["before"] if isinstance(window["before"], list) else []
                window["before"] = [
                    {**item, "path": arc_map[str(item["path"])]}
                    if isinstance(item, dict) and str(item.get("path") or "") in arc_map
                    else None
                    for item in items
                ]
            if window.get("carried"):
                window["carried"] = arc_map.get(str(window["carried"]))
            if window.get("take"):
                window["take"] = arc_map.get(str(window["take"]))
            if window.get("takes"):
                raw_takes = window["takes"] if isinstance(window["takes"], list) else []
                mapped = [arc_map[str(item)] for item in raw_takes if str(item) in arc_map]
                if window.get("take") and window["take"] not in mapped:
                    mapped.append(window["take"])
                window["takes"] = mapped

        project_json_dest = _contained_path(target_folder, target_folder / "project.json")
        project_json_payload = json.dumps(
            {k: v for k, v in project.items() if k not in {"folder", "updated"}}, indent=1
        )
        if folder_is_new:
            target_folder.mkdir(parents=True, exist_ok=True)
            write_json_atomic(project_json_dest, json.loads(project_json_payload))
        else:
            staged_project_json = tx.stage_file(project_json_dest)
            staged_project_json.write_text(project_json_payload, encoding="utf-8")
            _schedule_obsolete_deletes(
                tx,
                target_folder,
                {project_json_dest} | set(extracted_folder.values()) | set(extracted_takes.values()),
            )
        tx.commit()

    return _transfer_result("remake", orig_key, orig_name, target_key, target_name, status, src=src, tx=tx)
