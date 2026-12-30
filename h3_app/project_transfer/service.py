"""Orchestration entry points for building export plans and exporting/importing archives."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable
import zipfile

from h3_app.errors import H3Error

from .archive import (
    _ArchiveSource,
    _DirectMedia,
    _ExportPlan,
    _is_sha256_hex,
    _validate_archive,
    _write_planned_archive,
)
from .constants import (
    CONFLICT_MODES,
    PROJECT_KINDS,
    TRANSFER_SCHEMA_VERSION,
    _MAX_METADATA_BYTES,
    PROJECT_TRANSFER_LOCK,
    normalize_storyboard_takes,
)
from .avatar import export_avatar, import_avatar
from .dubbing import _export_dubbing, _import_dubbing
from .podcast import _export_podcast, _import_podcast
from .remake import _export_remake, _import_remake
from .soundstage import _export_soundstage, _import_soundstage
from .storyboard import _export_storyboard, _import_storyboard
from .virtual_host import _export_virtual_host, _import_virtual_host

def build_project_export_plan(
    kind: str,
    project_id: str,
    *,
    store,
    runtime,
    compute_digests: bool = False,
    storyboard_takes: str = "all",
) -> _ExportPlan:
    """Build a project's deterministic virtual archive layout, optionally hashing its entries."""
    if kind not in PROJECT_KINDS:
        raise H3Error(f"Unsupported project kind: {kind!r}")
    takes_mode = normalize_storyboard_takes(storyboard_takes)
    plan = _ExportPlan(kind, project_id)
    plan.storyboard_takes = takes_mode if kind == "storyboard" else "all"
    with PROJECT_TRANSFER_LOCK:
        if kind == "soundstage":
            if store is None:
                raise H3Error("Workspace store is unavailable.")
            plan.display_name = _export_soundstage(plan, project_id, store=store, runtime=runtime)
        elif kind == "storyboard":
            if store is None:
                raise H3Error("Workspace store is unavailable.")
            plan.display_name = _export_storyboard(
                plan, project_id, store=store, runtime=runtime, storyboard_takes=takes_mode
            )
        elif kind == "dubbing":
            plan.display_name = _export_dubbing(plan, project_id, runtime=runtime)
        elif kind == "avatar":
            plan.display_name = export_avatar(plan, project_id, store=store, runtime=runtime)
        elif kind == "podcast":
            plan.display_name = _export_podcast(plan, project_id, runtime=runtime)
        elif kind == "virtual_host":
            plan.display_name = _export_virtual_host(plan, project_id, runtime=runtime)
        else:
            plan.display_name = _export_remake(plan, project_id, runtime=runtime)
    if compute_digests:
        plan.populate_digests()
    return plan


def export_project_archive(
    kind: str,
    project_id: str,
    destination: Path,
    *,
    store,
    runtime,
    storyboard_takes: str = "all",
    plan: _ExportPlan | None = None,
    direct: _DirectMedia | None = None,
    on_progress: Callable[[str, int, int, int, int], None] | None = None,
) -> Path:
    """Export one project and all of its media, sidecars, and presets into a portable zip archive."""
    if plan is None:
        if on_progress is not None:
            on_progress("scanning", 0, 0, 0, 0)
        plan = build_project_export_plan(
            kind, project_id, store=store, runtime=runtime, compute_digests=False, storyboard_takes=storyboard_takes
        )
    return _write_planned_archive(plan, destination, direct=direct, on_progress=on_progress)


def export_project_delta_archive(
    kind: str,
    project_id: str,
    destination: Path,
    *,
    store,
    runtime,
    known_digests: Iterable[str] = (),
    plan: _ExportPlan | None = None,
    storyboard_takes: str = "all",
    direct: _DirectMedia | None = None,
    on_progress: Callable[[str, int, int, int, int], None] | None = None,
) -> Path:
    """Export an incremental delta archive omitting content assets already present in ``known_digests``."""
    if plan is None:
        plan = build_project_export_plan(
            kind, project_id, store=store, runtime=runtime, compute_digests=True, storyboard_takes=storyboard_takes
        )
    elif not plan.portable_digest:
        plan.populate_digests()

    known = {str(d).lower() for d in known_digests if _is_sha256_hex(str(d).lower())}
    return _write_planned_archive(plan, destination, delta=True, known_digests=known, direct=direct, on_progress=on_progress)


def _read_manifest(archive: zipfile.ZipFile) -> dict[str, Any]:
    """Validate the archive and its schema before selecting a project importer."""
    _validate_archive(archive)
    try:
        if archive.getinfo("manifest.json").file_size > _MAX_METADATA_BYTES:
            raise H3Error("Archive manifest is too large.")
        manifest = json.loads(archive.read("manifest.json"))
    except (KeyError, ValueError) as exc:
        raise H3Error("Invalid project archive: missing manifest.json.") from exc
    if not isinstance(manifest, dict):
        raise H3Error("Invalid project archive manifest.")
    try:
        version = int(manifest.get("schema_version") or 0)
    except (TypeError, ValueError, OverflowError) as exc:
        raise H3Error("Invalid project archive schema version.") from exc
    if version <= 0 or version > TRANSFER_SCHEMA_VERSION:
        raise H3Error(f"Project archive schema version {version} requires a newer Prism version.")
    kind = str(manifest.get("kind") or "")
    if kind not in PROJECT_KINDS:
        raise H3Error(f"Unsupported project kind in archive: {kind!r}")
    return manifest


def import_project_archive(
    archive_path: Path,
    *,
    store,
    runtime,
    conflict: str = "rename",
    owner: str = "imported",
    deferred_media: list[tuple[Path, dict[str, Any] | None]] | None = None,
    local_files: dict[str, list[Path]] | None = None,
    expected_local_digest: str | None = None,
    direct_paths: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Validate and import a full or incremental delta project archive into the local store and runtime."""
    if conflict not in CONFLICT_MODES:
        raise H3Error(f"Unsupported conflict mode: {conflict!r}")
    archive_path = Path(archive_path)
    if not archive_path.is_file():
        raise H3Error("Project archive file was not found.")
    with PROJECT_TRANSFER_LOCK, zipfile.ZipFile(archive_path, "r") as archive:
        manifest = _read_manifest(archive)
        kind = manifest["kind"]
        source_id = str(manifest.get("id") or "")
        source_name = str(manifest.get("name") or source_id)
        if expected_local_digest is not None:
            from .catalog import inspect_local_project_for_delta

            if conflict != "overwrite" or not manifest.get("delta"):
                raise H3Error("An incremental push requires an overwrite archive.")
            target = inspect_local_project_for_delta(
                kind, source_id, source_name, store=store, runtime=runtime,
                storyboard_takes=manifest.get("storyboard_takes"),
            )
            if target is None or target.portable_digest != expected_local_digest:
                raise H3Error("The destination project changed during transfer. Retry the push.")
            local_files = target.files_by_sha256
        src = _ArchiveSource(archive, manifest, local_files=local_files, archive_path=archive_path,
                             direct_paths=direct_paths)
        if kind == "soundstage":
            if store is None:
                raise H3Error("Workspace store is unavailable.")
            return _import_soundstage(
                src,
                store=store,
                runtime=runtime,
                conflict=conflict,
                source_id=source_id,
                source_name=source_name,
                deferred_media=deferred_media,
            )
        if kind == "storyboard":
            if store is None:
                raise H3Error("Workspace store is unavailable.")
            return _import_storyboard(
                src,
                store=store,
                runtime=runtime,
                conflict=conflict,
                owner=owner,
                source_id=source_id,
                source_name=source_name,
                manifest=manifest,
            )
        if kind == "dubbing":
            from h3_app.dubbing import projects, session
            with projects.project_lock(), session.session_lock():
                return _import_dubbing(
                    src,
                    store=store,
                    runtime=runtime,
                    conflict=conflict,
                    source_id=source_id,
                    source_name=source_name,
                    deferred_media=deferred_media,
                )
        if kind == "avatar":
            return import_avatar(
                src, store=store, runtime=runtime, conflict=conflict, owner=owner,
                source_id=source_id, source_name=source_name,
            )
        if kind == "podcast":
            return _import_podcast(
                src,
                runtime=runtime,
                conflict=conflict,
                source_id=source_id,
                source_name=source_name,
            )
        if kind == "virtual_host":
            return _import_virtual_host(
                src,
                runtime=runtime,
                conflict=conflict,
                source_id=source_id,
                source_name=source_name,
            )
        from h3_app.remake import project
        with project.project_lock():
            return _import_remake(
                src,
                runtime=runtime,
                conflict=conflict,
                owner=owner,
                source_id=source_id,
                source_name=source_name,
            )
