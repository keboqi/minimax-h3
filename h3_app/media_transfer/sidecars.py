"""Managed media path validation, sidecar packaging, atomic import, and safe deletion."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import threading
from typing import Any, Mapping, Sequence
import uuid

from h3_app import gallery_store, media_review
from h3_app.errors import H3Error
from h3_app.jobs import JOBS
from h3_app.layered_images import layer_project_path, project_lock
from h3_app.media_catalog import MediaCatalog
from h3_app.provenance import read_score, read_snapshot, score_path, snapshot_path, write_score, write_snapshot

from .constants import (
    ALL_KIND,
    EXTENSIONS,
    KINDS,
    STRIPPED_SNAPSHOT_KEYS,
    infer_media_kind,
    normalize_conflict_mode,
    normalize_sha256,
    safe_import_name,
)
from .digests import file_sha256, find_matching_assets, record_asset_sha256, remember_file_sha256

_INSTALL_LOCK = threading.RLock()


def runtime_roots(runtime) -> tuple[Path, Path]:
    return (Path(runtime.output_dir).resolve(), Path(runtime.outputs_dir).resolve())


def managed_media_path(raw_path: str, mode: str, runtime) -> tuple[Path, str]:
    """Resolve and validate ``raw_path`` inside managed output roots for ``mode``."""
    concrete = infer_media_kind(raw_path) if mode == ALL_KIND else mode
    if concrete not in KINDS:
        raise H3Error("Choose Video, Image or Audio.")
    if not raw_path:
        raise H3Error("Specify a media path.")
    validator = {
        "Video": gallery_store.video_download_path,
        "Image": gallery_store.image_download_path,
        "Audio": gallery_store.audio_download_path,
    }[concrete]
    try:
        validator(raw_path, runtime=runtime)
    except (H3Error, OSError, ValueError) as exc:
        raise H3Error("This media item is unavailable on the server.") from exc
    resolved = Path(raw_path)
    if not resolved.is_file():
        raise H3Error("This media item is unavailable on the server.")
    return resolved, concrete


def asset_row_for_path(store, path: Path) -> dict[str, Any] | None:
    if store is None:
        return None
    with store.connect() as db:
        row = db.execute(
            "SELECT a.*, COALESCE(n.tags, '[]') AS tags, COALESCE(n.favorite,0) AS favorite "
            "FROM assets a LEFT JOIN annotations n ON n.asset_id=a.id WHERE a.path=?",
            (str(path.resolve()),),
        ).fetchone()
    return dict(row) if row else None


def parse_tags(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(t).strip() for t in raw if str(t).strip()]
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [str(t).strip() for t in parsed if str(t).strip()]
            except ValueError:
                pass
        return [part.strip() for part in text.split(",") if part.strip()]
    return []


def strip_local_snapshot_fields(snapshot: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(snapshot, Mapping):
        return {}
    return {k: v for k, v in snapshot.items() if k not in STRIPPED_SNAPSHOT_KEYS}


def read_sidecar_bundle(path: Path, store=None) -> dict[str, Any]:
    """Read portable metadata sidecars (snapshot, review, score, tags, favorite, layered flag)."""
    resolved = path.resolve()
    snapshot = strip_local_snapshot_fields(read_snapshot(resolved))
    review_data: dict[str, Any] | None = None
    rev_file = media_review.review_path(resolved)
    if rev_file.is_file():
        try:
            parsed = json.loads(rev_file.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                review_data = parsed
        except (OSError, ValueError):
            review_data = None
    score_text = read_score(resolved)
    ora_file = layer_project_path(resolved)
    has_ora = ora_file.is_file() and not ora_file.is_symlink()
    tags: list[str] = []
    favorite = False
    row = asset_row_for_path(store, resolved)
    if row is not None:
        tags = parse_tags(row.get("tags"))
        favorite = bool(row.get("favorite"))
    return {
        "snapshot": snapshot,
        "review": review_data,
        "score": score_text,
        "tags": tags,
        "favorite": favorite,
        "layered": has_ora,
        "ora_size": ora_file.stat().st_size if has_ora else 0,
    }


def write_review_sidecar(path: Path, review_data: Mapping[str, Any] | None) -> None:
    if not isinstance(review_data, Mapping) or not review_data:
        return
    dest = media_review.review_path(path)
    tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(dict(review_data), indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, dest)
    except OSError:
        tmp.unlink(missing_ok=True)


def apply_sidecars_and_annotations(
    destination: Path,
    *,
    store,
    runtime,
    sha256: str = "",
    snapshot: Mapping[str, Any] | None = None,
    review: Mapping[str, Any] | None = None,
    score: str = "",
    tags: Sequence[str] = (),
    favorite: bool | None = None,
    merge_annotations: bool = False,
) -> dict[str, Any] | None:
    """Write sidecar files, register once in MediaCatalog, persist digest, and apply annotations."""
    clean_snap = strip_local_snapshot_fields(snapshot)
    if clean_snap:
        try:
            write_snapshot(destination, clean_snap, record_job=False)
        except OSError:
            pass
    if review:
        write_review_sidecar(destination, review)
    if score:
        try:
            write_score(destination, score)
        except OSError:
            pass

    if runtime is not None and store is not None:
        try:
            catalog = MediaCatalog(store, lambda: runtime)
            catalog.register(destination, clean_snap)
        except OSError:
            pass

    if sha256 and store is not None:
        record_asset_sha256(store, destination, sha256)

    clean_tags = [str(t).strip() for t in tags if str(t).strip()]
    if store is not None and (clean_tags or favorite is not None):
        row = asset_row_for_path(store, destination)
        if row is not None:
            if merge_annotations:
                existing_tags = parse_tags(row.get("tags"))
                final_tags = list(dict.fromkeys([*existing_tags, *clean_tags]))
                final_fav = bool(row.get("favorite")) or bool(favorite)
            else:
                final_tags = clean_tags if clean_tags or not merge_annotations else parse_tags(row.get("tags"))
                final_fav = bool(row.get("favorite")) if favorite is None else bool(favorite)
            store.annotate(row["id"], tags=final_tags, favorite=final_fav)
            return asset_row_for_path(store, destination)
    return asset_row_for_path(store, destination)


def _atomic_move_or_copy(source: Path, destination: Path) -> None:
    """Atomically install ``source`` to ``destination`` (zero-copy rename on same filesystem)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f".{destination.name}.{uuid.uuid4().hex[:8]}.partial")
    try:
        try:
            os.replace(source, partial)
        except OSError:
            shutil.copyfile(source, partial)
            source.unlink(missing_ok=True)
        os.replace(partial, destination)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def install_imported_media(
    staged_file: Path,
    *,
    original_name: str,
    mode: str = "",
    runtime,
    store,
    expected_sha256: str = "",
    snapshot: Mapping[str, Any] | None = None,
    review: Mapping[str, Any] | None = None,
    score: str = "",
    staged_ora: Path | None = None,
    tags: Sequence[str] = (),
    favorite: bool | None = None,
    conflict: str = "rename",
) -> dict[str, Any]:
    """Verify, deduplicate, atomically install, register, and annotate an imported media file."""
    policy = normalize_conflict_mode(conflict, default="rename")
    clean_name = Path(original_name or staged_file.name or "").name
    suffix = Path(clean_name).suffix.lower()
    concrete = infer_media_kind(clean_name)
    if mode in KINDS and suffix in EXTENSIONS[mode]:
        concrete = mode
    if concrete is None:
        raise H3Error(f"{clean_name or 'This file'} is not a supported video, image, or audio file.")

    actual_sha = file_sha256(staged_file)
    expected = normalize_sha256(expected_sha256)
    if expected and actual_sha != expected:
        raise H3Error(f"Transfer integrity check failed for {clean_name} (SHA-256 mismatch).")

    file_size = staged_file.stat().st_size
    roots = runtime_roots(runtime)

    with _INSTALL_LOCK:
        existing = None
        if policy in {"skip", "overwrite"} and store is not None:
            matches = find_matching_assets(
                store, roots, [{"sha256": actual_sha, "size": file_size, "name": clean_name, "mode": concrete}]
            )
            existing = matches.get(actual_sha)

        if existing is not None and policy == "skip":
            staged_file.unlink(missing_ok=True)
            if staged_ora is not None:
                staged_ora.unlink(missing_ok=True)
            return {
                "ok": True,
                "outcome": "skipped",
                "name": existing["name"],
                "mode": existing["mode"],
                "path": existing["path"],
                "sha256": actual_sha,
                "status": f"Skipped {clean_name} (already in library)",
            }

        if existing is not None and policy == "overwrite":
            dest = Path(existing["path"])
            staged_file.unlink(missing_ok=True)
            if staged_ora is not None and staged_ora.is_file() and concrete == "Image":
                with project_lock:
                    _atomic_move_or_copy(staged_ora, layer_project_path(dest.resolve()))
            apply_sidecars_and_annotations(
                dest,
                store=store,
                runtime=runtime,
                sha256=actual_sha,
                snapshot=snapshot,
                review=review,
                score=score,
                tags=tags,
                favorite=favorite,
                merge_annotations=False,
            )
            return {
                "ok": True,
                "outcome": "overwritten",
                "name": dest.name,
                "mode": concrete,
                "path": str(dest),
                "sha256": actual_sha,
                "status": f"Updated metadata for {dest.name}",
            }

        destination_dir = Path(runtime.outputs_dir) / "imports"
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / safe_import_name(clean_name, suffix)
        _atomic_move_or_copy(staged_file, destination)
        remember_file_sha256(destination, actual_sha)

        if staged_ora is not None and staged_ora.is_file() and concrete == "Image":
            with project_lock:
                _atomic_move_or_copy(staged_ora, layer_project_path(destination.resolve()))

        apply_sidecars_and_annotations(
            destination,
            store=store,
            runtime=runtime,
            sha256=actual_sha,
            snapshot=snapshot,
            review=review,
            score=score,
            tags=tags,
            favorite=favorite,
            merge_annotations=False,
        )
        return {
            "ok": True,
            "outcome": "imported",
            "name": destination.name,
            "mode": concrete,
            "path": str(destination),
            "sha256": actual_sha,
            "status": f"Imported {clean_name}",
        }


def delete_managed_media(
    store,
    runtime,
    raw_path: str,
    mode: str,
    *,
    protected_paths: frozenset[str] = frozenset(),
) -> tuple[str, str]:
    """Safely delete one managed media file, its sidecars, thumbnails, and catalog record.

    Returns ``(filename, concrete_mode)``. Raises ``H3Error`` if unmanaged or job-protected.
    """
    media, concrete = managed_media_path(raw_path, mode, runtime)
    resolved = media.resolve()
    if str(resolved) in protected_paths or JOBS.references_path(str(resolved)):
        raise H3Error(f"{media.name} is used by a queued or active job and stays protected.")

    thumbnail = {
        "Video": gallery_store.gallery_thumbnail_path,
        "Image": gallery_store.gallery_image_thumbnail_path,
        "Audio": gallery_store.gallery_audio_thumbnail_path,
    }[concrete](resolved, runtime=runtime)
    placeholder = gallery_store.gallery_placeholder_path(resolved, kind=concrete, runtime=runtime)

    with project_lock:
        resolved.unlink()
        if store is not None:
            store.forget_asset(resolved)
        gallery_store.forget_gallery_metadata(resolved)
        if concrete == "Image":
            layer_project_path(resolved).unlink(missing_ok=True)

    snapshot_path(resolved).unlink(missing_ok=True)
    score_path(resolved).unlink(missing_ok=True)
    media_review.review_path(resolved).unlink(missing_ok=True)
    thumbnail.unlink(missing_ok=True)
    placeholder.unlink(missing_ok=True)
    return resolved.name, concrete
