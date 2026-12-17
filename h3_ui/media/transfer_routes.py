"""Cross-server media transfer and read-only browse routes (`/api/media/transfer/*`).

Mounted on Studio, Workshop, and the private Tailscale Workshop app alongside
`/api/projects/transfer/*` so any instance can browse another instance's media
read-only or push/pull media batches over either an endpoint URL or Tailscale.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, Callable
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from h3_app import gallery_store
from h3_app.errors import H3Error
from h3_app.layered_images import layer_project_path
from h3_app.media_catalog import MediaCatalog
from h3_app.project_transfer.constants import TRANSFER_HEADER
from h3_app.provenance import read_snapshot, write_snapshot
from h3_gpu import is_cpu_only

from ..library_tools import lineage_steps
from ..page_routes import file_response, file_version
from .metadata import structured_metadata
from .state import (
    ALL_KIND,
    EXTENSIONS,
    KINDS,
    PAGE_SIZE,
    SORTS,
    VIEW_KINDS,
    infer_mode,
)

MEDIA_TRANSFER_PREFIX = "/api/media/transfer"
MEDIA_TRANSFER_SCHEMA_VERSION = 1
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _managed_media_path(raw_path: str, mode: str, runtime) -> tuple[Path, str]:
    concrete = infer_mode(raw_path) if mode == ALL_KIND else mode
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
        raise H3Error("This media item is unavailable on the remote server.") from exc
    resolved = Path(raw_path)
    if not resolved.is_file():
        raise H3Error("This media item is unavailable on the remote server.")
    return resolved, concrete


def _asset_row(store, path: Path) -> dict[str, Any] | None:
    with store.connect() as db:
        row = db.execute(
            "SELECT a.*, COALESCE(n.tags, '[]') AS tags, COALESCE(n.favorite,0) AS favorite "
            "FROM assets a LEFT JOIN annotations n ON n.asset_id=a.id WHERE a.path=?",
            (str(path.resolve()),),
        ).fetchone()
    return dict(row) if row else None


def _roots_of(runtime) -> tuple[Path, Path]:
    return (Path(runtime.output_dir).resolve(), Path(runtime.outputs_dir).resolve())


def _safe_import_name(original_name: str, suffix: str) -> str:
    stem = Path(original_name or "media").stem
    cleaned = _SAFE_STEM_RE.sub("_", stem).strip("._-")[:64] or "media"
    return f"{cleaned}_{uuid.uuid4().hex[:8]}{suffix}"


def install_media_transfer_routes(
    app: FastAPI,
    *,
    store,
    runtime_config: Callable[[], Any],
    on_imported: Callable[[], None] | None = None,
    private_workshop: bool = False,
) -> None:
    """Mount `/api/media/transfer/{info,items,item,thumb,file,snapshot,import}`."""

    @app.get(f"{MEDIA_TRANSFER_PREFIX}/info", include_in_schema=False)
    def media_transfer_info():
        runtime = runtime_config()
        counts, _engines = store.catalog_summary(roots=_roots_of(runtime))
        return JSONResponse(
            {
                "app": "Prism Workshop" if is_cpu_only() else "Prism Studio",
                "schema_version": MEDIA_TRANSFER_SCHEMA_VERSION,
                "push": True,
                "kinds": list(VIEW_KINDS),
                "counts": {kind: counts.get(kind, 0) for kind in KINDS},
                **({"private_workshop": True} if private_workshop else {}),
            },
            headers={TRANSFER_HEADER: "1"},
        )

    @app.get(f"{MEDIA_TRANSFER_PREFIX}/items", include_in_schema=False)
    def media_transfer_items(
        mode: str = ALL_KIND,
        query: str = "",
        favorite: bool = False,
        engine: str = "",
        sort: str = "newest",
        limit: int = PAGE_SIZE,
    ):
        if mode not in VIEW_KINDS:
            raise HTTPException(
                status_code=400,
                detail="Choose All, Video, Image or Audio.",
                headers={TRANSFER_HEADER: "1"},
            )
        runtime = runtime_config()
        roots = _roots_of(runtime)
        counts_map, engines_map = store.catalog_summary(roots=roots)
        if mode == ALL_KIND:
            engine_choices = sorted({eng for kind in KINDS for eng in engines_map.get(kind, [])})
        else:
            engine_choices = list(engines_map.get(mode, []))
        active_engine = engine if engine in engine_choices else ""
        bounded_limit = max(1, min(int(limit), 2000))
        active_sort = sort if sort in {value for _label, value in SORTS} else "newest"

        rows, total = store.catalog_page(
            kind=None if mode == ALL_KIND else mode,
            query=str(query or "").strip(),
            favorite=bool(favorite),
            limit=bounded_limit,
            roots=roots,
            engine=active_engine,
            sort=active_sort,
        )
        thumb_root = Path(runtime.gallery_thumbnails_dir)
        items: list[dict[str, Any]] = []
        for row in rows:
            resolved = Path(row["path"])
            item_mode = str(row.get("kind") or infer_mode(resolved) or "Video")
            meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            media_meta = meta.get("_media") if isinstance(meta.get("_media"), dict) else {}
            thumb_name = str(media_meta.get("thumbnail") or "")
            if thumb_name and Path(thumb_name).name != thumb_name:
                thumb_name = ""
            thumb_ver = ""
            if thumb_name:
                thumb_file = thumb_root / thumb_name
                if thumb_file.is_file():
                    thumb_ver = file_version(thumb_file)
            is_layered = False
            if item_mode == "Image":
                try:
                    proj = layer_project_path(resolved.resolve())
                    is_layered = proj.is_file() and not proj.is_symlink()
                except OSError:
                    is_layered = False
            raw_tags = row.get("tags")
            parsed_tags = list(raw_tags) if isinstance(raw_tags, list) else []
            caption = str(media_meta.get("caption") or f"{item_mode} · {resolved.name}")
            items.append({
                "path": str(resolved),
                "mode": item_mode,
                "name": resolved.name,
                "caption": caption,
                "favorite": bool(row.get("favorite")),
                "asset_id": row.get("id"),
                "engine": str(media_meta.get("family") or meta.get("family") or ""),
                "tags": [str(tag).strip() for tag in parsed_tags if str(tag).strip()],
                "layered": is_layered,
                "svg": item_mode == "Image" and resolved.suffix.lower() == ".svg",
                "thumb_name": thumb_name,
                "thumb_v": thumb_ver,
                "size": int(media_meta.get("size") or 0),
                "mtime_ns": int(media_meta.get("mtime_ns") or 0),
            })

        noun = {"All": "media items", "Video": "videos", "Image": "images", "Audio": "audio files"}[mode]
        status = f"{total} matching remote {noun} · {len(items)} shown"
        return JSONResponse(
            {
                "items": items,
                "total": total,
                "more": total > len(items),
                "status": status,
                "counts": {kind: counts_map.get(kind, 0) for kind in KINDS},
                "engines": engine_choices,
                "engine": active_engine,
            },
            headers={TRANSFER_HEADER: "1"},
        )

    @app.get(f"{MEDIA_TRANSFER_PREFIX}/item", include_in_schema=False)
    def media_transfer_item(mode: str, path: str):
        runtime = runtime_config()
        try:
            file, concrete = _managed_media_path(path, mode, runtime)
        except H3Error as exc:
            raise HTTPException(status_code=404, detail=str(exc), headers={TRANSFER_HEADER: "1"}) from exc
        row = _asset_row(store, file)
        if row is not None:
            file = Path(row["path"])
        snapshot = read_snapshot(file)
        found: dict[str, Any] = {
            "path": str(file),
            "name": file.name,
            "mode": concrete,
            "settings": json.dumps(snapshot, indent=2, ensure_ascii=False)
            if snapshot
            else "Settings unavailable for this output.",
            "asset_id": None,
            "tags": "",
            "favorite": False,
            "lineage": [],
            "identity": None,
            "views": {"soundstage": "", "dub": "", "stage": "", "switch": False},
            "remote": True,
        }
        metadata: dict[str, Any] = {}
        if row is not None:
            metadata = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else dict(row["metadata"] or {})
            sources, copies = store.asset_lineage(row["id"])
            known_targets: dict[str, tuple[str, str]] = {}
            for candidate_path, _ in [*sources, *copies]:
                candidate = Path(candidate_path)
                cand_mode = infer_mode(candidate)
                if cand_mode is None:
                    continue
                try:
                    valid, _ = _managed_media_path(str(candidate), cand_mode, runtime)
                    known_targets[valid.name] = (str(valid), cand_mode)
                except H3Error:
                    continue
            lineage_items = []
            for name, note, current in lineage_steps(row["path"], metadata, sources, copies):
                step_entry: dict[str, Any] = {"name": name, "note": note, "current": current}
                if not current and name in known_targets:
                    step_entry["target_path"], step_entry["target_mode"] = known_targets[name]
                lineage_items.append(step_entry)
            tags_list = json.loads(row["tags"]) if isinstance(row["tags"], str) else list(row["tags"] or ())
            found.update(
                asset_id=row["id"],
                tags=", ".join(tags_list),
                favorite=bool(row["favorite"]),
                lineage=lineage_items,
                identity=json.dumps(
                    {
                        "asset_id": row["id"],
                        "filename": file.name,
                        "settings_and_lineage": {k: v for k, v in metadata.items() if k != "_media"},
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
            )
        if concrete == "Image" and file.suffix.lower() == ".svg":
            found["svg"] = True
        project = layer_project_path(file.resolve())
        is_layered = concrete == "Image" and project.is_file() and not project.is_symlink()
        if is_layered:
            found["layered"] = True
        prompt, parameters, item_summary = structured_metadata(
            file, concrete, snapshot, metadata, layered=is_layered
        )
        found["prompt"] = prompt
        found["parameters"] = parameters
        found["summary"] = item_summary
        return JSONResponse(found, headers={TRANSFER_HEADER: "1"})

    @app.get(f"{MEDIA_TRANSFER_PREFIX}/thumb", include_in_schema=False)
    def media_transfer_thumb(request: Request, name: str):
        if not name or Path(name).name != name:
            raise HTTPException(status_code=404, detail="Thumbnail not found", headers={TRANSFER_HEADER: "1"})
        runtime = runtime_config()
        thumb_path = (Path(runtime.gallery_thumbnails_dir) / name).resolve()
        thumb_root = Path(runtime.gallery_thumbnails_dir).resolve()
        if not thumb_path.is_relative_to(thumb_root) or not thumb_path.is_file():
            raise HTTPException(status_code=404, detail="Thumbnail not found", headers={TRANSFER_HEADER: "1"})
        return file_response(
            thumb_path,
            request=request,
            version=file_version(thumb_path),
            unversioned_cache="private, max-age=3600",
            headers={TRANSFER_HEADER: "1"},
        )

    @app.get(f"{MEDIA_TRANSFER_PREFIX}/file", include_in_schema=False)
    def media_transfer_file(request: Request, mode: str, path: str, download: bool = False):
        runtime = runtime_config()
        try:
            file, _concrete = _managed_media_path(path, mode, runtime)
        except H3Error as exc:
            raise HTTPException(status_code=404, detail=str(exc), headers={TRANSFER_HEADER: "1"}) from exc
        extra_headers: dict[str, str] = {TRANSFER_HEADER: "1"}
        if file.suffix.lower() == ".svg" and not download:
            extra_headers["Content-Security-Policy"] = "sandbox"
        return file_response(
            file,
            request=request,
            filename=file.name if download else None,
            version=file_version(file),
            unversioned_cache="private, max-age=3600",
            headers=extra_headers,
        )

    @app.get(f"{MEDIA_TRANSFER_PREFIX}/snapshot", include_in_schema=False)
    def media_transfer_snapshot(mode: str, path: str):
        runtime = runtime_config()
        try:
            file, _concrete = _managed_media_path(path, mode, runtime)
        except H3Error as exc:
            raise HTTPException(status_code=404, detail=str(exc), headers={TRANSFER_HEADER: "1"}) from exc
        row = _asset_row(store, file)
        tags_list: list[str] = []
        favorite = False
        if row is not None:
            raw_tags = row.get("tags")
            try:
                tags_list = json.loads(raw_tags) if isinstance(raw_tags, str) else list(raw_tags or ())
            except ValueError:
                tags_list = []
            favorite = bool(row.get("favorite"))
        return JSONResponse(
            {
                "snapshot": read_snapshot(file),
                "tags": [str(t).strip() for t in tags_list if str(t).strip()],
                "favorite": favorite,
            },
            headers={TRANSFER_HEADER: "1"},
        )

    @app.post(f"{MEDIA_TRANSFER_PREFIX}/import", include_in_schema=False)
    def media_transfer_import(
        file: UploadFile = File(...),
        filename: str = Form(""),
        mode: str = Form(""),
        tags: str = Form(""),
        favorite: str = Form("0"),
        snapshot_json: str = Form(""),
    ):
        original_name = Path(filename or file.filename or "").name
        suffix = Path(original_name).suffix.lower()
        concrete = infer_mode(original_name)
        if mode in KINDS and suffix in EXTENSIONS[mode]:
            concrete = mode
        if concrete is None:
            raise HTTPException(
                status_code=400,
                detail=f"{original_name or 'This file'} is not a supported video, image, or audio file.",
                headers={TRANSFER_HEADER: "1"},
            )
        runtime = runtime_config()
        destination_dir = Path(runtime.outputs_dir) / "imports"
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / _safe_import_name(original_name, suffix)
        try:
            with destination.open("wb") as handle:
                shutil.copyfileobj(file.file, handle, length=1024 * 1024)
        except OSError as exc:
            destination.unlink(missing_ok=True)
            raise HTTPException(
                status_code=500,
                detail=f"Could not save imported media: {exc}",
                headers={TRANSFER_HEADER: "1"},
            ) from exc

        snapshot_payload: dict[str, Any] = {}
        if snapshot_json.strip():
            try:
                parsed = json.loads(snapshot_json)
                if isinstance(parsed, dict):
                    snapshot_payload = {
                        k: v for k, v in parsed.items()
                        if k not in {"asset_id", "output", "source_asset_ids"}
                    }
            except ValueError:
                snapshot_payload = {}

        if snapshot_payload:
            try:
                write_snapshot(destination, snapshot_payload, record_job=False)
            except OSError:
                pass

        try:
            catalog = MediaCatalog(store, lambda: runtime)
            catalog.register(destination, snapshot_payload)
        except OSError:
            pass

        parsed_tags = [t.strip() for t in str(tags or "").split(",") if t.strip()]
        fav_flag = str(favorite or "").strip().lower() in {"1", "true", "yes", "on"}
        if parsed_tags or fav_flag:
            row = _asset_row(store, destination)
            if row is not None:
                store.annotate(row["id"], tags=parsed_tags, favorite=fav_flag)

        if on_imported is not None:
            try:
                on_imported()
            except Exception:
                pass

        return JSONResponse(
            {
                "ok": True,
                "name": destination.name,
                "mode": concrete,
                "path": str(destination),
                "status": f"Imported {original_name}",
            },
            headers={TRANSFER_HEADER: "1"},
        )
