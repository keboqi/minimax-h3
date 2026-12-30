"""Cross-server media transfer and remote library management routes (`/api/media/transfer/*`).

Mounted on Studio, Workshop, and the private Tailscale Workshop app alongside
`/api/projects/transfer/*` so any instance can browse, manage (star, tag, delete,
scan), and fast-transfer media batches over either an endpoint URL or Tailscale.
"""

from __future__ import annotations

import asyncio
import atexit
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from typing import Any, BinaryIO, Callable
import uuid

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from h3_app import gallery_store, media_review
from h3_app.errors import H3Error
from h3_app.layered_images import layer_project_path
from h3_app.media_catalog import MediaCatalog
from h3_app.media_transfer import (
    ALL_KIND,
    EXTENSIONS,
    KINDS,
    MAX_BATCH_ITEMS,
    MAX_CHECK_ITEMS,
    MAX_MEDIA_UPLOAD_BYTES,
    MAX_ORA_SIDECAR_BYTES,
    MEDIA_TRANSFER_PREFIX,
    MEDIA_TRANSFER_SCHEMA_VERSION,
    VIEW_KINDS,
    asset_row_for_path,
    asset_sha256,
    cached_file_sha256,
    delete_managed_media,
    find_matching_assets,
    infer_media_kind,
    install_imported_media,
    managed_media_path,
    normalize_conflict_mode,
    normalize_sha256,
    parse_tags,
    read_sidecar_bundle,
    runtime_roots,
)
from h3_app.media_transfer.constants import (
    IO_CHUNK_BYTES,
    MAX_ACTIVE_UPLOAD_SESSIONS,
    UPLOAD_PART_BYTES,
    UPLOAD_SESSION_TTL_SECONDS,
)
from h3_app.project_transfer.constants import TRANSFER_HEADER
from h3_app.provenance import read_snapshot
from h3_gpu import is_cpu_only

from ..asset_index import AssetIndex
from ..library_tools import lineage_steps
from ..page_routes import file_response, file_version
from .metadata import structured_metadata
from .state import PAGE_SIZE, SORTS


def _transfer_http_error(status_code: int, detail: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail=detail, headers={TRANSFER_HEADER: "1"})


def _record_interval(intervals: list[tuple[int, int]], start: int, end: int) -> list[tuple[int, int]]:
    if end <= start:
        return intervals
    merged: list[tuple[int, int]] = []
    placed = False
    cur_s, cur_e = start, end
    for iv_s, iv_e in intervals:
        if iv_e < cur_s:
            merged.append((iv_s, iv_e))
        elif cur_e < iv_s:
            if not placed:
                merged.append((cur_s, cur_e))
                placed = True
            merged.append((iv_s, iv_e))
        else:
            cur_s = min(cur_s, iv_s)
            cur_e = max(cur_e, iv_e)
    if not placed:
        merged.append((cur_s, cur_e))
    return merged


async def _receive_part_stream(request: Request, handle: BinaryIO, max_len: int) -> int:
    """Overlap network stream reads with threadpool disk writes."""
    def write_buf(buf: bytearray) -> None:
        view = memoryview(buf)
        while view:
            n = handle.write(view)
            if not n:
                raise OSError("Could not write upload part.")
            view = view[n:]

    received = 0
    buf = bytearray()
    pending = None
    try:
        async for chunk in request.stream():
            received += len(chunk)
            if received > max_len:
                raise _transfer_http_error(413, "Upload part exceeds declared media size.")
            buf.extend(chunk)
            if len(buf) >= IO_CHUNK_BYTES:
                if pending is not None:
                    await asyncio.shield(pending)
                pending = asyncio.create_task(run_in_threadpool(write_buf, buf))
                buf = bytearray()
        if pending is not None:
            await asyncio.shield(pending)
        if buf:
            pending = asyncio.create_task(run_in_threadpool(write_buf, buf))
            await asyncio.shield(pending)
    finally:
        if pending is not None and not pending.done():
            await pending
    return received


@dataclass
class _MediaUploadSession:
    upload_id: str
    directory: tempfile.TemporaryDirectory
    media_path: Path
    ora_path: Path | None
    filename: str
    mode: str
    size: int
    ora_size: int
    expected_sha256: str
    conflict: str
    updated_at: float
    media_intervals: list[tuple[int, int]] = field(default_factory=list)
    ora_intervals: list[tuple[int, int]] = field(default_factory=list)
    active_writers: int = 0
    aborted: bool = False


def _total_catalog_bytes(store, roots: tuple[Path, Path]) -> int:
    prefixes = tuple(str(root) + os.sep for root in roots)
    where = (
        "FROM assets a JOIN media_catalog c ON c.asset_id=a.id WHERE a.available=1 "
        "AND (" + " OR ".join("substr(a.path,1,?)=?" for _ in prefixes) + ")"
    )
    params = tuple(val for prefix in prefixes for val in (len(prefix), prefix))
    try:
        with store.connect() as db:
            row = db.execute(
                "SELECT COALESCE(SUM(CAST(json_extract(a.metadata, '$._media.size') AS INTEGER)), 0) " + where,
                params,
            ).fetchone()
        return int(row[0] or 0) if row is not None else 0
    except Exception:
        return 0


def _describe_remote_item(store, runtime, file: Path, concrete: str) -> dict[str, Any]:
    row = asset_row_for_path(store, file)
    if row is not None:
        file = Path(row["path"])
    snapshot = read_snapshot(file)
    try:
        st = file.stat()
        size = st.st_size
        mtime_ns = st.st_mtime_ns
        ver = f"{mtime_ns}-{size}"
    except OSError:
        size, mtime_ns, ver = 0, 0, ""

    found: dict[str, Any] = {
        "path": str(file),
        "name": file.name,
        "mode": concrete,
        "size": size,
        "mtime_ns": mtime_ns,
        "v": ver,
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
        "manage": True,
    }
    metadata: dict[str, Any] = {}
    if row is not None:
        metadata = json.loads(row["metadata"]) if isinstance(row["metadata"], str) else dict(row["metadata"] or {})
        media_meta = metadata.get("_media") if isinstance(metadata.get("_media"), dict) else {}
        rec_sha = normalize_sha256(media_meta.get("sha256")) or (cached_file_sha256(file) or "")
        if rec_sha:
            found["sha256"] = rec_sha
        sources, copies = store.asset_lineage(row["id"])
        known_targets: dict[str, tuple[str, str]] = {}
        for candidate_path, _ in [*sources, *copies]:
            candidate = Path(candidate_path)
            cand_mode = infer_media_kind(candidate)
            if cand_mode is None:
                continue
            try:
                valid, _ = managed_media_path(str(candidate), cand_mode, runtime)
                known_targets[valid.name] = (str(valid), cand_mode)
            except H3Error:
                continue
        lineage_items = []
        for name, note, current in lineage_steps(row["path"], metadata, sources, copies):
            step_entry: dict[str, Any] = {"name": name, "note": note, "current": current}
            if not current and name in known_targets:
                step_entry["target_path"], step_entry["target_mode"] = known_targets[name]
            lineage_items.append(step_entry)
        tags_list = parse_tags(row.get("tags"))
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
    found["review"] = media_review.public(file)
    found["llm_review"] = media_review.public_llm(file)
    return found


def install_media_transfer_routes(
    app: FastAPI,
    *,
    store,
    runtime_config: Callable[[], Any],
    on_imported: Callable[[], None] | None = None,
    private_workshop: bool = False,
) -> None:
    """Mount `/api/media/transfer/*` for fast transfer and remote media library management."""
    uploads_lock = threading.Lock()
    active_uploads: dict[str, _MediaUploadSession] = {}
    commit_lock = threading.Lock()

    scan_lock = threading.Lock()
    scan_state: dict[str, Any] = {
        "active": False,
        "status": "",
        "done": False,
        "error": None,
        "updated_at": 0.0,
    }

    def _trigger_commit() -> None:
        if on_imported is None:
            return
        with commit_lock:
            try:
                on_imported()
            except Exception:
                pass

    def _cleanup_expired_uploads_locked(now: float) -> list[tempfile.TemporaryDirectory]:
        reap: list[tempfile.TemporaryDirectory] = []
        expired = [
            uid
            for uid, sess in active_uploads.items()
            if sess.active_writers == 0 and (sess.aborted or now - sess.updated_at > UPLOAD_SESSION_TTL_SECONDS)
        ]
        for uid in expired:
            reap.append(active_uploads.pop(uid).directory)
        return reap

    def _cleanup_all_uploads() -> None:
        with uploads_lock:
            dirs = [sess.directory for sess in active_uploads.values()]
            active_uploads.clear()
        for d in dirs:
            d.cleanup()

    atexit.register(_cleanup_all_uploads)

    # Info & Discovery -----------------------------------------------------------
    @app.get(f"{MEDIA_TRANSFER_PREFIX}/info", include_in_schema=False)
    def media_transfer_info():
        runtime = runtime_config()
        roots = runtime_roots(runtime)
        counts, _engines = store.catalog_summary(roots=roots)
        return JSONResponse(
            {
                "app": "Prism Workshop" if is_cpu_only() else "Prism Studio",
                "schema_version": MEDIA_TRANSFER_SCHEMA_VERSION,
                "push": True,
                "manage": True,
                "chunked_upload": True,
                "batch_check": True,
                "batch_commit": True,
                "meta_batch": True,
                "scan": True,
                "kinds": list(VIEW_KINDS),
                "counts": {kind: counts.get(kind, 0) for kind in KINDS},
                "total_bytes": _total_catalog_bytes(store, roots),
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
        offset: int = 0,
    ):
        if mode not in VIEW_KINDS:
            raise _transfer_http_error(400, "Choose All, Video, Image or Audio.")
        runtime = runtime_config()
        roots = runtime_roots(runtime)
        counts_map, engines_map = store.catalog_summary(roots=roots)
        if mode == ALL_KIND:
            engine_choices = sorted({eng for kind in KINDS for eng in engines_map.get(kind, [])})
        else:
            engine_choices = list(engines_map.get(mode, []))
        active_engine = engine if engine in engine_choices else ""
        bounded_limit = max(1, min(int(limit), 2000))
        bounded_offset = max(0, int(offset or 0))
        active_sort = sort if sort in {value for _label, value in SORTS} else "newest"

        rows, total = store.catalog_page(
            kind=None if mode == ALL_KIND else mode,
            query=str(query or "").strip(),
            favorite=bool(favorite),
            limit=bounded_limit,
            offset=bounded_offset,
            roots=roots,
            engine=active_engine,
            sort=active_sort,
        )
        thumb_root = Path(runtime.gallery_thumbnails_dir)
        items: list[dict[str, Any]] = []
        for row in rows:
            resolved = Path(row["path"])
            item_mode = str(row.get("kind") or infer_media_kind(resolved) or "Video")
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
            is_svg = item_mode == "Image" and resolved.suffix.lower() == ".svg"
            is_layered = False
            if item_mode == "Image" and not is_svg:
                try:
                    proj = layer_project_path(resolved.resolve())
                    is_layered = proj.is_file() and not proj.is_symlink()
                except OSError:
                    is_layered = False
            parsed_tags = parse_tags(row.get("tags"))
            caption = str(media_meta.get("caption") or f"{item_mode} · {resolved.name}")
            size = int(media_meta.get("size") or 0)
            mtime_ns = int(media_meta.get("mtime_ns") or 0)
            rec_sha = normalize_sha256(media_meta.get("sha256"))
            rev = media_review.public(resolved)
            rev_score = (
                (rev.get("score") if rev.get("score") is not None else rev.get("fit"))
                if rev and rev.get("status") == media_review.DONE
                else None
            )
            items.append({
                "path": str(resolved),
                "mode": item_mode,
                "name": resolved.name,
                "caption": caption,
                "favorite": bool(row.get("favorite")),
                "asset_id": row.get("id"),
                "engine": str(media_meta.get("family") or meta.get("family") or ""),
                "tags": parsed_tags,
                "layered": is_layered,
                "svg": is_svg,
                "thumb_name": thumb_name,
                "thumb_v": thumb_ver,
                "size": size,
                "mtime_ns": mtime_ns,
                "v": f"{mtime_ns}-{size}" if (mtime_ns or size) else "",
                **({"sha256": rec_sha} if rec_sha else {}),
                **({"review_score": rev_score} if rev_score is not None else {}),
            })

        shown = bounded_offset + len(items)
        noun = {"All": "media items", "Video": "videos", "Image": "images", "Audio": "audio files"}[mode]
        status = f"{total} matching remote {noun} · {shown} shown"
        return JSONResponse(
            {
                "items": items,
                "total": total,
                "offset": bounded_offset,
                "more": shown < total,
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
            file, concrete = managed_media_path(path, mode, runtime)
        except H3Error as exc:
            raise _transfer_http_error(404, str(exc)) from exc
        return JSONResponse(_describe_remote_item(store, runtime, file, concrete), headers={TRANSFER_HEADER: "1"})

    @app.get(f"{MEDIA_TRANSFER_PREFIX}/thumb", include_in_schema=False)
    def media_transfer_thumb(request: Request, name: str):
        if not name or Path(name).name != name:
            raise _transfer_http_error(404, "Thumbnail not found")
        runtime = runtime_config()
        thumb_path = (Path(runtime.gallery_thumbnails_dir) / name).resolve()
        thumb_root = Path(runtime.gallery_thumbnails_dir).resolve()
        if not thumb_path.is_relative_to(thumb_root) or not thumb_path.is_file():
            raise _transfer_http_error(404, "Thumbnail not found")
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
            file, _concrete = managed_media_path(path, mode, runtime)
        except H3Error as exc:
            raise _transfer_http_error(404, str(exc)) from exc
        extra_headers: dict[str, str] = {TRANSFER_HEADER: "1", "Accept-Ranges": "bytes"}
        if file.suffix.lower() == ".svg" and not download:
            extra_headers["Content-Security-Policy"] = "sandbox"
        known_sha = cached_file_sha256(file)
        if known_sha:
            extra_headers["X-Prism-SHA256"] = known_sha
        return file_response(
            file,
            request=request,
            filename=file.name if download else None,
            version=file_version(file),
            unversioned_cache="private, max-age=3600",
            headers=extra_headers,
        )

    @app.get(f"{MEDIA_TRANSFER_PREFIX}/sidecar", include_in_schema=False)
    def media_transfer_sidecar(request: Request, mode: str, path: str, kind: str = "ora"):
        if kind != "ora":
            raise _transfer_http_error(400, "Unsupported sidecar kind.")
        runtime = runtime_config()
        try:
            file, concrete = managed_media_path(path, mode, runtime)
        except H3Error as exc:
            raise _transfer_http_error(404, str(exc)) from exc
        if concrete != "Image":
            raise _transfer_http_error(404, "Sidecar not found.")
        ora = layer_project_path(file.resolve())
        if not ora.is_file() or ora.is_symlink():
            raise _transfer_http_error(404, "Layer project not found.")
        return file_response(
            ora,
            request=request,
            media_type="image/openraster",
            version=file_version(ora),
            unversioned_cache="private, max-age=3600",
            headers={TRANSFER_HEADER: "1", "Accept-Ranges": "bytes"},
        )

    @app.get(f"{MEDIA_TRANSFER_PREFIX}/snapshot", include_in_schema=False)
    def media_transfer_snapshot(mode: str, path: str):
        runtime = runtime_config()
        try:
            file, _concrete = managed_media_path(path, mode, runtime)
        except H3Error as exc:
            raise _transfer_http_error(404, str(exc)) from exc
        bundle = read_sidecar_bundle(file, store)
        row = asset_row_for_path(store, file)
        meta = json.loads(row["metadata"]) if (row and isinstance(row.get("metadata"), str)) else {}
        try:
            st = file.stat()
            size, mtime_ns = st.st_size, st.st_mtime_ns
        except OSError:
            size, mtime_ns = 0, 0
        sha = asset_sha256(store, file, meta if isinstance(meta, dict) else None)
        return JSONResponse(
            {
                **bundle,
                "size": size,
                "mtime_ns": mtime_ns,
                "sha256": sha,
            },
            headers={TRANSFER_HEADER: "1"},
        )

    # Batch Preflight Metadata & Dedup Check (v2) --------------------------------
    @app.post(f"{MEDIA_TRANSFER_PREFIX}/meta-batch", include_in_schema=False)
    def media_transfer_meta_batch(body: dict = Body(...)):
        if not isinstance(body, dict) or not isinstance(body.get("items"), list):
            raise _transfer_http_error(400, "Provide a list of media items.")
        raw_items = body["items"]
        if len(raw_items) > MAX_BATCH_ITEMS:
            raise _transfer_http_error(400, f"At most {MAX_BATCH_ITEMS} items per metadata batch.")
        runtime = runtime_config()

        def inspect_one(entry: Any) -> dict[str, Any]:
            if not isinstance(entry, dict):
                return {"error": "Invalid item entry."}
            raw_path = str(entry.get("path") or "").strip()
            raw_mode = str(entry.get("mode") or ALL_KIND).strip()
            try:
                file, concrete = managed_media_path(raw_path, raw_mode, runtime)
                st = file.stat()
                row = asset_row_for_path(store, file)
                meta = json.loads(row["metadata"]) if (row and isinstance(row.get("metadata"), str)) else {}
                sha = asset_sha256(store, file, meta if isinstance(meta, dict) else None)
                bundle = read_sidecar_bundle(file, store)
                return {
                    "path": str(file),
                    "mode": concrete,
                    "name": file.name,
                    "size": st.st_size,
                    "mtime_ns": st.st_mtime_ns,
                    "sha256": sha,
                    **bundle,
                }
            except (H3Error, OSError, ValueError) as exc:
                return {"path": raw_path, "mode": raw_mode, "error": str(exc)}

        if len(raw_items) <= 2:
            results = [inspect_one(entry) for entry in raw_items]
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(raw_items)), thread_name_prefix="h3-meta-batch") as pool:
                results = list(pool.map(inspect_one, raw_items))
        return JSONResponse({"items": results}, headers={TRANSFER_HEADER: "1"})

    @app.post(f"{MEDIA_TRANSFER_PREFIX}/check", include_in_schema=False)
    def media_transfer_check(body: dict = Body(...)):
        if not isinstance(body, dict) or not isinstance(body.get("items"), list):
            raise _transfer_http_error(400, "Provide a list of items to check.")
        raw_items = body["items"]
        if len(raw_items) > MAX_CHECK_ITEMS:
            raise _transfer_http_error(400, f"At most {MAX_CHECK_ITEMS} items per check.")
        runtime = runtime_config()
        matches = find_matching_assets(
            store,
            runtime_roots(runtime),
            [entry for entry in raw_items if isinstance(entry, dict)],
        )
        return JSONResponse({"matches": matches}, headers={TRANSFER_HEADER: "1"})

    # Single-request Import (v1 compatible + v2 atomic/dedup/sidecar/commit) -----
    @app.post(f"{MEDIA_TRANSFER_PREFIX}/import", include_in_schema=False)
    def media_transfer_import(
        file: UploadFile = File(...),
        filename: str = Form(""),
        mode: str = Form(""),
        tags: str = Form(""),
        favorite: str = Form("0"),
        snapshot_json: str = Form(""),
        review_json: str = Form(""),
        score_text: str = Form(""),
        sha256: str = Form(""),
        conflict: str = Form("rename"),
        commit: str = Form("1"),
        ora_file: UploadFile | None = File(default=None),
    ):
        original_name = Path(filename or file.filename or "").name
        suffix = Path(original_name).suffix.lower()
        concrete = infer_media_kind(original_name)
        if mode in KINDS and suffix in EXTENSIONS[mode]:
            concrete = mode
        if concrete is None:
            raise _transfer_http_error(
                400, f"{original_name or 'This file'} is not a supported video, image, or audio file."
            )
        try:
            policy = normalize_conflict_mode(conflict, default="rename")
        except H3Error as exc:
            raise _transfer_http_error(400, str(exc)) from exc

        runtime = runtime_config()
        stage_dir = Path(runtime.outputs_dir) / ".processing" / "media-transfer"
        stage_dir.mkdir(parents=True, exist_ok=True)
        staged = stage_dir / f"import-{uuid.uuid4().hex[:10]}{suffix}"
        staged_ora: Path | None = None
        try:
            with staged.open("wb") as handle:
                shutil.copyfileobj(file.file, handle, length=1024 * 1024)
            if ora_file is not None and concrete == "Image":
                staged_ora = stage_dir / f"import-{uuid.uuid4().hex[:10]}.ora"
                with staged_ora.open("wb") as handle:
                    shutil.copyfileobj(ora_file.file, handle, length=1024 * 1024)

            snapshot_payload: dict[str, Any] = {}
            if snapshot_json.strip():
                try:
                    parsed = json.loads(snapshot_json)
                    if isinstance(parsed, dict):
                        snapshot_payload = parsed
                except ValueError:
                    snapshot_payload = {}

            review_payload: dict[str, Any] | None = None
            if review_json.strip():
                try:
                    parsed_rev = json.loads(review_json)
                    if isinstance(parsed_rev, dict):
                        review_payload = parsed_rev
                except ValueError:
                    review_payload = None

            parsed_tags = parse_tags(tags)
            fav_flag = str(favorite or "").strip().lower() in {"1", "true", "yes", "on"}
            result = install_imported_media(
                staged,
                original_name=original_name,
                mode=concrete,
                runtime=runtime,
                store=store,
                expected_sha256=sha256,
                snapshot=snapshot_payload,
                review=review_payload,
                score=str(score_text or ""),
                staged_ora=staged_ora,
                tags=parsed_tags,
                favorite=fav_flag,
                conflict=policy,
            )
            should_commit = str(commit or "1").strip().lower() not in {"0", "false", "no", "off"}
            if should_commit and result.get("outcome") != "skipped":
                _trigger_commit()
            return JSONResponse(result, headers={TRANSFER_HEADER: "1"})
        except H3Error as exc:
            raise _transfer_http_error(400, str(exc)) from exc
        except OSError as exc:
            raise _transfer_http_error(500, f"Could not save imported media: {exc}") from exc
        finally:
            staged.unlink(missing_ok=True)
            if staged_ora is not None:
                staged_ora.unlink(missing_ok=True)

    # Chunked Resumable Byte-Range Upload (v2) -----------------------------------
    @app.post(f"{MEDIA_TRANSFER_PREFIX}/upload/init", include_in_schema=False)
    def media_upload_init(body: dict = Body(...)):
        if not isinstance(body, dict):
            raise _transfer_http_error(400, "Invalid upload init payload.")
        filename = Path(str(body.get("filename") or "")).name
        suffix = Path(filename).suffix.lower()
        raw_mode = str(body.get("mode") or "")
        concrete = infer_media_kind(filename)
        if raw_mode in KINDS and suffix in EXTENSIONS[raw_mode]:
            concrete = raw_mode
        if concrete is None:
            raise _transfer_http_error(400, f"{filename or 'This file'} is not a supported media file.")
        try:
            size = int(body.get("size") or 0)
            ora_size = int(body.get("ora_size") or 0) if body.get("has_ora") and concrete == "Image" else 0
            policy = normalize_conflict_mode(body.get("conflict"), default="skip")
        except (TypeError, ValueError, H3Error) as exc:
            raise _transfer_http_error(400, str(exc)) from exc
        if size <= 0 or size > MAX_MEDIA_UPLOAD_BYTES:
            raise _transfer_http_error(413 if size > MAX_MEDIA_UPLOAD_BYTES else 400, "Invalid media upload size.")
        if ora_size < 0 or ora_size > MAX_ORA_SIDECAR_BYTES:
            raise _transfer_http_error(413 if ora_size > MAX_ORA_SIDECAR_BYTES else 400, "Invalid layer sidecar size.")

        expected_sha = normalize_sha256(body.get("sha256"))
        runtime = runtime_config()
        if expected_sha and policy == "skip":
            matches = find_matching_assets(
                store,
                runtime_roots(runtime),
                [{"sha256": expected_sha, "size": size, "name": filename, "mode": concrete}],
            )
            existing = matches.get(expected_sha)
            if existing is not None:
                return JSONResponse(
                    {
                        "ok": True,
                        "outcome": "skipped",
                        "name": existing["name"],
                        "mode": existing["mode"],
                        "path": existing["path"],
                        "sha256": expected_sha,
                        "status": f"Skipped {filename} (already in library)",
                    },
                    headers={TRANSFER_HEADER: "1"},
                )

        now = time.monotonic()
        with uploads_lock:
            reap = _cleanup_expired_uploads_locked(now)
            if len(active_uploads) >= MAX_ACTIVE_UPLOAD_SESSIONS:
                for d in reap:
                    d.cleanup()
                raise _transfer_http_error(409, "Destination server has too many concurrent media uploads.")
            # Stage inside outputs_dir/.processing so scans ignore in-flight files and os.replace stays zero-copy.
            stage_root = Path(runtime.outputs_dir) / ".processing" / "media-transfer"
            stage_root.mkdir(parents=True, exist_ok=True)
            directory = tempfile.TemporaryDirectory(prefix="mpmedia-", dir=stage_root)
            media_path = Path(directory.name) / f"media{suffix}"
            ora_path = (Path(directory.name) / "media.ora") if ora_size > 0 else None
            try:
                with media_path.open("wb") as fh:
                    fh.truncate(size)
                if ora_path is not None:
                    with ora_path.open("wb") as fh:
                        fh.truncate(ora_size)
            except BaseException:
                directory.cleanup()
                raise
            upload_id = uuid.uuid4().hex
            active_uploads[upload_id] = _MediaUploadSession(
                upload_id=upload_id,
                directory=directory,
                media_path=media_path,
                ora_path=ora_path,
                filename=filename,
                mode=concrete,
                size=size,
                ora_size=ora_size,
                expected_sha256=expected_sha,
                conflict=policy,
                updated_at=now,
            )
        for d in reap:
            d.cleanup()
        return JSONResponse(
            {"upload_id": upload_id, "part_size": UPLOAD_PART_BYTES},
            headers={TRANSFER_HEADER: "1"},
        )

    @app.put(f"{MEDIA_TRANSFER_PREFIX}/upload/part", include_in_schema=False)
    async def media_upload_part(request: Request, upload_id: str, offset: int, target: str = "media"):
        if target not in {"media", "ora"}:
            raise _transfer_http_error(400, "Invalid upload part target.")
        with uploads_lock:
            sess = active_uploads.get(upload_id)
            if sess is None or sess.aborted:
                raise _transfer_http_error(404, "Upload session expired or not found.")
            total_len = sess.size if target == "media" else sess.ora_size
            target_path = sess.media_path if target == "media" else sess.ora_path
            if target_path is None or offset < 0 or offset >= total_len:
                raise _transfer_http_error(400, "Invalid upload part offset.")
            sess.active_writers += 1
            sess.updated_at = time.monotonic()

        reap_dir: tempfile.TemporaryDirectory | None = None
        try:
            with target_path.open("r+b", buffering=0) as handle:
                handle.seek(offset)
                written = await _receive_part_stream(request, handle, total_len - offset)
            with uploads_lock:
                sess.updated_at = time.monotonic()
                if target == "media":
                    sess.media_intervals = _record_interval(sess.media_intervals, offset, offset + written)
                else:
                    sess.ora_intervals = _record_interval(sess.ora_intervals, offset, offset + written)
            return JSONResponse({"written": written}, headers={TRANSFER_HEADER: "1"})
        finally:
            with uploads_lock:
                sess.active_writers -= 1
                if sess.aborted and sess.active_writers == 0 and active_uploads.get(upload_id) is sess:
                    reap_dir = active_uploads.pop(upload_id).directory
            if reap_dir is not None:
                reap_dir.cleanup()

    @app.post(f"{MEDIA_TRANSFER_PREFIX}/upload/complete", include_in_schema=False)
    async def media_upload_complete(body: dict = Body(...)):
        if not isinstance(body, dict):
            raise _transfer_http_error(400, "Invalid upload complete payload.")
        upload_id = str(body.get("upload_id") or "")
        with uploads_lock:
            sess = active_uploads.get(upload_id)
            if sess is None or sess.aborted:
                raise _transfer_http_error(404, "Upload session expired or not found.")
            if sess.active_writers > 0 or sess.media_intervals != [(0, sess.size)]:
                raise _transfer_http_error(400, "Incomplete media upload.")
            if sess.ora_size > 0 and sess.ora_intervals != [(0, sess.ora_size)]:
                raise _transfer_http_error(400, "Incomplete layer sidecar upload.")
            active_uploads.pop(upload_id, None)

        try:
            policy = normalize_conflict_mode(body.get("conflict") or sess.conflict, default=sess.conflict)
            tags = parse_tags(body.get("tags"))
            favorite = bool(body.get("favorite"))
            snapshot = body.get("snapshot") if isinstance(body.get("snapshot"), dict) else {}
            review = body.get("review") if isinstance(body.get("review"), dict) else None
            score = str(body.get("score") or "")
            commit_flag = bool(body.get("commit", True))
            runtime = runtime_config()

            result = await run_in_threadpool(
                install_imported_media,
                sess.media_path,
                original_name=sess.filename,
                mode=sess.mode,
                runtime=runtime,
                store=store,
                expected_sha256=sess.expected_sha256,
                snapshot=snapshot,
                review=review,
                score=score,
                staged_ora=sess.ora_path,
                tags=tags,
                favorite=favorite,
                conflict=policy,
            )
            if commit_flag and result.get("outcome") != "skipped":
                await run_in_threadpool(_trigger_commit)
            return JSONResponse(result, headers={TRANSFER_HEADER: "1"})
        except H3Error as exc:
            raise _transfer_http_error(400, str(exc)) from exc
        except OSError as exc:
            raise _transfer_http_error(500, f"Could not finalize uploaded media: {exc}") from exc
        finally:
            sess.directory.cleanup()

    @app.delete(f"{MEDIA_TRANSFER_PREFIX}/upload/{{upload_id}}", include_in_schema=False)
    def media_upload_abort(upload_id: str):
        reap_dir: tempfile.TemporaryDirectory | None = None
        with uploads_lock:
            sess = active_uploads.get(upload_id)
            if sess is not None:
                sess.aborted = True
                if sess.active_writers == 0:
                    reap_dir = active_uploads.pop(upload_id).directory
        if reap_dir is not None:
            reap_dir.cleanup()
        return JSONResponse({"aborted": True}, headers={TRANSFER_HEADER: "1"})

    @app.post(f"{MEDIA_TRANSFER_PREFIX}/commit", include_in_schema=False)
    async def media_transfer_commit():
        await run_in_threadpool(_trigger_commit)
        return JSONResponse({"committed": True}, headers={TRANSFER_HEADER: "1"})

    # Remote Library Management Routes (v2) --------------------------------------
    @app.post(f"{MEDIA_TRANSFER_PREFIX}/annotate", include_in_schema=False)
    def media_transfer_annotate(body: dict = Body(...)):
        if not isinstance(body, dict):
            raise _transfer_http_error(400, "Invalid annotation request.")
        runtime = runtime_config()
        should_commit = bool(body.get("commit", True))

        # Batch annotation mode: {items: [{mode, path}], add_tags?, remove_tags?, set_tags?, favorite?}
        raw_items = body.get("items")
        if isinstance(raw_items, list):
            if not raw_items:
                raise _transfer_http_error(400, "Select at least one media item to annotate.")
            if len(raw_items) > MAX_BATCH_ITEMS:
                raise _transfer_http_error(400, f"Batch annotate supports up to {MAX_BATCH_ITEMS} items.")
            add_tags = parse_tags(body.get("add_tags"))
            remove_tags = {t.casefold() for t in parse_tags(body.get("remove_tags"))}
            has_set_tags = "set_tags" in body and body.get("set_tags") is not None
            set_tags = parse_tags(body.get("set_tags")) if has_set_tags else []
            raw_fav = body.get("favorite")
            fav_val = None if raw_fav is None else bool(raw_fav)

            updated: list[dict[str, Any]] = []
            failed: list[dict[str, str]] = []
            for entry in raw_items:
                if not isinstance(entry, dict):
                    continue
                raw_path = str(entry.get("path") or "").strip()
                raw_mode = str(entry.get("mode") or ALL_KIND).strip()
                try:
                    file, concrete = managed_media_path(raw_path, raw_mode, runtime)
                    row = asset_row_for_path(store, file)
                    if row is None:
                        raise H3Error("Item is not indexed yet; scan historical media first.")
                    current_tags = parse_tags(row.get("tags"))
                    if has_set_tags:
                        next_tags = set_tags
                    else:
                        next_tags = [t for t in current_tags if t.casefold() not in remove_tags]
                        for tag in add_tags:
                            if all(existing.casefold() != tag.casefold() for existing in next_tags):
                                next_tags.append(tag)
                    next_fav = bool(row.get("favorite")) if fav_val is None else fav_val
                    store.annotate(row["id"], tags=next_tags, favorite=next_fav)
                    refreshed = asset_row_for_path(store, file)
                    updated.append({
                        "path": str(file),
                        "mode": concrete,
                        "tags": parse_tags(refreshed.get("tags")) if refreshed else next_tags,
                        "favorite": bool(refreshed.get("favorite")) if refreshed else next_fav,
                    })
                except (H3Error, OSError, ValueError) as exc:
                    failed.append({"path": raw_path, "error": str(exc)})
            if updated and should_commit:
                _trigger_commit()
            if not updated and failed:
                raise _transfer_http_error(400, failed[0]["error"])
            noun = "item" if len(updated) == 1 else "items"
            msg = f"Updated {len(updated)} remote {noun}."
            if failed:
                msg += f" {len(failed)} failed."
            return JSONResponse(
                {"updated": updated, "failed": failed, "message": msg},
                headers={TRANSFER_HEADER: "1"},
            )

        # Single item mode: {mode, path, tags?, favorite?}
        raw_path = str(body.get("path") or "").strip()
        raw_mode = str(body.get("mode") or ALL_KIND).strip()
        try:
            file, concrete = managed_media_path(raw_path, raw_mode, runtime)
        except H3Error as exc:
            raise _transfer_http_error(404, str(exc)) from exc
        row = asset_row_for_path(store, file)
        if row is None:
            raise _transfer_http_error(400, "This remote item isn't indexed yet. Run remote historical scan first.")
        current_tags = parse_tags(row.get("tags"))
        next_tags = parse_tags(body.get("tags")) if "tags" in body and body.get("tags") is not None else current_tags
        raw_fav = body.get("favorite")
        next_fav = bool(row.get("favorite")) if raw_fav is None else bool(raw_fav)
        store.annotate(row["id"], tags=next_tags, favorite=next_fav)
        if should_commit:
            _trigger_commit()
        return JSONResponse(_describe_remote_item(store, runtime, file, concrete), headers={TRANSFER_HEADER: "1"})

    @app.post(f"{MEDIA_TRANSFER_PREFIX}/delete", include_in_schema=False)
    def media_transfer_delete(body: dict = Body(...)):
        if not isinstance(body, dict):
            raise _transfer_http_error(400, "Invalid delete request.")
        raw_items = body.get("items")
        if raw_items is None and body.get("path"):
            raw_items = [{"mode": body.get("mode") or ALL_KIND, "path": body.get("path")}]
        if not isinstance(raw_items, list) or not raw_items:
            raise _transfer_http_error(400, "Select at least one remote media item to delete.")
        if len(raw_items) > MAX_BATCH_ITEMS:
            raise _transfer_http_error(400, f"Delete supports up to {MAX_BATCH_ITEMS} items at once.")

        runtime = runtime_config()
        deleted: list[dict[str, str]] = []
        protected: list[dict[str, str]] = []
        failed: list[dict[str, str]] = []

        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            raw_path = str(entry.get("path") or "").strip()
            raw_mode = str(entry.get("mode") or ALL_KIND).strip()
            if not raw_path:
                continue
            try:
                name, concrete = delete_managed_media(store, runtime, raw_path, raw_mode)
                deleted.append({"path": raw_path, "name": name, "mode": concrete})
            except H3Error as exc:
                msg = str(exc)
                if "protected" in msg.lower():
                    protected.append({"path": raw_path, "name": Path(raw_path).name, "reason": msg})
                else:
                    failed.append({"path": raw_path, "name": Path(raw_path).name, "error": msg})
            except OSError as exc:
                failed.append({"path": raw_path, "name": Path(raw_path).name, "error": str(exc)})

        if deleted:
            _trigger_commit()

        if not deleted and protected and not failed:
            raise _transfer_http_error(409, protected[0]["reason"])
        if not deleted and failed:
            raise _transfer_http_error(400, failed[0]["error"])

        counts_map, _ = store.catalog_summary(roots=runtime_roots(runtime))
        noun = "item" if len(deleted) == 1 else "items"
        parts = [f"Deleted {len(deleted)} remote {noun}."]
        if protected:
            parts.append(f"{len(protected)} protected by active jobs.")
        if failed:
            parts.append(f"{len(failed)} failed.")
        return JSONResponse(
            {
                "deleted": deleted,
                "protected": protected,
                "failed": failed,
                "counts": {kind: counts_map.get(kind, 0) for kind in KINDS},
                "message": " ".join(parts),
            },
            headers={TRANSFER_HEADER: "1"},
        )

    @app.post(f"{MEDIA_TRANSFER_PREFIX}/scan", include_in_schema=False)
    def media_transfer_scan_start():
        runtime = runtime_config()
        with scan_lock:
            if scan_state["active"]:
                return JSONResponse(dict(scan_state), headers={TRANSFER_HEADER: "1"})
            scan_state.update(
                active=True,
                done=False,
                error=None,
                status="Scanning remote historical media…",
                updated_at=time.time(),
            )

        def _list_paths(kind: str):
            return {
                "Video": gallery_store.gallery_video_paths,
                "Image": gallery_store.gallery_image_paths,
                "Audio": gallery_store.gallery_audio_paths,
            }[kind](limit=None, runtime=runtime, strict=True)

        def _worker() -> None:
            try:
                catalog = MediaCatalog(store, lambda: runtime)
                index = AssetIndex(store, _list_paths, catalog=catalog)
                last_msg = "Remote historical scan complete."
                for message in index.rebuild():
                    last_msg = str(message)
                    with scan_lock:
                        scan_state.update(status=last_msg, updated_at=time.time())
                _trigger_commit()
                counts_map, _ = store.catalog_summary(roots=runtime_roots(runtime))
                with scan_lock:
                    scan_state.update(
                        active=False,
                        done=True,
                        error=None,
                        status=last_msg,
                        counts={kind: counts_map.get(kind, 0) for kind in KINDS},
                        updated_at=time.time(),
                    )
            except Exception as exc:
                with scan_lock:
                    scan_state.update(
                        active=False,
                        done=True,
                        error=str(exc),
                        status=f"Remote scan failed: {exc}",
                        updated_at=time.time(),
                    )

        threading.Thread(target=_worker, name="h3-remote-media-scan", daemon=True).start()
        with scan_lock:
            return JSONResponse(dict(scan_state), headers={TRANSFER_HEADER: "1"})

    @app.get(f"{MEDIA_TRANSFER_PREFIX}/scan", include_in_schema=False)
    def media_transfer_scan_status():
        with scan_lock:
            return JSONResponse(dict(scan_state), headers={TRANSFER_HEADER: "1"})
