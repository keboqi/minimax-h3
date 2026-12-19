"""Cross-server project transfer routes and System tab import UI."""

from __future__ import annotations

import asyncio
from bisect import bisect_right
import atexit
import hashlib
import json
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterable

import gradio as gr
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from h3_app.errors import H3Error
from h3_app.http_cache import cached_file_response, file_version
from h3_app.project_transfer import (
    CONFLICT_MODES,
    KIND_LABELS,
    MAX_KNOWN_DIGESTS,
    PROJECT_KINDS,
    PROJECT_TRANSFER_LOCK,
    STORYBOARD_TAKES_MODES,
    TRANSFER_HEADER,
    TRANSFER_SCHEMA_VERSION,
    build_auth_headers,
    build_project_export_plan,
    clear_local_project_history_takes,
    clear_local_projects_history_takes,
    delete_local_project,
    export_project_archive,
    export_project_delta_archive,
    fetch_remote_projects,
    format_import_summary_headline,
    import_remote_projects,
    import_project_archive,
    inspect_local_project_for_delta,
    list_local_projects,
    normalize_storyboard_takes,
    parse_clear_takes_request,
    project_export_stamp,
    rename_local_project,
    resolve_project_thumbnail,
)
from h3_app.project_transfer.archive import _DirectMedia, _PlannedFile
from h3_app.project_transfer.catalog import find_existing_local_project
from h3_app.workspace_store import request_owner
from h3_app.project_transfer.constants import IO_CHUNK_BYTES
from h3_gpu import is_cpu_only

_EXPORT_CACHE_TTL_SECONDS = 300.0
_EXPORT_CACHE_MAX_ENTRIES = 8
_EXPORT_CACHE_MAX_BYTES = 4 << 30


async def _receive_upload(request: Request, handle: BinaryIO, limit: int, limit_message: str) -> int:
    """Overlap receiving the next buffer with writing the previous one."""
    def write_buffer(buffer: bytearray) -> None:
        remaining = memoryview(buffer)
        while remaining:
            written = handle.write(remaining)
            if not written:
                raise OSError("Could not write project upload.")
            remaining = remaining[written:]

    received = 0
    buffer = bytearray()
    pending = None
    try:
        async for chunk in request.stream():
            received += len(chunk)
            if received > limit:
                raise HTTPException(status_code=413, detail=limit_message)
            buffer.extend(chunk)
            if len(buffer) >= IO_CHUNK_BYTES:
                if pending is not None:
                    await asyncio.shield(pending)
                pending = asyncio.create_task(run_in_threadpool(write_buffer, buffer))
                buffer = bytearray()
        if pending is not None:
            await asyncio.shield(pending)
        if buffer:
            pending = asyncio.create_task(run_in_threadpool(write_buffer, buffer))
            await asyncio.shield(pending)
    finally:
        if pending is not None and not pending.done():
            await pending
    return received


@dataclass
class _CachedArchive:
    path: Path
    size: int
    created_at: float
    last_access: float
    media: tuple[_PlannedFile, ...] = ()


@dataclass
class _PrepareJob:
    job_id: str
    cache_key: tuple[str, ...]
    status: str = "preparing"
    phase: str = "scanning"
    done_bytes: int = 0
    total_bytes: int = 0
    done_files: int = 0
    total_files: int = 0
    media_sizes: tuple[int, ...] = ()
    etag: str = ""
    size: int = 0
    error: str = ""
    status_code: int = 200
    updated_at: float = 0.0

    def public(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "status": self.status,
            "phase": self.phase,
            "done_bytes": self.done_bytes,
            "total_bytes": self.total_bytes,
            "done_files": self.done_files,
            "total_files": self.total_files,
        }
        if self.status == "ready":
            if self.cache_key[4].startswith("direct:"):
                payload["direct_sizes"] = self.media_sizes
            payload["etag"] = self.etag
            payload["size"] = self.size
        elif self.status == "failed":
            payload["error"] = self.error
            payload["status_code"] = self.status_code
        return payload


def _effective_storyboard_takes(kind: str, storyboard_takes: str) -> str:
    return normalize_storyboard_takes(storyboard_takes) if kind == "storyboard" else "all"


class _ExportArchiveCache:
    """Short-lived singleflight archive cache enabling instant HTTP Range resumption."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inflight: dict[tuple[str, ...], threading.Lock] = {}
        self._entries: dict[tuple[str, ...], _CachedArchive] = {}
        self._root: Path | None = None
        self._readers: dict[Path, int] = {}
        self._prepare_jobs: dict[str, _PrepareJob] = {}
        self._prepare_by_key: dict[tuple[str, ...], str] = {}

    def _ensure_root(self) -> Path:
        if self._root is None or not self._root.is_dir():
            self._root = Path(tempfile.mkdtemp(prefix="h3-project-export-cache-"))
        return self._root

    def _discard_locked(self, path: Path) -> None:
        if path not in self._readers:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    def response(self, path: Path, filename: str) -> FileResponse:
        with self._lock:
            self._readers[path] = self._readers.get(path, 0) + 1
        return _ArchiveResponse(self, path, filename)

    def release(self, path: Path) -> None:
        with self._lock:
            self._readers[path] -= 1
            if self._readers[path] == 0:
                del self._readers[path]
                if all(entry.path != path for entry in self._entries.values()):
                    self._discard_locked(path)

    def resume(
        self,
        runtime,
        kind: str,
        project_id: str,
        etag: str,
        *,
        takes_mode: str | None = None,
        prefix: str | None = None,
    ) -> Path | None:
        scope = (str(Path(runtime.output_dir).resolve()), str(Path(runtime.outputs_dir).resolve()), kind, project_id)
        with self._lock:
            now = time.monotonic()
            self._evict_locked(now)
            for key, entry in self._entries.items():
                if key[:4] != scope or etag != f'"{entry.path.stem}"':
                    continue
                if takes_mode is not None and not key[4].endswith(f":{takes_mode}"):
                    continue
                if prefix is not None and not key[4].startswith(f"{prefix}:"):
                    continue
                if entry.path.is_file():
                    entry.last_access = now
                    return entry.path
        return None

    def _evict_locked(self, now: float) -> None:
        expired_jobs = [
            jid
            for jid, job in self._prepare_jobs.items()
            if job.status != "preparing" and now - job.updated_at > _EXPORT_CACHE_TTL_SECONDS
        ]
        for jid in expired_jobs:
            job = self._prepare_jobs.pop(jid)
            if self._prepare_by_key.get(job.cache_key) == jid:
                self._prepare_by_key.pop(job.cache_key, None)

        expired = [
            key
            for key, entry in self._entries.items()
            if now - entry.last_access > _EXPORT_CACHE_TTL_SECONDS or not entry.path.is_file()
        ]
        for key in expired:
            entry = self._entries.pop(key)
            self._discard_locked(entry.path)

        total_bytes = sum(entry.size for entry in self._entries.values())
        if len(self._entries) <= _EXPORT_CACHE_MAX_ENTRIES and total_bytes <= _EXPORT_CACHE_MAX_BYTES:
            return
        by_oldest = sorted(self._entries.items(), key=lambda kv: kv[1].last_access)
        for key, entry in by_oldest:
            # Never evict an archive currently being streamed or accessed within the last 60s
            # (bridges the gap between the initial 2 MiB probe range and follow-up tail ranges).
            if entry.path in self._readers or (now - entry.last_access) < 60.0:
                continue
            if len(self._entries) == 1 or (
                len(self._entries) <= _EXPORT_CACHE_MAX_ENTRIES and total_bytes <= _EXPORT_CACHE_MAX_BYTES
            ):
                break
            self._entries.pop(key, None)
            total_bytes -= entry.size
            self._discard_locked(entry.path)

    def _build_cached(
        self,
        cache_key: tuple[str, ...],
        stale_predicate: Callable[[tuple[str, ...]], bool],
        builder: Callable[[Path], Path],
        direct: _DirectMedia | None = None,
    ) -> Path:
        now = time.monotonic()
        with self._lock:
            self._evict_locked(now)
            hit = self._entries.get(cache_key)
            if hit is not None and hit.path.is_file():
                hit.last_access = now
                return hit.path
            key_lock = self._inflight.get(cache_key)
            if key_lock is None:
                key_lock = threading.Lock()
                self._inflight[cache_key] = key_lock

        with key_lock:
            now = time.monotonic()
            with self._lock:
                hit = self._entries.get(cache_key)
                if hit is not None and hit.path.is_file():
                    hit.last_access = now
                    return hit.path
                root = self._ensure_root()
                dest = root / f"{uuid.uuid4().hex}.zip"

            try:
                built = builder(dest)
                size = built.stat().st_size
            except BaseException:
                try:
                    dest.unlink(missing_ok=True)
                except OSError:
                    pass
                with self._lock:
                    self._inflight.pop(cache_key, None)
                raise

            now = time.monotonic()
            with self._lock:
                self._inflight.pop(cache_key, None)
                stale_keys = [k for k in self._entries if k != cache_key and stale_predicate(k)]
                for stale in stale_keys:
                    old = self._entries.pop(stale)
                    self._discard_locked(old.path)
                self._entries[cache_key] = _CachedArchive(
                    path=built, size=size, created_at=now, last_access=now,
                    media=tuple(direct.files) if direct else (),
                )
                self._evict_locked(now)
            return built

    def get_or_build(
        self,
        kind: str,
        project_id: str,
        *,
        store,
        runtime,
        storyboard_takes: str = "all",
        plan: Any | None = None,
    ) -> Path:
        takes_mode = _effective_storyboard_takes(kind, storyboard_takes)
        stamp = project_export_stamp(
            kind, project_id, store=store, runtime=runtime, storyboard_takes=takes_mode
        )
        cache_key = (
            str(Path(runtime.output_dir).resolve()),
            str(Path(runtime.outputs_dir).resolve()),
            kind,
            project_id,
            f"full:{takes_mode}",
            stamp,
        )
        extra_kwargs = {"plan": plan} if plan is not None else {}
        return self._build_cached(
            cache_key,
            stale_predicate=lambda k: k[:5] == cache_key[:5],
            builder=lambda dest: export_project_archive(
                kind,
                project_id,
                dest,
                store=store,
                runtime=runtime,
                storyboard_takes=takes_mode,
                **extra_kwargs,
            ),
        )

    def start_prepare(
        self,
        kind: str,
        project_id: str,
        *,
        store,
        runtime,
        storyboard_takes: str = "all",
        allow_direct: bool = False,
    ) -> dict[str, Any]:
        takes_mode = _effective_storyboard_takes(kind, storyboard_takes)
        stamp = project_export_stamp(
            kind, project_id, store=store, runtime=runtime, storyboard_takes=takes_mode
        )
        cache_key = (
            str(Path(runtime.output_dir).resolve()),
            str(Path(runtime.outputs_dir).resolve()),
            kind,
            project_id,
            f"direct:{takes_mode}" if allow_direct else f"full:{takes_mode}",
            stamp,
        )
        now = time.monotonic()
        with self._lock:
            self._evict_locked(now)
            hit = self._entries.get(cache_key)
            if hit is not None and hit.path.is_file():
                hit.last_access = now
                return {
                    "status": "ready",
                    "phase": "ready",
                    "etag": f'"{hit.path.stem}"',
                    "size": hit.size,
                    **({"direct_sizes": [f.size for f in hit.media]} if allow_direct else {}),
                }
            existing_id = self._prepare_by_key.get(cache_key)
            existing_job = self._prepare_jobs.get(existing_id) if existing_id else None
            if existing_job is not None and existing_job.status == "preparing":
                existing_job.updated_at = now
                return existing_job.public()
            job_id = uuid.uuid4().hex
            job = _PrepareJob(
                job_id=job_id,
                cache_key=cache_key,
                status="preparing",
                phase="scanning",
                updated_at=now,
            )
            self._prepare_jobs[job_id] = job
            self._prepare_by_key[cache_key] = job_id
            initial_snapshot = job.public()

        def on_progress(phase: str, done_bytes: int, total_bytes: int, done_files: int, total_files: int) -> None:
            with self._lock:
                job.phase = phase
                job.done_bytes = done_bytes
                job.total_bytes = total_bytes
                job.done_files = done_files
                job.total_files = total_files
                job.updated_at = time.monotonic()

        def run() -> None:
            try:
                direct = _DirectMedia(lambda: True) if allow_direct else None
                built = self._build_cached(
                    cache_key,
                    direct=direct,
                    stale_predicate=lambda k: k[:5] == cache_key[:5],
                    builder=lambda dest: export_project_archive(
                        kind,
                        project_id,
                        dest,
                        store=store,
                        runtime=runtime,
                        storyboard_takes=takes_mode,
                        on_progress=on_progress,
                        **({"direct": direct} if direct else {}),
                    ),
                )
                size = built.stat().st_size
                with self._lock:
                    job.media_sizes = tuple(f.size for f in self._entries[cache_key].media)
                    job.status = "ready"
                    job.phase = "ready"
                    job.etag = f'"{built.stem}"'
                    job.size = size
                    job.updated_at = time.monotonic()
            except (H3Error, ValueError) as exc:
                with self._lock:
                    job.status = "failed"
                    job.error = str(exc)
                    job.status_code = 404 if _is_not_found_error(exc) else 400
                    job.updated_at = time.monotonic()
                    if self._prepare_by_key.get(cache_key) == job_id:
                        self._prepare_by_key.pop(cache_key, None)
            except Exception as exc:
                with self._lock:
                    job.status = "failed"
                    job.error = str(exc) or "Could not prepare project archive."
                    job.status_code = 500
                    job.updated_at = time.monotonic()
                    if self._prepare_by_key.get(cache_key) == job_id:
                        self._prepare_by_key.pop(cache_key, None)

        threading.Thread(target=run, name=f"h3-export-prep-{job_id[:8]}", daemon=True).start()
        return initial_snapshot

    def direct_response(self, runtime, kind: str, project_id: str, token: str, index: int, mode: str):
        # Never accept a filesystem path from a client. Bind the token to this
        # workspace, project, and take selection, even for resumed range requests.
        scope = (str(Path(runtime.output_dir).resolve()), str(Path(runtime.outputs_dir).resolve()),
                 kind, project_id)
        with self._lock:
            now = time.monotonic()
            self._evict_locked(now)
            entry = next((
                v for k, v in self._entries.items()
                if k[:4] == scope and k[4] in (f"direct:{mode}", f"direct-delta:{mode}") and v.path.stem == token
            ), None)
            if entry is None or not 0 <= index <= len(entry.media):
                raise HTTPException(status_code=404, detail="Prepared project file expired or not found.")
            entry.last_access = now
            if index == 0:
                self._readers[entry.path] = self._readers.get(entry.path, 0) + 1
                return _ArchiveResponse(self, entry.path, _archive_filename(kind, project_id))
            media = entry.media[index - 1]
        try:
            st = media.checked_stat()
        except (H3Error, OSError) as exc:
            # A project's lightweight stamp may not cover every referenced file.
            # Discard this snapshot so the next prepare can rescan immediately.
            with self._lock:
                for key, cached in list(self._entries.items()):
                    if cached is entry:
                        self._entries.pop(key)
                        self._discard_locked(entry.path)
                        break
            raise HTTPException(status_code=409, detail="Project media changed during transfer.") from exc
        response = FileResponse(
            media.source, stat_result=st, media_type="application/octet-stream",
            headers={"etag": f'"{token}-{index}"', TRANSFER_HEADER: "1"},
        )
        response.chunk_size = 1 << 20
        return response

    def get_prepare(self, job_id: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            self._evict_locked(now)
            job = self._prepare_jobs.get(job_id)
            if job is None:
                return None
            job.updated_at = now
            if job.status == "ready":
                entry = self._entries.get(job.cache_key)
                if entry is not None and entry.path.is_file():
                    entry.last_access = now
            return job.public()

    def get_or_build_delta(
        self,
        kind: str,
        project_id: str,
        *,
        store,
        runtime,
        known_digests: Iterable[str] = (),
        expected_tree_digest: str = "",
        allow_direct: bool = False,
        storyboard_takes: str = "all",
    ) -> tuple[str, Path | dict[str, Any]]:
        takes_mode = _effective_storyboard_takes(kind, storyboard_takes)
        plan = build_project_export_plan(
            kind,
            project_id,
            store=store,
            runtime=runtime,
            compute_digests=True,
            storyboard_takes=takes_mode,
        )
        expected = str(expected_tree_digest or "").strip().lower()
        if expected and expected == plan.portable_digest:
            return (
                "up_to_date",
                {
                    "status": "up_to_date",
                    "kind": kind,
                    "id": project_id,
                    "name": plan.display_name,
                    "tree_digest": plan.portable_digest,
                    "total_files": plan.content_file_count,
                    "total_bytes": plan.content_bytes,
                },
            )
        known_set = {
            str(d).strip().lower()
            for d in known_digests
            if isinstance(d, str) and len(d.strip()) == 64
        }
        matched = sorted(plan.reusable_digests & known_set)
        direct = _DirectMedia(lambda: True) if allow_direct and any(
            f.sha256 not in known_set and _DirectMedia.eligible(f) for f in plan.files
        ) else None
        if not matched and not direct:
            return "archive", self.get_or_build(
                kind, project_id, store=store, runtime=runtime, storyboard_takes=takes_mode, plan=plan
            )
        matched_hash = hashlib.sha256("\n".join(matched).encode("utf-8")).hexdigest()[:24]
        cache_key = (
            str(Path(runtime.output_dir).resolve()),
            str(Path(runtime.outputs_dir).resolve()),
            kind,
            project_id,
            f"direct-delta:{takes_mode}" if direct else f"delta:{takes_mode}",
            plan.portable_digest,
            matched_hash,
        )
        built = self._build_cached(
            cache_key,
            stale_predicate=lambda k: k[:5] == cache_key[:5] and k[5] != plan.portable_digest,
            direct=direct,
            builder=lambda dest: export_project_delta_archive(
                kind,
                project_id,
                dest,
                store=store,
                runtime=runtime,
                known_digests=known_set,
                direct=direct,
                plan=plan,
                storyboard_takes=takes_mode,
            ),
        )
        if direct:
            with self._lock:
                cached = self._entries[cache_key]
                return "direct", {
                    "status": "direct", "etag": f'"{built.stem}"', "size": cached.size,
                    "direct_sizes": [f.size for f in cached.media],
                }
        return "archive", built

    def cleanup(self) -> None:
        with self._lock:
            root = self._root
            self._root = None
            self._entries.clear()
            self._prepare_jobs.clear()
            self._prepare_by_key.clear()
        if root is not None:
            shutil.rmtree(root, ignore_errors=True)


class _ArchiveResponse(FileResponse):
    chunk_size = 1 << 20

    def __init__(self, cache, path, filename):
        super().__init__(path, media_type="application/zip", filename=filename,
                         headers={TRANSFER_HEADER: "1", "etag": f'"{path.stem}"'})
        self.cache = cache

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.cache.release(self.path)


_EXPORT_CACHE = _ExportArchiveCache()
atexit.register(_EXPORT_CACHE.cleanup)


def _is_not_found_error(exc: Exception) -> bool:
    text = str(exc)
    return any(
        phrase in text
        for phrase in ("no longer exists", "Select a saved", "Choose a saved")
    )


def _archive_filename(kind: str, project_id: str) -> str:
    slug = re.sub(r"[^\w.-]+", "_", f"{kind}_{project_id}").strip("._")[:80] or "project"
    return f"{slug}.zip"


def _project_key(kind: str, project_id: str, name: str | None = None) -> str:
    return json.dumps([kind, project_id, name] if name else [kind, project_id])


def _parse_project_key(raw: str | None) -> tuple[str, str]:
    if not raw:
        raise H3Error("Select a project first.")
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise H3Error("Select a valid project.") from exc
    if not isinstance(parsed, list) or len(parsed) not in (2, 3) or not parsed[0] or not parsed[1]:
        raise H3Error("Select a valid project.")
    return str(parsed[0]), str(parsed[1])


def _project_choice_label(item: dict[str, Any]) -> str:
    label = f"[{KIND_LABELS.get(item['kind'], item['kind'])}] {item['name']}"
    if item.get("summary"):
        label += f" · {item['summary']}"
    return label


def _format_import_summary(results: list[dict[str, Any]]) -> str:
    if not results:
        return "No projects were imported."
    lines = "\n".join(f"- {item['message']}" for item in results)
    return f"{format_import_summary_headline(results)}:\n\n{lines}"


def install_project_transfer_routes(
    app: FastAPI,
    *,
    store,
    runtime_config: Callable[[], Any],
    on_imported: Callable[[], None] | None = None,
    private_workshop: bool = False,
) -> None:
    """Mount `/api/projects/transfer/{list,export,delta,import}` on Studio or Workshop."""

    @app.get("/api/projects/transfer/list", include_in_schema=False)
    def transfer_list():
        return {
            "app": "Prism Workshop" if is_cpu_only() else "Prism Studio",
            "schema_version": TRANSFER_SCHEMA_VERSION,
            "incremental": True,
            "push": True,
            "storyboard_takes_modes": list(STORYBOARD_TAKES_MODES),
            "projects": list_local_projects(store, runtime_config()),
            **({"private_workshop": True} if private_workshop else {}),
        }

    @app.get("/api/projects/transfer/thumbnail", include_in_schema=False)
    def transfer_thumbnail(request: Request, kind: str, id: str, v: str = ""):
        if kind not in PROJECT_KINDS or not id:
            raise HTTPException(status_code=404, detail="Thumbnail not found.", headers={TRANSFER_HEADER: "1"})
        resolved = resolve_project_thumbnail(kind, id, store=store, runtime=runtime_config())
        if resolved is None:
            raise HTTPException(status_code=404, detail="Thumbnail not found.", headers={TRANSFER_HEADER: "1"})
        thumb_path, mime, source_ver = resolved
        return cached_file_response(
            thumb_path,
            request=request,
            media_type=mime,
            version=file_version(thumb_path),
            accepted_versions=(source_ver,) if source_ver else (),
            unversioned_cache="private, no-cache",
            headers={TRANSFER_HEADER: "1"},
        )

    @app.post("/api/projects/transfer/export/prepare", include_in_schema=False)
    def transfer_export_prepare(
        kind: str = "",
        id: str = "",
        storyboard_takes: str = "all",
        body: dict | None = Body(default=None),
    ):
        if isinstance(body, dict):
            kind = str(body.get("kind") or kind or "")
            id = str(body.get("id") or id or "")
            storyboard_takes = str(body.get("storyboard_takes") or storyboard_takes or "all")
        if not kind or not id:
            raise HTTPException(
                status_code=400,
                detail="Specify project kind and id.",
                headers={TRANSFER_HEADER: "1"},
            )
        try:
            takes_mode = _effective_storyboard_takes(kind, storyboard_takes)
            runtime = runtime_config()
            payload = _EXPORT_CACHE.start_prepare(
                kind,
                id,
                allow_direct=isinstance(body, dict) and body.get("direct") is True,
                store=store,
                runtime=runtime,
                storyboard_takes=takes_mode,
            )
        except (H3Error, ValueError) as exc:
            status_code = 404 if _is_not_found_error(exc) else 400
            raise HTTPException(
                status_code=status_code,
                detail=str(exc),
                headers={TRANSFER_HEADER: "1"},
            ) from exc
        return JSONResponse(payload, headers={TRANSFER_HEADER: "1"})

    @app.get("/api/projects/transfer/export/prepare/{job_id}", include_in_schema=False)
    def transfer_export_prepare_status(job_id: str):
        payload = _EXPORT_CACHE.get_prepare(job_id)
        if payload is None:
            raise HTTPException(
                status_code=404,
                detail="Export preparation job not found or expired.",
                headers={TRANSFER_HEADER: "1"},
            )
        return JSONResponse(payload, headers={TRANSFER_HEADER: "1"})

    @app.get("/api/projects/transfer/export", include_in_schema=False)
    def transfer_export(request: Request, kind: str, id: str, storyboard_takes: str = "all",
                        direct_token: str = "", index: int = 0):
        try:
            takes_mode = _effective_storyboard_takes(kind, storyboard_takes)
            runtime = runtime_config()
            if direct_token:
                return _EXPORT_CACHE.direct_response(runtime, kind, id, direct_token, index, takes_mode)
            if request.headers.get("range") and request.headers.get("if-range"):
                cached = _EXPORT_CACHE.resume(
                    runtime, kind, id, request.headers["if-range"], takes_mode=takes_mode, prefix="full"
                )
                if cached is not None:
                    return _EXPORT_CACHE.response(cached, _archive_filename(kind, id))
            archive_path = _EXPORT_CACHE.get_or_build(
                kind,
                id,
                store=store,
                runtime=runtime,
                storyboard_takes=takes_mode,
            )
        except (H3Error, ValueError) as exc:
            status_code = 404 if _is_not_found_error(exc) else 400
            raise HTTPException(
                status_code=status_code,
                detail=str(exc),
                headers={TRANSFER_HEADER: "1"},
            ) from exc
        return _EXPORT_CACHE.response(archive_path, _archive_filename(kind, id))

    @app.post("/api/projects/transfer/delta", include_in_schema=False)
    def transfer_delta(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400,
                detail="Invalid request body.",
                headers={TRANSFER_HEADER: "1"},
            )
        kind = str(body.get("kind") or "")
        project_id = str(body.get("id") or "")
        if not kind or not project_id:
            raise HTTPException(
                status_code=400,
                detail="Specify project kind and id.",
                headers={TRANSFER_HEADER: "1"},
            )
        raw_digests = body.get("known_digests")
        if raw_digests is None:
            raw_digests = []
        if not isinstance(raw_digests, list):
            raise HTTPException(
                status_code=400,
                detail="known_digests must be a list.",
                headers={TRANSFER_HEADER: "1"},
            )
        if len(raw_digests) > MAX_KNOWN_DIGESTS:
            raise HTTPException(status_code=400, detail="Too many known_digests.", headers={TRANSFER_HEADER: "1"})
        storyboard_takes = str(body.get("storyboard_takes") or "all")
        try:
            takes_mode = _effective_storyboard_takes(kind, storyboard_takes)
        except (H3Error, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc), headers={TRANSFER_HEADER: "1"}) from exc
        runtime = runtime_config()
        if request.headers.get("range") and request.headers.get("if-range"):
            cached = _EXPORT_CACHE.resume(
                runtime, kind, project_id, request.headers["if-range"], takes_mode=takes_mode
            )
            if cached is not None:
                return _EXPORT_CACHE.response(cached, _archive_filename(kind, project_id))
        expected_tree_digest = str(body.get("expected_tree_digest") or "")
        try:
            outcome, payload = _EXPORT_CACHE.get_or_build_delta(
                kind,
                project_id,
                store=store,
                runtime=runtime,
                known_digests=raw_digests,
                expected_tree_digest=expected_tree_digest,
                allow_direct=body.get("direct") is True,
                storyboard_takes=takes_mode,
            )
        except (H3Error, ValueError) as exc:
            status_code = 404 if _is_not_found_error(exc) else 400
            raise HTTPException(
                status_code=status_code,
                detail=str(exc),
                headers={TRANSFER_HEADER: "1"},
            ) from exc
        if outcome in ("up_to_date", "direct") and isinstance(payload, dict):
            return JSONResponse(payload, headers={TRANSFER_HEADER: "1"})
        assert isinstance(payload, Path)
        return _EXPORT_CACHE.response(payload, _archive_filename(kind, project_id))

    upload_lock = threading.Lock()
    uploads_lock = threading.Lock()
    upload_ttl_seconds = 600.0
    max_archive_bytes = 20 << 30

    @dataclass
    class _UploadSession:
        upload_id: str
        directory: tempfile.TemporaryDirectory
        archive: Path
        size: int
        updated_at: float
        intervals: list[tuple[int, int]]
        boundaries: list[int]
        paths: tuple[Path, ...]
        active_writers: int = 0
        aborted: bool = False

        def record_range(self, start: int, end: int) -> None:
            if end <= start:
                return
            merged: list[tuple[int, int]] = []
            placed = False
            cur_s, cur_e = start, end
            for iv_s, iv_e in self.intervals:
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
            self.intervals = merged

    active_uploads: dict[str, _UploadSession] = {}

    async def _acquire_upload_lock(timeout: float) -> bool:
        """Wait for ``upload_lock`` in a worker thread so the event loop keeps serving requests."""
        waiter = asyncio.ensure_future(run_in_threadpool(upload_lock.acquire, True, timeout))
        try:
            return await asyncio.shield(waiter)
        except asyncio.CancelledError:
            # The request went away while waiting; release the lock if the worker still gets it.
            def _release_if_acquired(fut: asyncio.Future) -> None:
                if not fut.cancelled() and fut.exception() is None and fut.result():
                    upload_lock.release()

            waiter.add_done_callback(_release_if_acquired)
            raise

    def _cleanup_expired_uploads_locked(now: float) -> list[tempfile.TemporaryDirectory]:
        reap: list[tempfile.TemporaryDirectory] = []
        expired = [
            uid
            for uid, sess in active_uploads.items()
            if sess.active_writers == 0 and (sess.aborted or now - sess.updated_at > upload_ttl_seconds)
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

    @app.get("/api/projects/transfer/upload/overwrite", include_in_schema=False)
    def transfer_upload_overwrite(
        kind: str,
        id: str,
        name: str = "",
        storyboard_takes: str = "all",
        conflict: str = "overwrite",
    ):
        try:
            if conflict == "skip":
                if kind not in PROJECT_KINDS:
                    raise H3Error(f"Unsupported project kind: {kind!r}")
                normalize_storyboard_takes(storyboard_takes)
                with PROJECT_TRANSFER_LOCK:
                    found = find_existing_local_project(
                        kind, id, name or None, store=store, runtime=runtime_config()
                    )
                if found is None:
                    return {}
                local_id, local_name = found
                return {"exists": True, "id": local_id, "name": local_name}
            target = inspect_local_project_for_delta(
                kind, id, name, store=store, runtime=runtime_config(), storyboard_takes=storyboard_takes,
            )
        except (H3Error, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if target is None:
            return {}
        return {
            "tree_digest": target.portable_digest,
            "known_digests": sorted(target.known_digests)[:MAX_KNOWN_DIGESTS],
            "id": target.local_id,
            "name": target.local_name,
        }

    @app.post("/api/projects/transfer/upload/commit", include_in_schema=False)
    async def transfer_upload_commit():
        if not await _acquire_upload_lock(60.0):
            raise HTTPException(status_code=409, detail="Destination server is already receiving a project.")
        try:
            if on_imported is not None:
                await run_in_threadpool(on_imported)
            return {"committed": True}
        finally:
            upload_lock.release()

    @app.get("/api/projects/transfer/upload/direct", include_in_schema=False)
    def transfer_upload_direct():
        return JSONResponse({"direct": True}, headers={"X-Prism-Direct": "1"})

    @app.post("/api/projects/transfer/upload/init", include_in_schema=False)
    def transfer_upload_init(size: int, media: list[int] | None = Body(default=None)):
        if size <= 0 or size > max_archive_bytes:
            raise HTTPException(status_code=413 if size > max_archive_bytes else 400, detail="Invalid archive size.")
        media = media or []
        if len(media) > 4096 or any(n <= 0 for n in media) or sum(media) >= size:
            raise HTTPException(status_code=400, detail="Invalid media sizes.")
        boundaries = [0, size - sum(media)]
        for length in media:
            boundaries.append(boundaries[-1] + length)
        now = time.monotonic()
        with uploads_lock:
            reap = _cleanup_expired_uploads_locked(now)
            if len(active_uploads) >= 4:
                for d in reap:
                    d.cleanup()
                raise HTTPException(status_code=409, detail="Destination server is already receiving a project.")
            directory = tempfile.TemporaryDirectory(prefix="h3-workshop-mpupload-")
            archive = Path(directory.name) / "project.zip"
            paths = (archive, *(archive.with_name(f"media-{i}") for i in range(len(media))))
            try:
                for i, path in enumerate(paths):
                    with path.open("wb") as handle:
                        handle.truncate(boundaries[i + 1] - boundaries[i])
            except BaseException:
                directory.cleanup()
                raise
            upload_id = uuid.uuid4().hex
            active_uploads[upload_id] = _UploadSession(
                upload_id=upload_id,
                directory=directory,
                archive=archive,
                size=size,
                updated_at=now,
                intervals=[], boundaries=boundaries, paths=paths,
            )
        for d in reap:
            d.cleanup()
        return {"upload_id": upload_id, "direct": bool(media)}

    @app.put("/api/projects/transfer/upload/part", include_in_schema=False)
    async def transfer_upload_part(request: Request, upload_id: str, offset: int):
        with uploads_lock:
            session = active_uploads.get(upload_id)
            if session is None or session.aborted:
                raise HTTPException(status_code=404, detail="Upload session expired or not found.")
            if offset < 0 or offset >= session.size:
                raise HTTPException(status_code=400, detail="Invalid upload part offset.")
            session.active_writers += 1
            session.updated_at = time.monotonic()

        reap_dir: tempfile.TemporaryDirectory | None = None
        try:
            index = bisect_right(session.boundaries, offset) - 1
            with session.paths[index].open("r+b", buffering=0) as handle:
                handle.seek(offset - session.boundaries[index])
                written = await _receive_upload(
                    request, handle, session.boundaries[index + 1] - offset, "Upload part exceeds archive size."
                )

            with uploads_lock:
                session.updated_at = time.monotonic()
                session.record_range(offset, offset + written)
            return {"written": written}
        finally:
            with uploads_lock:
                session.active_writers -= 1
                if session.aborted and session.active_writers == 0 and active_uploads.get(upload_id) is session:
                    reap_dir = active_uploads.pop(upload_id).directory
            if reap_dir is not None:
                reap_dir.cleanup()

    @app.post("/api/projects/transfer/upload/complete", include_in_schema=False)
    async def transfer_upload_complete(
        upload_id: str,
        conflict: str = "rename",
        expected_local_digest: str | None = None,
        commit: bool = True,
    ):
        if conflict not in CONFLICT_MODES:
            raise HTTPException(status_code=400, detail="Invalid conflict policy.")
        with uploads_lock:
            session = active_uploads.get(upload_id)
            if session is None or session.aborted:
                raise HTTPException(status_code=404, detail="Upload session expired or not found.")
            if session.active_writers > 0 or session.intervals != [(0, session.size)]:
                raise HTTPException(status_code=400, detail="Incomplete project archive upload.")
            active_uploads.pop(upload_id, None)

        try:
            if not await _acquire_upload_lock(300.0):
                raise HTTPException(status_code=409, detail="Destination server is already receiving a project.")
            try:
                result = await run_in_threadpool(
                    import_project_archive,
                    session.archive,
                    direct_paths=session.paths[1:],
                    store=store,
                    runtime=runtime_config(),
                    conflict=conflict,
                    expected_local_digest=expected_local_digest,
                )
                if commit and on_imported is not None and result["status"] in {"imported", "renamed", "overwritten"}:
                    await run_in_threadpool(on_imported)
                return result
            finally:
                upload_lock.release()
        except (H3Error, ValueError, zipfile.BadZipFile) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            session.directory.cleanup()

    @app.delete("/api/projects/transfer/upload/{upload_id}", include_in_schema=False)
    def transfer_upload_abort(upload_id: str):
        reap_dir: tempfile.TemporaryDirectory | None = None
        with uploads_lock:
            session = active_uploads.get(upload_id)
            if session is not None:
                session.aborted = True
                if session.active_writers == 0:
                    reap_dir = active_uploads.pop(upload_id).directory
        if reap_dir is not None:
            reap_dir.cleanup()
        return {"aborted": True}

    @app.put("/api/projects/transfer/upload", include_in_schema=False)
    async def transfer_upload(
        request: Request,
        conflict: str = "rename",
        expected_local_digest: str | None = None,
        commit: bool = True,
    ):
        if conflict not in CONFLICT_MODES:
            raise HTTPException(status_code=400, detail="Invalid conflict policy.")
        if request.headers.get("content-type") != "application/zip":
            raise HTTPException(status_code=415, detail="Expected a project ZIP archive.")
        if not upload_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Destination server is already receiving a project.")
        try:
            with tempfile.TemporaryDirectory(prefix="h3-workshop-upload-") as directory:
                archive = Path(directory) / "project.zip"
                with archive.open("wb", buffering=0) as handle:
                    await _receive_upload(request, handle, max_archive_bytes, "Project archive exceeds 20 GiB.")
                result = await run_in_threadpool(
                    import_project_archive, archive, store=store, runtime=runtime_config(), conflict=conflict,
                    expected_local_digest=expected_local_digest,
                )
                if commit and on_imported is not None and result["status"] in {"imported", "renamed", "overwritten"}:
                    await run_in_threadpool(on_imported)
                return result
        except (H3Error, ValueError, zipfile.BadZipFile) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            upload_lock.release()

    if private_workshop:
        return

    @app.post("/api/projects/transfer/import", include_in_schema=False)
    def transfer_import(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Invalid request body.")
        url = str(body.get("url") or "")
        items = body.get("items")
        if not isinstance(items, list) or not items:
            raise HTTPException(status_code=400, detail="Select at least one project to import.")
        selections: list[tuple[str, str, str | None]] = []
        for entry in items:
            if not isinstance(entry, dict) or not entry.get("kind") or not entry.get("id"):
                raise HTTPException(status_code=400, detail="Each item must specify kind and id.")
            selections.append(
                (
                    str(entry["kind"]),
                    str(entry["id"]),
                    str(entry["name"]) if entry.get("name") else None,
                )
            )
        conflict = str(body.get("conflict") or "rename")
        storyboard_takes = str(body.get("storyboard_takes") or "all")
        try:
            headers = build_auth_headers(
                str(body.get("modal_key") or ""),
                str(body.get("modal_secret") or ""),
            )
            try:
                owner = request_owner(request, store)
            except ValueError:
                owner = "imported"
            results = import_remote_projects(
                url,
                selections,
                store=store,
                runtime=runtime_config(),
                conflict=conflict,
                headers=headers,
                owner=owner,
                on_imported=on_imported,
                storyboard_takes=storyboard_takes,
            )
        except H3Error as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"results": results}

    @app.post("/api/projects/manage/rename", include_in_schema=False)
    def manage_rename(body: dict = Body(...)):
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Invalid request body.")
        kind = str(body.get("kind") or "")
        project_id = str(body.get("id") or "")
        new_name = str(body.get("name") or "")
        if not kind or not project_id:
            raise HTTPException(status_code=400, detail="Specify project kind and id.")
        try:
            return rename_local_project(
                kind,
                project_id,
                new_name,
                store=store,
                runtime=runtime_config(),
                on_changed=on_imported,
            )
        except H3Error as exc:
            status_code = 404 if _is_not_found_error(exc) else 400
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc

    @app.post("/api/projects/manage/clear-takes", include_in_schema=False)
    def manage_clear_takes(body: dict = Body(...)):
        try:
            mode, selections = parse_clear_takes_request(body)
            if mode == "batch":
                return clear_local_projects_history_takes(
                    selections,
                    store=store,
                    runtime=runtime_config(),
                    on_changed=on_imported,
                )
            kind, project_id = selections[0]
            return clear_local_project_history_takes(
                kind,
                project_id,
                store=store,
                runtime=runtime_config(),
                on_changed=on_imported,
            )
        except H3Error as exc:
            status_code = 404 if _is_not_found_error(exc) else 400
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc

    @app.post("/api/projects/manage/delete", include_in_schema=False)
    def manage_delete(body: dict = Body(...)):
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Invalid request body.")
        kind = str(body.get("kind") or "")
        project_id = str(body.get("id") or "")
        if not kind or not project_id:
            raise HTTPException(status_code=400, detail="Specify project kind and id.")
        try:
            return delete_local_project(
                kind,
                project_id,
                store=store,
                runtime=runtime_config(),
                on_changed=on_imported,
            )
        except H3Error as exc:
            status_code = 404 if _is_not_found_error(exc) else 400
            raise HTTPException(status_code=status_code, detail=str(exc)) from exc

    from .media.transfer_routes import install_media_transfer_routes

    install_media_transfer_routes(
        app,
        store=store,
        runtime_config=runtime_config,
        on_imported=on_imported,
        private_workshop=private_workshop,
    )


def build_project_manage_view(
    root,
    *,
    store,
    runtime_config: Callable[[], Any],
    on_changed: Callable[[], None] | None = None,
) -> None:
    """Build the local project rename/remove panel inside the System tab."""
    if root is None:
        return

    def load_local_choices(selected_kind: str = "all", preferred_key: str | None = None):
        items = list_local_projects(store, runtime_config())
        if selected_kind in KIND_LABELS:
            items = [item for item in items if item.get("kind") == selected_kind]
        choices: list[tuple[str, str]] = []
        names_map: dict[str, str] = {}
        for item in items:
            kind = item.get("kind")
            pid = item.get("id")
            if not kind or not pid:
                continue
            key = _project_key(str(kind), str(pid))
            choices.append((_project_choice_label(item), key))
            names_map[key] = str(item.get("name") or pid)
        values = [val for _label, val in choices]
        selected = preferred_key if preferred_key in values else (values[0] if values else None)
        selected_name = names_map.get(selected, "") if selected else ""
        return choices, selected, selected_name, names_map

    initial_choices, initial_value, initial_name, initial_names = load_local_choices()

    with root, gr.Column(elem_classes=["h3-ops-panel"]):
        gr.Markdown(
            "### Manage local projects\n"
            "Rename or remove saved Soundstage, Storyboard, Dubbing, and Remake projects on this server.",
            elem_classes=["h3-ops-section-title"],
        )
        with gr.Row():
            kind_filter = gr.Radio(
                [
                    ("All", "all"),
                    ("Soundstage", "soundstage"),
                    ("Storyboard", "storyboard"),
                    ("Dubbing", "dubbing"),
                    ("Remake", "remake"),
                ],
                value="all",
                label="Project type",
                scale=1,
            )
            refresh_btn = gr.Button("Refresh list", scale=0)
        project_select = gr.Dropdown(
            label="Local project",
            choices=initial_choices,
            value=initial_value,
            interactive=True,
        )
        with gr.Row():
            new_name = gr.Textbox(
                label="New name",
                value=initial_name,
                placeholder="Enter new project name",
                scale=1,
            )
            rename_btn = gr.Button("Rename project", scale=0)
            clear_takes_btn = gr.Button("Clear history takes", scale=0)
            delete_btn = gr.Button("Remove project", variant="stop", scale=0)
        manage_status = gr.Markdown(elem_classes=["h3-ops-note"])
        names_state = gr.State(initial_names)

    def refresh_projects(selected_kind: str, current_key: str | None = None):
        choices, selected, selected_name, names_map = load_local_choices(selected_kind, preferred_key=current_key)
        msg = f"Showing {len(choices)} project(s)." if choices else "No saved projects match this filter."
        return gr.update(choices=choices, value=selected), selected_name, names_map, msg

    def sync_selected_name(selected_key: str | None, current_names: dict[str, str] | None) -> str:
        if not selected_key or not isinstance(current_names, dict):
            return ""
        return str(current_names.get(selected_key) or "")

    def rename_selected(
        selected_kind: str,
        selected_key: str | None,
        target_name: str,
        current_names: dict[str, str] | None,
    ):
        try:
            kind, project_id = _parse_project_key(selected_key)
            outcome = rename_local_project(
                kind,
                project_id,
                target_name,
                store=store,
                runtime=runtime_config(),
                on_changed=on_changed,
            )
        except H3Error as exc:
            return gr.update(), target_name, current_names or {}, f"**Error:** {exc}"
        new_key = _project_key(kind, str(outcome["id"]))
        choices, selected, selected_name, names_map = load_local_choices(selected_kind, preferred_key=new_key)
        return gr.update(choices=choices, value=selected), selected_name, names_map, outcome["message"]

    def delete_selected(
        selected_kind: str,
        selected_key: str | None,
        current_names: dict[str, str] | None,
    ):
        try:
            kind, project_id = _parse_project_key(selected_key)
            outcome = delete_local_project(
                kind,
                project_id,
                store=store,
                runtime=runtime_config(),
                on_changed=on_changed,
            )
        except H3Error as exc:
            fallback_name = current_names.get(selected_key or "", "") if isinstance(current_names, dict) else ""
            return gr.update(), fallback_name, current_names or {}, f"**Error:** {exc}"
        choices, selected, selected_name, names_map = load_local_choices(selected_kind)
        return gr.update(choices=choices, value=selected), selected_name, names_map, outcome["message"]

    def clear_takes_selected(
        selected_kind: str,
        selected_key: str | None,
        current_names: dict[str, str] | None,
    ):
        try:
            kind, project_id = _parse_project_key(selected_key)
            outcome = clear_local_project_history_takes(
                kind,
                project_id,
                store=store,
                runtime=runtime_config(),
                on_changed=on_changed,
            )
        except H3Error as exc:
            fallback_name = current_names.get(selected_key or "", "") if isinstance(current_names, dict) else ""
            return gr.update(), fallback_name, current_names or {}, f"**Error:** {exc}"
        choices, selected, selected_name, names_map = load_local_choices(selected_kind, preferred_key=selected_key)
        return gr.update(choices=choices, value=selected), selected_name, names_map, outcome["message"]

    kind_filter.change(
        refresh_projects,
        inputs=[kind_filter, project_select],
        outputs=[project_select, new_name, names_state, manage_status],
        api_name=False,
    )
    refresh_btn.click(
        refresh_projects,
        inputs=[kind_filter, project_select],
        outputs=[project_select, new_name, names_state, manage_status],
        api_name=False,
    )
    project_select.change(
        sync_selected_name,
        inputs=[project_select, names_state],
        outputs=[new_name],
        queue=False,
        api_name=False,
    )
    rename_btn.click(
        rename_selected,
        inputs=[kind_filter, project_select, new_name, names_state],
        outputs=[project_select, new_name, names_state, manage_status],
        api_name=False,
    )
    clear_takes_btn.click(
        clear_takes_selected,
        inputs=[kind_filter, project_select, names_state],
        outputs=[project_select, new_name, names_state, manage_status],
        api_name=False,
    )
    delete_btn.click(
        delete_selected,
        inputs=[kind_filter, project_select, names_state],
        outputs=[project_select, new_name, names_state, manage_status],
        api_name=False,
    )


def build_project_import_view(
    root,
    *,
    store,
    runtime_config: Callable[[], Any],
    on_imported: Callable[[], None] | None = None,
) -> None:
    """Build the remote project import panel inside the System tab."""
    if root is None:
        return
    with root, gr.Column(elem_classes=["h3-ops-panel"]):
        gr.Markdown(
            "### Import projects from another server\n"
            "Works with both Prism Studio and Prism Workshop URLs. Imports Soundstage, "
            "Storyboard, Dubbing, and Remake projects along with their clips, cast, takes, and results. "
            "Choosing **Overwrite existing** syncs incrementally so only changed or newly generated files transfer.",
            elem_classes=["h3-ops-section-title"],
        )
        with gr.Row():
            remote_url = gr.Textbox(
                label="Remote Studio or Workshop URL",
                placeholder="https://your-server.modal.run or http://host:7860",
                scale=1,
            )
            load_btn = gr.Button("Load projects", scale=0)
        with gr.Accordion("Authentication (optional)", open=False):
            with gr.Row():
                modal_key = gr.Textbox(label="Modal-Key")
                modal_secret = gr.Textbox(label="Modal-Secret", type="password")
        projects = gr.CheckboxGroup(
            label="Projects on remote server",
            choices=[],
            value=[],
        )
        with gr.Row():
            select_all = gr.Button("Select all", scale=0)
            clear_sel = gr.Button("Clear selection", scale=0)
            conflict = gr.Radio(
                [
                    ("Import as copy (rename)", "rename"),
                    ("Skip existing", "skip"),
                    ("Overwrite existing", "overwrite"),
                ],
                value="rename",
                label="If a project already exists locally",
            )
            storyboard_takes = gr.Radio(
                [
                    ("All takes", "all"),
                    ("Takes in use only", "in_use"),
                    ("Without takes", "none"),
                ],
                value="all",
                label="Storyboard takes",
            )
        import_btn = gr.Button("Import selected projects", variant="primary", scale=0)
        status = gr.Markdown(elem_classes=["h3-ops-note"])
        loaded_choices = gr.State([])

    def load_projects(url: str, key: str, secret: str):
        try:
            headers = build_auth_headers(key, secret)
            data = fetch_remote_projects(url, headers=headers)
        except H3Error as exc:
            return gr.update(choices=[], value=[]), [], f"**Error:** {exc}"
        choices = [
            (
                _project_choice_label(item),
                _project_key(
                    str(item["kind"]),
                    str(item["id"]),
                    str(item["name"]) if item.get("name") else None,
                ),
            )
            for item in data["projects"]
            if isinstance(item, dict) and item.get("kind") and item.get("id")
        ]
        server_name = data.get("app") or "remote server"
        if not choices:
            return (
                gr.update(choices=[], value=[]),
                [],
                f"Connected to {server_name}, but no saved projects were found.",
            )
        return (
            gr.update(choices=choices, value=[]),
            choices,
            f"Loaded {len(choices)} project(s) from {server_name}. Select projects to import.",
        )

    def select_all_projects(choices):
        return [value for _label, value in (choices or [])]

    def clear_selection():
        return []

    def run_import(
        url: str,
        key: str,
        secret: str,
        selected: list[str] | None,
        conflict_mode: str,
        storyboard_takes_mode: str = "all",
        progress=gr.Progress(),
    ) -> str:
        try:
            headers = build_auth_headers(key, secret)
            if conflict_mode not in CONFLICT_MODES:
                raise H3Error(f"Unsupported conflict mode: {conflict_mode!r}")
            takes_mode = normalize_storyboard_takes(storyboard_takes_mode)
            selections: list[tuple[str, str] | tuple[str, str, str]] = []
            for entry in selected or []:
                parsed = json.loads(entry)
                if isinstance(parsed, list) and len(parsed) == 3 and parsed[2]:
                    selections.append((str(parsed[0]), str(parsed[1]), str(parsed[2])))
                elif isinstance(parsed, list) and len(parsed) in (2, 3):
                    selections.append((str(parsed[0]), str(parsed[1])))
            results = import_remote_projects(
                url,
                selections,
                store=store,
                runtime=runtime_config(),
                conflict=conflict_mode,
                headers=headers,
                progress=lambda fraction, desc: progress(fraction, desc=desc),
                on_imported=on_imported,
                storyboard_takes=takes_mode,
            )
        except (H3Error, ValueError, TypeError) as exc:
            return f"**Error:** {exc}"
        return _format_import_summary(results)

    load_btn.click(
        load_projects,
        inputs=[remote_url, modal_key, modal_secret],
        outputs=[projects, loaded_choices, status],
        api_name=False,
    )
    select_all.click(
        select_all_projects,
        inputs=[loaded_choices],
        outputs=[projects],
        queue=False,
        api_name=False,
    )
    clear_sel.click(
        clear_selection,
        outputs=[projects],
        queue=False,
        api_name=False,
    )
    import_btn.click(
        run_import,
        inputs=[remote_url, modal_key, modal_secret, projects, conflict, storyboard_takes],
        outputs=[status],
        api_name=False,
    )
