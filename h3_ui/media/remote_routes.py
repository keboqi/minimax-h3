"""Local Media page routes for fast remote browsing, library management, and parallel pull/push."""

from __future__ import annotations

import atexit
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import tempfile
from threading import RLock
import time
from typing import Any, Callable
from urllib.parse import quote, urlsplit
import uuid

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
import httpx

from h3_app.errors import H3Error
from h3_app.http_cache import IMMUTABLE_MEDIA_CACHE, is_not_modified
from h3_app.jobs import JOBS
from h3_app.media_transfer import (
    DEFAULT_CONFLICT_MODE,
    MediaCancelToken,
    RemoteCapabilities,
    RemoteMediaClient,
    STREAM_CHUNK_BYTES,
    download_remote_zip,
    normalize_conflict_mode,
    pull_media_batch,
    push_media_batch,
    translate_remote_error,
)
from h3_app.project_transfer import build_auth_headers, tailscale
from h3_app.project_transfer.constants import normalize_server_url

from ..page_routes import commit_shared_volume, owner_of
from ..page_runs import Runs, guarded
from .state import (
    ALL_KIND,
    API,
    IMPORT_LIMIT,
    KINDS,
    MediaPageState,
    MediaRun,
    PAGE_SIZE,
    TRANSFER,
    VIEW_KINDS,
    infer_mode,
)


@dataclass
class RemoteMediaSession:
    id: str
    kind: str  # "tailscale" | "url"
    base_url: str
    label: str
    app: str
    transport: RemoteMediaClient
    capabilities: RemoteCapabilities
    peer_id: str | None = None
    direct: bool | None = None
    relay: str = ""
    private_workshop: bool = False
    counts: dict[str, int] = field(default_factory=dict)
    total_bytes: int = 0
    latency_ms: int | None = None

    @property
    def push(self) -> bool:
        return self.capabilities.push

    @property
    def manage(self) -> bool:
        return self.capabilities.manage

    def close(self) -> None:
        self.transport.close()

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "app": self.app,
            "peer_id": self.peer_id,
            "direct": self.direct,
            "relay": self.relay,
            "target": self.label if self.kind == "tailscale" else self.base_url,
            "push": self.capabilities.push,
            "manage": self.capabilities.manage,
            "capabilities": self.capabilities.public(),
            "private_workshop": self.private_workshop,
            "counts": dict(self.counts),
            "total_bytes": int(self.total_bytes),
            "latency_ms": self.latency_ms,
        }


def _label_from_url(base_url: str) -> str:
    parsed = urlsplit(base_url)
    return parsed.netloc or base_url


def _normalize_batch_items(body: dict[str, Any], *, require_concrete: bool = False) -> list[tuple[str, str, str]]:
    raw_items = body.get("items")
    entries: list[tuple[str, str, str]] = []
    if isinstance(raw_items, list) and raw_items:
        for raw in raw_items:
            if not isinstance(raw, dict):
                continue
            path = str(raw.get("path") or "").strip()
            if not path:
                continue
            mode = str(raw.get("mode") or ALL_KIND).strip()
            if mode == ALL_KIND or mode not in KINDS:
                inferred = infer_mode(path)
                if inferred:
                    mode = inferred
            if require_concrete and mode not in KINDS:
                raise H3Error(f"Could not determine media type for {Path(path).name}.")
            name = str(raw.get("name") or Path(path).name).strip() or Path(path).name
            entries.append((mode, path, name))
    else:
        mode = str(body.get("mode") or ALL_KIND).strip()
        raw_paths = body.get("paths") or []
        if isinstance(raw_paths, list):
            for raw_path in raw_paths:
                path = str(raw_path or "").strip()
                if not path:
                    continue
                item_mode = infer_mode(path) if mode == ALL_KIND else mode
                if require_concrete and item_mode not in KINDS:
                    raise H3Error(f"Could not determine media type for {Path(path).name}.")
                entries.append((item_mode or ALL_KIND, path, Path(path).name))
    if not entries:
        raise H3Error("Select at least one media item first.")
    if len(entries) > IMPORT_LIMIT:
        raise H3Error(f"Batch transfer supports up to {IMPORT_LIMIT} items at once.")
    return entries


def _resolve_local_catalog_runtime(pages: MediaPageState):
    """Return ``(runtime, store)`` when backed by a real MediaCatalog, else ``(None, JOBS.store)``."""
    try:
        index = pages.services.index()
    except Exception:
        index = None
    media_catalog = getattr(index, "catalog", None) if index is not None else None
    if media_catalog is not None and callable(getattr(media_catalog, "runtime", None)):
        try:
            runtime = media_catalog.runtime()
            if runtime is not None and getattr(runtime, "outputs_dir", None) is not None:
                return runtime, getattr(media_catalog, "store", None) or JOBS.store
        except Exception:
            pass
    return None, JOBS.store


def install_media_remote_routes(
    app: FastAPI,
    pages: MediaPageState,
    runs: dict[str, Runs],
    run_payloads: Callable[[str], dict[str, Any]],
) -> Callable[[str], dict[str, Any] | None]:
    """Install `/media/api/remote/*` routes and return a helper to read an owner's active connection."""
    sessions_lock = RLock()
    sessions: dict[str, RemoteMediaSession] = {}

    def _close_all_sessions() -> None:
        with sessions_lock:
            to_close = list(sessions.values())
            sessions.clear()
        for sess in to_close:
            sess.close()

    atexit.register(_close_all_sessions)

    def get_session(owner: str) -> RemoteMediaSession:
        with sessions_lock:
            session = sessions.get(owner)
        if session is None:
            raise H3Error("Connect to a remote server or Tailscale Workshop first.")
        return session

    def public_session(owner: str) -> dict[str, Any] | None:
        with sessions_lock:
            session = sessions.get(owner)
            return session.public() if session is not None else None

    def rewrite_item_urls(session: RemoteMediaSession, item: dict[str, Any], fallback_mode: str, fallback_path: str) -> dict[str, Any]:
        item_mode = str(item.get("mode") or fallback_mode)
        item_path = str(item.get("path") or fallback_path)
        ver = str(item.get("v") or "")
        base_file = (
            f"{API}/remote/file?c={quote(session.id, safe='')}"
            f"&mode={quote(item_mode, safe='')}"
            f"&path={quote(item_path, safe='')}"
            + (f"&v={quote(ver, safe='')}" if ver else "")
        )
        item["url"] = base_file
        item["download"] = f"{base_file}&download=1"
        item["remote"] = True
        item["manage"] = session.manage
        return item

    # Discovery & Connection -----------------------------------------------------
    @app.get(f"{API}/remote/tailscale", include_in_schema=False)
    @guarded
    def remote_tailscale(request: Request):
        owner_of(request)
        if not tailscale.client_enabled():
            return {"enabled": False, "peers": []}
        peers = tailscale.client().peers(refresh=True)
        return {
            "enabled": True,
            "peers": [
                {"id": peer.id, "name": peer.name, "direct": peer.direct, "relay": peer.relay}
                for peer in peers
            ],
        }

    @app.get(f"{API}/remote/status", include_in_schema=False)
    @guarded
    def remote_status(request: Request):
        owner = owner_of(request)
        return {"remote": public_session(owner), "tailscale": tailscale.client_enabled()}

    @app.post(f"{API}/remote/connect", include_in_schema=False)
    @guarded
    def remote_connect(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid remote server request.")
        owner = owner_of(request)
        peer_id = str(body.get("peer_id") or "").strip()
        direct: bool | None = None
        relay = ""
        if peer_id:
            peer, proxy = tailscale.peer_target(peer_id)
            base_url = peer.url
            headers: dict[str, str] = {}
            kind = "tailscale"
            label = peer.name
            direct = bool(getattr(peer, "direct", False))
            relay = str(getattr(peer, "relay", "") or "")
        else:
            raw_url = str(body.get("url") or "").strip()
            base_url = normalize_server_url(raw_url)
            headers = build_auth_headers(
                str(body.get("modal_key") or ""),
                str(body.get("modal_secret") or ""),
            )
            proxy = None
            kind = "url"
            label = _label_from_url(base_url)

        # Resolve httpx.Client dynamically from this module so tests patching remote_routes.httpx.Client work.
        transport = RemoteMediaClient(base_url, headers=headers, proxy=proxy, client_factory=httpx.Client)
        t0 = time.monotonic()
        try:
            try:
                response = transport.get("/info", retry=True)
            except httpx.RequestError as exc:
                raise H3Error(f"Could not reach {label}: {exc}") from exc
            if response.status_code >= 400:
                raise translate_remote_error(response, base_url)
            try:
                info = response.json()
            except (ValueError, TypeError) as exc:
                raise H3Error("Remote server did not return a valid Prism media response.") from exc
            if not isinstance(info, dict) or "counts" not in info:
                raise H3Error("Remote server returned an unexpected media info format.")
            if kind == "tailscale" and info.get("private_workshop") is not True:
                raise H3Error("This Tailscale peer is not serving private Workshop media.")
        except BaseException:
            transport.close()
            raise

        latency_ms = max(1, int((time.monotonic() - t0) * 1000))
        counts = info.get("counts") if isinstance(info.get("counts"), dict) else {}
        caps = RemoteCapabilities.from_info(info)
        session = RemoteMediaSession(
            id=uuid.uuid4().hex[:10],
            kind=kind,
            base_url=base_url,
            label=label,
            app=str(info.get("app") or "Remote server"),
            transport=transport,
            capabilities=caps,
            peer_id=peer_id or None,
            direct=direct,
            relay=relay,
            private_workshop=bool(info.get("private_workshop")),
            counts={k: int(counts.get(k, 0)) for k in KINDS},
            total_bytes=int(info.get("total_bytes") or 0),
            latency_ms=latency_ms,
        )
        previous = None
        with sessions_lock:
            previous = sessions.get(owner)
            sessions[owner] = session
        if previous is not None:
            previous.close()
        return {"remote": session.public()}

    @app.post(f"{API}/remote/disconnect", include_in_schema=False)
    @guarded
    def remote_disconnect(request: Request):
        owner = owner_of(request)
        with sessions_lock:
            previous = sessions.pop(owner, None)
        if previous is not None:
            previous.close()
        return {"remote": None}

    # Browsing & Cached Media Proxy ----------------------------------------------
    @app.get(f"{API}/remote/items", include_in_schema=False)
    @guarded
    def remote_items(
        request: Request,
        mode: str = ALL_KIND,
        query: str = "",
        favorite: bool = False,
        engine: str = "",
        sort: str = "newest",
        limit: int = PAGE_SIZE,
        offset: int = 0,
    ):
        owner = owner_of(request)
        session = get_session(owner)
        if mode not in VIEW_KINDS:
            raise H3Error("Choose All, Video, Image or Audio.")
        params: dict[str, str] = {
            "mode": mode,
            "query": query or "",
            "favorite": "true" if favorite else "false",
            "engine": engine or "",
            "sort": sort or "newest",
            "limit": str(max(1, min(int(limit), 2000))),
        }
        bounded_offset = max(0, int(offset or 0))
        if bounded_offset > 0:
            params["offset"] = str(bounded_offset)
        try:
            response = session.transport.get("/items", params=params, retry=True)
        except httpx.RequestError as exc:
            raise H3Error(f"Could not reach {session.label}: {exc}") from exc
        if response.status_code >= 400:
            raise translate_remote_error(response, session.base_url)
        data = response.json()
        if not isinstance(data, dict) or not isinstance(data.get("items"), list):
            raise H3Error("Remote server returned an unexpected media list.")

        rewritten: list[dict[str, Any]] = []
        for entry in data["items"]:
            if not isinstance(entry, dict):
                continue
            thumb_name = str(entry.get("thumb_name") or "")
            thumb_v = str(entry.get("thumb_v") or "")
            if thumb_name:
                thumb_url = (
                    f"{API}/remote/thumb?c={quote(session.id, safe='')}"
                    f"&name={quote(thumb_name, safe='')}"
                    + (f"&v={quote(thumb_v, safe='')}" if thumb_v else "")
                )
            else:
                thumb_url = ""
            rewritten.append({
                **entry,
                "thumb": thumb_url,
                "remote": True,
                "manage": session.manage,
            })

        if isinstance(data.get("counts"), dict):
            session.counts = {k: int(data["counts"].get(k, 0)) for k in KINDS}
        return {
            **data,
            "items": rewritten,
            "remote": session.public(),
        }

    @app.get(f"{API}/remote/item", include_in_schema=False)
    @guarded
    def remote_item(request: Request, mode: str, path: str):
        owner = owner_of(request)
        session = get_session(owner)
        try:
            response = session.transport.get("/item", params={"mode": mode, "path": path}, retry=True)
        except httpx.RequestError as exc:
            raise H3Error(f"Could not reach {session.label}: {exc}") from exc
        if response.status_code >= 400:
            raise translate_remote_error(response, session.base_url)
        item = response.json()
        if not isinstance(item, dict) or not item.get("path"):
            raise H3Error("Remote server returned an invalid media item.")
        return rewrite_item_urls(session, item, mode, path)

    @app.get(f"{API}/remote/thumb", include_in_schema=False)
    def remote_thumb(request: Request, name: str, c: str = "", v: str = ""):
        try:
            owner = owner_of(request)
            session = get_session(owner)
        except H3Error as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if c and c != session.id:
            raise HTTPException(status_code=404, detail="Remote session changed")
        if not name or Path(name).name != name:
            raise HTTPException(status_code=404, detail="Thumbnail not found")

        cache_ctrl = IMMUTABLE_MEDIA_CACHE if v else "private, max-age=3600"
        cached = session.transport.thumb_cache.get(name, v)
        if cached is not None:
            content, media_type, etag = cached
            resp_headers = {"Cache-Control": cache_ctrl, "ETag": etag}
            if is_not_modified(request, etag):
                return Response(status_code=304, headers=resp_headers)
            return Response(content=content, media_type=media_type, headers=resp_headers)

        req_headers: dict[str, str] = {}
        if "if-none-match" in request.headers:
            req_headers["If-None-Match"] = request.headers["if-none-match"]
        params = {"name": name, **({"v": v} if v else {})}
        try:
            response = session.transport.get("/thumb", params=params, headers=req_headers, retry=True)
        except httpx.RequestError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        if response.status_code == 304:
            headers_304 = {"Cache-Control": cache_ctrl}
            if "etag" in response.headers:
                headers_304["ETag"] = response.headers["etag"]
            return Response(status_code=304, headers=headers_304)
        if response.status_code >= 400:
            raise HTTPException(status_code=response.status_code, detail="Thumbnail not found")

        content = response.content
        media_type = response.headers.get("content-type", "image/jpeg")
        etag = response.headers.get("etag") or f'"{hashlib.sha256(content).hexdigest()[:24]}"'
        session.transport.thumb_cache.put(name, v, content, media_type, etag)
        resp_headers = {"Cache-Control": cache_ctrl, "ETag": etag}
        if is_not_modified(request, etag):
            return Response(status_code=304, headers=resp_headers)
        return Response(content=content, media_type=media_type, headers=resp_headers)

    @app.get(f"{API}/remote/file", include_in_schema=False)
    def remote_file(request: Request, mode: str, path: str, download: bool = False, c: str = "", v: str = ""):
        try:
            owner = owner_of(request)
            session = get_session(owner)
        except H3Error as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if c and c != session.id:
            raise HTTPException(status_code=404, detail="Remote session changed")

        req_headers: dict[str, str] = {}
        for key in ("range", "if-range", "if-none-match", "if-modified-since"):
            if key in request.headers:
                req_headers[key] = request.headers[key]

        params = {"mode": mode, "path": path, "download": "1" if download else "0", **({"v": v} if v else {})}
        stream_ctx = session.transport.stream_get("/file", params=params, headers=req_headers)
        try:
            upstream = stream_ctx.__enter__()
        except httpx.RequestError as exc:
            raise HTTPException(status_code=502, detail=f"Could not stream remote media: {exc}") from exc

        if upstream.status_code == 304:
            headers_304: dict[str, str] = {
                "Cache-Control": IMMUTABLE_MEDIA_CACHE if (v and not download) else "private, max-age=3600"
            }
            for key in ("etag", "last-modified"):
                if key in upstream.headers:
                    headers_304[key] = upstream.headers[key]
            stream_ctx.__exit__(None, None, None)
            return Response(status_code=304, headers=headers_304)

        if upstream.status_code >= 400:
            status = upstream.status_code
            stream_ctx.__exit__(None, None, None)
            raise HTTPException(status_code=status, detail="Remote file not found")

        pass_headers: dict[str, str] = {
            "Cache-Control": IMMUTABLE_MEDIA_CACHE if (v and not download) else "private, max-age=3600"
        }
        for key in (
            "content-length",
            "content-range",
            "accept-ranges",
            "content-disposition",
            "content-security-policy",
            "etag",
            "last-modified",
        ):
            if key in upstream.headers:
                pass_headers[key] = upstream.headers[key]
        media_type = upstream.headers.get("content-type") or "application/octet-stream"
        status_code = upstream.status_code

        def body_iter():
            try:
                for chunk in upstream.iter_bytes(chunk_size=STREAM_CHUNK_BYTES):
                    yield chunk
            finally:
                stream_ctx.__exit__(None, None, None)

        return StreamingResponse(body_iter(), status_code=status_code, media_type=media_type, headers=pass_headers)

    # Remote Library Management (Annotate / Delete / Scan) -----------------------
    @app.post(f"{API}/remote/annotate", include_in_schema=False)
    @guarded
    def remote_annotate(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid remote annotation request.")
        owner = owner_of(request)
        session = get_session(owner)
        if not session.manage:
            raise H3Error(f"{session.label} does not support remote library management yet. Update and redeploy it first.")
        try:
            response = session.transport.post("/annotate", json_body=body, retry=False)
        except httpx.RequestError as exc:
            raise H3Error(f"Could not reach {session.label}: {exc}") from exc
        if response.status_code >= 400:
            raise translate_remote_error(response, session.base_url)
        data = response.json()
        if isinstance(data, dict) and data.get("path") and "items" not in body:
            return rewrite_item_urls(session, data, str(body.get("mode") or ALL_KIND), str(body.get("path") or ""))
        return data

    @app.post(f"{API}/remote/delete", include_in_schema=False)
    @guarded
    def remote_delete(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid remote delete request.")
        owner = owner_of(request)
        session = get_session(owner)
        if not session.manage:
            raise H3Error(f"{session.label} does not support remote library deletion yet. Update and redeploy it first.")
        entries = _normalize_batch_items(body, require_concrete=False)
        payload = {"items": [{"mode": m, "path": p} for m, p, _ in entries]}
        try:
            response = session.transport.post("/delete", json_body=payload, retry=False)
        except httpx.RequestError as exc:
            raise H3Error(f"Could not reach {session.label}: {exc}") from exc
        if response.status_code >= 400:
            raise translate_remote_error(response, session.base_url)
        data = response.json()
        if isinstance(data, dict) and isinstance(data.get("counts"), dict):
            session.counts = {k: int(data["counts"].get(k, 0)) for k in KINDS}
        return {**(data if isinstance(data, dict) else {}), "remote": session.public()}

    @app.post(f"{API}/remote/scan", include_in_schema=False)
    @guarded
    def remote_scan_start(request: Request):
        owner = owner_of(request)
        session = get_session(owner)
        if not session.capabilities.scan:
            raise H3Error(f"{session.label} does not support remote historical scan yet.")
        try:
            response = session.transport.post("/scan", retry=False)
        except httpx.RequestError as exc:
            raise H3Error(f"Could not reach {session.label}: {exc}") from exc
        if response.status_code >= 400:
            raise translate_remote_error(response, session.base_url)
        return response.json()

    @app.get(f"{API}/remote/scan", include_in_schema=False)
    @guarded
    def remote_scan_status(request: Request):
        owner = owner_of(request)
        session = get_session(owner)
        if not session.capabilities.scan:
            raise H3Error(f"{session.label} does not support remote historical scan yet.")
        try:
            response = session.transport.get("/scan", retry=True)
        except httpx.RequestError as exc:
            raise H3Error(f"Could not reach {session.label}: {exc}") from exc
        if response.status_code >= 400:
            raise translate_remote_error(response, session.base_url)
        data = response.json()
        if isinstance(data, dict) and isinstance(data.get("counts"), dict):
            session.counts = {k: int(data["counts"].get(k, 0)) for k in KINDS}
        return {**(data if isinstance(data, dict) else {}), "remote": session.public()}

    # Parallel, Resumable, Deduplicated Pull & Push ------------------------------
    @app.post(f"{API}/remote/pull", include_in_schema=False)
    @guarded
    def remote_pull(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid remote import request.")
        owner = owner_of(request)
        session = get_session(owner)
        entries = _normalize_batch_items(body, require_concrete=False)
        conflict = normalize_conflict_mode(body.get("conflict"), default=DEFAULT_CONFLICT_MODE)
        cancel_token = MediaCancelToken()
        local_runtime, local_store = _resolve_local_catalog_runtime(pages)

        def work(run: MediaRun):
            def on_progress(snap: dict[str, Any]) -> None:
                run.progress = snap.get("progress")
                run.status = str(snap.get("status") or run.status)
                run.items = snap.get("items")
                run.summary = snap.get("summary")
                run.revision += 1

            outcome = pull_media_batch(
                session.transport,
                entries,
                remote_label=session.label,
                capabilities=session.capabilities,
                conflict=conflict,
                local_store=local_store,
                local_runtime=local_runtime,
                import_fallback=pages.import_file,
                on_local_imported=lambda: commit_shared_volume(app),
                on_progress=on_progress,
                cancel=cancel_token,
            )
            imported = outcome["imported"]
            if imported:
                run.result = imported[-1]["selected"]
                run.mode = imported[-1]["mode"]
            snap = outcome["tracker"]
            run.progress = 1.0
            run.items = snap["items"]
            run.summary = snap["summary"]
            run.status = outcome["status"]
            run.revision += 1

        run = MediaRun(
            owner,
            TRANSFER,
            TRANSFER,
            status=f"Importing {len(entries)} item(s) from {session.label}…",
            batch_paths=("remote",),
            progress=0.0,
            direction="pull",
            cancel=cancel_token,
        )
        runs[TRANSFER].start(run, work)
        return {"runs": run_payloads(owner)}

    @app.post(f"{API}/remote/push", include_in_schema=False)
    @guarded
    def remote_push(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid remote push request.")
        owner = owner_of(request)
        session = get_session(owner)
        if not session.push:
            raise H3Error(f"{session.label} does not support pushing media yet.")
        entries = _normalize_batch_items(body, require_concrete=True)
        conflict = normalize_conflict_mode(body.get("conflict"), default=DEFAULT_CONFLICT_MODE)

        resolved_items: list[tuple[Path, str]] = []
        for item_mode, item_path, _name in entries:
            managed = pages.managed(item_path, item_mode)
            resolved_items.append((managed, item_mode))

        cancel_token = MediaCancelToken()
        _local_rt, local_store = _resolve_local_catalog_runtime(pages)

        def work(run: MediaRun):
            def on_progress(snap: dict[str, Any]) -> None:
                run.progress = snap.get("progress")
                run.status = str(snap.get("status") or run.status)
                run.items = snap.get("items")
                run.summary = snap.get("summary")
                run.revision += 1

            outcome = push_media_batch(
                session.transport,
                resolved_items,
                remote_label=session.label,
                capabilities=session.capabilities,
                conflict=conflict,
                local_store=local_store,
                on_progress=on_progress,
                cancel=cancel_token,
            )
            snap = outcome["tracker"]
            run.progress = 1.0
            run.items = snap["items"]
            run.summary = snap["summary"]
            run.status = outcome["status"]
            run.revision += 1

        run = MediaRun(
            owner,
            TRANSFER,
            TRANSFER,
            status=f"Pushing {len(resolved_items)} item(s) to {session.label}…",
            batch_paths=("remote",),
            progress=0.0,
            direction="push",
            cancel=cancel_token,
        )
        runs[TRANSFER].start(run, work)
        return {"runs": run_payloads(owner)}

    @app.post(f"{API}/remote/download-batch", include_in_schema=False)
    @guarded
    def remote_download_batch(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid remote batch download request.")
        owner = owner_of(request)
        session = get_session(owner)
        entries = _normalize_batch_items(body, require_concrete=False)
        tmp = tempfile.NamedTemporaryFile(prefix="h3-remote-media-batch-", suffix=".zip", delete=False)
        tmp_path = Path(tmp.name)
        tmp.close()
        try:
            download_remote_zip(session.transport, entries, tmp_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return FileResponse(
            tmp_path,
            media_type="application/zip",
            filename=f"remote-media-batch-{len(entries)}.zip",
            headers={"Cache-Control": "no-store"},
            background=BackgroundTask(tmp_path.unlink, missing_ok=True),
        )

    @app.post(f"{API}/remote/transfer/stop", include_in_schema=False)
    @guarded
    def remote_transfer_stop(request: Request, body: dict = Body(default_factory=dict)):
        owner = owner_of(request)
        active = runs[TRANSFER].latest(owner, TRANSFER)
        if active is None or active.finished_at is not None:
            return {"message": "No remote media transfer is running.", "runs": run_payloads(owner)}
        raw_index = body.get("index") if isinstance(body, dict) else None
        stop_all = not isinstance(body, dict) or raw_index is None or bool(body.get("all"))
        if not stop_all and active.cancel is not None:
            try:
                idx = int(raw_index)
            except (TypeError, ValueError) as exc:
                raise H3Error("Invalid transfer item index.") from exc
            active.cancel.cancel_item(idx)
            if active.items and 0 <= idx < len(active.items):
                updated = [dict(it) for it in active.items]
                if updated[idx].get("state") not in {"done", "skipped", "cancelled", "failed"}:
                    updated[idx]["phase"] = "Cancelling…"
                active.items = updated
            active.revision += 1
            return {"message": f"Cancelling item #{idx + 1}…", "runs": run_payloads(owner)}

        active.stop_requested.set()
        if active.cancel is not None:
            active.cancel.cancel_all()
        active.status = "Stopping remote media transfer…"
        active.revision += 1
        return {"message": "Stopping remote media transfer…", "runs": run_payloads(owner)}

    return public_session
