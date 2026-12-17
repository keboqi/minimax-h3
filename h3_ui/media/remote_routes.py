"""Local Media page routes for browsing remote media (view-only) and batch pull/push."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import mimetypes
from pathlib import Path
import shutil
import tempfile
from threading import RLock
from typing import Any, Callable
from urllib.parse import quote, urlsplit
import uuid

import zipfile

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from starlette.background import BackgroundTask
import httpx

from h3_app.errors import H3Error
from h3_app.jobs import JOBS
from h3_app.project_transfer import build_auth_headers, tailscale
from h3_app.project_transfer.constants import normalize_server_url
from h3_app.project_transfer.tailscale import http_client_options
from h3_app.provenance import read_snapshot, write_snapshot

from ..page_routes import owner_of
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
from .transfer_routes import MEDIA_TRANSFER_PREFIX

_STREAM_CHUNK = 256 * 1024


@dataclass
class RemoteMediaSession:
    id: str
    kind: str  # "tailscale" | "url"
    base_url: str
    label: str
    app: str
    peer_id: str | None = None
    proxy: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    push: bool = True
    private_workshop: bool = False
    counts: dict[str, int] = field(default_factory=dict)

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "app": self.app,
            "peer_id": self.peer_id,
            "target": self.label if self.kind == "tailscale" else self.base_url,
            "push": self.push,
            "private_workshop": self.private_workshop,
            "counts": dict(self.counts),
        }


def _translate_remote_error(response: httpx.Response, base_url: str) -> H3Error:
    detail = ""
    try:
        payload = response.json()
        if isinstance(payload, dict) and payload.get("detail"):
            detail = str(payload["detail"])
    except (ValueError, TypeError):
        pass
    if response.status_code in (401, 403):
        return H3Error("Authentication failed on the remote server. Check Modal-Key and Modal-Secret.")
    if response.status_code == 404:
        return H3Error(
            detail or f"{base_url} does not support remote media yet. Update and redeploy it first."
        )
    if detail:
        return H3Error(detail)
    return H3Error(f"Remote server returned HTTP {response.status_code}.")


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


def install_media_remote_routes(
    app: FastAPI,
    pages: MediaPageState,
    runs: dict[str, Runs],
    run_payloads: Callable[[str], dict[str, Any]],
) -> Callable[[str], dict[str, Any] | None]:
    """Install `/media/api/remote/*` routes and return a helper to read an owner's active connection."""
    sessions_lock = RLock()
    sessions: dict[str, RemoteMediaSession] = {}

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

    def client_options(session: RemoteMediaSession) -> dict[str, Any]:
        return http_client_options(session.proxy if session.kind == "tailscale" else None)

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
        if peer_id:
            peer, proxy = tailscale.peer_target(peer_id)
            base_url = peer.url
            headers: dict[str, str] = {}
            timeout = 10.0
            kind = "tailscale"
            label = peer.name
        else:
            raw_url = str(body.get("url") or "").strip()
            base_url = normalize_server_url(raw_url)
            headers = build_auth_headers(
                str(body.get("modal_key") or ""),
                str(body.get("modal_secret") or ""),
            )
            proxy = None
            timeout = 20.0
            kind = "url"
            label = _label_from_url(base_url)

        with httpx.Client(timeout=timeout, **http_client_options(proxy)) as client:
            try:
                response = client.get(f"{base_url}{MEDIA_TRANSFER_PREFIX}/info", headers=headers)
            except httpx.RequestError as exc:
                raise H3Error(f"Could not reach {label}: {exc}") from exc
        if response.status_code >= 400:
            raise _translate_remote_error(response, base_url)
        try:
            info = response.json()
        except (ValueError, TypeError) as exc:
            raise H3Error("Remote server did not return a valid Prism media response.") from exc
        if not isinstance(info, dict) or "counts" not in info:
            raise H3Error("Remote server returned an unexpected media info format.")
        if kind == "tailscale" and info.get("private_workshop") is not True:
            raise H3Error("This Tailscale peer is not serving private Workshop media.")

        counts = info.get("counts") if isinstance(info.get("counts"), dict) else {}
        session = RemoteMediaSession(
            id=uuid.uuid4().hex[:10],
            kind=kind,
            base_url=base_url,
            label=label,
            app=str(info.get("app") or "Remote server"),
            peer_id=peer_id or None,
            proxy=proxy,
            headers=headers,
            push=bool(info.get("push", True)),
            private_workshop=bool(info.get("private_workshop")),
            counts={k: int(counts.get(k, 0)) for k in KINDS},
        )
        with sessions_lock:
            sessions[owner] = session
        return {"remote": session.public()}

    @app.post(f"{API}/remote/disconnect", include_in_schema=False)
    @guarded
    def remote_disconnect(request: Request):
        owner = owner_of(request)
        with sessions_lock:
            sessions.pop(owner, None)
        return {"remote": None}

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
    ):
        owner = owner_of(request)
        session = get_session(owner)
        if mode not in VIEW_KINDS:
            raise H3Error("Choose All, Video, Image or Audio.")
        params = {
            "mode": mode,
            "query": query or "",
            "favorite": "true" if favorite else "false",
            "engine": engine or "",
            "sort": sort or "newest",
            "limit": str(max(1, min(int(limit), 2000))),
        }
        with httpx.Client(timeout=30.0, **client_options(session)) as client:
            try:
                response = client.get(
                    f"{session.base_url}{MEDIA_TRANSFER_PREFIX}/items",
                    params=params,
                    headers=session.headers,
                )
            except httpx.RequestError as exc:
                raise H3Error(f"Could not reach {session.label}: {exc}") from exc
        if response.status_code >= 400:
            raise _translate_remote_error(response, session.base_url)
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
        with httpx.Client(timeout=30.0, **client_options(session)) as client:
            try:
                response = client.get(
                    f"{session.base_url}{MEDIA_TRANSFER_PREFIX}/item",
                    params={"mode": mode, "path": path},
                    headers=session.headers,
                )
            except httpx.RequestError as exc:
                raise H3Error(f"Could not reach {session.label}: {exc}") from exc
        if response.status_code >= 400:
            raise _translate_remote_error(response, session.base_url)
        item = response.json()
        if not isinstance(item, dict) or not item.get("path"):
            raise H3Error("Remote server returned an invalid media item.")
        item_mode = str(item.get("mode") or mode)
        item_path = str(item.get("path") or path)
        base_file = (
            f"{API}/remote/file?c={quote(session.id, safe='')}"
            f"&mode={quote(item_mode, safe='')}"
            f"&path={quote(item_path, safe='')}"
        )
        item["url"] = base_file
        item["download"] = f"{base_file}&download=1"
        item["remote"] = True
        return item

    @app.get(f"{API}/remote/thumb", include_in_schema=False)
    def remote_thumb(request: Request, name: str, c: str = ""):
        try:
            owner = owner_of(request)
            session = get_session(owner)
        except H3Error as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not name or Path(name).name != name:
            raise HTTPException(status_code=404, detail="Thumbnail not found")
        with httpx.Client(timeout=20.0, **client_options(session)) as client:
            try:
                response = client.get(
                    f"{session.base_url}{MEDIA_TRANSFER_PREFIX}/thumb",
                    params={"name": name},
                    headers=session.headers,
                )
            except httpx.RequestError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
        if response.status_code >= 400:
            raise HTTPException(status_code=response.status_code, detail="Thumbnail not found")
        return Response(
            content=response.content,
            media_type=response.headers.get("content-type", "image/jpeg"),
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.get(f"{API}/remote/file", include_in_schema=False)
    def remote_file(request: Request, mode: str, path: str, download: bool = False, c: str = ""):
        try:
            owner = owner_of(request)
            session = get_session(owner)
        except H3Error as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        req_headers = dict(session.headers)
        if "range" in request.headers:
            req_headers["Range"] = request.headers["range"]

        client = httpx.Client(timeout=httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0), **client_options(session))
        stream_ctx = client.stream(
            "GET",
            f"{session.base_url}{MEDIA_TRANSFER_PREFIX}/file",
            params={"mode": mode, "path": path, "download": "1" if download else "0"},
            headers=req_headers,
        )
        try:
            upstream = stream_ctx.__enter__()
        except httpx.RequestError as exc:
            client.close()
            raise HTTPException(status_code=502, detail=f"Could not stream remote media: {exc}") from exc

        if upstream.status_code >= 400:
            status = upstream.status_code
            stream_ctx.__exit__(None, None, None)
            client.close()
            raise HTTPException(status_code=status, detail="Remote file not found")

        pass_headers: dict[str, str] = {"Cache-Control": "private, max-age=3600"}
        for key in ("content-length", "content-range", "accept-ranges", "content-disposition", "content-security-policy"):
            if key in upstream.headers:
                pass_headers[key] = upstream.headers[key]
        media_type = upstream.headers.get("content-type") or "application/octet-stream"
        status_code = upstream.status_code

        def body_iter():
            try:
                for chunk in upstream.iter_bytes(chunk_size=_STREAM_CHUNK):
                    yield chunk
            finally:
                try:
                    stream_ctx.__exit__(None, None, None)
                finally:
                    client.close()

        return StreamingResponse(body_iter(), status_code=status_code, media_type=media_type, headers=pass_headers)

    @app.post(f"{API}/remote/pull", include_in_schema=False)
    @guarded
    def remote_pull(request: Request, body: dict = Body(...)):
        if not isinstance(body, dict):
            raise H3Error("Invalid remote import request.")
        owner = owner_of(request)
        session = get_session(owner)
        entries = _normalize_batch_items(body, require_concrete=False)

        def work(run: MediaRun):
            imported: list[dict[str, Any]] = []
            failed: list[str] = []
            total = len(entries)
            opts = client_options(session)
            with httpx.Client(timeout=httpx.Timeout(connect=15.0, read=300.0, write=60.0, pool=15.0), **opts) as client:
                for idx, (item_mode, item_path, item_name) in enumerate(entries, start=1):
                    if run.stop_requested.is_set():
                        break
                    run.status = f"Importing {idx}/{total} from {session.label}: {item_name}…"
                    run.revision += 1
                    folder = Path(tempfile.mkdtemp(prefix="h3-media-pull-"))
                    try:
                        snap_payload: dict[str, Any] = {}
                        remote_tags: list[str] = []
                        remote_fav = False
                        try:
                            snap_res = client.get(
                                f"{session.base_url}{MEDIA_TRANSFER_PREFIX}/snapshot",
                                params={"mode": item_mode, "path": item_path},
                                headers=session.headers,
                                timeout=15.0,
                            )
                            if snap_res.status_code == 200:
                                snap_data = snap_res.json()
                                if isinstance(snap_data, dict):
                                    if isinstance(snap_data.get("snapshot"), dict):
                                        snap_payload = {
                                            k: v for k, v in snap_data["snapshot"].items()
                                            if k not in {"asset_id", "output", "source_asset_ids"}
                                        }
                                    if isinstance(snap_data.get("tags"), list):
                                        remote_tags = [str(t).strip() for t in snap_data["tags"] if str(t).strip()]
                                    remote_fav = bool(snap_data.get("favorite"))
                        except Exception:
                            pass

                        download_path = folder / uuid.uuid4().hex
                        with client.stream(
                            "GET",
                            f"{session.base_url}{MEDIA_TRANSFER_PREFIX}/file",
                            params={"mode": item_mode, "path": item_path},
                            headers=session.headers,
                        ) as upstream:
                            if upstream.status_code >= 400:
                                raise _translate_remote_error(upstream, session.base_url)
                            with download_path.open("wb") as handle:
                                for chunk in upstream.iter_bytes(chunk_size=_STREAM_CHUNK):
                                    if run.stop_requested.is_set():
                                        break
                                    handle.write(chunk)
                        if run.stop_requested.is_set():
                            break

                        entry = pages.import_file(download_path, item_name)
                        imported_path = Path(entry["selected"])
                        if snap_payload:
                            try:
                                write_snapshot(imported_path, snap_payload, record_job=False)
                            except OSError:
                                pass
                        if remote_tags or remote_fav:
                            row = pages.asset_row(imported_path)
                            if row is not None:
                                existing = json.loads(row["tags"]) if isinstance(row.get("tags"), str) else []
                                merged_tags = list(dict.fromkeys([*existing, *remote_tags]))
                                JOBS.store.annotate(row["id"], tags=merged_tags, favorite=remote_fav or bool(row.get("favorite")))
                        imported.append(entry)
                    except (H3Error, OSError, ValueError, httpx.HTTPError) as exc:
                        failed.append(f"{item_name} ({exc})")
                    finally:
                        shutil.rmtree(folder, ignore_errors=True)

            if imported:
                run.result = imported[-1]["selected"]
                run.mode = imported[-1]["mode"]
            if run.stop_requested.is_set():
                run.status = f"Import interrupted. {len(imported)} of {total} imported from {session.label}."
            elif not imported and failed:
                raise H3Error(f"Could not import from {session.label}: {'; '.join(failed[:3])}")
            else:
                noun = "item" if len(imported) == 1 else "items"
                summary = f"Imported {len(imported)} {noun} from {session.label}."
                if failed:
                    summary += f" Failed ({len(failed)}): {'; '.join(failed[:3])}"
                run.status = summary
            run.revision += 1

        run = MediaRun(owner, TRANSFER, TRANSFER, status=f"Importing {len(entries)} item(s) from {session.label}…", batch_paths=("remote",))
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

        resolved_items: list[tuple[Path, str]] = []
        for item_mode, item_path, _name in entries:
            managed = pages.managed(item_path, item_mode)
            resolved_items.append((managed, item_mode))

        def work(run: MediaRun):
            pushed = 0
            failed: list[str] = []
            total = len(resolved_items)
            opts = client_options(session)
            with httpx.Client(timeout=httpx.Timeout(connect=15.0, read=300.0, write=300.0, pool=15.0), **opts) as client:
                for idx, (local_file, item_mode) in enumerate(resolved_items, start=1):
                    if run.stop_requested.is_set():
                        break
                    run.status = f"Pushing {idx}/{total} to {session.label}: {local_file.name}…"
                    run.revision += 1
                    try:
                        snapshot = read_snapshot(local_file)
                        row = pages.asset_row(local_file)
                        tags_str = ""
                        fav_str = "0"
                        if row is not None:
                            raw_tags = row.get("tags")
                            try:
                                parsed_tags = json.loads(raw_tags) if isinstance(raw_tags, str) else list(raw_tags or ())
                            except ValueError:
                                parsed_tags = []
                            tags_str = ", ".join(str(t).strip() for t in parsed_tags if str(t).strip())
                            fav_str = "1" if row.get("favorite") else "0"
                        mime = mimetypes.guess_type(local_file.name)[0] or "application/octet-stream"
                        form_data = {
                            "filename": local_file.name,
                            "mode": item_mode,
                            "tags": tags_str,
                            "favorite": fav_str,
                            "snapshot_json": json.dumps(snapshot, ensure_ascii=False) if snapshot else "",
                        }
                        with local_file.open("rb") as handle:
                            res = client.post(
                                f"{session.base_url}{MEDIA_TRANSFER_PREFIX}/import",
                                headers=session.headers,
                                data=form_data,
                                files={"file": (local_file.name, handle, mime)},
                            )
                        if res.status_code >= 400:
                            raise _translate_remote_error(res, session.base_url)
                        pushed += 1
                    except (H3Error, OSError, ValueError, httpx.HTTPError) as exc:
                        failed.append(f"{local_file.name} ({exc})")

            if run.stop_requested.is_set():
                run.status = f"Push interrupted. {pushed} of {total} pushed to {session.label}."
            elif pushed == 0 and failed:
                raise H3Error(f"Could not push to {session.label}: {'; '.join(failed[:3])}")
            else:
                noun = "item" if pushed == 1 else "items"
                summary = f"Pushed {pushed} {noun} to {session.label}."
                if failed:
                    summary += f" Failed ({len(failed)}): {'; '.join(failed[:3])}"
                run.status = summary
            run.revision += 1

        run = MediaRun(owner, TRANSFER, TRANSFER, status=f"Pushing {len(resolved_items)} item(s) to {session.label}…", batch_paths=("remote",))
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
        opts = client_options(session)
        try:
            with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_STORED) as zf:
                used: set[str] = set()
                with httpx.Client(timeout=httpx.Timeout(connect=15.0, read=300.0, write=60.0, pool=15.0), **opts) as client:
                    for idx, (item_mode, item_path, item_name) in enumerate(entries, start=1):
                        safe_name = Path(item_name).name or f"item_{idx}"
                        arc = f"{idx:02d}_{safe_name}"
                        if arc in used:
                            arc = f"{idx:02d}_{uuid.uuid4().hex[:6]}_{safe_name}"
                        used.add(arc)
                        with client.stream(
                            "GET",
                            f"{session.base_url}{MEDIA_TRANSFER_PREFIX}/file",
                            params={"mode": item_mode, "path": item_path},
                            headers=session.headers,
                        ) as upstream:
                            if upstream.status_code >= 400:
                                raise _translate_remote_error(upstream, session.base_url)
                            with zf.open(arc, "w") as entry_handle:
                                for chunk in upstream.iter_bytes(chunk_size=_STREAM_CHUNK):
                                    entry_handle.write(chunk)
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
    def remote_transfer_stop(request: Request):
        owner = owner_of(request)
        active = runs[TRANSFER].latest(owner, TRANSFER)
        if active is None or active.finished_at is not None:
            return {"message": "No remote media transfer is running.", "runs": run_payloads(owner)}
        active.stop_requested.set()
        active.status = "Stopping remote transfer after current item…"
        active.revision += 1
        return {"message": "Stopping remote media transfer…", "runs": run_payloads(owner)}

    return public_session
