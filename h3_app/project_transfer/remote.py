"""Remote HTTP project discovery, parallel range downloads, delta negotiation, and batch import."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import zipfile

import httpx

import h3_app.project_transfer as _pkg
from h3_app.errors import H3Error

from .archive import (
    _LocalOverwriteState,
    _MissingReusedFileError,
    _format_bytes,
    _plural,
    _register_imported_media_batch,
    _transfer_result,
)
from .catalog import _build_local_lookup
from .constants import (
    CONFLICT_MODES,
    KIND_LABELS,
    MAX_KNOWN_DIGESTS,
    PROJECT_KINDS,
    TRANSFER_HEADER,
    _HTTP_MAX_ATTEMPTS,
    _IO_CHUNK_BYTES,
    _MAX_ARCHIVE_RANGE_WORKERS,
    _MAX_PARALLEL_DOWNLOADS,
    _MAX_PARALLEL_UPLOADS,
    _STREAM_CHUNK_BYTES,
    _TRANSIENT_HTTP_STATUSES,
    normalize_server_url,
    normalize_storyboard_takes,
)
from .service import build_project_export_plan, export_project_archive, export_project_delta_archive, import_project_archive
from .tailscale import http_client_options

def _translate_http_error(response: httpx.Response, base_url: str) -> H3Error:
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
            detail or f"{base_url} does not support project transfer yet. Update and redeploy it first."
        )
    if detail:
        return H3Error(detail)
    return H3Error(f"Remote server returned HTTP {response.status_code}.")


def _retry_sleep_seconds(attempt: int, response: httpx.Response | None = None) -> float:
    if response is not None:
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                parsed = float(retry_after)
                if 0 < parsed <= 10.0:
                    return parsed
            except ValueError:
                pass
    return min(4.0, 0.25 * (2**attempt))


def fetch_remote_projects(
    base_url: str, *, headers: dict[str, str] | None = None, timeout: float = 30.0,
    proxy: str | None = None,
) -> dict[str, Any]:
    """Query a remote Prism Studio or Workshop server for its exportable projects."""
    normalized = normalize_server_url(base_url)
    response: httpx.Response | None = None
    with httpx.Client(timeout=timeout, **http_client_options(proxy)) as client:
        for attempt in range(_HTTP_MAX_ATTEMPTS):
            try:
                response = client.get(f"{normalized}/api/projects/transfer/list", headers=headers or {})
            except httpx.RequestError as exc:
                if attempt + 1 < _HTTP_MAX_ATTEMPTS:
                    time.sleep(_pkg._retry_sleep_seconds(attempt))
                    continue
                raise H3Error(f"Could not reach {normalized}: {exc}") from exc
            if response.status_code in _TRANSIENT_HTTP_STATUSES and attempt + 1 < _HTTP_MAX_ATTEMPTS:
                time.sleep(_pkg._retry_sleep_seconds(attempt, response))
                continue
            break
    assert response is not None
    if response.status_code >= 400:
        raise _translate_http_error(response, normalized)
    try:
        data = response.json()
    except (ValueError, TypeError) as exc:
        raise H3Error("Remote server did not return a valid Prism project list.") from exc
    if not isinstance(data, dict) or not isinstance(data.get("projects"), list):
        raise H3Error("Remote server returned an unexpected project list format.")
    return data


@dataclass
class _PreparedPush:
    kind: str
    project_id: str
    display: str
    immediate_result: dict[str, Any] | None = None
    archive_path: Path | None = None
    upload_params: dict[str, str] | None = None


def _upload_archive_multipart(
    client: httpx.Client,
    upload_url: str,
    base_url: str,
    archive: Path,
    size: int,
    upload_params: Mapping[str, str],
    display: str,
    progress: Callable[[str], None],
) -> dict[str, Any] | None:
    """Upload ``archive`` across parallel byte-range streams; returns ``None`` if unsupported by Workshop."""
    init_resp: httpx.Response | None = None
    for attempt in range(_HTTP_MAX_ATTEMPTS):
        try:
            init_resp = client.post(f"{upload_url}/init", params={"size": str(size)})
        except httpx.RequestError:
            if attempt + 1 < _HTTP_MAX_ATTEMPTS:
                time.sleep(_pkg._retry_sleep_seconds(attempt))
                continue
            raise
        if init_resp.status_code in (404, 405):
            return None
        if init_resp.status_code in _TRANSIENT_HTTP_STATUSES and attempt + 1 < _HTTP_MAX_ATTEMPTS:
            time.sleep(_pkg._retry_sleep_seconds(attempt, init_resp))
            continue
        break
    assert init_resp is not None
    if not init_resp.is_success:
        raise _translate_http_error(init_resp, base_url)
    init_payload = init_resp.json()
    upload_id = str(init_payload.get("upload_id") or "") if isinstance(init_payload, dict) else ""
    if not upload_id:
        raise H3Error("Workshop did not return a valid upload session.")

    part_workers = min(_MAX_PARALLEL_UPLOADS, max(2, (size + _IO_CHUNK_BYTES - 1) // _IO_CHUNK_BYTES))
    span = (size + part_workers - 1) // part_workers
    sent_lock = threading.Lock()
    sent_total = 0
    last_report = time.monotonic()

    def report_delta(delta: int) -> None:
        nonlocal sent_total, last_report
        msg: str | None = None
        with sent_lock:
            sent_total += delta
            now = time.monotonic()
            if now - last_report >= 0.4:
                last_report = now
                msg = f"Uploading {display} · {_format_bytes(sent_total)} of {_format_bytes(size)}"
        if msg is not None:
            progress(msg)

    def send_part(first: int, end_excl: int) -> None:
        part_len = end_excl - first
        for attempt in range(_HTTP_MAX_ATTEMPTS):
            part_sent = 0

            def part_chunks():
                nonlocal part_sent
                remaining = part_len
                with archive.open("rb") as handle:
                    handle.seek(first)
                    while remaining > 0:
                        chunk = handle.read(min(_IO_CHUNK_BYTES, remaining))
                        if not chunk:
                            break
                        remaining -= len(chunk)
                        part_sent += len(chunk)
                        yield chunk
                        report_delta(len(chunk))

            resp: httpx.Response | None = None
            try:
                resp = client.put(
                    f"{upload_url}/part",
                    params={"upload_id": upload_id, "offset": str(first)},
                    headers={"Content-Type": "application/octet-stream", "Content-Length": str(part_len)},
                    content=part_chunks(),
                )
                if resp.is_success:
                    return
                if resp.status_code not in _TRANSIENT_HTTP_STATUSES or attempt + 1 >= _HTTP_MAX_ATTEMPTS:
                    raise _translate_http_error(resp, base_url)
            except httpx.RequestError:
                if attempt + 1 >= _HTTP_MAX_ATTEMPTS:
                    raise
            if part_sent:
                with sent_lock:
                    nonlocal sent_total
                    sent_total = max(0, sent_total - part_sent)
            time.sleep(_pkg._retry_sleep_seconds(attempt, resp))

    completed = False
    try:
        with ThreadPoolExecutor(max_workers=part_workers, thread_name_prefix="h3-push-part") as pool:
            futures = [
                pool.submit(send_part, first, min(first + span, size))
                for first in range(0, size, span)
            ]
            for fut in futures:
                fut.result()
        progress(f"Saving {display} on Workshop…")
        comp_resp = client.post(
            f"{upload_url}/complete",
            params={**upload_params, "upload_id": upload_id},
        )
        if not comp_resp.is_success:
            raise _translate_http_error(comp_resp, base_url)
        completed = True
        result = comp_resp.json()
        if not isinstance(result, dict) or not result.get("message"):
            raise H3Error("Workshop did not confirm the save.")
        return result
    finally:
        if not completed:
            try:
                client.delete(f"{upload_url}/{upload_id}")
            except httpx.RequestError:
                pass


def push_remote_projects(
    base_url: str, selections: Sequence, *, store, runtime, conflict: str,
    storyboard_takes: str, proxy: str, progress: Callable[[str], None],
) -> list[dict[str, Any]]:
    """Push selected projects, reusing content on overwrite, skipping existing fast, and pipelining prep."""
    if conflict not in CONFLICT_MODES:
        raise H3Error(f"Unsupported conflict mode: {conflict!r}")
    takes_mode = normalize_storyboard_takes(storyboard_takes)
    items = [_normalize_selection_item(entry) for entry in selections]
    if not items:
        return []

    total_items = len(items)
    results: list[dict[str, Any]] = []
    timeout = httpx.Timeout(60, connect=10, read=600)
    limits = httpx.Limits(max_connections=16, max_keepalive_connections=12, keepalive_expiry=30.0)
    normalized_base = base_url.rstrip("/")
    upload_url = f"{normalized_base}/api/projects/transfer/upload"
    multipart_supported = True
    has_uncommitted_changes = False

    with (
        TemporaryDirectory(prefix="h3-project-push-") as directory,
        httpx.Client(timeout=timeout, limits=limits, **http_client_options(proxy)) as client,
    ):
        tmp_root = Path(directory)

        def prepare_item(idx: int) -> _PreparedPush:
            kind, project_id, name = items[idx]
            display = name or project_id
            archive = tmp_root / f"project_{idx}.zip"
            upload_params: dict[str, str] = {"conflict": conflict}
            target: dict[str, Any] = {}

            if conflict in {"overwrite", "skip"}:
                if idx == 0 or total_items == 1:
                    progress(f"Checking {display} on Workshop…")
                query_params: dict[str, str] = {
                    "kind": kind,
                    "id": project_id,
                    "name": name or "",
                    "storyboard_takes": takes_mode,
                }
                if conflict == "skip":
                    query_params["conflict"] = "skip"
                response = client.get(f"{upload_url}/overwrite", params=query_params)
                if response.status_code not in (404, 405):
                    if not response.is_success:
                        raise _translate_http_error(response, normalized_base)
                    parsed = response.json()
                    if not isinstance(parsed, dict):
                        raise H3Error("Workshop returned an invalid overwrite target.")
                    target = parsed

            if conflict == "skip" and target.get("id"):
                local_id = str(target["id"])
                local_name = str(target.get("name") or local_id)
                orig_name = (name or local_name) if kind in {"storyboard", "remake"} else local_name
                return _PreparedPush(
                    kind=kind,
                    project_id=project_id,
                    display=display,
                    immediate_result=_transfer_result(
                        kind, project_id, orig_name, local_id, local_name, "skipped"
                    ),
                )

            if idx == 0 or total_items == 1:
                progress(f"Preparing {display}…")
            plan = None
            if conflict == "overwrite" and (tree_digest := target.get("tree_digest")):
                plan = build_project_export_plan(
                    kind, project_id, store=store, runtime=runtime,
                    storyboard_takes=takes_mode, compute_digests=True,
                )
                if plan.portable_digest == tree_digest:
                    return _PreparedPush(
                        kind=kind,
                        project_id=project_id,
                        display=display,
                        immediate_result=_transfer_result(
                            kind, project_id, plan.display_name,
                            target["id"], target["name"], "up_to_date",
                        ),
                    )
                known = target.get("known_digests") or ()
                if plan.reusable_digests.intersection(known):
                    export_project_delta_archive(
                        kind, project_id, archive, store=store, runtime=runtime,
                        storyboard_takes=takes_mode, known_digests=known, plan=plan,
                    )
                    upload_params["expected_local_digest"] = str(tree_digest)
            if not archive.exists():
                extra = {"plan": plan} if plan is not None else {}
                export_project_archive(
                    kind, project_id, archive, store=store, runtime=runtime,
                    storyboard_takes=takes_mode, **extra,
                )
            return _PreparedPush(
                kind=kind,
                project_id=project_id,
                display=display,
                archive_path=archive,
                upload_params=upload_params,
            )

        def send_prepared(idx: int, prepared: _PreparedPush) -> dict[str, Any]:
            nonlocal multipart_supported, has_uncommitted_changes
            if prepared.immediate_result is not None:
                return prepared.immediate_result
            assert prepared.archive_path is not None and prepared.upload_params is not None
            archive = prepared.archive_path
            display = prepared.display
            upload_params = dict(prepared.upload_params)
            commit_now = idx == total_items - 1
            if total_items > 1 and not commit_now:
                upload_params["commit"] = "false"

            size = archive.stat().st_size
            progress(f"Uploading {display} to Workshop…")
            result: dict[str, Any] | None = None
            if multipart_supported and size >= _pkg._PARALLEL_UPLOAD_MIN_BYTES:
                result = _upload_archive_multipart(
                    client, upload_url, normalized_base, archive, size, upload_params, display, progress
                )
                if result is None:
                    multipart_supported = False

            if result is None:
                def chunks():
                    sent = 0
                    last_report = time.monotonic()
                    with archive.open("rb") as handle:
                        while chunk := handle.read(_IO_CHUNK_BYTES):
                            yield chunk
                            sent += len(chunk)
                            now = time.monotonic()
                            if now - last_report >= 0.5:
                                progress(f"Uploading {display} · {_format_bytes(sent)} of {_format_bytes(size)}")
                                last_report = now
                    progress(f"Saving {display} on Workshop…")

                response = client.put(
                    upload_url, params=upload_params,
                    headers={"Content-Type": "application/zip", "Content-Length": str(size)},
                    content=chunks(),
                )
                if not response.is_success:
                    raise _translate_http_error(response, normalized_base)
                parsed = response.json()
                if not isinstance(parsed, dict) or not parsed.get("message"):
                    raise H3Error("Workshop did not confirm the save.")
                result = parsed

            if result.get("status") in {"imported", "renamed", "overwritten"}:
                has_uncommitted_changes = not commit_now
            return result

        try:
            if total_items == 1:
                kind, project_id, name = items[0]
                display = name or project_id
                archive = tmp_root / "project_0.zip"
                try:
                    prepared = prepare_item(0)
                    results.append(send_prepared(0, prepared))
                except (H3Error, OSError, ValueError, TypeError, KeyError, httpx.RequestError) as exc:
                    results.append({
                        "kind": kind, "source_id": project_id, "source_name": display,
                        "status": "failed", "message": f'Could not confirm push of "{display}": {exc}',
                    })
                finally:
                    archive.unlink(missing_ok=True)
            else:
                prep_workers = min(_MAX_PARALLEL_DOWNLOADS, total_items)
                with ThreadPoolExecutor(max_workers=prep_workers, thread_name_prefix="h3-push-prep") as pool:
                    in_flight: dict[int, Future[_PreparedPush]] = {}
                    next_submit = 0

                    def refill() -> None:
                        nonlocal next_submit
                        while len(in_flight) < prep_workers and next_submit < total_items:
                            in_flight[next_submit] = pool.submit(prepare_item, next_submit)
                            next_submit += 1

                    refill()
                    for idx in range(total_items):
                        kind, project_id, name = items[idx]
                        display = name or project_id
                        archive = tmp_root / f"project_{idx}.zip"
                        fut = in_flight.pop(idx)
                        try:
                            prepared = fut.result()
                            results.append(send_prepared(idx, prepared))
                        except (H3Error, OSError, ValueError, TypeError, KeyError, httpx.RequestError) as exc:
                            results.append({
                                "kind": kind, "source_id": project_id, "source_name": display,
                                "status": "failed", "message": f'Could not confirm push of "{display}": {exc}',
                            })
                        finally:
                            archive.unlink(missing_ok=True)
                            refill()
        finally:
            if has_uncommitted_changes:
                progress("Saving pushed projects on Workshop…")
                try:
                    commit_resp = client.post(f"{upload_url}/commit")
                    if commit_resp.status_code not in (404, 405) and not commit_resp.is_success:
                        raise _translate_http_error(commit_resp, normalized_base)
                except (H3Error, httpx.RequestError):
                    pass
    return results


def _normalize_selection_item(raw: Any) -> tuple[str, str, str | None]:
    if isinstance(raw, dict):
        kind = str(raw.get("kind") or "")
        project_id = str(raw.get("id") or "")
        name = str(raw["name"]) if raw.get("name") else None
        return kind, project_id, name
    if isinstance(raw, (tuple, list)):
        if len(raw) >= 3:
            return str(raw[0]), str(raw[1]), (str(raw[2]) if raw[2] else None)
        if len(raw) == 2:
            return str(raw[0]), str(raw[1]), None
    raise H3Error("Each selection item must specify kind and id.")


def _parse_content_range_start(header_value: str | None) -> int | None:
    if not header_value:
        return None
    match = re.match(r"^bytes\s+(\d+)-\d+/(\d+|\*)$", header_value.strip(), flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def _download_archive_tail(
    client: httpx.Client,
    url: str,
    headers: Mapping[str, str],
    archive_path: Path,
    etag: str,
    start: int,
    total: int,
    on_bytes: Callable[[int, int], None] | None,
    *,
    method: str,
    params: Mapping[str, str] | None,
    json_body: Mapping[str, Any] | None,
) -> None:
    """Write disjoint ranges of one immutable archive, keeping its contiguous prefix for retry."""
    remaining = total - start
    max_range_workers = _MAX_PARALLEL_DOWNLOADS
    if remaining >= (32 << 20):
        max_range_workers = max(
            _MAX_PARALLEL_DOWNLOADS,
            min(_MAX_ARCHIVE_RANGE_WORKERS, remaining // (8 << 20)),
        )
    workers = min(
        max_range_workers,
        (remaining + _pkg._ARCHIVE_FIRST_RANGE_BYTES - 1) // _pkg._ARCHIVE_FIRST_RANGE_BYTES,
    )
    span = (total - start + workers - 1) // workers
    done = start
    lock = threading.Lock()

    def fetch(first: int, last: int) -> None:
        nonlocal done
        with archive_path.open("r+b") as handle:
            handle.seek(first)
            for attempt in range(_HTTP_MAX_ATTEMPTS):
                offset = handle.tell()
                range_headers = {**headers, "Range": f"bytes={offset}-{last}", "If-Range": etag}
                response = None
                try:
                    with client.stream(method, url, params=params, json=json_body, headers=range_headers) as response:
                        if response.status_code not in _TRANSIENT_HTTP_STATUSES:
                            if (response.status_code != 206 or response.headers.get("etag") != etag
                                    or response.headers.get("content-range") != f"bytes {offset}-{last}/{total}"
                                    or response.headers.get("content-encoding", "identity") != "identity"):
                                raise ValueError("Remote archive range changed or is unavailable")
                            for chunk in response.iter_bytes(chunk_size=_STREAM_CHUNK_BYTES):
                                if handle.tell() + len(chunk) > last + 1:
                                    raise ValueError("Oversized archive range")
                                handle.write(chunk)
                                if on_bytes:
                                    with lock:
                                        done += len(chunk)
                                        current_done = done
                                    on_bytes(current_done, total)
                except httpx.RequestError:
                    if attempt + 1 == _HTTP_MAX_ATTEMPTS:
                        raise
                if handle.tell() == last + 1:
                    return
                if attempt + 1 < _HTTP_MAX_ATTEMPTS:
                    time.sleep(_pkg._retry_sleep_seconds(attempt, response))
            raise ValueError("Incomplete archive range")

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="h3-archive-range") as pool:
        futures = [pool.submit(fetch, first, min(first + span, total) - 1)
                   for first in range(start, total, span)]
        for future in futures:
            future.result()


def _stream_archive_with_resume(
    client: httpx.Client,
    normalized_url: str,
    *,
    method: str,
    endpoint: str,
    kind: str,
    project_id: str,
    archive_path: Path,
    params: Mapping[str, str] | None = None,
    json_body: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    on_bytes: Callable[[int, int], None] | None = None,
    allow_delta_responses: bool = False,
) -> tuple[str, Path | dict[str, Any] | None]:
    """Stream an exported or delta archive with transient retry and HTTP Range resume."""
    base_headers = {**(headers or {}), "Accept-Encoding": "identity"}
    downloaded = 0
    total_bytes = 0
    etag: str | None = None
    used_range_resume = False
    archive_noun = "delta archive" if allow_delta_responses else "archive"

    for attempt in range(_HTTP_MAX_ATTEMPTS):
        req_headers = dict(base_headers)
        first_range = attempt == 0
        split_tail = False
        if first_range:
            req_headers["Range"] = f"bytes=0-{_pkg._ARCHIVE_FIRST_RANGE_BYTES - 1}"
        if downloaded > 0 and archive_path.is_file():
            req_headers["Range"] = f"bytes={downloaded}-"
            if etag:
                req_headers["If-Range"] = etag

        try:
            with client.stream(
                method,
                f"{normalized_url}{endpoint}",
                params=params,
                json=json_body,
                headers=req_headers,
            ) as response:
                status = response.status_code
                if allow_delta_responses and status in (404, 405) and TRANSFER_HEADER.lower() not in response.headers:
                    response.read()
                    return "unsupported", None
                if status == 416 and (first_range or downloaded > 0):
                    archive_path.unlink(missing_ok=True)
                    downloaded = 0
                    total_bytes = 0
                    etag = None
                    continue
                if status in _TRANSIENT_HTTP_STATUSES and attempt + 1 < _HTTP_MAX_ATTEMPTS:
                    response.read()
                    time.sleep(_pkg._retry_sleep_seconds(attempt, response))
                    continue
                if status >= 400:
                    response.read()
                    raise _translate_http_error(response, normalized_url)

                if allow_delta_responses:
                    content_type = (response.headers.get("content-type") or "").lower()
                    if status == 200 and content_type.startswith("application/json"):
                        raw_body = response.read()
                        try:
                            meta = json.loads(raw_body)
                        except (TypeError, ValueError) as exc:
                            raise H3Error("Invalid delta transfer response from remote server.") from exc
                        if isinstance(meta, dict) and meta.get("status") == "up_to_date":
                            archive_path.unlink(missing_ok=True)
                            return "up_to_date", meta
                        raise H3Error("Unexpected JSON response from delta transfer endpoint.")

                range_start = _parse_content_range_start(response.headers.get("content-range"))
                if status == 206 and downloaded > 0 and range_start == downloaded:
                    mode = "ab"
                    used_range_resume = True
                    if total_bytes <= 0:
                        try:
                            rem = int(response.headers.get("content-length") or 0)
                            if rem > 0:
                                total_bytes = downloaded + rem
                        except ValueError:
                            pass
                else:
                    mode = "wb"
                    downloaded = 0
                    etag = response.headers.get("etag") or response.headers.get("last-modified")
                    try:
                        total_bytes = int(response.headers.get("content-length") or 0)
                    except ValueError:
                        total_bytes = 0

                if first_range and status == 206:
                    extent = re.fullmatch(r"bytes 0-(\d+)/(\d+)", response.headers.get("content-range", ""))
                    if not extent:
                        continue
                    end, total_bytes = map(int, extent.groups())
                    if end != min(_pkg._ARCHIVE_FIRST_RANGE_BYTES, total_bytes) - 1:
                        continue
                    if end + 1 < total_bytes:
                        if not response.headers.get("etag") or response.headers.get("content-encoding", "identity") != "identity":
                            continue
                        split_tail = True

                last_reported_bytes = downloaded
                with archive_path.open(mode, buffering=_IO_CHUNK_BYTES) as handle:
                    for chunk in response.iter_bytes():
                        if not chunk:
                            continue
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if on_bytes is not None and (
                            downloaded - last_reported_bytes >= _STREAM_CHUNK_BYTES
                            or (total_bytes > 0 and downloaded >= total_bytes)
                        ):
                            last_reported_bytes = downloaded
                            on_bytes(downloaded, total_bytes)
                if on_bytes is not None and downloaded > last_reported_bytes:
                    on_bytes(downloaded, total_bytes)

            if split_tail and etag and downloaded == _pkg._ARCHIVE_FIRST_RANGE_BYTES:
                try:
                    _download_archive_tail(
                        client, f"{normalized_url}{endpoint}", base_headers,
                        archive_path, etag, downloaded, total_bytes, on_bytes,
                        method=method, params=params, json_body=json_body,
                    )
                except (ValueError, httpx.RequestError):
                    with archive_path.open("r+b") as handle:
                        handle.truncate(downloaded)
                    continue
                downloaded = total_bytes

            if total_bytes > 0 and downloaded < total_bytes:
                if attempt + 1 < _HTTP_MAX_ATTEMPTS:
                    time.sleep(_pkg._retry_sleep_seconds(attempt))
                    continue
                raise H3Error(
                    f"Incomplete {archive_noun} download ({downloaded / (1 << 20):.1f} of {total_bytes / (1 << 20):.1f} MB)."
                )

            if not zipfile.is_zipfile(archive_path):
                archive_path.unlink(missing_ok=True)
                downloaded = 0
                total_bytes = 0
                etag = None
                if used_range_resume and attempt + 1 < _HTTP_MAX_ATTEMPTS:
                    used_range_resume = False
                    continue
                raise H3Error(f"Downloaded project {archive_noun} is corrupted or incomplete.")

            return "archive", archive_path
        except httpx.RequestError as exc:
            if attempt + 1 < _HTTP_MAX_ATTEMPTS:
                time.sleep(_pkg._retry_sleep_seconds(attempt))
                continue
            raise H3Error(f"Transfer connection error from {normalized_url}: {exc}") from exc

    verb = "sync" if allow_delta_responses else "download"
    raise H3Error(f"Could not {verb} {KIND_LABELS.get(kind, kind)} project {project_id!r}.")


def _download_project_archive(
    client: httpx.Client,
    normalized_url: str,
    kind: str,
    project_id: str,
    archive_path: Path,
    *,
    headers: dict[str, str] | None = None,
    on_bytes: Callable[[int, int], None] | None = None,
    storyboard_takes: str = "all",
) -> Path:
    """Stream one exported project archive with transient retry and HTTP Range resume."""
    params = {"kind": kind, "id": project_id}
    if kind == "storyboard" and storyboard_takes != "all":
        params["storyboard_takes"] = storyboard_takes
    _outcome, payload = _stream_archive_with_resume(
        client,
        normalized_url,
        method="GET",
        endpoint="/api/projects/transfer/export",
        kind=kind,
        project_id=project_id,
        archive_path=archive_path,
        params=params,
        headers=headers,
        on_bytes=on_bytes,
    )
    assert isinstance(payload, Path)
    return payload


def _download_project_delta(
    client: httpx.Client,
    normalized_url: str,
    kind: str,
    project_id: str,
    archive_path: Path,
    local_state: _LocalOverwriteState,
    *,
    headers: dict[str, str] | None = None,
    on_bytes: Callable[[int, int], None] | None = None,
    storyboard_takes: str = "all",
) -> tuple[str, Path | dict[str, Any] | None]:
    """Request an incremental delta archive; returns ``('up_to_date', meta)``, ``('archive', path)``, or ``('unsupported', None)``."""
    req_body: dict[str, Any] = {
        "kind": kind,
        "id": project_id,
        "known_digests": sorted(local_state.known_digests)[:MAX_KNOWN_DIGESTS],
        "expected_tree_digest": local_state.portable_digest,
    }
    if kind == "storyboard" and storyboard_takes != "all":
        req_body["storyboard_takes"] = storyboard_takes
    return _stream_archive_with_resume(
        client,
        normalized_url,
        method="POST",
        endpoint="/api/projects/transfer/delta",
        kind=kind,
        project_id=project_id,
        archive_path=archive_path,
        json_body=req_body,
        headers=headers,
        on_bytes=on_bytes,
        allow_delta_responses=True,
    )


@dataclass
class _DownloadedItem:
    outcome: str  # "archive" | "up_to_date"
    archive_path: Path | None = None
    local_state: _LocalOverwriteState | None = None
    up_to_date_meta: dict[str, Any] | None = None


def import_remote_projects(
    base_url: str,
    selections: Sequence[tuple[str, str] | tuple[str, str, str | None] | dict[str, Any]],
    *,
    store,
    runtime,
    conflict: str = "rename",
    headers: dict[str, str] | None = None,
    owner: str = "imported",
    progress: Callable[[float, str], None] | None = None,
    on_imported: Callable[[], None] | None = None,
    timeout: float = 300.0,
    storyboard_takes: str = "all",
    proxy: str | None = None,
) -> list[dict[str, Any]]:
    """Download and import selected projects from a remote Prism Studio or Workshop URL."""
    if conflict not in CONFLICT_MODES:
        raise H3Error(f"Unsupported conflict mode: {conflict!r}")
    takes_mode = normalize_storyboard_takes(storyboard_takes)
    normalized = normalize_server_url(base_url)
    items = [_normalize_selection_item(entry) for entry in selections]
    if not items:
        raise H3Error("Select at least one project to import.")

    total_items = len(items)
    ordered_results: list[dict[str, Any] | None] = [None] * total_items
    pending_indices: list[int] = []

    if conflict == "skip":
        check_kinds = {kind for kind, _pid, _name in items if kind in PROJECT_KINDS}
        lookup = _build_local_lookup(check_kinds, store=store, runtime=runtime) if check_kinds else None
        for index, (kind, project_id, remote_name) in enumerate(items):
            if lookup is not None and kind in PROJECT_KINDS:
                found = lookup(kind, project_id, remote_name)
                if found is not None:
                    local_id, local_name = found
                    orig_name = (remote_name or local_name) if kind in {"storyboard", "remake"} else local_name
                    ordered_results[index] = _transfer_result(
                        kind, project_id, orig_name, local_id, local_name, "skipped"
                    )
                    continue
            pending_indices.append(index)
    else:
        pending_indices = list(range(total_items))

    if not pending_indices:
        if progress is not None:
            progress(1.0, "Import complete.")
        return [res for res in ordered_results if res is not None]

    progress_lock = threading.Lock()
    item_units: list[float] = [1.0 if ordered_results[i] is not None else 0.0 for i in range(total_items)]
    max_fraction = 0.0
    last_report_at = 0.0
    delta_supported = True

    def emit_progress(desc: str, *, force: bool = False) -> None:
        nonlocal max_fraction, last_report_at
        if progress is None:
            return
        with progress_lock:
            now = time.monotonic()
            if not force and now - last_report_at < 0.25:
                return
            last_report_at = now
            raw = 0.94 * (sum(item_units) / total_items)
            max_fraction = max(max_fraction, min(0.94, raw))
            frac = max_fraction
        progress(frac, desc)

    changed = False
    deferred_media: list[tuple[Path, dict[str, Any] | None]] = []
    http_timeout = httpx.Timeout(connect=30.0, read=max(float(timeout), 600.0), write=60.0, pool=30.0)
    http_limits = httpx.Limits(max_connections=24, max_keepalive_connections=16, keepalive_expiry=30.0)
    workers = min(_MAX_PARALLEL_DOWNLOADS, len(pending_indices))

    try:
        with (
            TemporaryDirectory(prefix="h3-project-import-") as tmp_dir,
            httpx.Client(timeout=http_timeout, limits=http_limits, **http_client_options(proxy)) as client,
            ThreadPoolExecutor(max_workers=workers, thread_name_prefix="h3-transfer-dl") as pool,
        ):
            tmp_root = Path(tmp_dir)

            def download_task(item_idx: int) -> _DownloadedItem:
                nonlocal delta_supported
                kind, project_id, remote_name = items[item_idx]
                label = KIND_LABELS.get(kind, kind)
                display = remote_name or project_id
                archive_path = tmp_root / f"transfer_{item_idx}.zip"

                def on_bytes(done_bytes: int, expected_bytes: int, *, verb: str = "Downloading") -> None:
                    frac = (done_bytes / expected_bytes) if expected_bytes > 0 else 0.35
                    with progress_lock:
                        item_units[item_idx] = max(item_units[item_idx], 0.5 * min(1.0, frac))
                    mb_done = done_bytes / (1 << 20)
                    size_note = (
                        f"{mb_done:.1f} / {expected_bytes / (1 << 20):.1f} MB"
                        if expected_bytes > 0
                        else f"{mb_done:.1f} MB"
                    )
                    emit_progress(f"{verb} {label} project {display}… ({size_note})")

                local_state: _LocalOverwriteState | None = None
                if conflict == "overwrite" and kind in PROJECT_KINDS and delta_supported:
                    emit_progress(
                        f"Checking local {label} project {display} for incremental sync…",
                        force=item_idx == pending_indices[0],
                    )
                    local_state = _pkg.inspect_local_project_for_delta(
                        kind,
                        project_id,
                        remote_name,
                        store=store,
                        runtime=runtime,
                        storyboard_takes=takes_mode,
                    )

                if local_state is not None and delta_supported:
                    outcome, payload = _download_project_delta(
                        client,
                        normalized,
                        kind,
                        project_id,
                        archive_path,
                        local_state,
                        headers=headers,
                        on_bytes=lambda done, exp: on_bytes(done, exp, verb="Syncing"),
                        storyboard_takes=takes_mode,
                    )
                    if outcome == "up_to_date":
                        return _DownloadedItem(
                            outcome="up_to_date",
                            local_state=local_state,
                            up_to_date_meta=payload if isinstance(payload, dict) else {},
                        )
                    if outcome == "archive" and isinstance(payload, Path):
                        return _DownloadedItem(
                            outcome="archive",
                            archive_path=payload,
                            local_state=local_state,
                        )
                    delta_supported = False

                emit_progress(f"Downloading {label} project {display}…", force=item_idx == pending_indices[0])
                full_path = _download_project_archive(
                    client,
                    normalized,
                    kind,
                    project_id,
                    archive_path,
                    headers=headers,
                    on_bytes=on_bytes,
                    storyboard_takes=takes_mode,
                )
                return _DownloadedItem(outcome="archive", archive_path=full_path, local_state=local_state)

            max_buffered = workers + 2
            in_flight: dict[Future[_DownloadedItem], int] = {}
            ready: dict[int, _DownloadedItem | Exception] = {}
            unfinished: set[int] = set(pending_indices)
            next_submit_pos = 0

            def refill_window() -> None:
                nonlocal next_submit_pos
                while (
                    len(in_flight) < workers
                    and (len(in_flight) + len(ready)) < max_buffered
                    and next_submit_pos < len(pending_indices)
                ):
                    idx = pending_indices[next_submit_pos]
                    next_submit_pos += 1
                    in_flight[pool.submit(download_task, idx)] = idx

            def can_finalize(item_idx: int) -> bool:
                entry = ready[item_idx]
                if isinstance(entry, Exception) or entry.outcome == "up_to_date":
                    return True
                head_idx = min(unfinished)
                if item_idx == head_idx:
                    return True
                item_kind = items[item_idx][0]
                return not any(
                    earlier < item_idx and items[earlier][0] == item_kind
                    for earlier in unfinished
                )

            def finalize_item(item_idx: int) -> None:
                nonlocal changed
                kind, project_id, remote_name = items[item_idx]
                label = KIND_LABELS.get(kind, kind)
                display = remote_name or project_id
                archive_path = tmp_root / f"transfer_{item_idx}.zip"
                outcome_or_exc = ready.pop(item_idx)
                try:
                    if isinstance(outcome_or_exc, Exception):
                        raise outcome_or_exc
                    downloaded = outcome_or_exc
                    if downloaded.outcome == "up_to_date" and downloaded.local_state is not None:
                        meta = downloaded.up_to_date_meta or {}
                        ls = downloaded.local_state
                        total_files = int(meta.get("total_files", ls.content_file_count) or 0)
                        reused_bytes = int(meta.get("total_bytes", ls.content_bytes) or 0)
                        remote_disp = str(meta.get("name") or remote_name or ls.local_name)
                        if total_files > 0:
                            detail = f"{_plural(total_files, 'file')} unchanged"
                            if reused_bytes >= (64 << 10):
                                detail += f" · {_format_bytes(reused_bytes)} kept"
                            up_msg = f'{label} "{ls.local_name}" is already up to date ({detail}).'
                        else:
                            up_msg = f'{label} "{ls.local_name}" is already up to date.'
                        ordered_results[item_idx] = _transfer_result(
                            kind,
                            project_id,
                            remote_disp,
                            ls.local_id,
                            ls.local_name,
                            "up_to_date",
                            message=up_msg,
                            extra={
                                "incremental": True,
                                "transferred_files": 0,
                                "reused_files": total_files,
                                "removed_files": 0,
                                "transferred_bytes": 0,
                                "reused_bytes": reused_bytes,
                            },
                        )
                        return

                    assert downloaded.archive_path is not None
                    with progress_lock:
                        item_units[item_idx] = max(item_units[item_idx], 0.55)
                    emit_progress(f"Importing {label} project {display}…", force=True)
                    local_map = downloaded.local_state.files_by_sha256 if downloaded.local_state else None
                    try:
                        result = import_project_archive(
                            downloaded.archive_path,
                            store=store,
                            runtime=runtime,
                            conflict=conflict,
                            owner=owner,
                            deferred_media=deferred_media,
                            local_files=local_map,
                        )
                    except _MissingReusedFileError:
                        downloaded.archive_path.unlink(missing_ok=True)
                        emit_progress(f"Downloading full {label} project {display}…", force=True)
                        fallback_path = _download_project_archive(
                            client,
                            normalized,
                            kind,
                            project_id,
                            archive_path,
                            headers=headers,
                            storyboard_takes=takes_mode,
                        )
                        result = import_project_archive(
                            fallback_path,
                            store=store,
                            runtime=runtime,
                            conflict=conflict,
                            owner=owner,
                            deferred_media=deferred_media,
                        )
                    if result["status"] in {"imported", "renamed", "overwritten"}:
                        changed = True
                    ordered_results[item_idx] = result
                except (H3Error, httpx.RequestError, zipfile.BadZipFile, KeyError, OSError, ValueError) as exc:
                    ordered_results[item_idx] = {
                        "kind": kind,
                        "source_id": project_id,
                        "source_name": display,
                        "target_id": None,
                        "target_name": None,
                        "status": "failed",
                        "message": f'Failed {label} "{display}": {exc}',
                    }
                finally:
                    archive_path.unlink(missing_ok=True)
                    unfinished.discard(item_idx)
                    with progress_lock:
                        item_units[item_idx] = 1.0
                    refill_window()

            refill_window()
            while unfinished:
                while True:
                    eligible = [idx for idx in sorted(ready) if can_finalize(idx)]
                    if not eligible:
                        break
                    for idx in eligible:
                        finalize_item(idx)
                if not unfinished:
                    break
                done_futs, _ = wait(tuple(in_flight), return_when=FIRST_COMPLETED)
                for fut in done_futs:
                    idx = in_flight.pop(fut)
                    try:
                        ready[idx] = fut.result()
                    except (H3Error, httpx.RequestError, zipfile.BadZipFile, KeyError, OSError, ValueError) as exc:
                        ready[idx] = exc
                refill_window()
    finally:
        if deferred_media:
            if progress is not None:
                progress(0.94, "Indexing imported media…")
            _register_imported_media_batch(deferred_media, store=store, runtime=runtime)
        if changed and on_imported is not None:
            if progress is not None:
                progress(0.97, "Saving imported projects to workspace…")
            on_imported()

    if progress is not None:
        progress(1.0, "Import complete.")
    return [res for res in ordered_results if res is not None]
