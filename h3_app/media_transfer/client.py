"""Pooled HTTP client and parallel, resumable, deduplicated pull/push engine for remote media."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import mimetypes
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import uuid
import zipfile

import httpx

from h3_app.errors import H3Error
from h3_app.formatting import format_bytes
from h3_app.layered_images import layer_project_path
from h3_app.project_transfer.tailscale import http_client_options

from .constants import (
    HTTP_MAX_ATTEMPTS,
    IO_CHUNK_BYTES,
    MAX_PARALLEL_ITEMS,
    MAX_RANGE_WORKERS,
    MAX_UPLOAD_PART_WORKERS,
    MEDIA_TRANSFER_PREFIX,
    PARALLEL_RANGE_MIN_BYTES,
    RANGE_FIRST_BYTES,
    STREAM_CHUNK_BYTES,
    THUMB_CACHE_MAX_BYTES,
    THUMB_CACHE_MAX_ITEM_BYTES,
    TRANSIENT_HTTP_STATUSES,
    UPLOAD_PART_BYTES,
    normalize_conflict_mode,
    normalize_sha256,
    retry_sleep_seconds,
    translate_remote_error,
)
from .digests import asset_sha256, file_sha256, find_matching_assets
from .progress import MediaCancelToken, MediaTransferCancelled, MediaTransferTracker
from .sidecars import (
    apply_sidecars_and_annotations,
    asset_row_for_path,
    install_imported_media,
    parse_tags,
    read_sidecar_bundle,
    runtime_roots,
    strip_local_snapshot_fields,
)


@dataclass(frozen=True)
class RemoteCapabilities:
    schema_version: int = 1
    push: bool = True
    manage: bool = False
    chunked_upload: bool = False
    batch_check: bool = False
    batch_commit: bool = False
    meta_batch: bool = False
    scan: bool = False

    @classmethod
    def from_info(cls, info: Mapping[str, Any]) -> RemoteCapabilities:
        ver = int(info.get("schema_version") or 1)
        is_v2 = ver >= 2
        return cls(
            schema_version=ver,
            push=bool(info.get("push", True)),
            manage=bool(info.get("manage", is_v2)),
            chunked_upload=bool(info.get("chunked_upload", is_v2)),
            batch_check=bool(info.get("batch_check", is_v2)),
            batch_commit=bool(info.get("batch_commit", is_v2)),
            meta_batch=bool(info.get("meta_batch", is_v2)),
            scan=bool(info.get("scan", is_v2)),
        )

    def public(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "push": self.push,
            "manage": self.manage,
            "chunked_upload": self.chunked_upload,
            "batch_check": self.batch_check,
            "batch_commit": self.batch_commit,
            "meta_batch": self.meta_batch,
            "scan": self.scan,
        }


class ThumbCache:
    """Thread-safe byte-bounded LRU cache for proxied remote thumbnails."""

    def __init__(self, max_bytes: int = THUMB_CACHE_MAX_BYTES) -> None:
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, str], tuple[bytes, str, str]] = OrderedDict()
        self._bytes = 0

    def get(self, name: str, version: str) -> tuple[bytes, str, str] | None:
        key = (name, version)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
            return entry

    def put(self, name: str, version: str, content: bytes, media_type: str, etag: str) -> None:
        size = len(content)
        if size == 0 or size > THUMB_CACHE_MAX_ITEM_BYTES or size > self._max_bytes:
            return
        key = (name, version)
        with self._lock:
            prev = self._entries.pop(key, None)
            if prev is not None:
                self._bytes -= len(prev[0])
            while self._entries and (self._bytes + size) > self._max_bytes:
                _, evicted = self._entries.popitem(last=False)
                self._bytes -= len(evicted[0])
            self._entries[key] = (content, media_type, etag)
            self._bytes += size

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._bytes = 0


class RemoteMediaClient:
    """Pooled HTTP transport for one connected remote media server."""

    def __init__(
        self,
        base_url: str,
        *,
        headers: Mapping[str, str] | None = None,
        proxy: str | None = None,
        client_factory: Callable[..., httpx.Client] = httpx.Client,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.headers = dict(headers or {})
        self.proxy = proxy
        self._client_factory = client_factory
        self._lock = threading.Lock()
        self._closed = False
        self.thumb_cache = ThumbCache()
        self._client = self._make_client()

    def _make_client(self) -> httpx.Client:
        opts = http_client_options(self.proxy)
        timeout = httpx.Timeout(connect=15.0, read=300.0, write=300.0, pool=30.0)
        limits = httpx.Limits(max_connections=32, max_keepalive_connections=16, keepalive_expiry=60.0)
        return self._client_factory(timeout=timeout, limits=limits, **opts)

    @property
    def client(self) -> httpx.Client:
        with self._lock:
            if self._closed:
                raise H3Error("Remote media session was disconnected.")
            return self._client

    def url(self, path: str) -> str:
        return f"{self.base_url}{MEDIA_TRANSFER_PREFIX}{path}"

    def merged_headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        if not extra:
            return dict(self.headers)
        out = dict(self.headers)
        out.update(extra)
        return out

    def get(
        self,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        retry: bool = True,
        cancel_check: Callable[[], None] | None = None,
    ) -> httpx.Response:
        attempts = HTTP_MAX_ATTEMPTS if retry else 1
        last_exc: Exception | None = None
        response: httpx.Response | None = None
        for attempt in range(attempts):
            if cancel_check is not None:
                cancel_check()
            response = None
            try:
                response = self.client.get(
                    self.url(path),
                    params=params,
                    headers=self.merged_headers(headers),
                )
                if response.status_code not in TRANSIENT_HTTP_STATUSES or attempt + 1 >= attempts:
                    return response
            except httpx.RequestError as exc:
                last_exc = exc
                if attempt + 1 >= attempts:
                    raise
            if cancel_check is not None:
                cancel_check()
            time.sleep(retry_sleep_seconds(attempt, response))
        if last_exc is not None:
            raise last_exc
        assert response is not None
        return response

    def post(
        self,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json_body: Any = None,
        data: Mapping[str, Any] | None = None,
        files: Any = None,
        headers: Mapping[str, str] | None = None,
        retry: bool = False,
        cancel_check: Callable[[], None] | None = None,
    ) -> httpx.Response:
        attempts = HTTP_MAX_ATTEMPTS if retry else 1
        last_exc: Exception | None = None
        response: httpx.Response | None = None
        for attempt in range(attempts):
            if cancel_check is not None:
                cancel_check()
            response = None
            try:
                kwargs: dict[str, Any] = {
                    "params": params,
                    "headers": self.merged_headers(headers),
                }
                if json_body is not None:
                    kwargs["json"] = json_body
                if data is not None:
                    kwargs["data"] = data
                if files is not None:
                    kwargs["files"] = files
                response = self.client.post(self.url(path), **kwargs)
                if response.status_code not in TRANSIENT_HTTP_STATUSES or attempt + 1 >= attempts:
                    return response
            except httpx.RequestError as exc:
                last_exc = exc
                if attempt + 1 >= attempts:
                    raise
            if cancel_check is not None:
                cancel_check()
            time.sleep(retry_sleep_seconds(attempt, response))
        if last_exc is not None:
            raise last_exc
        assert response is not None
        return response

    def put(
        self,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        content: Any = None,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        return self.client.put(
            self.url(path),
            params=params,
            content=content,
            headers=self.merged_headers(headers),
        )

    def delete(self, path: str) -> httpx.Response:
        return self.client.delete(self.url(path), headers=self.merged_headers())

    def stream_get(
        self,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ):
        return self.client.stream(
            "GET",
            self.url(path),
            params=params,
            headers=self.merged_headers(headers),
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            client = self._client
        self.thumb_cache.clear()
        try:
            client.close()
        except Exception:
            pass


def _claim_ranges(
    start: int,
    end: int,
    span: int,
    workers: int,
    name: str,
    worker_fn: Callable[[int, int, Callable[[], None]], None],
    cancel_check: Callable[[], None] | None,
) -> None:
    """Dynamically claim half-open byte ranges across workers; abort siblings on first error."""

    class _SiblingFailed(Exception):
        pass

    failed = threading.Event()
    offsets = iter(range(start, end, span))
    lock = threading.Lock()

    def check() -> None:
        if failed.is_set():
            raise _SiblingFailed
        if cancel_check is not None:
            cancel_check()

    def loop() -> None:
        try:
            while True:
                with lock:
                    first = next(offsets, None)
                if first is None:
                    return
                check()
                worker_fn(first, min(first + span, end), check)
        except _SiblingFailed:
            return
        except Exception:
            failed.set()
            raise

    if workers <= 1:
        loop()
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name) as pool:
        futures = [pool.submit(loop) for _ in range(workers)]
        for fut in futures:
            fut.result()


def _parse_content_range(headers: httpx.Headers) -> tuple[int, int, int] | None:
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", headers.get("content-range", ""), re.I)
    if not match or headers.get("content-encoding", "identity") != "identity":
        return None
    first, last, total = map(int, match.groups())
    if first > last or last >= total:
        return None
    return first, last, total


def _strong_etag(headers: httpx.Headers) -> str | None:
    etag = headers.get("etag")
    if etag and not etag.startswith(("W/", "w/")):
        return etag
    return None


def download_remote_file(
    transport: RemoteMediaClient,
    *,
    endpoint: str,
    params: Mapping[str, Any],
    dest_path: Path,
    expected_size: int = 0,
    on_bytes: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> int:
    """Download one remote media file with transient retry, HTTP Range resume, and parallel ranges for large files."""
    use_range_probe = expected_size == 0 or expected_size >= PARALLEL_RANGE_MIN_BYTES
    downloaded = 0
    total_bytes = expected_size
    etag: str | None = None

    for attempt in range(HTTP_MAX_ATTEMPTS):
        if cancel_check is not None:
            cancel_check()
        req_headers: dict[str, str] = {"Accept-Encoding": "identity"}
        probing = attempt == 0 and use_range_probe and downloaded == 0
        if probing:
            req_headers["Range"] = f"bytes=0-{RANGE_FIRST_BYTES - 1}"
        elif downloaded > 0 and etag and dest_path.is_file():
            req_headers["Range"] = f"bytes={downloaded}-"
            req_headers["If-Range"] = etag

        response: httpx.Response | None = None
        split_tail = False
        try:
            with transport.stream_get(endpoint, params=params, headers=req_headers) as response:
                status = response.status_code
                if status == 416 and (probing or downloaded > 0):
                    dest_path.unlink(missing_ok=True)
                    downloaded = 0
                    etag = None
                    use_range_probe = False
                    continue
                if status in TRANSIENT_HTTP_STATUSES and attempt + 1 < HTTP_MAX_ATTEMPTS:
                    response.read()
                    time.sleep(retry_sleep_seconds(attempt, response))
                    continue
                if status >= 400:
                    response.read()
                    raise translate_remote_error(response, transport.base_url)

                resp_etag = _strong_etag(response.headers)
                if status == 206:
                    parsed_range = _parse_content_range(response.headers)
                    if parsed_range is None:
                        downloaded = 0
                        etag = None
                        use_range_probe = False
                        continue
                    first, last, total_bytes = parsed_range
                    if first != downloaded or (downloaded > 0 and resp_etag != etag):
                        downloaded = 0
                        etag = None
                        use_range_probe = False
                        continue
                    mode = "ab" if downloaded > 0 else "wb"
                    etag = resp_etag
                    expected_end = last + 1
                    split_tail = probing and expected_end < total_bytes and bool(etag)
                else:
                    mode = "wb"
                    downloaded = 0
                    etag = resp_etag if response.headers.get("content-encoding", "identity") == "identity" else None
                    try:
                        cl = int(response.headers.get("content-length") or 0)
                        if cl > 0:
                            total_bytes = cl
                    except ValueError:
                        pass
                    expected_end = total_bytes

                dest_path.parent.mkdir(parents=True, exist_ok=True)
                with dest_path.open(mode) as handle:
                    for chunk in response.iter_bytes(chunk_size=STREAM_CHUNK_BYTES):
                        if cancel_check is not None:
                            cancel_check()
                        if not chunk:
                            continue
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if on_bytes is not None:
                            on_bytes(downloaded, total_bytes)

            if split_tail and etag and downloaded == RANGE_FIRST_BYTES and total_bytes > downloaded:
                # Pre-allocate file and pull remaining tail slices in parallel.
                with dest_path.open("r+b") as handle:
                    handle.truncate(total_bytes)
                remaining = total_bytes - downloaded
                workers = min(MAX_RANGE_WORKERS, max(2, (remaining + IO_CHUNK_BYTES - 1) // IO_CHUNK_BYTES))
                span = min(IO_CHUNK_BYTES, max(RANGE_FIRST_BYTES, (remaining + workers - 1) // workers))
                done_lock = threading.Lock()
                done_total = downloaded

                def fetch_slice(first: int, end_excl: int, check: Callable[[], None]) -> None:
                    nonlocal done_total
                    last = end_excl - 1
                    with dest_path.open("r+b") as handle:
                        handle.seek(first)
                        for r_attempt in range(HTTP_MAX_ATTEMPTS):
                            check()
                            offset = handle.tell()
                            r_headers = {
                                "Accept-Encoding": "identity",
                                "Range": f"bytes={offset}-{last}",
                                "If-Range": etag,
                            }
                            r_resp: httpx.Response | None = None
                            try:
                                with transport.stream_get(endpoint, params=params, headers=r_headers) as r_resp:
                                    if r_resp.status_code not in TRANSIENT_HTTP_STATUSES:
                                        if (
                                            r_resp.status_code != 206
                                            or _strong_etag(r_resp.headers) != etag
                                            or r_resp.headers.get("content-range") != f"bytes {offset}-{last}/{total_bytes}"
                                        ):
                                            raise H3Error("Remote media changed while streaming.")
                                        for chunk in r_resp.iter_bytes(chunk_size=STREAM_CHUNK_BYTES):
                                            check()
                                            if not chunk:
                                                continue
                                            if handle.tell() + len(chunk) > last + 1:
                                                raise H3Error("Remote media slice exceeded range.")
                                            handle.write(chunk)
                                            if on_bytes is not None:
                                                with done_lock:
                                                    done_total += len(chunk)
                                                    cur = done_total
                                                on_bytes(cur, total_bytes)
                            except MediaTransferCancelled:
                                raise
                            except httpx.RequestError:
                                if r_attempt + 1 >= HTTP_MAX_ATTEMPTS:
                                    raise
                            if handle.tell() == last + 1:
                                return
                            if r_attempt + 1 < HTTP_MAX_ATTEMPTS:
                                check()
                                time.sleep(retry_sleep_seconds(r_attempt, r_resp))
                        raise H3Error("Incomplete remote media range.")

                _claim_ranges(downloaded, total_bytes, span, workers, "h3-media-range", fetch_slice, cancel_check)
                if on_bytes is not None:
                    on_bytes(total_bytes, total_bytes)
                return total_bytes

            if total_bytes > 0 and downloaded < total_bytes:
                if attempt + 1 < HTTP_MAX_ATTEMPTS:
                    time.sleep(retry_sleep_seconds(attempt, response))
                    continue
                raise H3Error(f"Download truncated ({format_bytes(downloaded)} of {format_bytes(total_bytes)}).")

            if on_bytes is not None:
                on_bytes(downloaded, total_bytes or downloaded)
            return downloaded

        except MediaTransferCancelled:
            dest_path.unlink(missing_ok=True)
            raise
        except httpx.RequestError:
            if attempt + 1 >= HTTP_MAX_ATTEMPTS:
                dest_path.unlink(missing_ok=True)
                raise
            time.sleep(retry_sleep_seconds(attempt))

    raise H3Error("Failed to download remote media after multiple retries.")


def _upload_file_chunked(
    transport: RemoteMediaClient,
    *,
    local_file: Path,
    mode: str,
    sha256: str,
    sidecars: Mapping[str, Any],
    conflict: str,
    commit: bool,
    on_bytes: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> dict[str, Any] | None:
    """Upload one media file (and optional .ora sidecar) over parallel resumable byte-range parts.

    Returns ``None`` if the remote server does not support chunked uploads (404/405).
    """
    file_size = local_file.stat().st_size
    ora_file = layer_project_path(local_file.resolve()) if mode == "Image" else None
    has_ora = bool(ora_file is not None and ora_file.is_file() and not ora_file.is_symlink())
    ora_size = ora_file.stat().st_size if has_ora and ora_file is not None else 0
    total_bytes = file_size + ora_size

    init_resp = transport.post(
        "/upload/init",
        json_body={
            "filename": local_file.name,
            "mode": mode,
            "size": file_size,
            "sha256": sha256,
            "conflict": conflict,
            "has_ora": has_ora,
            "ora_size": ora_size,
        },
        retry=True,
        cancel_check=cancel_check,
    )
    if init_resp.status_code in (404, 405):
        return None
    if init_resp.status_code >= 400:
        raise translate_remote_error(init_resp, transport.base_url)
    init_data = init_resp.json()
    if not isinstance(init_data, dict):
        raise H3Error("Remote server returned an invalid upload session.")
    if init_data.get("outcome") == "skipped":
        return init_data
    upload_id = str(init_data.get("upload_id") or "")
    if not upload_id:
        raise H3Error("Remote server did not return an upload session id.")
    part_size = max(32 << 10, min(int(init_data.get("part_size") or UPLOAD_PART_BYTES), 16 << 20))

    sent_lock = threading.Lock()
    sent_total = 0
    max_reported = 0

    def add_sent(delta: int) -> None:
        nonlocal sent_total, max_reported
        with sent_lock:
            sent_total = max(0, sent_total + delta)
            if sent_total > max_reported:
                max_reported = min(total_bytes, sent_total)
                report_val = max_reported
            else:
                report_val = None
        if report_val is not None and on_bytes is not None:
            on_bytes(report_val, total_bytes)

    def upload_source(source: Path, length: int, target: str) -> None:
        if length <= 0:
            return
        workers = (
            min(MAX_UPLOAD_PART_WORKERS, max(2, (length + part_size - 1) // part_size))
            if length >= PARALLEL_RANGE_MIN_BYTES
            else 1
        )

        def send_part(first: int, end_excl: int, check: Callable[[], None]) -> None:
            part_len = end_excl - first
            for attempt in range(HTTP_MAX_ATTEMPTS):
                check()
                part_sent = 0

                def chunk_iter():
                    nonlocal part_sent
                    remaining = part_len
                    with source.open("rb") as handle:
                        handle.seek(first)
                        while remaining > 0:
                            check()
                            chunk = handle.read(min(STREAM_CHUNK_BYTES, remaining))
                            if not chunk:
                                raise H3Error(f"{source.name} was truncated during upload.")
                            remaining -= len(chunk)
                            part_sent += len(chunk)
                            add_sent(len(chunk))
                            yield chunk

                resp: httpx.Response | None = None
                try:
                    resp = transport.put(
                        "/upload/part",
                        params={"upload_id": upload_id, "offset": str(first), "target": target},
                        headers={
                            "Content-Type": "application/octet-stream",
                            "Content-Length": str(part_len),
                        },
                        content=chunk_iter(),
                    )
                    if resp.is_success:
                        return
                    if resp.status_code not in TRANSIENT_HTTP_STATUSES or attempt + 1 >= HTTP_MAX_ATTEMPTS:
                        raise translate_remote_error(resp, transport.base_url)
                except MediaTransferCancelled:
                    raise
                except httpx.RequestError:
                    if attempt + 1 >= HTTP_MAX_ATTEMPTS:
                        raise
                if part_sent:
                    add_sent(-part_sent)
                check()
                time.sleep(retry_sleep_seconds(attempt, resp))

        _claim_ranges(0, length, part_size, workers, "h3-media-push-part", send_part, cancel_check)

    completed = False
    try:
        upload_source(local_file, file_size, "media")
        if has_ora and ora_file is not None and ora_size > 0:
            upload_source(ora_file, ora_size, "ora")
        if cancel_check is not None:
            cancel_check()

        comp_resp = transport.post(
            "/upload/complete",
            json_body={
                "upload_id": upload_id,
                "commit": bool(commit),
                "conflict": conflict,
                "tags": sidecars.get("tags") or [],
                "favorite": bool(sidecars.get("favorite")),
                "snapshot": sidecars.get("snapshot") or {},
                "review": sidecars.get("review"),
                "score": sidecars.get("score") or "",
            },
            retry=False,
            cancel_check=cancel_check,
        )
        if comp_resp.status_code >= 400:
            raise translate_remote_error(comp_resp, transport.base_url)
        completed = True
        data = comp_resp.json()
        return data if isinstance(data, dict) else {"ok": True, "outcome": "imported"}
    finally:
        if not completed:
            try:
                transport.delete(f"/upload/{upload_id}")
            except Exception:
                pass


def _upload_file_single(
    transport: RemoteMediaClient,
    *,
    local_file: Path,
    mode: str,
    sha256: str,
    sidecars: Mapping[str, Any],
    conflict: str,
    commit: bool,
    on_bytes: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Single-request upload via `/import` (fast 1-RTT path for small files and v1 fallback)."""
    file_size = local_file.stat().st_size
    mime = mimetypes.guess_type(local_file.name)[0] or "application/octet-stream"
    tags_list = sidecars.get("tags") or []
    tags_str = ", ".join(str(t).strip() for t in tags_list if str(t).strip())
    snapshot = sidecars.get("snapshot") or {}
    review = sidecars.get("review")
    score = str(sidecars.get("score") or "")
    form_data: dict[str, str] = {
        "filename": local_file.name,
        "mode": mode,
        "tags": tags_str,
        "favorite": "1" if sidecars.get("favorite") else "0",
        "snapshot_json": json.dumps(snapshot, ensure_ascii=False) if snapshot else "",
        "sha256": sha256,
        "conflict": conflict,
        "commit": "1" if commit else "0",
    }
    if review:
        form_data["review_json"] = json.dumps(review, ensure_ascii=False)
    if score:
        form_data["score_text"] = score

    ora_file = layer_project_path(local_file.resolve()) if mode == "Image" else None
    has_ora = bool(ora_file is not None and ora_file.is_file() and not ora_file.is_symlink())

    for attempt in range(HTTP_MAX_ATTEMPTS):
        if cancel_check is not None:
            cancel_check()
        resp: httpx.Response | None = None
        try:
            with local_file.open("rb") as media_fh:
                if has_ora and ora_file is not None:
                    with ora_file.open("rb") as ora_fh:
                        resp = transport.post(
                            "/import",
                            data=form_data,
                            files={
                                "file": (local_file.name, media_fh, mime),
                                "ora_file": (ora_file.name, ora_fh, "image/openraster"),
                            },
                            retry=False,
                            cancel_check=cancel_check,
                        )
                else:
                    resp = transport.post(
                        "/import",
                        data=form_data,
                        files={"file": (local_file.name, media_fh, mime)},
                        retry=False,
                        cancel_check=cancel_check,
                    )
            if resp.is_success:
                if on_bytes is not None:
                    on_bytes(file_size, file_size)
                data = resp.json()
                return data if isinstance(data, dict) else {"ok": True, "outcome": "imported"}
            if resp.status_code not in TRANSIENT_HTTP_STATUSES or attempt + 1 >= HTTP_MAX_ATTEMPTS:
                raise translate_remote_error(resp, transport.base_url)
        except MediaTransferCancelled:
            raise
        except httpx.RequestError:
            if attempt + 1 >= HTTP_MAX_ATTEMPTS:
                raise
        time.sleep(retry_sleep_seconds(attempt, resp))

    raise H3Error(f"Could not upload {local_file.name}.")


def pull_media_batch(
    transport: RemoteMediaClient,
    entries: Sequence[tuple[str, str, str]],
    *,
    remote_label: str,
    capabilities: RemoteCapabilities,
    conflict: str = "skip",
    local_store=None,
    local_runtime=None,
    import_fallback: Callable[[Path, str], dict[str, Any]] | None = None,
    on_local_imported: Callable[[], None] | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    cancel: MediaCancelToken | None = None,
) -> dict[str, Any]:
    """Pull a batch of remote media items in parallel with dedup, Range resume, and sidecar preservation."""
    policy = normalize_conflict_mode(conflict, default="skip")
    tracker = MediaTransferTracker(entries, direction="pull", remote_label=remote_label, on_update=on_progress)
    total = len(entries)
    if total == 0:
        return {"imported": [], "skipped": 0, "failed": [], "cancelled": 0, "status": "Nothing selected.", "tracker": tracker.snapshot()}

    def check(idx: int) -> None:
        if cancel is not None:
            cancel.check(idx)

    # Phase 1: Batch metadata preflight (1 RPC on v2, graceful per-item fallback on v1).
    meta_by_index: list[dict[str, Any]] = [{} for _ in range(total)]
    if capabilities.meta_batch:
        try:
            resp = transport.post(
                "/meta-batch",
                json_body={"items": [{"mode": m, "path": p} for m, p, _ in entries]},
                retry=True,
                cancel_check=lambda: check(-1) if cancel else None,
            )
            if resp.is_success:
                payload = resp.json()
                raw_list = payload.get("items") if isinstance(payload, dict) else None
                if isinstance(raw_list, list) and len(raw_list) == total:
                    for i, entry_meta in enumerate(raw_list):
                        if isinstance(entry_meta, dict):
                            meta_by_index[i] = entry_meta
                            sz = int(entry_meta.get("size") or 0)
                            if sz > 0:
                                tracker.set_item_size(i, sz)
        except Exception:
            pass

    # Phase 2: Local content-hash dedup when local_store + local_runtime are available.
    local_matches: dict[str, dict[str, Any]] = {}
    if local_store is not None and local_runtime is not None and policy in {"skip", "overwrite"}:
        wanted = [
            {
                "sha256": normalize_sha256(m.get("sha256")),
                "size": int(m.get("size") or 0),
                "name": entries[i][2],
                "mode": entries[i][0],
            }
            for i, m in enumerate(meta_by_index)
            if normalize_sha256(m.get("sha256"))
        ]
        if wanted:
            local_matches = find_matching_assets(local_store, runtime_roots(local_runtime), wanted)

    imported_results: list[tuple[int, dict[str, Any]]] = []
    failed_messages: list[str] = []
    skipped_count = 0
    cancelled_count = 0
    results_lock = threading.Lock()
    large_sem = threading.Semaphore(2)
    can_direct_install = local_runtime is not None and local_store is not None

    def process_one(idx: int) -> None:
        nonlocal skipped_count, cancelled_count
        item_mode, item_path, item_name = entries[idx]
        try:
            check(idx)
            meta = dict(meta_by_index[idx])
            if not meta:
                # Legacy v1 server fallback: fetch /snapshot for this item.
                try:
                    snap_res = transport.get(
                        "/snapshot",
                        params={"mode": item_mode, "path": item_path},
                        retry=True,
                        cancel_check=lambda: check(idx),
                    )
                    if snap_res.is_success:
                        sdata = snap_res.json()
                        if isinstance(sdata, dict):
                            meta = sdata
                except MediaTransferCancelled:
                    raise
                except Exception:
                    meta = {}

            remote_sha = normalize_sha256(meta.get("sha256"))
            remote_size = int(meta.get("size") or 0)
            if remote_size > 0:
                tracker.set_item_size(idx, remote_size)
            snap_payload = strip_local_snapshot_fields(meta.get("snapshot") if isinstance(meta.get("snapshot"), dict) else {})
            review_payload = meta.get("review") if isinstance(meta.get("review"), dict) else None
            score_text = str(meta.get("score") or "")
            remote_tags = parse_tags(meta.get("tags"))
            remote_fav = bool(meta.get("favorite"))
            has_ora = bool(meta.get("layered"))

            # Fast dedup hit before transferring any media bytes!
            existing = local_matches.get(remote_sha) if remote_sha else None
            if existing is not None and policy == "skip":
                tracker.finish_item(idx, state="skipped", phase="Already in library", detail=existing["name"])
                with results_lock:
                    skipped_count += 1
                return

            if existing is not None and policy == "overwrite" and can_direct_install:
                dest = Path(existing["path"])
                apply_sidecars_and_annotations(
                    dest,
                    store=local_store,
                    runtime=local_runtime,
                    sha256=remote_sha,
                    snapshot=snap_payload,
                    review=review_payload,
                    score=score_text,
                    tags=remote_tags,
                    favorite=remote_fav,
                    merge_annotations=False,
                )
                tracker.finish_item(idx, state="done", phase="Updated", detail="Metadata synced", result_path=str(dest))
                with results_lock:
                    imported_results.append((idx, {"selected": str(dest), "mode": existing["mode"], "name": dest.name}))
                return

            tracker.update_item(idx, phase="Downloading", progress=0.05, force=True)
            stage_root = (
                (Path(local_runtime.outputs_dir) / ".processing" / "media-transfer")
                if can_direct_install
                else Path(tempfile.mkdtemp(prefix="h3-media-pull-"))
            )
            stage_root.mkdir(parents=True, exist_ok=True)
            download_path = stage_root / f"pull-{uuid.uuid4().hex[:10]}{Path(item_name).suffix.lower()}"
            ora_download_path: Path | None = None
            is_large = remote_size >= PARALLEL_RANGE_MIN_BYTES
            try:
                def _do_download() -> None:
                    download_remote_file(
                        transport,
                        endpoint="/file",
                        params={"mode": item_mode, "path": item_path},
                        dest_path=download_path,
                        expected_size=remote_size,
                        on_bytes=lambda d, t: tracker.update_item_bytes(idx, phase="Downloading", done_bytes=d, total_bytes=t),
                        cancel_check=lambda: check(idx),
                    )

                if is_large:
                    with large_sem:
                        _do_download()
                else:
                    _do_download()

                if has_ora:
                    ora_download_path = stage_root / f"pull-{uuid.uuid4().hex[:10]}.ora"
                    try:
                        download_remote_file(
                            transport,
                            endpoint="/sidecar",
                            params={"mode": item_mode, "path": item_path, "kind": "ora"},
                            dest_path=ora_download_path,
                            cancel_check=lambda: check(idx),
                        )
                    except MediaTransferCancelled:
                        raise
                    except Exception:
                        ora_download_path.unlink(missing_ok=True)
                        ora_download_path = None

                check(idx)
                tracker.update_item(idx, phase="Saving", progress=0.97, detail="Registering in library…", force=True)

                if can_direct_install:
                    installed = install_imported_media(
                        download_path,
                        original_name=item_name,
                        mode=item_mode,
                        runtime=local_runtime,
                        store=local_store,
                        expected_sha256=remote_sha,
                        snapshot=snap_payload,
                        review=review_payload,
                        score=score_text,
                        staged_ora=ora_download_path,
                        tags=remote_tags,
                        favorite=remote_fav,
                        conflict=policy,
                    )
                    if installed.get("outcome") == "skipped":
                        tracker.finish_item(idx, state="skipped", phase="Already in library", detail=installed["name"])
                        with results_lock:
                            skipped_count += 1
                        return
                    entry = {
                        "selected": installed["path"],
                        "mode": installed["mode"],
                        "name": installed["name"],
                    }
                else:
                    assert import_fallback is not None
                    if remote_sha:
                        actual_sha = file_sha256(download_path)
                        if actual_sha != remote_sha:
                            raise H3Error(f"Integrity check failed for {item_name}.")
                    entry = import_fallback(download_path, item_name)
                    imported_path = Path(entry["selected"])
                    if ora_download_path is not None and ora_download_path.is_file():
                        try:
                            shutil.move(str(ora_download_path), str(layer_project_path(imported_path.resolve())))
                        except OSError:
                            pass
                    apply_sidecars_and_annotations(
                        imported_path,
                        store=local_store,
                        runtime=None,
                        sha256=remote_sha,
                        snapshot=snap_payload,
                        review=review_payload,
                        score=score_text,
                        tags=remote_tags,
                        favorite=remote_fav,
                        merge_annotations=True,
                    )
                tracker.finish_item(
                    idx,
                    state="done",
                    phase="Imported",
                    detail=format_bytes(remote_size) if remote_size > 0 else "Saved",
                    result_path=entry["selected"],
                )
                with results_lock:
                    imported_results.append((idx, entry))
            finally:
                download_path.unlink(missing_ok=True)
                if ora_download_path is not None:
                    ora_download_path.unlink(missing_ok=True)
                if not can_direct_install:
                    shutil.rmtree(stage_root, ignore_errors=True)

        except MediaTransferCancelled:
            tracker.finish_item(idx, state="cancelled", phase="Cancelled", detail="Stopped")
            with results_lock:
                cancelled_count += 1
        except (H3Error, OSError, ValueError, httpx.HTTPError) as exc:
            tracker.finish_item(idx, state="failed", phase="Failed", detail=str(exc))
            with results_lock:
                failed_messages.append(f"{item_name} ({exc})")

    workers = min(MAX_PARALLEL_ITEMS, total)
    if workers <= 1:
        for idx in range(total):
            process_one(idx)
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="h3-media-pull") as pool:
            futs = [pool.submit(process_one, idx) for idx in range(total)]
            for fut in as_completed(futs):
                fut.result()

    imported_results.sort(key=lambda pair: pair[0])
    imported = [entry for _, entry in imported_results]

    if imported and on_local_imported is not None:
        tracker.set_stage("Committing imported media…", progress=0.98)
        try:
            on_local_imported()
        except Exception:
            pass

    interrupted = bool(cancel is not None and cancel.is_cancelled()) or cancelled_count > 0
    if interrupted:
        parts = [f"Import interrupted. {len(imported)} of {total} imported from {remote_label}."]
        if skipped_count:
            parts.append(f"{skipped_count} already in library.")
        status = " ".join(parts)
    elif not imported and not skipped_count and failed_messages:
        raise H3Error(f"Could not import from {remote_label}: {'; '.join(failed_messages[:3])}")
    else:
        if imported:
            noun = "item" if len(imported) == 1 else "items"
            status = f"Imported {len(imported)} {noun} from {remote_label}."
            if skipped_count:
                status += f" {skipped_count} skipped (already in library)."
        elif skipped_count:
            noun = "item" if skipped_count == 1 else "items"
            status = f"All {skipped_count} {noun} already in library (0 bytes transferred)."
        else:
            status = f"No items imported from {remote_label}."
        if failed_messages:
            status += f" Failed ({len(failed_messages)}): {'; '.join(failed_messages[:3])}"

    tracker.set_stage(status, progress=1.0)
    return {
        "imported": imported,
        "skipped": skipped_count,
        "failed": failed_messages,
        "cancelled": cancelled_count,
        "status": status,
        "tracker": tracker.snapshot(),
    }


def push_media_batch(
    transport: RemoteMediaClient,
    items: Sequence[tuple[Path, str]],
    *,
    remote_label: str,
    capabilities: RemoteCapabilities,
    conflict: str = "skip",
    local_store=None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    cancel: MediaCancelToken | None = None,
) -> dict[str, Any]:
    """Push a batch of local media items with preflight dedup, parallel chunked uploads, and single batch commit."""
    policy = normalize_conflict_mode(conflict, default="skip")
    entries = [(mode, str(path), path.name) for path, mode in items]
    tracker = MediaTransferTracker(entries, direction="push", remote_label=remote_label, on_update=on_progress)
    total = len(items)
    if total == 0:
        return {"pushed": 0, "skipped": 0, "failed": [], "cancelled": 0, "status": "Nothing selected.", "tracker": tracker.snapshot()}

    def check(idx: int) -> None:
        if cancel is not None:
            cancel.check(idx)

    # Phase 1: Parallel local digest & sidecar prep.
    prepared: list[dict[str, Any]] = [{} for _ in range(total)]

    def prep_one(idx: int) -> None:
        local_file, item_mode = items[idx]
        st = local_file.stat()
        tracker.set_item_size(idx, st.st_size)
        row = asset_row_for_path(local_store, local_file)
        meta = {}
        if row is not None:
            raw_meta = row.get("metadata")
            if isinstance(raw_meta, str):
                try:
                    meta = json.loads(raw_meta)
                except ValueError:
                    meta = {}
            elif isinstance(raw_meta, dict):
                meta = raw_meta
        sha = asset_sha256(local_store, local_file, meta)
        sidecars = read_sidecar_bundle(local_file, local_store)
        prepared[idx] = {
            "file": local_file,
            "mode": item_mode,
            "size": st.st_size,
            "sha256": sha,
            "sidecars": sidecars,
        }

    prep_workers = min(MAX_PARALLEL_ITEMS, total)
    if prep_workers <= 1:
        for idx in range(total):
            prep_one(idx)
    else:
        with ThreadPoolExecutor(max_workers=prep_workers, thread_name_prefix="h3-media-prep") as pool:
            futs = [pool.submit(prep_one, idx) for idx in range(total)]
            for fut in as_completed(futs):
                fut.result()

    # Phase 2: Remote preflight dedup check (1 RPC on v2).
    remote_matches: dict[str, dict[str, Any]] = {}
    if capabilities.batch_check and policy in {"skip", "overwrite"}:
        check_items = [
            {
                "sha256": p["sha256"],
                "size": p["size"],
                "name": p["file"].name,
                "mode": p["mode"],
            }
            for p in prepared
            if p.get("sha256")
        ]
        if check_items:
            try:
                chk_resp = transport.post(
                    "/check",
                    json_body={"items": check_items},
                    retry=True,
                    cancel_check=lambda: check(-1) if cancel else None,
                )
                if chk_resp.is_success:
                    chk_data = chk_resp.json()
                    if isinstance(chk_data, dict) and isinstance(chk_data.get("matches"), dict):
                        remote_matches = chk_data["matches"]
            except MediaTransferCancelled:
                raise
            except Exception:
                pass

    pushed_count = 0
    skipped_count = 0
    cancelled_count = 0
    failed_messages: list[str] = []
    uncommitted_count = 0
    results_lock = threading.Lock()
    large_sem = threading.Semaphore(2)
    batch_defer_commit = capabilities.batch_commit and total > 1
    chunked_supported = capabilities.chunked_upload

    def push_one(idx: int) -> None:
        nonlocal pushed_count, skipped_count, cancelled_count, uncommitted_count, chunked_supported
        p = prepared[idx]
        local_file: Path = p["file"]
        item_mode: str = p["mode"]
        sha: str = p["sha256"]
        size: int = p["size"]
        sidecars: dict[str, Any] = p["sidecars"]
        try:
            check(idx)
            existing = remote_matches.get(sha) if sha else None
            if existing is not None and policy == "skip":
                tracker.finish_item(idx, state="skipped", phase="Already on remote", detail=existing.get("name", ""))
                with results_lock:
                    skipped_count += 1
                return

            if existing is not None and policy == "overwrite" and capabilities.manage:
                # Sync tags/favorite without re-uploading bytes!
                tracker.update_item(idx, phase="Syncing metadata", progress=0.5, force=True)
                ann_resp = transport.post(
                    "/annotate",
                    json_body={
                        "mode": existing.get("mode") or item_mode,
                        "path": existing["path"],
                        "tags": sidecars.get("tags") or [],
                        "favorite": bool(sidecars.get("favorite")),
                        "commit": not batch_defer_commit,
                    },
                    retry=False,
                    cancel_check=lambda: check(idx),
                )
                if ann_resp.is_success:
                    tracker.finish_item(idx, state="done", phase="Updated", detail="Metadata synced")
                    with results_lock:
                        pushed_count += 1
                        if batch_defer_commit:
                            uncommitted_count += 1
                    return

            tracker.update_item(idx, phase="Uploading", progress=0.05, force=True)
            commit_now = not batch_defer_commit

            def on_bytes(d: int, t: int) -> None:
                tracker.update_item_bytes(idx, phase="Uploading", done_bytes=d, total_bytes=t)

            result: dict[str, Any] | None = None
            is_large = size >= PARALLEL_RANGE_MIN_BYTES or bool(sidecars.get("ora_size", 0) >= PARALLEL_RANGE_MIN_BYTES)

            if chunked_supported and is_large:
                with large_sem:
                    result = _upload_file_chunked(
                        transport,
                        local_file=local_file,
                        mode=item_mode,
                        sha256=sha,
                        sidecars=sidecars,
                        conflict=policy,
                        commit=commit_now,
                        on_bytes=on_bytes,
                        cancel_check=lambda: check(idx),
                    )
                if result is None:
                    chunked_supported = False

            if result is None:
                result = _upload_file_single(
                    transport,
                    local_file=local_file,
                    mode=item_mode,
                    sha256=sha,
                    sidecars=sidecars,
                    conflict=policy,
                    commit=commit_now,
                    on_bytes=on_bytes,
                    cancel_check=lambda: check(idx),
                )

            outcome = str(result.get("outcome") or "imported")
            if outcome == "skipped":
                tracker.finish_item(idx, state="skipped", phase="Already on remote", detail=str(result.get("name") or ""))
                with results_lock:
                    skipped_count += 1
            else:
                phase_label = "Updated" if outcome == "overwritten" else "Pushed"
                tracker.finish_item(
                    idx,
                    state="done",
                    phase=phase_label,
                    detail=format_bytes(size) if size > 0 else "Saved",
                    result_path=result.get("path"),
                )
                with results_lock:
                    pushed_count += 1
                    if batch_defer_commit:
                        uncommitted_count += 1
        except MediaTransferCancelled:
            tracker.finish_item(idx, state="cancelled", phase="Cancelled", detail="Stopped")
            with results_lock:
                cancelled_count += 1
        except (H3Error, OSError, ValueError, httpx.HTTPError) as exc:
            tracker.finish_item(idx, state="failed", phase="Failed", detail=str(exc))
            with results_lock:
                failed_messages.append(f"{local_file.name} ({exc})")

    workers = min(MAX_PARALLEL_ITEMS, total) if capabilities.schema_version >= 2 else 1
    if workers <= 1:
        for idx in range(total):
            push_one(idx)
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="h3-media-push") as pool:
            futs = [pool.submit(push_one, idx) for idx in range(total)]
            for fut in as_completed(futs):
                fut.result()

    if uncommitted_count > 0:
        tracker.set_stage(f"Committing pushed media on {remote_label}…", progress=0.98)
        try:
            commit_resp = transport.post("/commit", retry=True)
            if commit_resp.status_code >= 400 and commit_resp.status_code not in (404, 405):
                raise translate_remote_error(commit_resp, transport.base_url)
        except Exception as exc:
            failed_messages.append(f"Batch commit warning ({exc})")

    interrupted = bool(cancel is not None and cancel.is_cancelled()) or cancelled_count > 0
    if interrupted:
        parts = [f"Push interrupted. {pushed_count} of {total} pushed to {remote_label}."]
        if skipped_count:
            parts.append(f"{skipped_count} already on remote.")
        status = " ".join(parts)
    elif pushed_count == 0 and skipped_count == 0 and failed_messages:
        raise H3Error(f"Could not push to {remote_label}: {'; '.join(failed_messages[:3])}")
    else:
        if pushed_count:
            noun = "item" if pushed_count == 1 else "items"
            status = f"Pushed {pushed_count} {noun} to {remote_label}."
            if skipped_count:
                status += f" {skipped_count} skipped (already on remote)."
        elif skipped_count:
            noun = "item" if skipped_count == 1 else "items"
            status = f"All {skipped_count} {noun} already on {remote_label} (0 bytes uploaded)."
        else:
            status = f"No items pushed to {remote_label}."
        if failed_messages:
            status += f" Failed ({len(failed_messages)}): {'; '.join(failed_messages[:3])}"

    tracker.set_stage(status, progress=1.0)
    return {
        "pushed": pushed_count,
        "skipped": skipped_count,
        "failed": failed_messages,
        "cancelled": cancelled_count,
        "status": status,
        "tracker": tracker.snapshot(),
    }


def download_remote_zip(
    transport: RemoteMediaClient,
    entries: Sequence[tuple[str, str, str]],
    zip_dest: Path,
) -> Path:
    """Download multiple remote media items in parallel with retry/resume and pack a ZIP_STORED archive."""
    stage_dir = Path(tempfile.mkdtemp(prefix="h3-remote-zip-stage-"))
    staged: list[tuple[int, str, Path]] = []
    try:
        def fetch_one(idx: int, item_mode: str, item_path: str, item_name: str) -> tuple[int, str, Path]:
            safe_name = Path(item_name).name or f"item_{idx}"
            target = stage_dir / f"{idx:03d}_{uuid.uuid4().hex[:6]}_{safe_name}"
            download_remote_file(
                transport,
                endpoint="/file",
                params={"mode": item_mode, "path": item_path},
                dest_path=target,
            )
            return idx, safe_name, target

        workers = min(MAX_PARALLEL_ITEMS, max(1, len(entries)))
        if workers <= 1:
            for idx, (m, p, n) in enumerate(entries, start=1):
                staged.append(fetch_one(idx, m, p, n))
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="h3-remote-zip") as pool:
                futs = [
                    pool.submit(fetch_one, idx, m, p, n)
                    for idx, (m, p, n) in enumerate(entries, start=1)
                ]
                for fut in as_completed(futs):
                    staged.append(fut.result())

        staged.sort(key=lambda item: item[0])
        with zipfile.ZipFile(zip_dest, "w", compression=zipfile.ZIP_STORED) as zf:
            used: set[str] = set()
            for idx, safe_name, fpath in staged:
                arc = f"{idx:02d}_{safe_name}"
                if arc in used:
                    arc = f"{idx:02d}_{uuid.uuid4().hex[:6]}_{safe_name}"
                used.add(arc)
                zf.write(fpath, arcname=arc)
        return zip_dest
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
