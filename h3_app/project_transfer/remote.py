"""Remote HTTP project discovery, parallel range downloads, delta negotiation, and batch import."""

from __future__ import annotations

from collections import defaultdict, deque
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
from h3_app.formatting import format_bytes, plural

from .archive import (
    _DirectMedia,
    _PlannedFile,
    _LocalOverwriteState,
    _MissingReusedFileError,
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
    IO_CHUNK_BYTES,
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


def _get_metadata(client: httpx.Client, url: str, **kwargs: Any) -> httpx.Response:
    """Retry read-only probes without replaying a potentially committed upload."""
    for attempt in range(_HTTP_MAX_ATTEMPTS - 1):
        response = None
        try:
            response = client.get(url, **kwargs)
            if response.status_code not in _TRANSIENT_HTTP_STATUSES:
                return response
        except httpx.RequestError:
            pass
        time.sleep(_pkg._retry_sleep_seconds(attempt, response))
    return client.get(url, **kwargs)


def fetch_remote_projects(
    base_url: str, *, headers: dict[str, str] | None = None, timeout: float = 30.0,
    proxy: str | None = None,
) -> dict[str, Any]:
    """Query a remote Prism Studio or Workshop server for its exportable projects."""
    normalized = normalize_server_url(base_url)
    with httpx.Client(timeout=timeout, **http_client_options(proxy)) as client:
        try:
            response = _get_metadata(client, f"{normalized}/api/projects/transfer/list", headers=headers or {})
        except httpx.RequestError as exc:
            raise H3Error(f"Could not reach {normalized}: {exc}") from exc
    if response.status_code >= 400:
        raise _translate_http_error(response, normalized)
    try:
        data = response.json()
    except (ValueError, TypeError) as exc:
        raise H3Error("Remote server did not return a valid Prism project list.") from exc
    if not isinstance(data, dict) or not isinstance(data.get("projects"), list):
        raise H3Error("Remote server returned an unexpected project list format.")
    return data


_TERMINAL_STATES = frozenset({"done", "up_to_date", "skipped", "cancelled", "failed"})


class _TransferCancelled(H3Error):
    """Raised internally when an individual project transfer or the whole batch is aborted."""


class TransferCancelToken:
    """Thread-safe cancellation control for an entire transfer batch or specific item indices."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._all = False
        self._items: set[int] = set()

    def cancel_all(self) -> None:
        with self._lock:
            self._all = True

    def cancel_item(self, index: int) -> None:
        with self._lock:
            self._items.add(int(index))

    def is_cancelled(self, index: int | None = None) -> bool:
        with self._lock:
            if self._all:
                return True
            return index is not None and index in self._items

    def check(self, index: int | None = None) -> None:
        if self.is_cancelled(index):
            raise _TransferCancelled("Transfer aborted.")


def _kind_phrase(kind: str) -> str:
    label = KIND_LABELS.get(kind, kind)
    return label if kind == "virtual_host" else f"{label} project"


def _batch_noun(items: Sequence[Mapping[str, Any]], *, plural_form: bool = True) -> str:
    kinds = [str(it.get("kind") or "") for it in items]
    if kinds and all(k == "virtual_host" for k in kinds):
        base = "virtual host"
    elif any(k == "virtual_host" for k in kinds):
        base = "item"
    else:
        base = "project"
    return f"{base}s" if plural_form else base


def _result_state_and_phase(status: str, *, direction: str) -> tuple[str, str]:
    cleaned = str(status or "").strip().lower()
    if cleaned == "imported":
        return "done", ("Pushed" if direction == "push" else "Imported")
    if cleaned == "overwritten":
        return "done", "Overwritten"
    if cleaned == "renamed":
        return "done", "Copied"
    if cleaned == "up_to_date":
        return "up_to_date", "Up to date"
    if cleaned == "skipped":
        return "skipped", "Skipped"
    if cleaned == "cancelled":
        return "cancelled", "Cancelled"
    if cleaned == "failed":
        return "failed", "Failed"
    return "done", cleaned.replace("_", " ").capitalize() or "Done"


def build_transfer_progress_items(
    items: Sequence[tuple[str, str, str | None]],
) -> list[dict[str, Any]]:
    """Build initial per-project progress entries in selection order."""
    entries: list[dict[str, Any]] = []
    for idx, (kind, project_id, name) in enumerate(items):
        entries.append({
            "index": idx,
            "kind": kind,
            "kind_label": KIND_LABELS.get(kind, kind.title()),
            "id": project_id,
            "name": name or project_id,
            "state": "queued",
            "phase": "Queued",
            "detail": "",
            "progress": 0.0,
        })
    return entries


def apply_transfer_result_to_item(
    item: dict[str, Any],
    result: Mapping[str, Any],
    *,
    direction: str,
) -> dict[str, Any]:
    """Return a completed item progress entry derived from a transfer result dict."""
    state, phase = _result_state_and_phase(str(result.get("status") or ""), direction=direction)
    detail = str(result.get("message") or "").strip()
    name = (
        str(result.get("target_name") or result.get("source_name") or item.get("name") or item.get("id") or "")
    )
    return {
        **item,
        "name": name,
        "state": state,
        "phase": phase,
        "detail": detail,
        "progress": 1.0,
    }


class _TransferProgressTracker:
    """Thread-safe, strictly monotonic progress tracker for multi-project pull/push transfers."""

    def __init__(
        self,
        items: Sequence[tuple[str, str, str | None]],
        *,
        direction: str,
        active_cap: float,
        on_summary: Callable[[float, str], None] | None = None,
        on_snapshot: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._direction = direction
        self._active_cap = active_cap
        self._on_summary = on_summary
        self._on_snapshot = on_snapshot
        self._lock = threading.Lock()
        self._items: list[dict[str, Any]] = build_transfer_progress_items(items)
        self._max_bytes: list[int] = [0] * len(self._items)
        self._byte_started_at: list[float] = [0.0] * len(self._items)
        self._max_progress = 0.0
        self._stage_status: str | None = None
        self._last_emit_at = 0.0

    def _compute_progress_locked(self, floor: float = 0.0) -> float:
        total = len(self._items)
        if total == 0:
            raw = 1.0
        else:
            raw = self._active_cap * (sum(float(it["progress"]) for it in self._items) / total)
        target = max(raw, floor)
        self._max_progress = max(self._max_progress, min(1.0, target))
        return self._max_progress

    def _summary_locked(self, single_desc: str | None = None) -> str:
        if self._stage_status:
            return self._stage_status
        total = len(self._items)
        if total == 1:
            if single_desc:
                return single_desc
            it = self._items[0]
            if it["detail"]:
                return f"{it['phase']} {it['name']} · {it['detail']}"
            return f"{it['phase']} {it['name']}…"
        done = sum(1 for it in self._items if it["state"] in _TERMINAL_STATES)
        verb = "Pushing" if self._direction == "push" else "Importing"
        return f"{verb} {total} {_batch_noun(self._items, plural_form=total != 1)} · {done} of {total} done"

    def _emit(
        self,
        *,
        force: bool = False,
        single_desc: str | None = None,
        floor: float = 0.0,
    ) -> None:
        if self._on_summary is None and self._on_snapshot is None:
            return
        with self._lock:
            now = time.monotonic()
            if not force and now - self._last_emit_at < 0.25:
                return
            self._last_emit_at = now
            frac = self._compute_progress_locked(floor=floor)
            summary = self._summary_locked(single_desc=single_desc)
            snapshot = (
                {
                    "progress": frac,
                    "status": summary,
                    "items": [dict(it) for it in self._items],
                }
                if self._on_snapshot is not None
                else None
            )
        if self._on_summary is not None:
            self._on_summary(frac, summary)
        if self._on_snapshot is not None and snapshot is not None:
            self._on_snapshot(snapshot)

    def update_item(
        self,
        idx: int,
        *,
        phase: str,
        progress: float,
        detail: str = "",
        single_desc: str | None = None,
        force: bool = False,
        only_if_no_bytes: bool = False,
    ) -> None:
        with self._lock:
            it = self._items[idx]
            if it["state"] in _TERMINAL_STATES:
                return
            if only_if_no_bytes and self._max_bytes[idx] > 0:
                return
            it["state"] = "active"
            it["phase"] = phase
            it["detail"] = detail
            it["progress"] = max(float(it["progress"]), min(0.99, max(0.0, progress)))
        self._emit(force=force, single_desc=single_desc)

    def update_item_bytes(
        self,
        idx: int,
        *,
        phase: str,
        done_bytes: int,
        total_bytes: int,
        base_progress: float,
        span_progress: float,
        unknown_progress: float = 0.35,
        single_desc: str | None = None,
    ) -> None:
        with self._lock:
            it = self._items[idx]
            if it["state"] in _TERMINAL_STATES:
                return
            now = time.monotonic()
            if self._byte_started_at[idx] <= 0.0:
                self._byte_started_at[idx] = now
            clamped_done = min(done_bytes, total_bytes) if total_bytes > 0 else done_bytes
            monotonic_done = max(self._max_bytes[idx], max(0, clamped_done))
            self._max_bytes[idx] = monotonic_done
            ratio = (monotonic_done / total_bytes) if total_bytes > 0 else unknown_progress
            target = base_progress + span_progress * min(1.0, max(0.0, ratio))
            detail = (
                f"{format_bytes(monotonic_done)} / {format_bytes(total_bytes)}"
                if total_bytes > 0
                else format_bytes(monotonic_done)
            )
            elapsed = now - self._byte_started_at[idx]
            if elapsed >= 0.35 and monotonic_done >= (64 << 10):
                rate = monotonic_done / elapsed
                detail = f"{detail} · {format_bytes(int(rate))}/s"
            it["state"] = "active"
            it["phase"] = phase
            it["detail"] = detail
            it["progress"] = max(float(it["progress"]), min(0.99, target))
        self._emit(force=False, single_desc=single_desc)

    def finish_item(self, idx: int, result: Mapping[str, Any]) -> None:
        with self._lock:
            self._items[idx] = apply_transfer_result_to_item(
                self._items[idx], result, direction=self._direction
            )
        self._emit(force=True)

    def set_stage(self, fraction: float, status: str) -> None:
        with self._lock:
            self._stage_status = status
        self._emit(force=True, floor=fraction)


@dataclass
class _PreparedPush:
    kind: str
    project_id: str
    display: str
    immediate_result: dict[str, Any] | None = None
    archive_path: Path | None = None
    upload_params: dict[str, str] | None = None
    media: tuple[_PlannedFile, ...] = ()

    @property
    def size(self) -> int:
        assert self.archive_path is not None
        return self.archive_path.stat().st_size + sum(f.size for f in self.media)


def _transfer_ranges(
    start: int, end: int, span: int, workers: int, name: str,
    transfer: Callable[[int, int, Callable[[], None]], None],
    cancel_check: Callable[[], None] | None,
) -> None:
    """Claim half-open ranges on demand and stop siblings on the first error."""
    class SiblingFailed(Exception):
        pass

    failed = threading.Event()
    offsets = iter(range(start, end, span))
    lock = threading.Lock()

    def check() -> None:
        if failed.is_set():
            raise SiblingFailed
        if cancel_check is not None:
            cancel_check()

    def run() -> None:
        try:
            while True:
                with lock:
                    first = next(offsets, None)
                if first is None:
                    return
                check()
                transfer(first, min(first + span, end), check)
        except SiblingFailed:
            return
        except Exception:
            failed.set()
            raise

    if workers == 1:
        run()
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name) as pool:
        futures = [pool.submit(run) for _ in range(workers)]
        for future in futures:
            future.result()


def _upload_archive_parts(
    client: httpx.Client,
    upload_url: str,
    base_url: str,
    archive: Path,
    size: int,
    display: str,
    progress: Callable[[str], None],
    *,
    media: tuple[_PlannedFile, ...] = (),
    parallel_parts: bool = True,
    on_bytes: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> str | None:
    """Upload ``archive`` to a Workshop multipart session and return ``upload_id``, or ``None`` if unsupported."""
    if cancel_check is not None:
        cancel_check()
    init_resp: httpx.Response | None = None
    for attempt in range(_HTTP_MAX_ATTEMPTS):
        if cancel_check is not None:
            cancel_check()
        try:
            init_resp = client.post(
                f"{upload_url}/init", params={"size": str(size)},
                json=[f.size for f in media] if media else None,
            )
        except httpx.RequestError:
            if attempt + 1 < _HTTP_MAX_ATTEMPTS:
                if cancel_check is not None:
                    cancel_check()
                time.sleep(_pkg._retry_sleep_seconds(attempt))
                continue
            raise
        if init_resp.status_code in (404, 405):
            if media:
                raise H3Error("Destination no longer supports direct media uploads.")
            return None
        if init_resp.status_code in _TRANSIENT_HTTP_STATUSES and attempt + 1 < _HTTP_MAX_ATTEMPTS:
            if cancel_check is not None:
                cancel_check()
            time.sleep(_pkg._retry_sleep_seconds(attempt, init_resp))
            continue
        break
    assert init_resp is not None
    if not init_resp.is_success:
        raise _translate_http_error(init_resp, base_url)
    init_payload = init_resp.json()
    upload_id = str(init_payload.get("upload_id") or "") if isinstance(init_payload, dict) else ""
    if not upload_id:
        raise H3Error("Remote server did not return a valid upload session.")

    if parallel_parts:
        part_workers = min(_MAX_PARALLEL_UPLOADS, max(2, (size + IO_CHUNK_BYTES - 1) // IO_CHUNK_BYTES))
    else:
        part_workers = 1
    # Bound retransmission on long uploads independently of the connection count.
    span = min(2 * IO_CHUNK_BYTES, (size + part_workers - 1) // part_workers)
    sent_lock = threading.Lock()
    sent_total = 0
    max_reported_sent = 0
    last_report = time.monotonic()

    def report_delta(delta: int) -> None:
        nonlocal sent_total, max_reported_sent, last_report
        reported: int | None = None
        with sent_lock:
            sent_total += delta
            now = time.monotonic()
            if now - last_report >= 0.25 or sent_total >= size:
                last_report = now
                max_reported_sent = max(max_reported_sent, min(size, sent_total))
                reported = max_reported_sent
        if reported is not None:
            if on_bytes is not None:
                on_bytes(reported, size)
            else:
                progress(f"Uploading {display} · {format_bytes(reported)} of {format_bytes(size)}")

    def send_part(first: int, end_excl: int, check: Callable[[], None]) -> None:
        part_len = end_excl - first
        for attempt in range(_HTTP_MAX_ATTEMPTS):
            check()
            part_sent = 0

            def part_chunks():
                nonlocal part_sent
                remaining = part_len
                with source.open("rb") as handle:
                    handle.seek(first - base)
                    while remaining > 0:
                        check()
                        chunk = handle.read(min(_STREAM_CHUNK_BYTES, remaining))
                        if not chunk:
                            raise H3Error("Project archive was truncated during upload.")
                        remaining -= len(chunk)
                        yield chunk
                        part_sent += len(chunk)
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
            except _TransferCancelled:
                raise
            except httpx.RequestError:
                if cancel_check is not None:
                    cancel_check()
                if attempt + 1 >= _HTTP_MAX_ATTEMPTS:
                    raise
            if part_sent:
                with sent_lock:
                    nonlocal sent_total
                    sent_total = max(0, sent_total - part_sent)
            check()
            time.sleep(_pkg._retry_sleep_seconds(attempt, resp))

    uploaded = False
    try:
        if media and init_payload.get("direct") is not True:
            raise H3Error("Destination did not confirm direct media upload.")
        # Offsets cover one logical session. No part crosses a file boundary.
        source, base = archive, 0
        archive_size = archive.stat().st_size
        _transfer_ranges(0, archive_size, span, min(part_workers, (archive_size + span - 1) // span),
                         "h3-push-part", send_part, cancel_check)
        base = archive_size
        for entry in media:
            entry.checked_stat()
            source = entry.source
            _transfer_ranges(base, base + entry.size, span, part_workers, "h3-push-part", send_part, cancel_check)
            entry.checked_stat()
            base += entry.size
        if cancel_check is not None:
            cancel_check()
        uploaded = True
        return upload_id
    finally:
        if not uploaded:
            try:
                client.delete(f"{upload_url}/{upload_id}")
            except httpx.RequestError:
                pass


def _complete_multipart_upload(
    client: httpx.Client,
    upload_url: str,
    base_url: str,
    upload_id: str,
    upload_params: Mapping[str, str],
    *,
    cancel_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Finalize an uploaded Workshop multipart session, aborting it on error or cancellation."""
    completed = False
    try:
        if cancel_check is not None:
            cancel_check()
        comp_resp = client.post(
            f"{upload_url}/complete",
            params={**upload_params, "upload_id": upload_id},
        )
        if not comp_resp.is_success:
            raise _translate_http_error(comp_resp, base_url)
        completed = True
        result = comp_resp.json()
        if not isinstance(result, dict) or not result.get("message"):
            raise H3Error("Remote server did not confirm the save.")
        return result
    finally:
        if not completed:
            try:
                client.delete(f"{upload_url}/{upload_id}")
            except httpx.RequestError:
                pass


def _upload_archive_multipart(
    client: httpx.Client,
    upload_url: str,
    base_url: str,
    archive: Path,
    size: int,
    upload_params: Mapping[str, str],
    display: str,
    progress: Callable[[str], None],
    *,
    on_bytes: Callable[[int, int], None] | None = None,
    on_saving: Callable[[], None] | None = None,
    media: tuple[_PlannedFile, ...] = (),
    cancel_check: Callable[[], None] | None = None,
) -> dict[str, Any] | None:
    """Upload ``archive`` across parallel byte-range streams; returns ``None`` if unsupported by Workshop."""
    upload_id = _upload_archive_parts(
        client, upload_url, base_url, archive, size, display, progress,
        parallel_parts=True, media=media,
        on_bytes=on_bytes,
        cancel_check=cancel_check,
    )
    if upload_id is None:
        return None
    if on_saving is not None:
        on_saving()
    else:
        progress(f"Saving {display} on remote server…")
    return _complete_multipart_upload(
        client, upload_url, base_url, upload_id, upload_params, cancel_check=cancel_check
    )


def push_remote_projects(
    base_url: str, selections: Sequence, *, store, runtime, conflict: str,
    storyboard_takes: str, proxy: str | None = None, headers: Mapping[str, str] | None = None,
    progress: Callable[[str], None],
    on_progress_update: Callable[[dict[str, Any]], None] | None = None,
    cancel: TransferCancelToken | None = None,
) -> list[dict[str, Any]]:
    """Push selected projects, reusing content on overwrite, skipping existing fast, and pipelining prep/upload/save."""
    if conflict not in CONFLICT_MODES:
        raise H3Error(f"Unsupported conflict mode: {conflict!r}")
    takes_mode = normalize_storyboard_takes(storyboard_takes)
    items = [_normalize_selection_item(entry) for entry in selections]
    if not items:
        return []

    total_items = len(items)
    tracker = _TransferProgressTracker(
        items,
        direction="push",
        active_cap=0.95,
        on_summary=(lambda _frac, desc: progress(desc)) if progress is not None else None,
        on_snapshot=on_progress_update,
    )
    ordered_results: list[dict[str, Any] | None] = [None] * total_items
    timeout = httpx.Timeout(60, connect=10, read=600)
    limits = httpx.Limits(max_connections=24, max_keepalive_connections=16, keepalive_expiry=30.0)
    normalized_base = normalize_server_url(base_url)
    upload_url = f"{normalized_base}/api/projects/transfer/upload"
    multipart_supported = True
    uncommitted: list[int] = []

    def check_item_cancel(idx: int) -> None:
        if cancel is not None:
            cancel.check(idx)

    client_kwargs = http_client_options(proxy)
    if headers:
        client_kwargs["headers"] = dict(headers)

    with (
        TemporaryDirectory(prefix="h3-project-push-") as directory,
        httpx.Client(timeout=timeout, limits=limits, **client_kwargs) as client,
    ):
        tmp_root = Path(directory)

        def fetch_overwrite_target(kind: str, project_id: str, name: str | None) -> dict[str, Any]:
            query_params: dict[str, str] = {
                "kind": kind,
                "id": project_id,
                "name": name or "",
                "storyboard_takes": takes_mode,
            }
            if conflict == "skip":
                query_params["conflict"] = "skip"
            response = _get_metadata(client, f"{upload_url}/overwrite", params=query_params)
            if response.status_code in (404, 405):
                return {}
            if not response.is_success:
                raise _translate_http_error(response, normalized_base)
            parsed = response.json()
            if not isinstance(parsed, dict):
                raise H3Error("Remote server returned an invalid overwrite target.")
            return parsed

        def supports_direct() -> bool:
            if not multipart_supported:
                return False
            response = _get_metadata(client, f"{upload_url}/direct")
            return response.is_success and response.headers.get("X-Prism-Direct") == "1"

        def prepare_item(idx: int) -> _PreparedPush:
            check_item_cancel(idx)
            kind, project_id, name = items[idx]
            display = name or project_id
            archive = tmp_root / f"project_{idx}.zip"
            upload_params: dict[str, str] = {"conflict": conflict}
            target: dict[str, Any] = {}
            plan = None
            direct = _DirectMedia(supports_direct)

            if conflict in {"overwrite", "skip"}:
                tracker.update_item(
                    idx,
                    phase="Checking",
                    progress=0.02,
                    detail="Checking remote server…",
                    single_desc=f"Checking {display} on remote server…",
                    force=True,
                )
                target = fetch_overwrite_target(kind, project_id, name)

            check_item_cancel(idx)
            if conflict == "skip" and target.get("id"):
                local_id = str(target["id"])
                local_name = str(target.get("name") or local_id)
                orig_name = (name or local_name) if kind in {"storyboard", "remake"} else local_name
                immediate = _transfer_result(
                    kind, project_id, orig_name, local_id, local_name, "skipped"
                )
                tracker.finish_item(idx, immediate)
                return _PreparedPush(
                    kind=kind,
                    project_id=project_id,
                    display=display,
                    immediate_result=immediate,
                )

            tracker.update_item(
                idx,
                phase="Preparing",
                progress=0.04,
                detail="Packaging virtual host…" if kind == "virtual_host" else "Packaging project…",
                single_desc=f"Preparing {display}…",
                force=True,
            )

            def report_packaging(phase: str, done: int, total: int, _files: int, _count: int) -> None:
                check_item_cancel(idx)
                if phase == "packaging" and total:
                    tracker.update_item(
                        idx, phase="Preparing", progress=0.04 + 0.01 * done / total,
                        detail=f"Packaging {format_bytes(done)} / {format_bytes(total)}",
                        single_desc=f"Packaging {display}… {done / total:.0%}",
                    )

            if conflict == "overwrite" and (tree_digest := target.get("tree_digest")):
                # Only read the media for hashing when there is a destination to compare.
                plan = build_project_export_plan(
                    kind, project_id, store=store, runtime=runtime,
                    storyboard_takes=takes_mode, compute_digests=True,
                )
                if plan.portable_digest == tree_digest:
                    immediate = _transfer_result(
                        kind, project_id, plan.display_name,
                        target["id"], target["name"], "up_to_date",
                    )
                    tracker.finish_item(idx, immediate)
                    return _PreparedPush(
                        kind=kind,
                        project_id=project_id,
                        display=display,
                        immediate_result=immediate,
                    )
                known = target.get("known_digests") or ()
                if plan.reusable_digests.intersection(known):
                    check_item_cancel(idx)
                    export_project_delta_archive(
                        kind, project_id, archive, store=store, runtime=runtime,
                        storyboard_takes=takes_mode, known_digests=known, plan=plan,
                        on_progress=report_packaging, direct=direct,
                    )
                    upload_params["expected_local_digest"] = str(tree_digest)
            if not archive.exists():
                check_item_cancel(idx)
                extra = {"plan": plan} if plan is not None else {}
                export_project_archive(
                    kind, project_id, archive, store=store, runtime=runtime,
                    storyboard_takes=takes_mode, on_progress=report_packaging, direct=direct, **extra,
                )
            check_item_cancel(idx)
            if total_items > 1:
                archive_size = archive.stat().st_size + sum(f.size for f in direct.files)
                tracker.update_item(
                    idx,
                    phase="Ready to upload",
                    progress=0.05,
                    detail=format_bytes(archive_size) if archive_size > 0 else "",
                    force=True,
                )
            return _PreparedPush(
                kind=kind,
                project_id=project_id,
                display=display,
                archive_path=archive,
                upload_params=upload_params,
                media=tuple(direct.files),
            )

        def send_single_stream(
            idx: int,
            archive: Path,
            size: int,
            upload_params: Mapping[str, str],
            display: str,
            on_upload_bytes: Callable[[int, int], None],
            on_saving: Callable[[], None],
        ) -> dict[str, Any]:
            def chunks():
                sent = 0
                last_report = time.monotonic()
                with archive.open("rb") as handle:
                    while chunk := handle.read(_STREAM_CHUNK_BYTES):
                        check_item_cancel(idx)
                        yield chunk
                        sent += len(chunk)
                        now = time.monotonic()
                        if now - last_report >= 0.25 or sent >= size:
                            on_upload_bytes(sent, size)
                            last_report = now
                check_item_cancel(idx)
                on_saving()

            response = client.put(
                upload_url, params=upload_params,
                headers={"Content-Type": "application/zip", "Content-Length": str(size)},
                content=chunks(),
            )
            if not response.is_success:
                raise _translate_http_error(response, normalized_base)
            parsed = response.json()
            if not isinstance(parsed, dict) or not parsed.get("message"):
                raise H3Error("Remote server did not confirm the save.")
            return parsed

        def make_upload_callbacks(idx: int, display: str) -> tuple[Callable[[int, int], None], Callable[[], None]]:
            def on_upload_bytes(sent_bytes: int, total_bytes: int) -> None:
                tracker.update_item_bytes(
                    idx,
                    phase="Uploading",
                    done_bytes=sent_bytes,
                    total_bytes=total_bytes,
                    base_progress=0.0,
                    span_progress=1.0,
                    single_desc=f"Uploading {display} · {format_bytes(sent_bytes)} of {format_bytes(total_bytes)}",
                )

            def on_saving() -> None:
                tracker.update_item(
                    idx,
                    phase="Saving",
                    progress=0.99,
                    detail="Saving on remote server…",
                    single_desc=f"Saving {display} on remote server…",
                    force=True,
                )

            return on_upload_bytes, on_saving

        def record_completed(idx: int, result: dict[str, Any], commit_now: bool) -> None:
            if result.get("status") in {"imported", "renamed", "overwritten"}:
                if commit_now:
                    uncommitted.clear()
                else:
                    uncommitted.append(idx)
            tracker.finish_item(idx, result)
            ordered_results[idx] = result

        def record_cancelled(idx: int, kind: str, project_id: str, display: str) -> None:
            cancelled = {
                "kind": kind, "source_id": project_id, "source_name": display,
                "status": "cancelled", "message": f'Aborted push of "{display}".',
            }
            tracker.finish_item(idx, cancelled)
            ordered_results[idx] = cancelled

        def record_failed(idx: int, kind: str, project_id: str, display: str, exc: Exception) -> None:
            failed = {
                "kind": kind, "source_id": project_id, "source_name": display,
                "status": "failed", "message": f'Could not confirm push of "{display}": {exc}',
            }
            tracker.finish_item(idx, failed)
            ordered_results[idx] = failed

        try:
            if total_items == 1:
                kind, project_id, name = items[0]
                display = name or project_id
                archive = tmp_root / "project_0.zip"
                try:
                    prepared = prepare_item(0)
                    if prepared.immediate_result is not None:
                        ordered_results[0] = prepared.immediate_result
                    else:
                        check_item_cancel(0)
                        assert prepared.archive_path is not None and prepared.upload_params is not None
                        size = prepared.size
                        tracker.update_item(
                            0,
                            phase="Uploading",
                            progress=0.05,
                            detail=f"0 B / {format_bytes(size)}" if size > 0 else "",
                            single_desc=f"Uploading {display}…",
                            force=True,
                        )
                        on_upload_bytes, on_saving = make_upload_callbacks(0, display)
                        result: dict[str, Any] | None = None
                        if prepared.media or (multipart_supported and size >= _pkg._PARALLEL_UPLOAD_MIN_BYTES):
                            result = _upload_archive_multipart(
                                client, upload_url, normalized_base, prepared.archive_path, size,
                                prepared.upload_params, display, progress,
                                on_bytes=on_upload_bytes,
                                on_saving=on_saving, media=prepared.media,
                                cancel_check=lambda: check_item_cancel(0),
                            )
                            if result is None:
                                multipart_supported = False
                        if result is None:
                            result = send_single_stream(
                                0, prepared.archive_path, size, prepared.upload_params,
                                display, on_upload_bytes, on_saving,
                            )
                        record_completed(0, result, commit_now=True)
                except _TransferCancelled:
                    record_cancelled(0, kind, project_id, display)
                except (H3Error, OSError, ValueError, TypeError, KeyError, httpx.RequestError) as exc:
                    record_failed(0, kind, project_id, display, exc)
                finally:
                    archive.unlink(missing_ok=True)
            else:
                prep_workers = min(_MAX_PARALLEL_DOWNLOADS, total_items)
                pending_completes: list[tuple[int, str, str, str, bool, Future[dict[str, Any]]]] = []

                def drain_completes(*, keep_at_most: int) -> None:
                    while len(pending_completes) > keep_at_most:
                        c_idx, c_kind, c_pid, c_disp, c_commit, c_fut = pending_completes.pop(0)
                        try:
                            record_completed(c_idx, c_fut.result(), commit_now=c_commit)
                        except _TransferCancelled:
                            record_cancelled(c_idx, c_kind, c_pid, c_disp)
                        except (H3Error, OSError, ValueError, TypeError, KeyError, httpx.RequestError) as exc:
                            record_failed(c_idx, c_kind, c_pid, c_disp, exc)

                with (
                    ThreadPoolExecutor(max_workers=prep_workers, thread_name_prefix="h3-push-prep") as prep_pool,
                    ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3-push-complete") as complete_pool,
                ):
                    in_flight: dict[int, Future[_PreparedPush]] = {}
                    next_submit = 0

                    def refill() -> None:
                        nonlocal next_submit
                        while len(in_flight) < prep_workers and next_submit < total_items:
                            if cancel is not None and cancel.is_cancelled(next_submit):
                                next_submit += 1
                                continue
                            in_flight[next_submit] = prep_pool.submit(prepare_item, next_submit)
                            next_submit += 1

                    refill()
                    try:
                        for idx in range(total_items):
                            kind, project_id, name = items[idx]
                            display = name or project_id
                            archive = tmp_root / f"project_{idx}.zip"
                            fut = in_flight.pop(idx, None)
                            try:
                                check_item_cancel(idx)
                                if fut is None:
                                    raise _TransferCancelled("Transfer aborted.")
                                prepared = fut.result()
                                if prepared.immediate_result is not None:
                                    ordered_results[idx] = prepared.immediate_result
                                    continue
                                check_item_cancel(idx)
                                assert prepared.archive_path is not None and prepared.upload_params is not None
                                upload_params = dict(prepared.upload_params)
                                commit_now = idx == total_items - 1
                                if not commit_now:
                                    upload_params["commit"] = "false"
                                size = prepared.size
                                tracker.update_item(
                                    idx,
                                    phase="Uploading",
                                    progress=0.05,
                                    detail=f"0 B / {format_bytes(size)}" if size > 0 else "",
                                    single_desc=f"Uploading {display}…",
                                    force=True,
                                )
                                on_upload_bytes, on_saving = make_upload_callbacks(idx, display)
                                item_cancel = lambda i=idx: check_item_cancel(i)
                                upload_id: str | None = None
                                if multipart_supported or prepared.media:
                                    # Keep at most 2 in-flight saves so Workshop's session cap (4) is never hit.
                                    drain_completes(keep_at_most=2)
                                    upload_id = _upload_archive_parts(
                                        client, upload_url, normalized_base, prepared.archive_path, size,
                                        display, progress,
                                        parallel_parts=size >= _pkg._PARALLEL_UPLOAD_MIN_BYTES,
                                        media=prepared.media,
                                        on_bytes=on_upload_bytes,
                                        cancel_check=item_cancel,
                                    )
                                    if upload_id is None:
                                        multipart_supported = False

                                if upload_id is not None:
                                    archive.unlink(missing_ok=True)
                                    on_saving()
                                    comp_fut = complete_pool.submit(
                                        _complete_multipart_upload,
                                        client, upload_url, normalized_base, upload_id, upload_params,
                                        cancel_check=item_cancel,
                                    )
                                    pending_completes.append((idx, kind, project_id, display, commit_now, comp_fut))
                                else:
                                    drain_completes(keep_at_most=0)
                                    result = send_single_stream(
                                        idx, prepared.archive_path, size, upload_params,
                                        display, on_upload_bytes, on_saving,
                                    )
                                    record_completed(idx, result, commit_now=commit_now)
                            except _TransferCancelled:
                                record_cancelled(idx, kind, project_id, display)
                            except (H3Error, OSError, ValueError, TypeError, KeyError, httpx.RequestError) as exc:
                                record_failed(idx, kind, project_id, display, exc)
                            finally:
                                archive.unlink(missing_ok=True)
                                refill()
                    finally:
                        drain_completes(keep_at_most=0)
        finally:
            if uncommitted:
                tracker.set_stage(0.97, "Saving pushed projects on remote server…")
                try:
                    commit_resp = client.post(f"{upload_url}/commit")
                    if not commit_resp.is_success:
                        raise _translate_http_error(commit_resp, normalized_base)
                    confirmation = commit_resp.json()
                    if not isinstance(confirmation, dict) or confirmation.get("committed") is not True:
                        raise H3Error("Remote server did not confirm the batch save.")
                except (H3Error, httpx.RequestError, ValueError) as exc:
                    for idx in uncommitted:
                        result = ordered_results[idx]
                        assert result is not None
                        result.update(status="failed", message=f"Uploaded, but could not confirm batch save: {exc}")
                        tracker.finish_item(idx, result)
    tracker.set_stage(1.0, "Push aborted." if (cancel is not None and cancel.is_cancelled()) else "Push complete.")
    return [res for res in ordered_results if res is not None]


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


def _archive_validator(headers: httpx.Headers) -> str | None:
    etag = headers.get("etag")
    if etag and not etag.startswith("W/"):
        return etag
    return headers.get("last-modified")


def _archive_range_extent(
    headers: httpx.Headers, start: int, known_total: int, prefix: bool,
) -> tuple[int, int] | None:
    """Return the exclusive end and archive size for the requested byte range."""
    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", headers.get("content-range", ""), re.I)
    if not match or headers.get("content-encoding", "identity") != "identity":
        return None
    first, last, total = map(int, match.groups())
    end = min(_pkg._ARCHIVE_FIRST_RANGE_BYTES, total) if prefix else total
    if first != start or first >= end or last + 1 != end or (known_total and total != known_total):
        return None
    return end, total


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
    max_workers_cap: int | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> None:
    """Write disjoint ranges of one immutable archive, keeping its contiguous prefix for retry."""
    remaining = total - start
    max_range_workers = _MAX_PARALLEL_DOWNLOADS
    if remaining >= (32 << 20):
        max_range_workers = max(
            _MAX_PARALLEL_DOWNLOADS,
            min(_MAX_ARCHIVE_RANGE_WORKERS, remaining // (8 << 20)),
        )
    if max_workers_cap is not None:
        max_range_workers = min(max_range_workers, max(1, max_workers_cap))
    workers = min(
        max_range_workers,
        (remaining + _pkg._ARCHIVE_FIRST_RANGE_BYTES - 1) // _pkg._ARCHIVE_FIRST_RANGE_BYTES,
    )
    # Cap each range slice at 4 MiB so fast workers keep claiming chunks via
    # _transfer_ranges instead of sitting idle behind a single slow tail stream.
    max_slice = max(4 << 20, _pkg._ARCHIVE_FIRST_RANGE_BYTES)
    span = min(max_slice, (total - start + workers - 1) // workers)
    done = start
    lock = threading.Lock()

    def fetch(first: int, end: int, check: Callable[[], None]) -> None:
        nonlocal done
        last = end - 1
        with archive_path.open("r+b") as handle:
            handle.seek(first)
            for attempt in range(_HTTP_MAX_ATTEMPTS):
                check()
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
                                check()
                                if handle.tell() + len(chunk) > last + 1:
                                    raise ValueError("Oversized archive range")
                                handle.write(chunk)
                                if on_bytes:
                                    with lock:
                                        done += len(chunk)
                                        current_done = done
                                    on_bytes(current_done, total)
                except _TransferCancelled:
                    raise
                except httpx.RequestError:
                    if cancel_check is not None:
                        cancel_check()
                    if attempt + 1 == _HTTP_MAX_ATTEMPTS:
                        raise
                if handle.tell() == last + 1:
                    return
                if attempt + 1 < _HTTP_MAX_ATTEMPTS:
                    check()
                    time.sleep(_pkg._retry_sleep_seconds(attempt, response))
            raise ValueError("Incomplete archive range")

    _transfer_ranges(start, total, span, workers, "h3-archive-range", fetch, cancel_check)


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
    raw_size: int | None = None,
    max_range_workers: int | None = None,
    prepared_etag: str | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[str, Path | dict[str, Any] | None]:
    """Stream an exported or delta archive with transient retry and HTTP Range resume."""
    base_headers = {**(headers or {}), "Accept-Encoding": "identity"}
    downloaded = 0
    total_bytes = 0
    etag: str | None = None
    used_range_resume = False
    archive_noun = "delta archive" if allow_delta_responses else "archive"

    for attempt in range(_HTTP_MAX_ATTEMPTS):
        if cancel_check is not None:
            cancel_check()
        req_headers = dict(base_headers)
        first_range = attempt == 0
        split_tail = False
        if first_range:
            req_headers["Range"] = f"bytes=0-{_pkg._ARCHIVE_FIRST_RANGE_BYTES - 1}"
            if prepared_etag:
                req_headers["If-Range"] = prepared_etag
        if downloaded > 0 and etag and archive_path.is_file():
            req_headers["Range"] = f"bytes={downloaded}-"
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
                    if cancel_check is not None:
                        cancel_check()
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
                        if isinstance(meta, dict) and meta.get("status") == "direct" and "direct_sizes" in meta:
                            return "direct", meta
                        if isinstance(meta, dict) and meta.get("status") == "up_to_date":
                            archive_path.unlink(missing_ok=True)
                            return "up_to_date", meta
                        raise H3Error("Unexpected JSON response from delta transfer endpoint.")

                validator = _archive_validator(response.headers)
                if raw_size is not None and validator != prepared_etag:
                    raise H3Error("Project media changed during download.")
                if status == 206:
                    extent = _archive_range_extent(response.headers, downloaded, total_bytes, first_range)
                    if "Range" not in req_headers or extent is None or (downloaded and validator != etag):
                        downloaded = total_bytes = 0
                        etag = None
                        continue
                    mode = "ab" if downloaded else "wb"
                    used_range_resume = bool(downloaded)
                    etag = validator
                    expected_end, total_bytes = extent
                    split_tail = expected_end < total_bytes
                    if split_tail and (not etag or etag != response.headers.get("etag")):
                        continue
                else:
                    mode = "wb"
                    downloaded = 0
                    etag = validator
                    try:
                        total_bytes = int(response.headers.get("content-length") or 0)
                    except ValueError:
                        total_bytes = 0

                    if response.headers.get("content-encoding", "identity") != "identity":
                        # iter_bytes yields decoded bytes, which cannot be used as wire offsets.
                        etag = None
                        total_bytes = 0

                if raw_size is not None and total_bytes != raw_size:
                    raise H3Error("Unexpected direct media size.")
                last_reported_bytes = downloaded
                with archive_path.open(mode, buffering=IO_CHUNK_BYTES) as handle:
                    for chunk in response.iter_bytes():
                        if cancel_check is not None:
                            cancel_check()
                        if not chunk:
                            continue
                        if raw_size is not None and downloaded + len(chunk) > raw_size:
                            raise H3Error("Direct media exceeds expected size.")
                        if status == 206 and downloaded + len(chunk) > expected_end:
                            downloaded = total_bytes = 0
                            etag = None
                            break
                        handle.write(chunk)
                        downloaded += len(chunk)
                        if on_bytes is not None and (
                            downloaded - last_reported_bytes >= _STREAM_CHUNK_BYTES
                            or (total_bytes > 0 and downloaded >= total_bytes)
                        ):
                            last_reported_bytes = downloaded
                            on_bytes(downloaded, total_bytes)
                if status == 206 and not total_bytes:
                    continue
                if on_bytes is not None and downloaded > last_reported_bytes:
                    on_bytes(downloaded, total_bytes)

            if split_tail and etag and downloaded == _pkg._ARCHIVE_FIRST_RANGE_BYTES:
                try:
                    _download_archive_tail(
                        client, f"{normalized_url}{endpoint}", base_headers,
                        archive_path, etag, downloaded, total_bytes, on_bytes,
                        method=method, params=params, json_body=json_body,
                        max_workers_cap=max_range_workers,
                        cancel_check=cancel_check,
                    )
                except _TransferCancelled:
                    raise
                except (ValueError, httpx.RequestError):
                    with archive_path.open("r+b") as handle:
                        handle.truncate(downloaded)
                    continue
                downloaded = total_bytes

            if total_bytes > 0 and downloaded < total_bytes:
                if attempt + 1 < _HTTP_MAX_ATTEMPTS:
                    if cancel_check is not None:
                        cancel_check()
                    time.sleep(_pkg._retry_sleep_seconds(attempt))
                    continue
                raise H3Error(
                    f"Incomplete {archive_noun} download ({downloaded / (1 << 20):.1f} of {total_bytes / (1 << 20):.1f} MB)."
                )

            if raw_size is not None:
                if archive_path.stat().st_size != raw_size:
                    raise H3Error("Incomplete direct media download.")
                return "media", archive_path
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
        except _TransferCancelled:
            raise
        except httpx.RequestError as exc:
            if cancel_check is not None:
                cancel_check()
            if attempt + 1 < _HTTP_MAX_ATTEMPTS:
                time.sleep(_pkg._retry_sleep_seconds(attempt))
                continue
            raise H3Error(f"Transfer connection error from {normalized_url}: {exc}") from exc

    verb = "sync" if allow_delta_responses else "download"
    raise H3Error(f"Could not {verb} {_kind_phrase(kind)} {project_id!r}.")


def _prepare_remote_export(
    client: httpx.Client,
    normalized_url: str,
    kind: str,
    project_id: str,
    *,
    headers: dict[str, str] | None = None,
    storyboard_takes: str = "all",
    on_update: Callable[[dict[str, Any], float], None] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Ask the remote server to package the archive asynchronously, polling progress until ready.

    Returns ``('ready', metadata)`` when prepared or ``('unsupported', None)`` for older servers.
    """
    req_body: dict[str, Any] = {"kind": kind, "id": project_id, "direct": True}
    if kind == "storyboard" and storyboard_takes != "all":
        req_body["storyboard_takes"] = storyboard_takes
    req_headers = dict(headers or {})
    poll_timeout = httpx.Timeout(connect=30.0, read=30.0, write=30.0, pool=30.0)
    started_at = time.monotonic()

    response: httpx.Response | None = None
    for attempt in range(_HTTP_MAX_ATTEMPTS):
        if cancel_check is not None:
            cancel_check()
        try:
            response = client.post(
                f"{normalized_url}/api/projects/transfer/export/prepare",
                json=req_body,
                headers=req_headers,
                timeout=poll_timeout,
            )
        except httpx.RequestError as exc:
            if cancel_check is not None:
                cancel_check()
            if attempt + 1 < _HTTP_MAX_ATTEMPTS:
                time.sleep(_pkg._retry_sleep_seconds(attempt))
                continue
            raise H3Error(f"Transfer connection error from {normalized_url}: {exc}") from exc
        if response.status_code in (404, 405) and TRANSFER_HEADER.lower() not in response.headers:
            return "unsupported", None
        if response.status_code in _TRANSIENT_HTTP_STATUSES and attempt + 1 < _HTTP_MAX_ATTEMPTS:
            if cancel_check is not None:
                cancel_check()
            time.sleep(_pkg._retry_sleep_seconds(attempt, response))
            continue
        if response.status_code >= 400:
            raise _translate_http_error(response, normalized_url)
        break

    assert response is not None
    try:
        payload = response.json()
    except (TypeError, ValueError):
        return "unsupported", None
    if not isinstance(payload, dict):
        return "unsupported", None

    def check_payload(data: dict[str, Any]) -> bool:
        status = str(data.get("status") or "")
        if status == "ready":
            return True
        if status == "failed":
            raise H3Error(str(data.get("error") or "Remote server failed to prepare project archive."))
        if on_update is not None:
            on_update(data, max(0.0, time.monotonic() - started_at))
        return False

    if check_payload(payload):
        return "ready", payload
    job_id = str(payload.get("job_id") or "")
    if not job_id:
        return "unsupported", None

    polls = 0
    consecutive_errors = 0
    while True:
        if cancel_check is not None:
            cancel_check()
        sleep_s = 0.15 if polls < 4 else 0.5
        time.sleep(sleep_s)
        polls += 1
        if cancel_check is not None:
            cancel_check()
        try:
            poll_resp = client.get(
                f"{normalized_url}/api/projects/transfer/export/prepare/{job_id}",
                headers=req_headers,
                timeout=poll_timeout,
            )
        except httpx.RequestError as exc:
            if cancel_check is not None:
                cancel_check()
            consecutive_errors += 1
            if consecutive_errors < _HTTP_MAX_ATTEMPTS:
                time.sleep(_pkg._retry_sleep_seconds(consecutive_errors - 1))
                continue
            raise H3Error(f"Transfer connection error from {normalized_url}: {exc}") from exc

        if poll_resp.status_code == 404:
            # Job expired or server restarted mid-prepare; fall back to direct download.
            return "unsupported", None
        if poll_resp.status_code in _TRANSIENT_HTTP_STATUSES:
            consecutive_errors += 1
            if consecutive_errors < _HTTP_MAX_ATTEMPTS:
                time.sleep(_pkg._retry_sleep_seconds(consecutive_errors - 1, poll_resp))
                continue
            raise _translate_http_error(poll_resp, normalized_url)
        if poll_resp.status_code >= 400:
            raise _translate_http_error(poll_resp, normalized_url)

        consecutive_errors = 0
        try:
            poll_data = poll_resp.json()
        except (TypeError, ValueError):
            return "unsupported", None
        if not isinstance(poll_data, dict):
            return "unsupported", None
        if check_payload(poll_data):
            return "ready", poll_data


def _download_direct(
    client: httpx.Client, base: str, kind: str, project_id: str, archive_path: Path,
    ready: dict[str, Any], *, storyboard_takes: str, headers: Mapping[str, str] | None,
    on_bytes: Callable[[int, int], None], max_range_workers: int | None, cancel_check: Callable[[], None],
) -> tuple[Path, ...]:
    token = str(ready.get("etag", "")).strip('"')
    sizes = ready["direct_sizes"]
    if (not re.fullmatch(r"[0-9a-f]{32}", token) or not isinstance(sizes, list)
            or len(sizes) > 4096 or any(type(n) is not int or n <= 0 for n in sizes)):
        raise H3Error("Invalid direct transfer description.")
    if type(ready.get("size")) is not int or ready["size"] <= 0:
        raise H3Error("Invalid direct transfer archive size.")
    lengths = [ready["size"], *sizes]
    total = sum(lengths)
    paths = []
    offset = 0
    for index, length in enumerate(lengths):
        path = archive_path if index == 0 else archive_path.with_suffix(f".media-{index}")
        _stream_archive_with_resume(
            client, base, method="GET", endpoint="/api/projects/transfer/export",
            kind=kind, project_id=project_id, archive_path=path, headers=headers,
            params={"kind": kind, "id": project_id, "storyboard_takes": storyboard_takes,
                    "direct_token": token, "index": str(index)},
            on_bytes=lambda done, _, start=offset: on_bytes(start + done, total),
            max_range_workers=max_range_workers, cancel_check=cancel_check,
            prepared_etag=f'"{token}-{index}"' if index else f'"{token}"',
            raw_size=length if index else None,
        )
        if index:
            paths.append(path)
        offset += length
    return tuple(paths)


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
    max_range_workers: int | None = None,
    prepared_etag: str | None = None,
    cancel_check: Callable[[], None] | None = None,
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
        max_range_workers=max_range_workers,
        prepared_etag=prepared_etag,
        cancel_check=cancel_check,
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
    max_range_workers: int | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> tuple[str, Path | dict[str, Any] | None]:
    """Request an incremental archive, a direct transfer description, or the unchanged status."""
    req_body: dict[str, Any] = {
        "kind": kind,
        "id": project_id,
        "known_digests": sorted(local_state.known_digests)[:MAX_KNOWN_DIGESTS],
        "expected_tree_digest": local_state.portable_digest,
        "direct": True,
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
        max_range_workers=max_range_workers,
        cancel_check=cancel_check,
    )


@dataclass
class _DownloadedItem:
    outcome: str  # "archive" | "up_to_date"
    archive_path: Path | None = None
    local_state: _LocalOverwriteState | None = None
    up_to_date_meta: dict[str, Any] | None = None
    direct_paths: tuple[Path, ...] = ()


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
    on_progress_update: Callable[[dict[str, Any]], None] | None = None,
    on_imported: Callable[[], None] | None = None,
    timeout: float = 300.0,
    storyboard_takes: str = "all",
    proxy: str | None = None,
    cancel: TransferCancelToken | None = None,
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
    tracker = _TransferProgressTracker(
        items,
        direction="pull",
        active_cap=0.94,
        on_summary=progress,
        on_snapshot=on_progress_update,
    )

    def check_item_cancel(idx: int) -> None:
        if cancel is not None:
            cancel.check(idx)

    if conflict == "skip":
        check_kinds = {kind for kind, _pid, _name in items if kind in PROJECT_KINDS}
        lookup = _build_local_lookup(check_kinds, store=store, runtime=runtime) if check_kinds else None
        for index, (kind, project_id, remote_name) in enumerate(items):
            if lookup is not None and kind in PROJECT_KINDS:
                found = lookup(kind, project_id, remote_name)
                if found is not None:
                    local_id, local_name = found
                    orig_name = (remote_name or local_name) if kind in {"storyboard", "remake"} else local_name
                    skipped_res = _transfer_result(
                        kind, project_id, orig_name, local_id, local_name, "skipped"
                    )
                    ordered_results[index] = skipped_res
                    tracker.finish_item(index, skipped_res)
                    continue
            pending_indices.append(index)
    else:
        pending_indices = list(range(total_items))

    if not pending_indices:
        tracker.set_stage(1.0, "Import complete.")
        return [res for res in ordered_results if res is not None]

    delta_supported = True
    prepare_supported = True
    changed = False
    deferred_media: list[tuple[Path, dict[str, Any] | None]] = []
    http_timeout = httpx.Timeout(connect=30.0, read=max(float(timeout), 600.0), write=60.0, pool=30.0)
    http_limits = httpx.Limits(max_connections=24, max_keepalive_connections=16, keepalive_expiry=30.0)
    workers = min(_MAX_PARALLEL_DOWNLOADS, len(pending_indices))
    # Keep total concurrent TCP streams bounded across multi-project transfers (especially over Tailscale userspace netstack).
    per_item_range_cap = max(2, _MAX_ARCHIVE_RANGE_WORKERS // workers) if workers > 1 else None

    try:
        with (
            TemporaryDirectory(prefix="h3-project-import-") as tmp_dir,
            httpx.Client(timeout=http_timeout, limits=http_limits, **http_client_options(proxy)) as client,
            ThreadPoolExecutor(max_workers=workers, thread_name_prefix="h3-transfer-dl") as pool,
        ):
            tmp_root = Path(tmp_dir)

            def download_task(item_idx: int) -> _DownloadedItem:
                nonlocal delta_supported, prepare_supported
                check_item_cancel(item_idx)
                kind, project_id, remote_name = items[item_idx]
                kind_desc = _kind_phrase(kind)
                display = remote_name or project_id
                archive_path = tmp_root / f"transfer_{item_idx}.zip"
                item_cancel = lambda: check_item_cancel(item_idx)
                dl_base_progress = 0.0
                dl_span_progress = 1.0
                first_byte_received = threading.Event()

                def on_bytes(done_bytes: int, expected_bytes: int, *, verb: str = "Downloading") -> None:
                    first_byte_received.set()
                    mb_done = done_bytes / (1 << 20)
                    size_note = (
                        f"{mb_done:.1f} / {expected_bytes / (1 << 20):.1f} MB"
                        if expected_bytes > 0
                        else f"{mb_done:.1f} MB"
                    )
                    tracker.update_item_bytes(
                        item_idx,
                        phase=verb,
                        done_bytes=done_bytes,
                        total_bytes=expected_bytes,
                        base_progress=dl_base_progress,
                        span_progress=dl_span_progress,
                        single_desc=f"{verb} {kind_desc} {display}… ({size_note})",
                    )

                local_state: _LocalOverwriteState | None = None
                if conflict == "overwrite" and kind in PROJECT_KINDS and delta_supported:
                    tracker.update_item(
                        item_idx,
                        phase="Checking",
                        progress=0.01,
                        detail="Checking local files…",
                        single_desc=f"Checking local {kind_desc} {display} for incremental sync…",
                        force=True,
                    )
                    local_state = _pkg.inspect_local_project_for_delta(
                        kind,
                        project_id,
                        remote_name,
                        store=store,
                        runtime=runtime,
                        storyboard_takes=takes_mode,
                    )

                check_item_cancel(item_idx)

                def receive_direct(info: dict[str, Any]) -> _DownloadedItem:
                    paths = _download_direct(
                        client, normalized, kind, project_id, archive_path, info,
                        headers=headers, storyboard_takes=takes_mode, on_bytes=on_bytes,
                        max_range_workers=per_item_range_cap, cancel_check=item_cancel,
                    )
                    return _DownloadedItem(outcome="archive", archive_path=archive_path,
                                           local_state=local_state, direct_paths=paths)

                if local_state is not None and delta_supported:
                    tracker.update_item(
                        item_idx,
                        phase="Syncing",
                        progress=0.02,
                        detail="Requesting changed files…",
                        single_desc=f"Syncing {kind_desc} {display}…",
                        force=True,
                    )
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
                        max_range_workers=per_item_range_cap,
                        cancel_check=item_cancel,
                    )
                    if outcome == "direct" and isinstance(payload, dict):
                        return receive_direct(payload)
                    if outcome == "up_to_date":
                        return _DownloadedItem(
                            outcome="up_to_date",
                            local_state=local_state,
                            up_to_date_meta=payload if isinstance(payload, dict) else {},
                        )
                    if outcome == "archive" and isinstance(payload, Path):
                        check_item_cancel(item_idx)
                        if total_items > 1:
                            tracker.update_item(
                                item_idx,
                                phase="Waiting to import",
                                progress=0.96,
                                detail="Downloaded · queued to unpack",
                                force=True,
                            )
                        return _DownloadedItem(
                            outcome="archive",
                            archive_path=payload,
                            local_state=local_state,
                        )
                    delta_supported = False

                check_item_cancel(item_idx)
                prepared_etag: str | None = None
                ready_info = None
                if prepare_supported:
                    tracker.update_item(
                        item_idx,
                        phase="Preparing",
                        progress=0.01,
                        detail="Preparing on remote…",
                        single_desc=f"Preparing {kind_desc} {display} on remote…",
                        force=True,
                    )

                    def on_prepare_update(info: dict[str, Any], elapsed_s: float) -> None:
                        phase_name = str(info.get("phase") or "scanning")
                        done_b = int(info.get("done_bytes") or 0)
                        total_b = int(info.get("total_bytes") or 0)
                        if phase_name == "packaging" and total_b > 0:
                            ratio = min(1.0, max(0.0, done_b / total_b))
                            prog = 0.02 + 0.13 * ratio
                            detail = f"Packaging on remote · {format_bytes(done_b)} / {format_bytes(total_b)}"
                        else:
                            prog = 0.02
                            detail = (
                                f"Preparing on remote… ({int(elapsed_s)}s)"
                                if elapsed_s >= 5.0
                                else "Preparing on remote…"
                            )
                        tracker.update_item(
                            item_idx,
                            phase="Preparing",
                            progress=prog,
                            detail=detail,
                            single_desc=f"Preparing {kind_desc} {display}… ({detail})",
                        )

                    prep_outcome, ready_info = _prepare_remote_export(
                        client,
                        normalized,
                        kind,
                        project_id,
                        headers=headers,
                        storyboard_takes=takes_mode,
                        on_update=on_prepare_update,
                        cancel_check=item_cancel,
                    )
                    if prep_outcome == "ready" and ready_info:
                        prepared_etag = str(ready_info.get("etag") or "") or None
                        dl_base_progress = 0.15
                        dl_span_progress = 0.81
                    else:
                        prepare_supported = False

                check_item_cancel(item_idx)
                tracker.update_item(
                    item_idx,
                    phase="Downloading",
                    progress=dl_base_progress if prepared_etag else 0.01,
                    detail="Starting download…" if prepared_etag else "Connecting…",
                    single_desc=f"Downloading {kind_desc} {display}…",
                    force=True,
                )
                if ready_info and "direct_sizes" in ready_info:
                    return receive_direct(ready_info)
                stop_wait_heartbeat = threading.Event()
                if not prepared_etag:
                    wait_started = time.monotonic()

                    def wait_heartbeat() -> None:
                        while not stop_wait_heartbeat.wait(2.0):
                            if first_byte_received.is_set() or (cancel is not None and cancel.is_cancelled(item_idx)):
                                return
                            elapsed = int(time.monotonic() - wait_started)
                            if elapsed >= 3:
                                tracker.update_item(
                                    item_idx,
                                    phase="Preparing",
                                    progress=0.01,
                                    detail=f"Waiting for remote to package… ({elapsed}s)",
                                    single_desc=f"Waiting for remote to package {kind_desc} {display}… ({elapsed}s)",
                                    only_if_no_bytes=True,
                                )

                    threading.Thread(
                        target=wait_heartbeat,
                        name=f"h3-transfer-wait-{item_idx}",
                        daemon=True,
                    ).start()
                try:
                    full_path = _download_project_archive(
                        client,
                        normalized,
                        kind,
                        project_id,
                        archive_path,
                        headers=headers,
                        on_bytes=on_bytes,
                        storyboard_takes=takes_mode,
                        max_range_workers=per_item_range_cap,
                        prepared_etag=prepared_etag,
                        cancel_check=item_cancel,
                    )
                finally:
                    stop_wait_heartbeat.set()
                check_item_cancel(item_idx)
                if total_items > 1:
                    tracker.update_item(
                        item_idx,
                        phase="Waiting to import",
                        progress=0.96,
                        detail="Downloaded · queued to unpack",
                        force=True,
                    )
                return _DownloadedItem(outcome="archive", archive_path=full_path, local_state=local_state)

            max_buffered = workers + 2
            in_flight: dict[Future[_DownloadedItem], int] = {}
            ready: dict[int, _DownloadedItem | Exception] = {}
            unfinished: set[int] = set(pending_indices)
            # Preserve conflict resolution order within each kind. Each index
            # leaves its queue once, including out-of-order failures and skips.
            by_kind: dict[str, deque[int]] = defaultdict(deque)
            for idx in pending_indices:
                by_kind[items[idx][0]].append(idx)
            next_submit_pos = 0

            def refill_window() -> None:
                nonlocal next_submit_pos
                while next_submit_pos < len(pending_indices):
                    idx = pending_indices[next_submit_pos]
                    if cancel is not None and cancel.is_cancelled(idx):
                        next_submit_pos += 1
                        ready[idx] = _TransferCancelled("Transfer aborted.")
                        continue
                    if len(in_flight) >= workers or (len(in_flight) + len(ready)) >= max_buffered:
                        break
                    next_submit_pos += 1
                    in_flight[pool.submit(download_task, idx)] = idx

            def can_finalize(item_idx: int) -> bool:
                entry = ready[item_idx]
                if isinstance(entry, Exception) or entry.outcome == "up_to_date":
                    return True
                if cancel is not None and cancel.is_cancelled(item_idx):
                    return True
                queue = by_kind[items[item_idx][0]]
                while queue[0] not in unfinished:
                    queue.popleft()
                return queue[0] == item_idx

            def finalize_item(item_idx: int) -> None:
                nonlocal changed
                kind, project_id, remote_name = items[item_idx]
                label = KIND_LABELS.get(kind, kind)
                kind_desc = _kind_phrase(kind)
                display = remote_name or project_id
                archive_path = tmp_root / f"transfer_{item_idx}.zip"
                outcome_or_exc = ready.pop(item_idx)
                try:
                    if isinstance(outcome_or_exc, Exception):
                        raise outcome_or_exc
                    check_item_cancel(item_idx)
                    downloaded = outcome_or_exc
                    if downloaded.outcome == "up_to_date" and downloaded.local_state is not None:
                        meta = downloaded.up_to_date_meta or {}
                        ls = downloaded.local_state
                        total_files = int(meta.get("total_files", ls.content_file_count) or 0)
                        reused_bytes = int(meta.get("total_bytes", ls.content_bytes) or 0)
                        remote_disp = str(meta.get("name") or remote_name or ls.local_name)
                        if total_files > 0:
                            detail = f"{plural(total_files, 'file')} unchanged"
                            if reused_bytes >= (64 << 10):
                                detail += f" · {format_bytes(reused_bytes)} kept"
                            up_msg = f'{label} "{ls.local_name}" is already up to date ({detail}).'
                        else:
                            up_msg = f'{label} "{ls.local_name}" is already up to date.'
                        up_result = _transfer_result(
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
                        ordered_results[item_idx] = up_result
                        tracker.finish_item(item_idx, up_result)
                        return

                    assert downloaded.archive_path is not None
                    tracker.update_item(
                        item_idx,
                        phase="Importing",
                        progress=0.98,
                        detail="Unpacking & saving…",
                        single_desc=f"Importing {kind_desc} {display}…",
                        force=True,
                    )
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
                            direct_paths=downloaded.direct_paths,
                        )
                    except _MissingReusedFileError:
                        check_item_cancel(item_idx)
                        downloaded.archive_path.unlink(missing_ok=True)
                        tracker.update_item(
                            item_idx,
                            phase="Downloading",
                            progress=0.80,
                            detail="Downloading full archive…",
                            single_desc=f"Downloading full {kind_desc} {display}…",
                            force=True,
                        )
                        fallback_path = _download_project_archive(
                            client,
                            normalized,
                            kind,
                            project_id,
                            archive_path,
                            headers=headers,
                            storyboard_takes=takes_mode,
                            cancel_check=lambda: check_item_cancel(item_idx),
                        )
                        check_item_cancel(item_idx)
                        tracker.update_item(
                            item_idx,
                            phase="Importing",
                            progress=0.88,
                            detail="Unpacking & saving…",
                            single_desc=f"Importing {kind_desc} {display}…",
                            force=True,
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
                    tracker.finish_item(item_idx, result)
                except _TransferCancelled:
                    cancelled_result = {
                        "kind": kind,
                        "source_id": project_id,
                        "source_name": display,
                        "target_id": None,
                        "target_name": None,
                        "status": "cancelled",
                        "message": f'Aborted {label} "{display}".',
                    }
                    ordered_results[item_idx] = cancelled_result
                    tracker.finish_item(item_idx, cancelled_result)
                except (H3Error, httpx.RequestError, zipfile.BadZipFile, KeyError, OSError, ValueError) as exc:
                    failed_result = {
                        "kind": kind,
                        "source_id": project_id,
                        "source_name": display,
                        "target_id": None,
                        "target_name": None,
                        "status": "failed",
                        "message": f'Failed {label} "{display}": {exc}',
                    }
                    ordered_results[item_idx] = failed_result
                    tracker.finish_item(item_idx, failed_result)
                finally:
                    archive_path.unlink(missing_ok=True)
                    for path in tmp_root.glob(f"{archive_path.stem}.media-*"):
                        path.unlink(missing_ok=True)
                    unfinished.discard(item_idx)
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
                if not in_flight:
                    refill_window()
                    if not in_flight and not ready:
                        break
                    continue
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
            tracker.set_stage(0.94, "Indexing imported media…")
            _register_imported_media_batch(deferred_media, store=store, runtime=runtime)
        if changed and on_imported is not None:
            tracker.set_stage(0.97, "Saving imported projects to workspace…")
            on_imported()

    tracker.set_stage(1.0, "Import aborted." if (cancel is not None and cancel.is_cancelled()) else "Import complete.")
    return [res for res in ordered_results if res is not None]
