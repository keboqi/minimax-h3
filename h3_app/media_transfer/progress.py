"""Thread-safe cancellation tokens and monotonic byte/item transfer progress tracking."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Sequence

from h3_app.errors import H3Error
from h3_app.formatting import format_bytes

TERMINAL_STATES = frozenset({"done", "skipped", "cancelled", "failed"})


class MediaTransferCancelled(H3Error):
    """Raised when a batch transfer or individual item transfer is cancelled."""


class MediaCancelToken:
    """Thread-safe cancellation control for an entire media batch or individual items."""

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
            return index is not None and int(index) in self._items

    def check(self, index: int | None = None) -> None:
        if self.is_cancelled(index):
            raise MediaTransferCancelled("Media transfer cancelled.")


def build_media_progress_items(
    entries: Sequence[tuple[str, str, str]],
) -> list[dict[str, Any]]:
    """Create initial per-item transfer progress entries in selection order."""
    return [
        {
            "index": idx,
            "mode": mode,
            "path": path,
            "name": name,
            "state": "queued",
            "phase": "Queued",
            "detail": "",
            "progress": 0.0,
            "done_bytes": 0,
            "total_bytes": 0,
        }
        for idx, (mode, path, name) in enumerate(entries)
    ]


class MediaTransferTracker:
    """Thread-safe, monotonic per-item and aggregate byte-throughput tracker."""

    def __init__(
        self,
        entries: Sequence[tuple[str, str, str]],
        *,
        direction: str,
        remote_label: str,
        on_update: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._direction = direction
        self._remote_label = remote_label
        self._on_update = on_update
        self._lock = threading.Lock()
        self._items = build_media_progress_items(entries)
        self._started_at = time.monotonic()
        self._item_started_at: list[float] = [0.0] * len(self._items)
        self._max_progress = 0.0
        self._stage_status: str | None = None
        self._last_emit = 0.0

    def set_item_size(self, idx: int, size: int) -> None:
        if size <= 0:
            return
        with self._lock:
            if 0 <= idx < len(self._items):
                self._items[idx]["total_bytes"] = max(int(self._items[idx]["total_bytes"]), int(size))

    def update_item(
        self,
        idx: int,
        *,
        phase: str,
        progress: float | None = None,
        detail: str = "",
        force: bool = False,
    ) -> None:
        with self._lock:
            it = self._items[idx]
            if it["state"] in TERMINAL_STATES:
                return
            it["state"] = "active"
            it["phase"] = phase
            if detail:
                it["detail"] = detail
            if progress is not None:
                it["progress"] = max(float(it["progress"]), min(0.99, max(0.0, float(progress))))
        self._emit(force=force)

    def update_item_bytes(
        self,
        idx: int,
        *,
        phase: str,
        done_bytes: int,
        total_bytes: int,
        base: float = 0.05,
        span: float = 0.90,
    ) -> None:
        with self._lock:
            it = self._items[idx]
            if it["state"] in TERMINAL_STATES:
                return
            now = time.monotonic()
            if self._item_started_at[idx] <= 0.0:
                self._item_started_at[idx] = now
            tot = max(int(total_bytes), int(it["total_bytes"]))
            done = max(int(it["done_bytes"]), max(0, int(done_bytes)))
            if tot > 0:
                done = min(done, tot)
            it["done_bytes"] = done
            it["total_bytes"] = tot
            ratio = (done / tot) if tot > 0 else 0.35
            it["state"] = "active"
            it["phase"] = phase
            it["progress"] = max(float(it["progress"]), min(0.97, base + span * min(1.0, ratio)))
            detail = f"{format_bytes(done)} / {format_bytes(tot)}" if tot > 0 else format_bytes(done)
            elapsed = now - self._item_started_at[idx]
            if elapsed >= 0.3 and done >= (64 << 10):
                detail = f"{detail} · {format_bytes(int(done / elapsed))}/s"
            it["detail"] = detail
        self._emit(force=False)

    def finish_item(
        self,
        idx: int,
        *,
        state: str,
        phase: str,
        detail: str = "",
        result_path: str | None = None,
    ) -> None:
        with self._lock:
            it = self._items[idx]
            it["state"] = state
            it["phase"] = phase
            it["detail"] = detail
            it["progress"] = 1.0
            if state == "done" and it["total_bytes"] > 0:
                it["done_bytes"] = it["total_bytes"]
            if result_path:
                it["result_path"] = result_path
        self._emit(force=True)

    def set_stage(self, status: str, *, progress: float | None = None) -> None:
        with self._lock:
            self._stage_status = status
            if progress is not None:
                self._max_progress = max(self._max_progress, min(1.0, max(0.0, float(progress))))
        self._emit(force=True)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> dict[str, Any]:
        total = len(self._items)
        if total == 0:
            frac = 1.0
        else:
            known_total_bytes = sum(int(it["total_bytes"]) for it in self._items if it["state"] != "skipped")
            done_item_progress = sum(float(it["progress"]) for it in self._items) / total
            if known_total_bytes > 0:
                transferred_bytes = sum(int(it["done_bytes"]) for it in self._items if it["state"] != "skipped")
                byte_frac = min(1.0, transferred_bytes / known_total_bytes)
                raw = 0.75 * byte_frac + 0.25 * done_item_progress
            else:
                raw = done_item_progress
            all_done = all(it["state"] in TERMINAL_STATES for it in self._items)
            frac = 1.0 if all_done else min(0.98, raw)
        self._max_progress = max(self._max_progress, frac)

        counts = {
            "total": total,
            "done": sum(1 for it in self._items if it["state"] == "done"),
            "skipped": sum(1 for it in self._items if it["state"] == "skipped"),
            "failed": sum(1 for it in self._items if it["state"] == "failed"),
            "cancelled": sum(1 for it in self._items if it["state"] == "cancelled"),
            "active": sum(1 for it in self._items if it["state"] == "active"),
            "queued": sum(1 for it in self._items if it["state"] == "queued"),
        }
        done_bytes = sum(int(it["done_bytes"]) for it in self._items)
        total_bytes = sum(int(it["total_bytes"]) for it in self._items if it["state"] != "skipped")
        elapsed = max(0.001, time.monotonic() - self._started_at)
        rate_bps = int(done_bytes / elapsed) if done_bytes >= (64 << 10) and elapsed >= 0.25 else 0

        if self._stage_status:
            status = self._stage_status
        else:
            finished = counts["done"] + counts["skipped"] + counts["failed"] + counts["cancelled"]
            verb = "Pushing" if self._direction == "push" else "Importing"
            prep = "to" if self._direction == "push" else "from"
            if total == 1:
                it = self._items[0]
                tail = f" · {it['detail']}" if it["detail"] else ""
                status = f"{it['phase']} {it['name']} {prep} {self._remote_label}{tail}"
            else:
                rate_txt = f" · {format_bytes(rate_bps)}/s" if rate_bps > 0 else ""
                status = f"{verb} {finished}/{total} {prep} {self._remote_label}{rate_txt}"

        return {
            "progress": round(self._max_progress, 4),
            "status": status,
            "items": [dict(it) for it in self._items],
            "summary": {
                **counts,
                "done_bytes": done_bytes,
                "total_bytes": total_bytes,
                "rate_bps": rate_bps,
            },
        }

    def _emit(self, *, force: bool = False) -> None:
        if self._on_update is None:
            return
        with self._lock:
            now = time.monotonic()
            if not force and (now - self._last_emit) < 0.2:
                return
            self._last_emit = now
            snap = self._snapshot_locked()
        self._on_update(snap)
