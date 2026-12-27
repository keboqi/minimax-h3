"""Adaptive server-side micro-batch cohort scheduler for DiT / diffusion / flow models (`h3_app.serve.sched.cohort`)."""

from __future__ import annotations

import collections
import concurrent.futures
from dataclasses import dataclass, field
import threading
import time
from typing import Any, Callable, Generic, TypeVar

TReq = TypeVar("TReq")
TRes = TypeVar("TRes")


@dataclass
class _CohortTicket(Generic[TReq, TRes]):
    item: TReq
    group_key: Any
    max_batch: int
    cost: float
    cancel_event: threading.Event | None
    future: concurrent.futures.Future
    enqueued_at: float = field(default_factory=time.monotonic)


class DiffusionCohortScheduler(Generic[TReq, TRes]):
    """Coalesces concurrent DiT/flow requests arriving within `coalesce_window_s` into compatible GPU batches.

    - Single idle requests with `coalesce_window_s <= 0` or full cohorts dispatch immediately.
    - Requests arriving while an earlier GPU batch is executing accumulate and merge automatically
      into compatible `(group_key, max_batch)` cohorts on the next turn.
    - If a multi-item GPU batch raises an unexpected runtime/OOM error, recursively splits the cohort
      in half so one bad item never poisons healthy peers.
    """

    def __init__(
        self,
        *,
        name: str,
        plan_fn: Callable[[TReq], tuple[Any, int, float]],
        infer_fn: Callable[[list[TReq]], list[TRes]],
        coalesce_window_s: float = 0.003,
        max_pending: int = 128,
    ) -> None:
        self.name = name
        self._plan_fn = plan_fn
        self._infer_fn = infer_fn
        self.coalesce_window_s = max(0.0, float(coalesce_window_s))
        self.max_pending = max(1, int(max_pending))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._queue: collections.deque[_CohortTicket[TReq, TRes]] = collections.deque()
        self._stop = False
        self._active_items = 0
        self._worker: threading.Thread | None = None

    @property
    def active_count(self) -> int:
        with self._lock:
            return self._active_items + len(self._queue)

    def queued_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def start(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stop = False
            self._worker = threading.Thread(target=self._loop, name=f"h3-cohort-{self.name}", daemon=True)
            self._worker.start()

    def stop(self) -> None:
        with self._lock:
            self._stop = True
            self._cond.notify_all()
            worker = self._worker
            self._worker = None
        if worker is not None and worker.is_alive():
            worker.join(timeout=5.0)
        with self._lock:
            while self._queue:
                t = self._queue.popleft()
                if not t.future.done():
                    t.future.set_exception(RuntimeError(f"{self.name} scheduler stopped"))

    def submit_many(
        self,
        items: list[TReq],
        *,
        cancel_event: threading.Event | None = None,
        keep_going: bool = False,
    ) -> tuple[list[TRes | None], list[str]]:
        """Submit `items` (preserving order), coalescing with concurrent callers on the GPU worker."""
        if not items:
            return [], []
        self.start()
        futs: list[tuple[int, concurrent.futures.Future]] = []
        outputs: list[TRes | None] = [None] * len(items)
        errors: list[str] = [""] * len(items)

        with self._lock:
            if len(self._queue) + len(items) > self.max_pending:
                from h3_app.serve.memory import EngineOverloadedError

                raise EngineOverloadedError(f"{self.name} queue is full ({self.max_pending} pending items)")
            for idx, item in enumerate(items):
                try:
                    gkey, limit, cost = self._plan_fn(item)
                except Exception as exc:
                    if not keep_going:
                        raise
                    errors[idx] = f"{type(exc).__name__}: {exc}"
                    continue
                fut: concurrent.futures.Future = concurrent.futures.Future()
                self._queue.append(
                    _CohortTicket(
                        item=item,
                        group_key=gkey,
                        max_batch=max(1, int(limit)),
                        cost=float(cost),
                        cancel_event=cancel_event,
                        future=fut,
                    )
                )
                futs.append((idx, fut))
            self._cond.notify_all()

        first_exc: BaseException | None = None
        for idx, fut in futs:
            try:
                outputs[idx] = fut.result()
            except Exception as exc:
                if keep_going:
                    errors[idx] = f"{type(exc).__name__}: {exc}"
                elif first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc
        return outputs, errors

    def _pop_next_cohort(self) -> list[_CohortTicket[TReq, TRes]]:
        with self._lock:
            while True:
                while self._queue and (
                    self._queue[0].future.cancelled()
                    or (self._queue[0].cancel_event is not None and self._queue[0].cancel_event.is_set())
                ):
                    t = self._queue.popleft()
                    if not t.future.done():
                        t.future.cancel()
                if self._stop:
                    return []
                if self._queue:
                    break
                self._cond.wait(timeout=0.1)

            head = self._queue[0]
            if self.coalesce_window_s > 0 and head.max_batch > 1:
                deadline = head.enqueued_at + self.coalesce_window_s
                while True:
                    matching = sum(
                        1
                        for t in self._queue
                        if t.group_key == head.group_key
                        and not t.future.cancelled()
                        and not (t.cancel_event is not None and t.cancel_event.is_set())
                    )
                    if matching >= head.max_batch or self._stop:
                        break
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    self._cond.wait(timeout=rem)

            # Re-pop head and gather up to `head.max_batch` compatible items sorted by cost
            while self._queue and (
                self._queue[0].future.cancelled()
                or (self._queue[0].cancel_event is not None and self._queue[0].cancel_event.is_set())
            ):
                t = self._queue.popleft()
                if not t.future.done():
                    t.future.cancel()
            if not self._queue or self._stop:
                return []

            first = self._queue.popleft()
            cohort = [first]
            if first.max_batch > 1:
                kept: collections.deque[_CohortTicket[TReq, TRes]] = collections.deque()
                while self._queue:
                    cand = self._queue.popleft()
                    if cand.future.cancelled() or (cand.cancel_event is not None and cand.cancel_event.is_set()):
                        if not cand.future.done():
                            cand.future.cancel()
                        continue
                    if cand.group_key == first.group_key and len(cohort) < first.max_batch:
                        cohort.append(cand)
                    else:
                        kept.append(cand)
                while kept:
                    self._queue.appendleft(kept.pop())

            cohort.sort(key=lambda t: t.cost)
            self._active_items = len(cohort)
            return cohort

    def _execute_recursive(self, cohort: list[_CohortTicket[TReq, TRes]]) -> None:
        live = [
            t
            for t in cohort
            if not t.future.cancelled() and not (t.cancel_event is not None and t.cancel_event.is_set())
        ]
        live_ids = {id(t) for t in live}
        for t in cohort:
            if id(t) not in live_ids and not t.future.done():
                t.future.cancel()
        if not live:
            return
        try:
            results = self._infer_fn([t.item for t in live])
            if len(results) != len(live):
                raise RuntimeError(f"Expected {len(live)} results from {self.name}, got {len(results)}")
        except Exception as exc:
            if len(live) == 1:
                if not live[0].future.done():
                    live[0].future.set_exception(exc)
                return
            mid = len(live) // 2
            self._execute_recursive(live[:mid])
            self._execute_recursive(live[mid:])
            return

        for ticket, res in zip(live, results):
            if not ticket.future.done():
                ticket.future.set_result(res)

    def _loop(self) -> None:
        while not self._stop:
            cohort = self._pop_next_cohort()
            if not cohort:
                continue
            try:
                self._execute_recursive(cohort)
            finally:
                with self._lock:
                    self._active_items = 0


__all__ = ["DiffusionCohortScheduler"]
