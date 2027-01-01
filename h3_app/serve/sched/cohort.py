"""Compatible micro-batches for alignment, diffusion and flow models (`h3_app.serve.sched.cohort`)."""

from __future__ import annotations

import collections
import concurrent.futures
from dataclasses import dataclass, field
import threading
import time
import traceback
from typing import Any, Callable, Generic, TypeVar

from ..memory import EngineOverloadedError
from ._worker import SchedulerWorker

TReq = TypeVar("TReq")
TRes = TypeVar("TRes")


@dataclass
class _CohortTicket(Generic[TReq, TRes]):
    item: TReq
    group_key: Any
    max_batch: int
    cost: float
    cancel_event: threading.Event | None
    future: concurrent.futures.Future[TRes] = field(default_factory=concurrent.futures.Future)
    enqueued_at: float = 0.0

    def live(self) -> bool:
        if self.cancel_event is not None and self.cancel_event.is_set():
            self.future.cancel()
        return not self.future.done()


class CohortScheduler(SchedulerWorker, Generic[TReq, TRes]):
    """Coalesces concurrent requests arriving within `coalesce_window_s` into compatible GPU batches.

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
        max_pending: int | None = 128,
    ) -> None:
        super().__init__(name, prefix="h3-cohort-")
        self._plan_fn = plan_fn
        self._infer_fn = infer_fn
        self.coalesce_window_s = max(0.0, float(coalesce_window_s))
        self.max_pending = None if max_pending is None else max(1, int(max_pending))

        self._queue: collections.deque[_CohortTicket[TReq, TRes]] = collections.deque()
        self._active_items = 0

    @property
    def active_count(self) -> int:
        with self._condition:
            return self._active_items + len(self._queue)

    def queued_count(self) -> int:
        with self._condition:
            return len(self._queue)

    def _cancel_pending(self) -> None:
        while self._queue:
            ticket = self._queue.popleft()
            ticket.future.set_exception(RuntimeError(f"{self.name} scheduler stopped"))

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
        outputs: list[TRes | None] = [None] * len(items)
        errors: list[str] = [""] * len(items)
        # Plan before publishing any work. A failed plan must never run a partial batch.
        planned: list[tuple[int, _CohortTicket[TReq, TRes]]] = []
        for idx, item in enumerate(items):
            try:
                key, limit, cost = self._plan_fn(item)
                ticket = _CohortTicket[TReq, TRes](item, key, max(1, int(limit)), float(cost), cancel_event)
                planned.append((idx, ticket))
            except Exception as exc:
                if not keep_going:
                    raise
                errors[idx] = f"{type(exc).__name__}: {exc}"

        if not planned:
            return outputs, errors
        with self._condition:
            self.start()
            if self.max_pending is not None:
                self._remove_cancelled()
            if self.max_pending is not None and len(self._queue) + len(planned) > self.max_pending:
                raise EngineOverloadedError(f"{self.name} queue is full ({self.max_pending} pending items)")
            now = time.perf_counter()
            for _, ticket in planned:
                ticket.enqueued_at = now
                self._queue.append(ticket)
            self._condition.notify()

        first_exc: BaseException | None = None
        for idx, ticket in planned:
            try:
                outputs[idx] = ticket.future.result()
            except Exception as exc:
                if keep_going:
                    errors[idx] = f"{type(exc).__name__}: {exc}"
                elif first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc
        return outputs, errors

    def _remove_cancelled(self) -> None:
        self._queue = collections.deque(t for t in self._queue if t.live())

    def _pop_next_cohort(self) -> list[_CohortTicket[TReq, TRes]]:
        with self._condition:
            while not self._stopped:
                while self._queue and not self._queue[0].live():
                    self._queue.popleft()
                if not self._queue:
                    self._condition.wait()
                    continue
                head = self._queue[0]
                # Long and short generations can share a key but have different GPU limits.
                selected = []
                for index, ticket in enumerate(self._queue):
                    if ticket.group_key == head.group_key and ticket.max_batch == head.max_batch and ticket.live():
                        selected.append(index)
                        if len(selected) == head.max_batch:
                            break
                remaining = head.enqueued_at + self.coalesce_window_s - time.perf_counter()
                if not selected:
                    continue
                if len(selected) < head.max_batch and remaining > 0:
                    self._condition.wait(remaining)
                    continue
                cohort = [self._queue[i] for i in selected]
                for i in reversed(selected):
                    del self._queue[i]
                self._active_items = len(cohort)
                return sorted(cohort, key=lambda ticket: ticket.cost)
            return []

    def _execute_recursive(self, cohort: list[_CohortTicket[TReq, TRes]]) -> None:
        live = [ticket for ticket in cohort if ticket.live()]
        if not live:
            return
        results = None
        try:
            results = self._infer_fn([t.item for t in live])
            if len(results) != len(live):
                raise RuntimeError(f"Expected {len(live)} results from {self.name}, got {len(results)}")
        except Exception as exc:
            # Traceback frames can own GPU tensors, even after a failed item
            # has been published to a future. Keep the stack but drop locals.
            results = None
            traceback.clear_frames(exc.__traceback__)
            if len(live) == 1:
                if not live[0].future.done():
                    live[0].future.set_exception(exc)
                return
        else:
            for ticket, res in zip(live, results):
                if not ticket.future.done():
                    ticket.future.set_result(res)
            return

        # Leave the exception handler before allocating the smaller batches.
        mid = len(live) // 2
        self._execute_recursive(live[:mid])
        self._execute_recursive(live[mid:])

    def _loop(self) -> None:
        while True:
            cohort = self._pop_next_cohort()
            if not cohort:
                return
            try:
                self._execute_recursive(cohort)
            except BaseException as exc:
                for ticket in cohort:
                    if not ticket.future.done():
                        ticket.future.set_exception(exc)
            finally:
                with self._condition:
                    self._active_items = 0
                del cohort


# Compatibility for existing diffusion runners and external imports.
DiffusionCohortScheduler = CohortScheduler

__all__ = ["CohortScheduler", "DiffusionCohortScheduler"]
