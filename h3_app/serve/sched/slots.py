"""FIFO admission and ownership of physical slots for continuous model runners."""

from __future__ import annotations

from collections import deque
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
import threading
from typing import Callable, Generic, Protocol, TypeVar

from ..memory import EngineOverloadedError
from ._worker import SchedulerWorker

Request = TypeVar("Request")
Stream = TypeVar("Stream")


class DeferAdmission(Exception):
    """Retry the head request after the current streams make progress."""


class EventRequest(Protocol):
    error: BaseException | None

    @property
    def done_event(self) -> threading.Event: ...


def finish_request(req: EventRequest, error: BaseException | None) -> None:
    if error is not None:
        req.error = error
    req.done_event.set()


@dataclass
class _Reservation(Generic[Request, Stream]):
    request: Request
    slots: tuple[int, ...]
    stream: Stream


class SlotScheduler(SchedulerWorker, Generic[Request, Stream]):
    """Own the queue, slot reservations and completion order for one model.

    Admission returns a stream, None for immediate completion, or raises
    DeferAdmission. A step returns the surviving streams in workspace order.
    The scheduler retains the original reservations until the step succeeds,
    so even a partially executed batch can be released on failure.
    """

    def __init__(
        self,
        *,
        name: str,
        slots: int,
        admit: Callable[[Request, tuple[int, ...], list[Stream]], Stream | None],
        step: Callable[[list[Stream]], list[Stream]],
        release: Callable[[int], None],
        finish: Callable[[Request, BaseException | None], None],
        max_pending: int | None = None,
        slots_needed: Callable[[Request], int] = lambda _: 1,
        runner_lock: AbstractContextManager | None = None,
        worker_context: Callable[[], AbstractContextManager] = nullcontext,
        retry: Callable[[Request], bool] | None = None,
        cancelled: Callable[[Request], bool] | None = None,
        idle_batch_wait_s: float = 0.0,
    ) -> None:
        super().__init__(name)
        if slots < 1:
            raise ValueError("At least one decode slot is required")
        self._capacity = slots
        self._free = deque(range(slots))
        self._active: list[_Reservation[Request, Stream]] = []
        self._pending: deque[Request] = deque()
        self._outstanding = 0
        self._inline_thread: threading.Thread | None = None
        self._max_pending = max_pending
        self._slots_needed = slots_needed
        self._idle_batch_wait_s = idle_batch_wait_s
        self.reserve_prefill: Callable[[], AbstractContextManager] = nullcontext
        self._admit = admit
        self._step = step
        self._release = release
        self._finish = finish
        self._retry = retry
        self._cancelled = cancelled
        self._runner_lock = runner_lock if runner_lock is not None else threading.RLock()
        self._worker_context = worker_context

    @property
    def active_count(self) -> int:
        with self._condition:
            return self._outstanding

    @property
    def running_count(self) -> int:
        with self._condition:
            return self._outstanding - len(self._pending)

    def queued_count(self) -> int:
        with self._condition:
            return len(self._pending)

    def enqueue(self, requests: list[Request]) -> None:
        if not requests:
            return
        with self._condition:
            self.start()
            if self._max_pending is not None and len(self._pending) + len(requests) > self._max_pending:
                raise EngineOverloadedError(f"{self.name} queue is overloaded")
            self._pending.extend(requests)
            self._outstanding += len(requests)
            self._condition.notify()

    def submit_or_run_inline(self, request: Request) -> None:
        """Preserve synchronous execution for runners loaded with start_worker=False."""
        with self._condition:
            if self._worker is not None:
                self.enqueue([request])
                return
        with self._runner_lock:
            with self._condition:
                if self._worker is not None:
                    self.enqueue([request])
                    return
                if self._stopped:
                    raise RuntimeError(f"{self.name} scheduler stopped")
                self._outstanding += 1
                self._pending.append(request)
                self._inline_thread = threading.current_thread()
            try:
                while self._active or self.queued_count():
                    if self._stopped:
                        self._abort_active()
                        return
                    self._tick()
            finally:
                with self._condition:
                    self._inline_thread = None
                    self._condition.notify_all()

    def stop(self) -> None:
        super().stop()
        with self._condition:
            if self._inline_thread is not threading.current_thread():
                self._condition.wait_for(lambda: self._inline_thread is None)

    def _abort_active(self) -> None:
        for entry in self._active:
            self._retire(entry, RuntimeError(f"{self.name} scheduler stopped"))
        self._active.clear()

    def _complete(self, req: Request, error: BaseException | None = None) -> None:
        with self._condition:
            self._outstanding -= 1
        self._finish(req, error)

    def _cancel_pending(self) -> None:
        while self._pending:
            self._complete(self._pending.popleft(), RuntimeError(f"{self.name} scheduler stopped"))

    def _release_slots(self, slots: tuple[int, ...]) -> BaseException | None:
        error = None
        for slot in slots:
            try:
                self._release(slot)
            except BaseException as exc:
                error = exc
            else:
                self._free.append(slot)
        if error is not None:
            # Reusing a partially released KV or recurrent slot could mix requests.
            with self._condition:
                self._stopped = True
                self._cancel_pending()
                self._condition.notify_all()
        return error

    def _admit_one(self, req: Request) -> bool:
        slots: tuple[int, ...] = ()
        try:
            if self._cancelled is not None and self._cancelled(req):
                self._complete(req)
                return True
            count = self._slots_needed(req)
            if not 1 <= count <= self._capacity:
                raise EngineOverloadedError(f"{self.name} requires {count} slots, capacity is {self._capacity}")
            if count > len(self._free):
                raise DeferAdmission
            slots = tuple(self._free.popleft() for _ in range(count))
            with self.reserve_prefill():
                stream = self._admit(req, slots, [entry.stream for entry in self._active])
        except DeferAdmission:
            error = self._release_slots(slots)
            if self._active and error is None:
                with self._condition:
                    if not self._stopped:
                        self._pending.appendleft(req)
                        return False
            self._complete(req, error or EngineOverloadedError(f"{self.name} cannot fit request in KV cache"))
        except BaseException as exc:
            self._release_slots(slots)
            self._complete(req, exc)
        else:
            if stream is None:
                self._complete(req, self._release_slots(slots))
            else:
                self._active.append(_Reservation(req, slots, stream))
        return True

    def _retire(self, entry: _Reservation[Request, Stream], error: BaseException | None = None) -> None:
        cleanup_error = self._release_slots(entry.slots)
        error = error or cleanup_error
        try:
            retry = error is None and self._retry is not None and self._retry(entry.request)
        except BaseException as exc:
            self._complete(entry.request, exc)
            return
        if retry:
            with self._condition:
                if not self._stopped:
                    self._pending.appendleft(entry.request)
                    return
                error = RuntimeError(f"{self.name} scheduler stopped")
        self._complete(entry.request, error)

    def _tick(self) -> None:
        # Limit admission to one wave, even when prefill immediately produces EOS.
        for _ in range(len(self._free)):
            with self._condition:
                if not self._pending or self._stopped:
                    break
                req = self._pending.popleft()
            if not self._admit_one(req):
                break
        if not self._active or self._stopped:
            return
        try:
            by_id = {id(entry.stream): entry for entry in self._active}
            survivors = self._step([entry.stream for entry in self._active])
            continuing = [by_id.pop(id(stream)) for stream in survivors]
        except BaseException as exc:
            failed, self._active = self._active, []
            for entry in failed:
                self._retire(entry, exc)
        else:
            self._active = continuing
            for entry in by_id.values():
                self._retire(entry)

    def _loop(self) -> None:
        try:
            with self._worker_context():
                while True:
                    with self._condition:
                        self._condition.wait_for(lambda: self._stopped or self._pending or self._active)
                        if self._idle_batch_wait_s > 0 and not self._active and not self._stopped:
                            # Let a burst fill the first wave before taking the GPU
                            # lock. Never delay a running stream or reset the deadline.
                            self._condition.wait_for(
                                lambda: self._stopped or sum(map(self._slots_needed, self._pending)) >= self._capacity,
                                timeout=self._idle_batch_wait_s,
                            )
                    with self._runner_lock:
                        if self._stopped:
                            self._abort_active()
                            return
                        self._tick()
        except BaseException as exc:
            # A failed CUDA context entry must also wake the first submitter.
            with self._condition:
                self._stopped = True
                while self._pending:
                    self._complete(self._pending.popleft(), exc)
                self._condition.notify_all()
            self._abort_active()
