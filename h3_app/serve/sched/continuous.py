"""Continuous token batching with one owner for each runner's KV slots."""

from __future__ import annotations

import threading
from typing import Callable, Protocol, TypeVar

from .slots import SlotScheduler


class TokenRequest(Protocol):
    cancel_event: threading.Event | None
    done: threading.Event
    error: BaseException | None


Request = TypeVar("Request", bound=TokenRequest)
Stream = TypeVar("Stream")


class ContinuousBatchScheduler(SlotScheduler[Request, tuple[Request, Stream]]):
    """Admit at most one wave of prefills before each decode step.

    The worker owns all slot transitions under the runner lock. The queue has
    its own condition so submissions and stats never wait for GPU execution.
    A None prefill, false prepare, or false advance completes a request.
    """

    def __init__(
        self,
        *,
        name: str,
        slots: int,
        runner_lock: threading.Lock,
        prefill: Callable[[Request, int], Stream | None],
        prepare: Callable[[Stream], bool],
        decode: Callable[[list[Stream]], list[int]],
        advance: Callable[[Stream, int], bool],
        release: Callable[[int], None],
        max_pending: int | None = None,
    ) -> None:
        super().__init__(
            name=name, slots=slots, runner_lock=runner_lock, max_pending=max_pending,
            cancelled=lambda req: req.cancel_event is not None and req.cancel_event.is_set(),
            admit=self._prefill_one, step=self._decode_batch, release=release, finish=self._signal,
        )
        self._prefill = prefill
        self._prepare = prepare
        self._decode = decode
        self._advance = advance

    def submit_many(self, requests: list[Request]) -> None:
        self.enqueue(requests)
        for req in requests:
            req.done.wait()
        for req in requests:
            if req.error is not None:
                raise req.error

    @staticmethod
    def _signal(req: Request, error: BaseException | None) -> None:
        if error is not None:
            req.error = error
        req.done.set()

    def _prefill_one(
        self, req: Request, slots: tuple[int, ...], peers: list[tuple[Request, Stream]],
    ) -> tuple[Request, Stream] | None:
        stream = self._prefill(req, slots[0])
        return None if stream is None else (req, stream)

    def _decode_batch(self, streams: list[tuple[Request, Stream]]) -> list[tuple[Request, Stream]]:
        ready = []
        for entry in streams:
            req, stream = entry
            try:
                if self._prepare(stream):
                    ready.append(entry)
            except BaseException as exc:
                req.error = exc
        if not ready:
            return []
        tokens = self._decode([stream for _, stream in ready])
        if len(tokens) != len(ready):
            raise RuntimeError(f"{self.name} returned {len(tokens)} tokens for {len(ready)} slots")
        continuing = []
        for entry, token in zip(ready, tokens):
            req, stream = entry
            try:
                if self._advance(stream, token):
                    continuing.append(entry)
            except BaseException as exc:
                req.error = exc
        return continuing
