"""7.5 Hz full-duplex frame coalescing scheduler, DRY penalty, and stream detokenizer (`h3_app.serve.sched.duplex`)."""

from __future__ import annotations

import collections
from concurrent.futures import Future
from dataclasses import dataclass, field
import time
from typing import Callable, Generic, TypeVar

import numpy as np
import torch

from ..memory import EngineOverloadedError
from ._worker import SchedulerWorker

TReq = TypeVar("TReq")
TRes = TypeVar("TRes")


class FixedFramePcmAppendBuffer:
    """Accumulates arbitrary PCM float32 chunks and pops fixed `frame_samples`-long frames (`3200` @ 24 kHz)."""

    def __init__(self, frame_samples: int = 3200) -> None:
        self.frame_samples = max(1, int(frame_samples))
        self._chunks: collections.deque[np.ndarray] = collections.deque()
        self._buffered = 0

    @property
    def buffered_samples(self) -> int:
        return self._buffered

    def append(self, samples: np.ndarray) -> list[np.ndarray]:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size > 0:
            self._chunks.append(arr)
            self._buffered += int(arr.size)
        out: list[np.ndarray] = []
        while self._buffered >= self.frame_samples:
            out.append(self._pop_exact(self.frame_samples))
        return out

    def _pop_exact(self, need: int) -> np.ndarray:
        parts: list[np.ndarray] = []
        rem = need
        while rem > 0 and self._chunks:
            head = self._chunks[0]
            if head.size <= rem:
                parts.append(self._chunks.popleft())
                rem -= int(head.size)
            else:
                parts.append(head[:rem])
                self._chunks[0] = head[rem:]
                rem = 0
        self._buffered -= need
        return parts[0] if len(parts) == 1 else np.concatenate(parts)


class DryRepetitionState:
    """Exact Haru DRY (`Don't Repeat Yourself`) n-gram suffix penalty (`haru/sampling.py`)."""

    def __init__(
        self,
        *,
        exempt_ids: set[int] | frozenset[int] = frozenset({248044, 248071, 248076}),
        multiplier: float = 0.8,
        base: float = 1.75,
        allowed_length: int = 1,
        lookback: int = 1024,
        max_match_length: int = 32,
        max_penalty: float = 32.0,
        history_size: int = 1057,
    ) -> None:
        self.exempt_ids = frozenset(int(x) for x in exempt_ids)
        self.multiplier = float(multiplier)
        self.base = float(base)
        self.allowed_length = max(1, int(allowed_length))
        self.lookback = max(1, int(lookback))
        self.max_match_length = max(1, int(max_match_length))
        self.max_penalty = float(max_penalty)
        self.history: list[int] = []
        self.history_size = max(16, int(history_size))

    def apply_inplace(self, logits_1d: torch.Tensor) -> None:
        """Subtract DRY penalty in-place on 1D `float32` `logits_1d`."""
        hist = self.history
        n = len(hist)
        if n < 2:
            return
        last_tok = hist[n - 1]
        longest: dict[int, int] = {}
        min_j = max(0, n - 1 - self.lookback)
        for j in range(n - 2, min_j - 1, -1):
            if hist[j] != last_tok:
                continue
            cand = hist[j + 1]
            if cand in self.exempt_ids:
                continue
            match_len = 1
            while (
                match_len < self.max_match_length
                and (j - match_len) >= 0
                and (n - 1 - match_len) >= 0
                and hist[j - match_len] == hist[n - 1 - match_len]
            ):
                match_len += 1
            if match_len >= self.allowed_length and match_len > longest.get(cand, 0):
                longest[cand] = match_len

        if not longest:
            return
        vocab_n = int(logits_1d.shape[0])
        toks: list[int] = []
        deltas: list[float] = []
        for tok, mlen in longest.items():
            if 0 <= tok < vocab_n:
                toks.append(tok)
                deltas.append(-min(self.max_penalty, self.multiplier * (self.base ** (mlen - self.allowed_length))))
        if not toks:
            return
        idx = torch.tensor(toks, dtype=torch.long, device=logits_1d.device)
        delta = torch.tensor(deltas, dtype=logits_1d.dtype, device=logits_1d.device)
        logits_1d.index_add_(0, idx, delta)

    def record(self, token_id: int) -> None:
        tid = int(token_id)
        if tid in self.exempt_ids:
            return
        self.history.append(tid)
        if len(self.history) > self.history_size:
            del self.history[: len(self.history) - self.history_size]


class HaruStreamDetokenizer:
    """Incremental Haru transcript detokenizer (`silent_ids = {PAD, EOP}` -> single space per silent run)."""

    def __init__(
        self,
        decode_fn: Callable[[list[int]], str],
        *,
        silent_ids: set[int] | frozenset[int] = frozenset({248071, 248076}),
        eos_id: int = 248044,
    ) -> None:
        self._decode_fn = decode_fn
        self.silent_ids = frozenset(int(x) for x in silent_ids)
        self.eos_id = int(eos_id)
        self._pending: list[int] = []
        self._in_gap = True  # avoid emitting a leading space before first spoken word

    def push(self, token_id: int) -> str:
        tid = int(token_id)
        if tid in self.silent_ids or tid == self.eos_id:
            if self._in_gap:
                return ""
            self._in_gap = True
            return " "
        self._in_gap = False
        self._pending.append(tid)
        text = self._decode_fn(self._pending)
        if text.endswith("\ufffd"):
            return ""
        self._pending.clear()
        return text


@dataclass
class _DuplexTicket(Generic[TReq, TRes]):
    session_key: str
    payload: TReq
    future: Future[TRes] = field(default_factory=Future)
    enqueued_at: float = field(default_factory=time.perf_counter)


class DuplexFrameScheduler(SchedulerWorker, Generic[TReq, TRes]):
    """Coalesces concurrent 7.5 Hz duplex frame ticks (e.g. dual-host cross-wired podcast pairs) into a
    single batched GPU pass while interleaving chunked session prefills between frame ticks."""

    def __init__(
        self,
        *,
        name: str,
        step_batch_fn: Callable[[list[TReq]], list[TRes]],
        prefill_chunk_fn: Callable[[TReq], TRes],
        coalesce_window_s: float = 0.0025,
        max_batch_size: int = 16,
        max_pending: int = 128,
        target_batch_fn: Callable[[], int] | None = None,
    ) -> None:
        super().__init__(name, prefix="h3-duplex-")
        self._step_batch_fn = step_batch_fn
        self._prefill_chunk_fn = prefill_chunk_fn
        self.coalesce_window_s = max(0.0, float(coalesce_window_s))
        self.max_batch_size = max(1, int(max_batch_size))
        self.max_pending = max(1, int(max_pending))
        self._target_batch_fn = target_batch_fn
        self._decode_q: collections.deque[_DuplexTicket[TReq, TRes]] = collections.deque()
        self._prefill_q: collections.deque[_DuplexTicket[TReq, TRes]] = collections.deque()
        self._in_flight = 0

    def _cancel_pending(self) -> None:
        for queue in (self._decode_q, self._prefill_q):
            while queue:
                queue.popleft().future.set_exception(RuntimeError(f"{self.name} scheduler stopped"))

    def queued_count(self) -> int:
        with self._condition:
            return len(self._decode_q) + len(self._prefill_q)

    def queued_decode_count(self) -> int:
        with self._condition:
            return len(self._decode_q)

    @property
    def active_count(self) -> int:
        with self._condition:
            return self._in_flight + self.queued_count()

    def submit_decode(self, session_key: str, payload: TReq) -> TRes:
        return self._submit(session_key, payload, decode=True)

    def submit_prefill_chunk(self, session_key: str, payload: TReq) -> TRes:
        return self._submit(session_key, payload, decode=False)

    def _submit(self, session_key: str, payload: TReq, *, decode: bool) -> TRes:
        with self._condition:
            self.start()
            if self.queued_count() >= self.max_pending:
                raise EngineOverloadedError(f"DuplexFrameScheduler ({self.name}) is overloaded")
            ticket = _DuplexTicket[TReq, TRes](session_key, payload)
            queue = self._decode_q if decode else self._prefill_q
            queue.append(ticket)
            self._condition.notify()
        return ticket.future.result()

    def _next_batch(self) -> tuple[bool, list[_DuplexTicket[TReq, TRes]]]:
        with self._condition:
            self._condition.wait_for(lambda: self._stopped or self._decode_q or self._prefill_q)
            if self._stopped:
                return False, []
            if not self._decode_q:
                self._in_flight = 1
                return False, [self._prefill_q.popleft()]

            deadline = self._decode_q[0].enqueued_at + self.coalesce_window_s
            while True:
                # Dispatch immediately once every active started session has submitted its tick
                # rather than burning the full `coalesce_window_s` waiting for non-existent sessions.
                target = self.max_batch_size
                if self._target_batch_fn is not None:
                    try:
                        t = int(self._target_batch_fn())
                        if t > 0:
                            target = min(self.max_batch_size, t)
                    except Exception:
                        pass
                # Leave duplicates in place so later ticks cannot overtake them.
                sessions: set[str] = set()
                selected = []
                for index, ticket in enumerate(self._decode_q):
                    if ticket.session_key not in sessions:
                        sessions.add(ticket.session_key)
                        selected.append(index)
                        if len(selected) == self.max_batch_size:
                            break
                remaining = deadline - time.perf_counter()
                if remaining <= 0 or len(selected) >= target:
                    break
                self._condition.wait(remaining)
                if self._stopped:
                    return False, []
            batch = [self._decode_q[i] for i in selected]
            for i in reversed(selected):
                del self._decode_q[i]
            self._in_flight = len(batch)
            return True, batch

    def _loop(self) -> None:
        while True:
            decode, batch = self._next_batch()
            if not batch:
                return
            try:
                self._execute(decode, batch)
            finally:
                with self._condition:
                    self._in_flight = 0
                del batch

    def _execute(self, decode: bool, batch: list[_DuplexTicket[TReq, TRes]]) -> None:
        try:
            if decode:
                outputs = self._step_batch_fn([t.payload for t in batch])
            else:
                outputs = [self._prefill_chunk_fn(batch[0].payload)]
            if len(outputs) != len(batch):
                raise RuntimeError(f"{self.name} returned {len(outputs)} outputs for {len(batch)} frames")
        except BaseException as exc:
            for ticket in batch:
                ticket.future.set_exception(exc)
        else:
            for ticket, result in zip(batch, outputs):
                ticket.future.set_result(result)


__all__ = [
    "DryRepetitionState",
    "DuplexFrameScheduler",
    "FixedFramePcmAppendBuffer",
    "HaruStreamDetokenizer",
]
