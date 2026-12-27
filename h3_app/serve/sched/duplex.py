"""7.5 Hz full-duplex frame coalescing scheduler, DRY penalty, and stream detokenizer (`h3_app.serve.sched.duplex`)."""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
import queue
import threading
import time
from typing import Any, Callable, Generic, TypeVar

import numpy as np
import torch

from ..memory import EngineOverloadedError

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
        for tok, mlen in longest.items():
            if 0 <= tok < int(logits_1d.shape[0]):
                pen = min(self.max_penalty, self.multiplier * (self.base ** (mlen - self.allowed_length)))
                logits_1d[tok] -= pen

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
    kind: str  # "prefill_step" | "decode_frame"
    session_key: str
    payload: TReq
    done: threading.Event = field(default_factory=threading.Event)
    result: TRes | None = None
    error: BaseException | None = None


class DuplexFrameScheduler(Generic[TReq, TRes]):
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
    ) -> None:
        self.name = name
        self._step_batch_fn = step_batch_fn
        self._prefill_chunk_fn = prefill_chunk_fn
        self.coalesce_window_s = max(0.0, float(coalesce_window_s))
        self.max_batch_size = max(1, int(max_batch_size))
        self.max_pending = max(4, int(max_pending))

        self._decode_q: queue.Queue[_DuplexTicket[TReq, TRes]] = queue.Queue()
        self._prefill_q: queue.Queue[_DuplexTicket[TReq, TRes]] = queue.Queue()
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_ev.clear()
            self._thread = threading.Thread(target=self._loop, name=f"h3-duplex-{self.name}", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        with self._lock:
            th = self._thread
            self._thread = None
        if th is not None and th.is_alive():
            th.join(timeout=3.0)

    def queued_count(self) -> int:
        return self._decode_q.qsize() + self._prefill_q.qsize()

    def submit_decode(self, session_key: str, payload: TReq) -> TRes:
        self.start()
        if self.queued_count() >= self.max_pending:
            raise EngineOverloadedError(f"DuplexFrameScheduler ({self.name}) is overloaded")
        tk = _DuplexTicket[TReq, TRes](kind="decode_frame", session_key=session_key, payload=payload)
        self._decode_q.put(tk)
        tk.done.wait()
        if tk.error is not None:
            raise tk.error
        assert tk.result is not None
        return tk.result

    def submit_prefill_chunk(self, session_key: str, payload: TReq) -> TRes:
        self.start()
        if self.queued_count() >= self.max_pending:
            raise EngineOverloadedError(f"DuplexFrameScheduler ({self.name}) is overloaded")
        tk = _DuplexTicket[TReq, TRes](kind="prefill_step", session_key=session_key, payload=payload)
        self._prefill_q.put(tk)
        tk.done.wait()
        if tk.error is not None:
            raise tk.error
        assert tk.result is not None
        return tk.result

    def _drain_decode_cohort(self) -> list[_DuplexTicket[TReq, TRes]]:
        batch: list[_DuplexTicket[TReq, TRes]] = []
        seen_sessions: set[str] = set()
        deferred: list[_DuplexTicket[TReq, TRes]] = []

        try:
            first = self._decode_q.get_nowait()
        except queue.Empty:
            return []

        batch.append(first)
        seen_sessions.add(first.session_key)
        deadline = time.perf_counter() + self.coalesce_window_s
        while len(batch) < self.max_batch_size:
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                while len(batch) < self.max_batch_size:
                    try:
                        cand = self._decode_q.get_nowait()
                    except queue.Empty:
                        break
                    if cand.session_key in seen_sessions:
                        deferred.append(cand)
                    else:
                        batch.append(cand)
                        seen_sessions.add(cand.session_key)
                break
            try:
                cand = self._decode_q.get(timeout=min(0.001, rem))
            except queue.Empty:
                continue
            if cand.session_key in seen_sessions:
                deferred.append(cand)
            else:
                batch.append(cand)
                seen_sessions.add(cand.session_key)

        for d in deferred:
            self._decode_q.put(d)
        return batch

    def _loop(self) -> None:
        while not self._stop_ev.is_set():
            # Always prioritize live 7.5 Hz decode ticks over background prefill chunks!
            decode_batch = self._drain_decode_cohort()
            if decode_batch:
                try:
                    outputs = self._step_batch_fn([t.payload for t in decode_batch])
                    for tk, res in zip(decode_batch, outputs):
                        tk.result = res
                        tk.done.set()
                except BaseException as exc:
                    for tk in decode_batch:
                        tk.error = exc
                        tk.done.set()
                continue

            try:
                pf_tk = self._prefill_q.get(timeout=0.01)
            except queue.Empty:
                continue
            try:
                pf_tk.result = self._prefill_chunk_fn(pf_tk.payload)
                pf_tk.done.set()
            except BaseException as exc:
                pf_tk.error = exc
                pf_tk.done.set()


__all__ = [
    "DryRepetitionState",
    "DuplexFrameScheduler",
    "FixedFramePcmAppendBuffer",
    "HaruStreamDetokenizer",
]
