"""CUDA decode graphs bound to the storage generations of their KV pools."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Callable

import torch

from .cache_pools import HybridRecurrentPool, PagedKVPool
from .kernels import PAGE_SIZE


def bucket_sizes(max_streams: int, limit: int = 32) -> tuple[int, ...]:
    smaller = tuple(b for b in (1, 2, 4, 8, 16, 32) if b < max_streams and b <= limit)
    return smaller + (max_streams,)


@dataclass
class _Captured:
    graph: torch.cuda.CUDAGraph
    output: Any
    # Retain closed-over static tensors, including optional split-K workspaces.
    forward: Callable[[], Any]


class DecodeGraphs:
    """Capture all phases atomically. Only the owning runner's worker may replay."""

    def __init__(self, pool: PagedKVPool, *others: PagedKVPool | HybridRecurrentPool) -> None:
        self.pool = pool
        self.pools = (pool, *others)
        self._generation: tuple[int, ...] | None = None
        self.capture_bytes = 0
        self._graphs: dict[int, dict[str, _Captured]] = {}
        self._capture_stream: torch.cuda.Stream | None = None
        self._capture_pool = None

    @property
    def captured(self) -> bool:
        return bool(self._graphs)

    def _current(self) -> tuple[int, ...]:
        return tuple(pool.generation for pool in self.pools)

    @property
    def stale(self) -> bool:
        return self._generation is not None and self._generation != self._current()

    def clear(self) -> None:
        self._graphs.clear()
        self._capture_stream = self._capture_pool = None
        self.capture_bytes = 0
        self._generation = None

    def select(self, count: int) -> int | None:
        if self.stale:
            # Keep the old generation as a signal to recapture at a safe point.
            generation = self._generation
            self.clear()
            self._generation = generation
            return None
        return next((size for size in self._graphs if size >= count), None)

    def replay(self, size: int, phase: str = "decode") -> Any:
        if self.stale:
            raise RuntimeError("Cannot replay a graph after KV storage changed")
        captured = self._graphs[size][phase]
        captured.graph.replay()
        return captured.output

    @torch.inference_mode()
    def capture(
        self,
        sizes: tuple[int, ...],
        build: Callable[[int], dict[str, Callable[[], Any]]],
        *,
        stream: torch.cuda.Stream | None = None,
        warmups: int = 2,
        extend: bool = False,
    ) -> None:
        """Extend only for mutually exclusive replays whose outputs are consumed before the next capture."""
        if not extend or self.stale:
            self.clear()
        elif self.captured:
            if stream is not None and stream != self._capture_stream:
                raise ValueError("Incremental graph capture requires the original stream")
            stream = self._capture_stream
            sizes = tuple(size for size in sizes if size not in self._graphs)
            if not sizes:
                return
        generation = self._current()
        device = self.pool.device
        graphs = {}
        before = torch.cuda.memory_allocated(device)
        with torch.cuda.device(device):
            stream = stream or torch.cuda.Stream(device=device)
            parent = torch.cuda.current_stream(device)
            stream.wait_stream(parent)
            pool = self._capture_pool or torch.cuda.graph_pool_handle()
            try:
                with torch.cuda.stream(stream):
                    for size in sizes:
                        phases = build(size)
                        graphs[size] = {}
                        for name, forward in phases.items():
                            for _ in range(warmups):
                                forward()
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph, pool=pool, stream=stream):
                                output = forward()
                            graphs[size][name] = _Captured(graph, output, forward)
            finally:
                parent.wait_stream(stream)
        if generation != self._current():
            raise RuntimeError("KV storage changed during graph capture")
        self._capture_stream, self._capture_pool = stream, pool
        self.capture_bytes += max(0, torch.cuda.memory_allocated(device) - before)
        self._graphs = dict(sorted((self._graphs | graphs).items()))
        self._generation = generation


def _pad_workspace(ws: Any, scratch: int, rows: slice) -> None:
    ws.slot_ids[rows].fill_(scratch)
    ws.positions[rows].fill_(-1)
    ws.seq_lens[rows].zero_()
    if hasattr(ws, "vq_mask"):
        ws.vq_mask[rows].zero_()


class WorkspaceGraphs(DecodeGraphs):
    """In-place speech decode. Warmup writes all rows, so capture only while idle."""

    def __init__(self, pool: PagedKVPool, forward: Callable[[int], None]) -> None:
        super().__init__(pool)
        self.forward = forward

    @torch.inference_mode()
    def capture_workspace(self, ws: Any) -> None:
        pool = self.pool
        if pool.device.type != "cuda" or ws is None:
            return
        self.clear()
        scratch = pool.scratch_slot
        if not pool.ensure_slot_tokens(scratch, PAGE_SIZE):
            return
        try:
            _pad_workspace(ws, scratch, slice(None))
            if hasattr(ws, "prev_token_count"):
                ws.prev_token_count.zero_()
            self.capture(bucket_sizes(pool.max_streams, 16), lambda size: {"decode": lambda: self.forward(size)})
        except Exception:
            logging.getLogger(__name__).warning("CUDA capture failed, using eager speech decode", exc_info=True)
        finally:
            pool.free_slot(scratch)

    @torch.inference_mode()
    def run(self, ws: Any, count: int) -> None:
        size = self.select(count)
        if size is None:
            self.forward(count)
            return
        if size > count:
            _pad_workspace(ws, self.pool.scratch_slot, slice(count, size))
        self.replay(size)


TokenForward = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


class TokenGraphs(DecodeGraphs):
    """Static token, slot, position and length inputs for batched language-model decoding."""

    def __init__(self, pool: PagedKVPool, *, position_dtype: torch.dtype) -> None:
        super().__init__(pool)
        self._dtypes = (torch.long, torch.int32, position_dtype, torch.int32)
        self._padding = (0, 0, -1, 0)
        self._inputs: dict[int, tuple[torch.Tensor, ...]] = {}
        self._staging: dict[int, tuple[torch.Tensor, ...]] = {}

    def clear(self) -> None:
        super().clear()
        self._inputs.clear()
        self._staging.clear()

    def capture_tokens(self, sizes: tuple[int, ...], make_forward: Callable[[int], TokenForward]) -> None:
        device = self.pool.device
        if device.type != "cuda":
            return
        use_pin = torch.cuda.is_available()

        def _alloc_staging(size: int, dtype: torch.dtype, pad: int) -> torch.Tensor:
            buf = torch.full((size,), pad, dtype=dtype, device="cpu")
            if use_pin:
                try:
                    return buf.pin_memory()
                except RuntimeError:
                    return buf
            return buf

        def build(size: int) -> dict[str, Callable[[], torch.Tensor]]:
            inputs = tuple(
                torch.full((size,), pad, dtype=dtype, device=device)
                for dtype, pad in zip(self._dtypes, self._padding)
            )
            staging = tuple(
                _alloc_staging(size, dtype, pad)
                for dtype, pad in zip(self._dtypes, self._padding)
            )
            self._inputs[size] = inputs
            self._staging[size] = staging
            forward = make_forward(size)
            return {"decode": lambda: forward(*inputs)}

        try:
            self.capture(sizes, build)
        except BaseException:
            self.clear()
            raise

    @torch.inference_mode()
    def run(
        self, tokens: list[int], slots: list[int], positions: list[int], lengths: list[int], eager: TokenForward,
    ) -> torch.Tensor:
        count = len(tokens)
        size = self.select(count)
        values = (tokens, slots, positions, lengths)
        if size is None:
            inputs = [torch.tensor(v, dtype=dt, device=self.pool.device) for v, dt in zip(values, self._dtypes)]
            return eager(*inputs)
        for dest, cpu_buf, data, pad in zip(self._inputs[size], self._staging[size], values, self._padding):
            arr = cpu_buf.numpy()
            arr[:count] = data
            if size > count:
                arr[count:] = pad
            dest.copy_(cpu_buf, non_blocking=cpu_buf.is_pinned())
        return self.replay(size)[:count]
