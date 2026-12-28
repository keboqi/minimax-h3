"""Paged attention and recurrent state storage shared by h3-serve runners."""

from __future__ import annotations

import collections
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import Callable

import torch

from .kernels import PAGE_SIZE


class EngineOverloadedError(RuntimeError):
    """A runner cannot admit more work with its queue or memory budget."""


# ---------------------------------------------------------------------------
# Copy-on-Write Dynamic Block-Table Paged KV Pool
# ---------------------------------------------------------------------------


@dataclass
class PrefixKVSnapshot:
    prefix_len: int
    shared_full_pages: tuple[int, ...]  # refcounted physical page IDs for `prefix_len // PAGE_SIZE` full blocks
    tail_tokens: int  # `prefix_len % PAGE_SIZE` (`0..PAGE_SIZE - 1`)
    tail_k: torch.Tensor | None  # `[num_layers, tail_tokens, HKV, D]` when `tail_tokens > 0`
    tail_v: torch.Tensor | None
    # Growth preserves page IDs. A reset or a release invalidates this handle.
    _owner: object | None = field(default=None, repr=False, compare=False)


class PagedKVPool:
    """Dynamic block-table Paged KV pool (`[num_layers, num_pages, PAGE_SIZE, kv_heads, head_dim]`) with CoW prefixes."""

    def __init__(
        self,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        max_streams: int,
        max_context_tokens: int,
        initial_pages: int,
        device: torch.device,
        dtype: torch.dtype,
        reserve_scratch_slot: bool = False,
        max_pages: int | None = None,
        evict_cb: Callable[[], bool] | None = None,
    ) -> None:
        self.num_layers = int(num_layers)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.max_streams = int(max_streams)
        self.scratch_slot = self.max_streams if reserve_scratch_slot else 0
        self.total_slots = self.max_streams + (1 if reserve_scratch_slot else 0)
        self.max_blocks_per_stream = (int(max_context_tokens) + PAGE_SIZE - 1) // PAGE_SIZE
        if max_pages is not None and int(max_pages) > 0:
            self.max_total_pages = int(max_pages)
        else:
            self.max_total_pages = max(int(initial_pages), self.max_blocks_per_stream * max(1, self.total_slots))
        self.initial_pages = max(1, min(int(initial_pages), self.max_total_pages))
        self.device = device
        self.dtype = dtype
        self.reserve_growth: Callable[[float, float], AbstractContextManager[float]] | None = None
        self._evict_cb: Callable[[], bool] | None = evict_cb

        self.k_pool: torch.Tensor | None
        self.v_pool: torch.Tensor | None
        self.slot_pages: list[list[int]] = [[] for _ in range(self.total_slots)]
        self.generation = 0
        self.restore_initial(device)

    def drop_all(self) -> None:
        self._owner = object()
        self.block_table.fill_(-1)
        self.k_pool = None
        self.v_pool = None
        self.num_pages = 0
        self.free_pages.clear()
        self.page_refcounts.clear()
        for s in range(self.total_slots):
            self.slot_pages[s].clear()
        self.generation += 1

    def restore_initial(self, device: torch.device) -> None:
        # Build a complete replacement before invalidating the current storage.
        # Workers may create a pool under inference mode and release it outside it.
        pages = self.initial_pages if self.num_layers else 0
        shape = (self.num_layers, pages, PAGE_SIZE, self.num_kv_heads, self.head_dim)
        with torch.inference_mode(False), torch.no_grad():
            table = torch.full(
                (self.total_slots, self.max_blocks_per_stream), -1, dtype=torch.int32, device=device,
            )
            k_pool = torch.zeros(shape, dtype=self.dtype, device=device)
            v_pool = torch.zeros_like(k_pool)
        self.device = device
        self.block_table = table
        self.k_pool, self.v_pool = k_pool, v_pool
        self.num_pages = pages
        self.free_pages = collections.deque(range(pages))
        self.page_refcounts = [0] * pages
        for slot in self.slot_pages:
            slot.clear()
        self._owner = object()
        self.generation += 1

    def set_evict_callback(self, cb: Callable[[], bool] | None) -> None:
        self._evict_cb = cb

    def available_pages(self) -> int:
        if self.num_layers == 0:
            return 1 << 30
        return len(self.free_pages) + max(0, self.max_total_pages - self.num_pages)

    def _block_count(self, total_tokens: int) -> int:
        needed_blocks = (int(total_tokens) + PAGE_SIZE - 1) // PAGE_SIZE
        if needed_blocks > self.max_blocks_per_stream:
            raise ValueError(
                f"Sequence length {total_tokens} exceeds max context ({self.max_blocks_per_stream * PAGE_SIZE})."
            )
        return needed_blocks

    def needed_additional_pages(self, slot: int, total_tokens: int) -> int:
        if self.num_layers == 0:
            return 0
        return max(0, self._block_count(total_tokens) - len(self.slot_pages[slot]))

    def can_satisfy(self, add_pages: int) -> bool:
        if self.num_layers == 0 or add_pages <= len(self.free_pages):
            return True
        deficit = add_pages - len(self.free_pages)
        return (self.num_pages + deficit) <= self.max_total_pages

    def reclaim_until_satisfiable(self, add_pages: int) -> bool:
        while not self.can_satisfy(add_pages) and self._evict_cb is not None:
            if not self._evict_cb():
                break
        return self.can_satisfy(add_pages)

    @property
    def page_bytes(self) -> int:
        return 2 * self.num_layers * PAGE_SIZE * self.num_kv_heads * self.head_dim * self.dtype.itemsize

    def trim_idle(self) -> bool:
        """Drop completely unreferenced storage. Empty tensors let the next admission grow lazily."""
        if not self.num_pages or any(self.page_refcounts) or any(self.slot_pages):
            return False
        assert self.k_pool is not None and self.v_pool is not None
        shape = (self.num_layers, 0, PAGE_SIZE, self.num_kv_heads, self.head_dim)
        self.k_pool = self.k_pool.new_empty(shape)
        self.v_pool = self.v_pool.new_empty(shape)
        self.num_pages = 0
        self.free_pages.clear()
        self.page_refcounts.clear()
        self._owner = object()
        self.generation += 1
        return True

    def _grow_to(self, target_pages: int) -> None:
        assert self.k_pool is not None and self.v_pool is not None
        old_pages = self.num_pages
        preferred = min(self.max_total_pages, max(target_pages, old_pages + max(64, old_pages // 2)))
        # The old buffers remain live throughout the copy. Reserve the entire
        # replacement, falling back to exact growth if spare capacity is tight.
        per_page = self.page_bytes / (1 << 20)
        reservation = (
            self.reserve_growth(target_pages * per_page, preferred * per_page)
            if self.reserve_growth else nullcontext(preferred * per_page)
        )
        with reservation as granted:
            new_pages = preferred if granted >= preferred * per_page else target_pages
            shape = (self.num_layers, new_pages, PAGE_SIZE, self.num_kv_heads, self.head_dim)
            with torch.inference_mode(False), torch.no_grad():
                new_k = torch.zeros(shape, dtype=self.dtype, device=self.device)
                new_v = torch.zeros_like(new_k)
                new_k[:, :old_pages].copy_(self.k_pool)
                new_v[:, :old_pages].copy_(self.v_pool)
            self.k_pool, self.v_pool = new_k, new_v
            self.free_pages.extend(range(old_pages, new_pages))
            self.page_refcounts.extend([0] * (new_pages - old_pages))
            self.num_pages = new_pages
            self.generation += 1

    def _reserve_pages(self, count: int) -> list[int] | None:
        if count == 0:
            return []
        if self.k_pool is None or not self.reclaim_until_satisfiable(count):
            return None
        if count > len(self.free_pages):
            self._grow_to(self.num_pages + count - len(self.free_pages))
        pages = [self.free_pages.popleft() for _ in range(count)]
        for pid in pages:
            self.page_refcounts[pid] = 1
        return pages

    def _release_pages(self, pages: list[int] | tuple[int, ...]) -> None:
        for pid in pages:
            if self.page_refcounts[pid] <= 0:
                raise RuntimeError(f"KV page {pid} is already free")
            self.page_refcounts[pid] -= 1
            if self.page_refcounts[pid] == 0:
                self.free_pages.append(pid)

    def _bind_pages(self, slot: int, pages: list[int]) -> None:
        if pages:
            start = len(self.slot_pages[slot])
            self.block_table[slot, start:start + len(pages)] = torch.tensor(
                pages, dtype=torch.int32, device=self.device,
            )
            self.slot_pages[slot].extend(pages)

    def ensure_slot_tokens(self, slot: int, total_tokens: int) -> bool:
        count = self.needed_additional_pages(slot, total_tokens)
        if not count:
            return True
        pages = self._reserve_pages(count)
        if pages is None:
            return False
        try:
            self._bind_pages(slot, pages)
        except BaseException:
            self._release_pages(pages)
            raise
        return True

    def require_slot_tokens(self, slot: int, total_tokens: int) -> None:
        """Fail before a kernel can read unbound block IDs when deferral is unavailable."""
        if not self.ensure_slot_tokens(slot, total_tokens):
            raise EngineOverloadedError(f"KV pool cannot reserve {total_tokens} tokens for slot {slot}")

    def free_slot(self, slot: int) -> None:
        pages = self.slot_pages[slot]
        if pages:
            self.block_table[slot, :len(pages)] = -1
            self._release_pages(pages)
            pages.clear()

    def capture_prefix(self, slot: int, prefix_len: int) -> PrefixKVSnapshot:
        """Share whole pages and clone only the partial tail."""
        if self.num_layers == 0 or prefix_len <= 0:
            return PrefixKVSnapshot(0, (), 0, None, None, self._owner)
        if self.needed_additional_pages(slot, prefix_len):
            raise ValueError("Cannot capture a prefix beyond the allocated KV pages")
        assert self.k_pool is not None and self.v_pool is not None
        full_blocks, tail_tokens = divmod(prefix_len, PAGE_SIZE)
        shared = tuple(self.slot_pages[slot][:full_blocks])
        tail_k = tail_v = None
        if tail_tokens:
            pid = self.slot_pages[slot][full_blocks]
            tail_k = self.k_pool[:, pid, :tail_tokens].clone()
            tail_v = self.v_pool[:, pid, :tail_tokens].clone()
        snap = PrefixKVSnapshot(prefix_len, shared, tail_tokens, tail_k, tail_v, self._owner)
        for pid in shared:
            self.page_refcounts[pid] += 1
        return snap

    def owns_snapshot(self, snap: PrefixKVSnapshot) -> bool:
        return snap._owner is self._owner

    def release_prefix_snapshot(self, snap: PrefixKVSnapshot) -> None:
        if self.owns_snapshot(snap):
            snap._owner = None
            self._release_pages(snap.shared_full_pages)

    def restore_prefix(self, slot: int, snap: PrefixKVSnapshot, total_needed_tokens: int) -> bool:
        """Pin shared pages across eviction, rolling back every reservation on failure."""
        if not self.owns_snapshot(snap):
            return False
        if self.num_layers == 0:
            return True
        total = max(snap.prefix_len, int(total_needed_tokens))
        count = self._block_count(total) - len(snap.shared_full_pages)
        self.free_slot(slot)
        for pid in snap.shared_full_pages:
            self.page_refcounts[pid] += 1
        private = None
        committed = False
        try:
            private = self._reserve_pages(count)
            if private is None:
                return False
            if snap.tail_tokens:
                assert self.k_pool is not None and self.v_pool is not None
                assert snap.tail_k is not None and snap.tail_v is not None
                self.k_pool[:, private[0], :snap.tail_tokens].copy_(snap.tail_k)
                self.v_pool[:, private[0], :snap.tail_tokens].copy_(snap.tail_v)
            self._bind_pages(slot, [*snap.shared_full_pages, *private])
            committed = True
            return True
        finally:
            if not committed:
                self._release_pages(snap.shared_full_pages)
                if private:
                    self._release_pages(private)


# ---------------------------------------------------------------------------
# Hybrid Recurrent State Pool (GatedDeltaNet / SSM)
# ---------------------------------------------------------------------------


@dataclass
class RecurrentPrefixSnapshot:
    conv: torch.Tensor
    recurrent: torch.Tensor


class HybridRecurrentPool:
    """Slot-indexed `(conv_state, recurrent_state)` pool for GatedDeltaNet / hybrid recurrent layers."""

    def __init__(
        self,
        *,
        num_layers: int,
        max_slots: int,
        conv_dim: int,
        conv_kernel: int,
        num_value_heads: int,
        value_head_dim: int,
        key_head_dim: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.num_layers = int(num_layers)
        self.max_slots = int(max_slots)
        self.scratch_slot = self.max_slots
        self.total_slots = self.max_slots + 1
        self.conv_dim = int(conv_dim)
        self.conv_hist = max(1, int(conv_kernel) - 1)
        self.num_value_heads = int(num_value_heads)
        self.value_head_dim = int(value_head_dim)
        self.key_head_dim = int(key_head_dim)
        self.device = device
        self.dtype = dtype
        self.conv: torch.Tensor | None = None
        self.recurrent: torch.Tensor | None = None
        self.generation = 0
        self._allocate()

    def _allocate(self) -> None:
        self.generation += 1
        if self.num_layers == 0:
            self.conv = torch.empty((0,), dtype=self.dtype, device=self.device)
            self.recurrent = torch.empty((0,), dtype=torch.float32, device=self.device)
            return
        self.conv = torch.zeros(
            (self.num_layers, self.total_slots, self.conv_dim, self.conv_hist),
            dtype=self.dtype,
            device=self.device,
        )
        self.recurrent = torch.zeros(
            (self.num_layers, self.total_slots, self.num_value_heads, self.value_head_dim, self.key_head_dim),
            dtype=torch.float32,
            device=self.device,
        )

    def reset_slot(self, slot: int) -> None:
        if self.num_layers > 0 and self.conv is not None and self.recurrent is not None:
            self.conv[:, slot].zero_()
            self.recurrent[:, slot].zero_()

    def capture_slot(self, slot: int) -> RecurrentPrefixSnapshot | None:
        if self.num_layers == 0 or self.conv is None or self.recurrent is None:
            return None
        return RecurrentPrefixSnapshot(
            conv=self.conv[:, slot].clone(),
            recurrent=self.recurrent[:, slot].clone(),
        )

    def restore_slot(self, slot: int, snap: RecurrentPrefixSnapshot | None) -> None:
        if self.num_layers == 0 or snap is None or self.conv is None or self.recurrent is None:
            return
        self.conv[:, slot].copy_(snap.conv)
        self.recurrent[:, slot].copy_(snap.recurrent)

    def drop_all(self) -> None:
        self.generation += 1
        self.conv = None
        self.recurrent = None

    def restore_initial(self, device: torch.device) -> None:
        self.device = device
        self._allocate()
