"""LRU ownership of KV prefixes and their model-specific continuation state."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Generic, TypeVar

from .cache_pools import PagedKVPool, PrefixKVSnapshot

State = TypeVar("State")


@dataclass
class _Entry(Generic[State]):
    length: int
    snapshots: tuple[PrefixKVSnapshot, ...]
    state: State


class PrefixCache(Generic[State]):
    """One eviction unit across all pools of a runner. Access under the runner's decode lock."""

    def __init__(self, capacity: int, *pools: PagedKVPool) -> None:
        if not pools:
            raise ValueError("A prefix cache needs at least one KV pool")
        self.capacity = max(0, capacity)
        self._pools = pools
        self._entries: OrderedDict[str, _Entry[State]] = OrderedDict()
        for pool in pools:
            pool.set_evict_callback(self.evict_oldest)

    def __len__(self) -> int:
        return len(self._entries)

    def _release(self, entry: _Entry[State]) -> None:
        for pool, snap in zip(self._pools, entry.snapshots, strict=True):
            pool.release_prefix_snapshot(snap)

    def evict_oldest(self) -> bool:
        if not self._entries:
            return False
        _, entry = self._entries.popitem(last=False)
        self._release(entry)
        return True

    def clear(self) -> None:
        while self.evict_oldest():
            pass

    def capture(self, key: str, slot: int, lengths: tuple[int, ...], state: State) -> None:
        if not key or not self.capacity:
            return
        if len(lengths) != len(self._pools):
            raise ValueError("Expected one prefix length per KV pool")
        snapshots = []
        try:
            for pool, length in zip(self._pools, lengths):
                snapshots.append(pool.capture_prefix(slot, length))
        except BaseException:
            for pool, snap in zip(self._pools, snapshots):
                pool.release_prefix_snapshot(snap)
            raise
        old = self._entries.pop(key, None)
        if old is not None:
            self._release(old)
        self._entries[key] = _Entry(lengths[0], tuple(snapshots), state)
        while len(self._entries) > self.capacity:
            self.evict_oldest()

    def _lookup(self, key: str | None, length: int) -> _Entry[State] | None:
        entry = self._entries.get(key) if key else None
        if entry is None or entry.length != length:
            return None
        # A reset can reuse page and slot IDs. Reject the whole entry before
        # touching any destination, even when only one partner was reset.
        if not all(pool.owns_snapshot(snap) for pool, snap in zip(self._pools, entry.snapshots)):
            del self._entries[key]
            self._release(entry)
            return None
        return entry

    def shared_pages(self, key: str | None, length: int) -> tuple[int, ...]:
        entry = self._lookup(key, length)
        if entry is None:
            return (0,) * len(self._pools)
        return tuple(len(snap.shared_full_pages) for snap in entry.snapshots)

    def restore(self, key: str | None, slot: int, length: int, total_tokens: int) -> State | None:
        if not key:
            return None
        entry = self._lookup(key, length)
        if entry is None:
            return None
        # Temporarily remove the whole entry. Reclaiming pages in one pool must
        # not evict its partner before the other pool has bound the same slot.
        del self._entries[key]
        committed = False
        try:
            for pool, snap in zip(self._pools, entry.snapshots):
                if not pool.restore_prefix(slot, snap, total_tokens):
                    return None
            self._entries[key] = entry
            committed = True
            return entry.state
        finally:
            if not committed:
                for pool in self._pools:
                    pool.free_slot(slot)
                self._release(entry)
