"""Multi-model VRAM supervisor, Copy-on-Write PagedKVPool, HybridRecurrentPool, and `<0.5s` Pinned-RAM Sleep/Wake (`h3_app.serve.memory`)."""

from __future__ import annotations

import collections
from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any, Callable, Protocol

import torch

from .kernels import PAGE_SIZE


class EngineOverloadedError(RuntimeError):
    """Raised when a model runner's pending request queue exceeds `max_pending_requests`."""


# ---------------------------------------------------------------------------
# Host / Cgroup Available RAM Probe (for Safe Pinned-RAM Weight Offload)
# ---------------------------------------------------------------------------


def _read_kv_stat(path: Path) -> dict[str, int]:
    stats: dict[str, int] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                try:
                    stats[parts[0]] = int(parts[1])
                except ValueError:
                    continue
    except OSError:
        pass
    return stats


def available_host_ram_gib(
    *,
    proc: Path = Path("/proc"),
    cgroup: Path = Path("/sys/fs/cgroup"),
) -> float | None:
    """Return available host/container RAM in GiB on Linux (cgroup v2/v1 aware), or `None` elsewhere."""
    mem_avail_bytes: int | None = None
    try:
        with (proc / "meminfo").open(encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        mem_avail_bytes = int(parts[1]) * 1024
                    break
    except (OSError, ValueError):
        return None
    if mem_avail_bytes is None:
        return None

    v2_dirs: list[Path] = [cgroup]
    v1_dirs: list[Path] = [cgroup / "memory"]
    try:
        for line in (proc / "self" / "cgroup").read_text(encoding="utf-8").splitlines():
            parts = line.split(":", 2)
            if len(parts) != 3:
                continue
            _, controllers, relative = parts
            rel_str = relative.lstrip("/")
            if not rel_str or ".." in Path(rel_str).parts:
                continue
            if controllers == "":
                nested = cgroup / rel_str
                while nested != cgroup:
                    if nested not in v2_dirs:
                        v2_dirs.append(nested)
                    nested = nested.parent
            elif "memory" in controllers.split(","):
                root_v1 = cgroup / "memory"
                nested = root_v1 / rel_str
                while nested != root_v1:
                    if nested not in v1_dirs:
                        v1_dirs.append(nested)
                    nested = nested.parent
    except OSError:
        pass

    for cg_dir in v2_dirs:
        try:
            raw_max = (cg_dir / "memory.max").read_text(encoding="utf-8").strip()
            if not raw_max or raw_max == "max":
                continue
            cg_max = int(raw_max)
            cg_cur = int((cg_dir / "memory.current").read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        st = _read_kv_stat(cg_dir / "memory.stat")
        file_lru = st.get("inactive_file", 0) + st.get("active_file", 0)
        reclaim = max(0, file_lru - st.get("file_dirty", 0) - st.get("file_writeback", 0))
        if "file" in st:
            reclaim = min(reclaim, max(0, st["file"] - st.get("shmem", 0)))
        reclaim += st.get("slab_reclaimable", 0)
        mem_avail_bytes = min(mem_avail_bytes, max(0, cg_max - max(0, cg_cur - reclaim)))

    for cg_dir in v1_dirs:
        try:
            raw_max = (cg_dir / "memory.limit_in_bytes").read_text(encoding="utf-8").strip()
            if not raw_max:
                continue
            cg_max = int(raw_max)
            if cg_max >= (1 << 62):
                continue
            cg_cur = int((cg_dir / "memory.usage_in_bytes").read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        st = _read_kv_stat(cg_dir / "memory.stat")
        reclaim = st.get("total_inactive_file", st.get("inactive_file", 0)) + st.get(
            "total_active_file", st.get("active_file", 0)
        )
        if "total_cache" in st:
            reclaim = min(reclaim, max(0, st["total_cache"] - st.get("total_shmem", 0)))
        elif "cache" in st:
            reclaim = min(reclaim, max(0, st["cache"] - st.get("shmem", 0)))
        mem_avail_bytes = min(mem_avail_bytes, max(0, cg_max - max(0, cg_cur - max(0, reclaim))))

    return round(mem_avail_bytes / float(1024**3), 2)


def query_cuda_free_total_mib(device: torch.device | str = "cuda:0") -> tuple[float, float] | None:
    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        free_b, total_b = torch.cuda.mem_get_info(dev)
        return free_b / float(1 << 20), total_b / float(1 << 20)
    except Exception:
        return None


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
        self._evict_cb: Callable[[], bool] | None = evict_cb

        self.k_pool: torch.Tensor | None = None
        self.v_pool: torch.Tensor | None = None
        self.num_pages = 0
        self.free_pages: collections.deque[int] = collections.deque()
        self.page_refcounts: list[int] = []
        self.slot_pages: list[list[int]] = [[] for _ in range(self.total_slots)]
        self.block_table = torch.full(
            (self.total_slots, self.max_blocks_per_stream),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.generation = 0
        self._allocate_initial()

    def _allocate_initial(self) -> None:
        with torch.inference_mode(False), torch.no_grad():
            if self.num_layers == 0:
                self.k_pool = torch.empty((0, 0, PAGE_SIZE, self.num_kv_heads, self.head_dim), dtype=self.dtype, device=self.device)
                self.v_pool = torch.empty_like(self.k_pool)
                self.num_pages = 0
                self.generation += 1
                return
            shape = (self.num_layers, self.initial_pages, PAGE_SIZE, self.num_kv_heads, self.head_dim)
            self.k_pool = torch.zeros(shape, dtype=self.dtype, device=self.device)
            self.v_pool = torch.zeros(shape, dtype=self.dtype, device=self.device)
            self.num_pages = self.initial_pages
            self.free_pages = collections.deque(range(self.initial_pages))
            self.page_refcounts = [0] * self.initial_pages
            self.block_table.fill_(-1)
            for s in range(self.total_slots):
                self.slot_pages[s].clear()
            self.generation += 1

    def drop_all(self) -> None:
        self.k_pool = None
        self.v_pool = None
        self.num_pages = 0
        self.free_pages.clear()
        self.page_refcounts.clear()
        for s in range(self.total_slots):
            self.slot_pages[s].clear()
        self.generation += 1

    def restore_initial(self, device: torch.device) -> None:
        self.device = device
        with torch.inference_mode(False), torch.no_grad():
            self.block_table = torch.full(
                (self.total_slots, self.max_blocks_per_stream),
                -1,
                dtype=torch.int32,
                device=device,
            )
        self._allocate_initial()

    def set_evict_callback(self, cb: Callable[[], bool] | None) -> None:
        self._evict_cb = cb

    def available_pages(self) -> int:
        if self.num_layers == 0:
            return 1 << 30
        return len(self.free_pages) + max(0, self.max_total_pages - self.num_pages)

    def needed_additional_pages(self, slot: int, total_tokens: int) -> int:
        if self.num_layers == 0:
            return 0
        needed_blocks = (int(total_tokens) + PAGE_SIZE - 1) // PAGE_SIZE
        if needed_blocks > self.max_blocks_per_stream:
            raise ValueError(
                f"Sequence length {total_tokens} exceeds max context ({self.max_blocks_per_stream * PAGE_SIZE})."
            )
        return max(0, needed_blocks - len(self.slot_pages[slot]))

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

    def _grow_to(self, target_pages: int) -> None:
        assert self.k_pool is not None and self.v_pool is not None
        new_pages = min(self.max_total_pages, max(target_pages, self.num_pages + max(64, self.num_pages // 2)))
        if new_pages <= self.num_pages:
            return
        old_pages = self.num_pages
        shape = (self.num_layers, new_pages, PAGE_SIZE, self.num_kv_heads, self.head_dim)
        with torch.inference_mode(False), torch.no_grad():
            new_k = torch.zeros(shape, dtype=self.dtype, device=self.device)
            new_v = torch.zeros(shape, dtype=self.dtype, device=self.device)
            new_k[:, :old_pages].copy_(self.k_pool)
            new_v[:, :old_pages].copy_(self.v_pool)
        self.k_pool = new_k
        self.v_pool = new_v
        self.free_pages.extend(range(old_pages, new_pages))
        self.page_refcounts.extend([0] * (new_pages - old_pages))
        self.num_pages = new_pages
        self.generation += 1

    def _alloc_page(self) -> int:
        if not self.free_pages:
            self._grow_to(self.num_pages + 64)
        pid = self.free_pages.popleft()
        self.page_refcounts[pid] = 1
        return pid

    def _decref_page(self, pid: int) -> None:
        if 0 <= pid < len(self.page_refcounts):
            self.page_refcounts[pid] -= 1
            if self.page_refcounts[pid] <= 0:
                self.page_refcounts[pid] = 0
                self.free_pages.append(pid)

    def ensure_slot_tokens(self, slot: int, total_tokens: int) -> bool:
        if self.num_layers == 0:
            return True
        needed_blocks = (int(total_tokens) + PAGE_SIZE - 1) // PAGE_SIZE
        if needed_blocks > self.max_blocks_per_stream:
            raise ValueError(
                f"Sequence length {total_tokens} exceeds max context ({self.max_blocks_per_stream * PAGE_SIZE})."
            )
        cur_blocks = len(self.slot_pages[slot])
        add = needed_blocks - cur_blocks
        if add <= 0:
            return True
        if add > len(self.free_pages):
            if not self.reclaim_until_satisfiable(add):
                return False
            if add > len(self.free_pages):
                self._grow_to(self.num_pages + (add - len(self.free_pages)))
        new_ids = [self._alloc_page() for _ in range(add)]
        self.slot_pages[slot].extend(new_ids)
        self.block_table[slot, cur_blocks:needed_blocks] = torch.tensor(
            new_ids, dtype=torch.int32, device=self.device
        )
        return True

    def free_slot(self, slot: int) -> None:
        pages = self.slot_pages[slot]
        if not pages:
            return
        n = len(pages)
        for pid in pages:
            self._decref_page(pid)
        pages.clear()
        self.block_table[slot, :n] = -1

    def capture_prefix(self, slot: int, prefix_len: int) -> PrefixKVSnapshot:
        """Pin full `PAGE_SIZE` prefix blocks zero-copy via refcounting and snapshot only the `<64`-token tail."""
        if self.num_layers == 0 or prefix_len <= 0:
            return PrefixKVSnapshot(prefix_len=0, shared_full_pages=(), tail_tokens=0, tail_k=None, tail_v=None)
        assert self.k_pool is not None and self.v_pool is not None
        full_blocks = prefix_len // PAGE_SIZE
        tail_tokens = prefix_len % PAGE_SIZE
        shared = tuple(self.slot_pages[slot][:full_blocks])
        for pid in shared:
            self.page_refcounts[pid] += 1
        tail_k = None
        tail_v = None
        if tail_tokens > 0:
            tail_pid = self.slot_pages[slot][full_blocks]
            tail_k = self.k_pool[:, tail_pid, :tail_tokens].clone()
            tail_v = self.v_pool[:, tail_pid, :tail_tokens].clone()
        return PrefixKVSnapshot(
            prefix_len=prefix_len,
            shared_full_pages=shared,
            tail_tokens=tail_tokens,
            tail_k=tail_k,
            tail_v=tail_v,
        )

    def release_prefix_snapshot(self, snap: PrefixKVSnapshot) -> None:
        for pid in snap.shared_full_pages:
            self._decref_page(pid)

    def restore_prefix(self, slot: int, snap: PrefixKVSnapshot, total_needed_tokens: int) -> bool:
        """Bind refcounted prefix pages into `slot` zero-copy and allocate private pages for tail + suffix."""
        self.free_slot(slot)
        if self.num_layers == 0:
            return True
        assert self.k_pool is not None and self.v_pool is not None
        total_blocks = (max(snap.prefix_len, int(total_needed_tokens)) + PAGE_SIZE - 1) // PAGE_SIZE
        full_blocks = len(snap.shared_full_pages)
        private_needed = max(0, total_blocks - full_blocks)
        # Pin shared pages first so `_evict_cb` cannot recycle `snap`'s own pages while reclaiming `private_needed`!
        for pid in snap.shared_full_pages:
            self.page_refcounts[pid] += 1
        if private_needed > len(self.free_pages):
            if not self.reclaim_until_satisfiable(private_needed):
                for pid in snap.shared_full_pages:
                    self._decref_page(pid)
                return False
            if private_needed > len(self.free_pages):
                self._grow_to(self.num_pages + (private_needed - len(self.free_pages)))
        priv_ids = [self._alloc_page() for _ in range(private_needed)]
        if snap.tail_tokens > 0 and priv_ids and snap.tail_k is not None and snap.tail_v is not None:
            first_priv = priv_ids[0]
            self.k_pool[:, first_priv, : snap.tail_tokens].copy_(snap.tail_k)
            self.v_pool[:, first_priv, : snap.tail_tokens].copy_(snap.tail_v)
        all_ids = [*snap.shared_full_pages, *priv_ids]
        self.slot_pages[slot].extend(all_ids)
        if all_ids:
            self.block_table[slot, : len(all_ids)] = torch.tensor(all_ids, dtype=torch.int32, device=self.device)
        return True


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
        self._allocate()

    def _allocate(self) -> None:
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
        self.conv = None
        self.recurrent = None

    def restore_initial(self, device: torch.device) -> None:
        self.device = device
        self._allocate()


# ---------------------------------------------------------------------------
# Universal Pinned-RAM Weight Offload Helper & Multi-Model Supervisor
# ---------------------------------------------------------------------------


def offload_tensor_refs_to_cpu(
    refs: Any,
    device: torch.device,
    *,
    pin: bool = True,
    sync_and_empty_cache: bool = True,
) -> float:
    """Move `(owner_obj, attr_name_or_index)` GPU tensors to (pinned) host RAM; return offloaded GiB."""
    cpu_dev = torch.device("cpu")
    use_pin = bool(pin and device.type == "cuda")
    seen_ptrs: dict[int, torch.Tensor] = {}
    moved_bytes = 0
    for obj, attr in refs:
        t = obj[attr] if isinstance(attr, int) else getattr(obj, attr, None)
        if not torch.is_tensor(t) or t.device.type == "cpu":
            continue
        ptr = t.data_ptr()
        cached = seen_ptrs.get(ptr)
        if cached is not None:
            if isinstance(attr, int):
                obj[attr] = cached
            else:
                setattr(obj, attr, cached)
            continue
        moved_bytes += t.numel() * t.element_size()
        cpu_t = t.detach().to(cpu_dev, copy=True)
        if use_pin:
            try:
                cpu_t = cpu_t.pin_memory()
            except RuntimeError:
                pass
        seen_ptrs[ptr] = cpu_t
        if isinstance(attr, int):
            obj[attr] = cpu_t
        else:
            setattr(obj, attr, cpu_t)
    if sync_and_empty_cache and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    return moved_bytes / float(1 << 30)


def restore_tensor_refs_to_device(
    refs: Any,
    device: torch.device,
    *,
    sync: bool = True,
) -> None:
    """Stream `(owner_obj, attr_name_or_index)` tensors from pinned host RAM back to `device` asynchronously."""
    non_blocking = device.type == "cuda"
    seen_ptrs: dict[int, torch.Tensor] = {}
    for obj, attr in refs:
        t = obj[attr] if isinstance(attr, int) else getattr(obj, attr, None)
        if not torch.is_tensor(t) or t.device == device:
            continue
        ptr = t.data_ptr()
        cached = seen_ptrs.get(ptr)
        if cached is not None:
            if isinstance(attr, int):
                obj[attr] = cached
            else:
                setattr(obj, attr, cached)
            continue
        gpu_t = t.to(device, non_blocking=non_blocking)
        seen_ptrs[ptr] = gpu_t
        if isinstance(attr, int):
            obj[attr] = gpu_t
        else:
            setattr(obj, attr, gpu_t)
    if sync and non_blocking and torch.cuda.is_available():
        torch.cuda.synchronize(device)


class ManagedModelRunner(Protocol):
    model_id: str

    @property
    def is_sleeping(self) -> bool: ...

    @property
    def active_requests(self) -> int: ...

    def footprint_mib(self) -> float: ...

    def sleep(self) -> None: ...

    def wake_up(self) -> None: ...

    def stop(self) -> None: ...

    def stats(self) -> dict[str, Any]: ...


class RunnerLease:
    """Active request lease preventing `ModelSupervisor` from sleeping or unloading `runner`."""

    def __init__(self, supervisor: "ModelSupervisor", model_id: str, runner: ManagedModelRunner) -> None:
        self._supervisor = supervisor
        self.model_id = model_id
        self.runner = runner
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._supervisor._release_lease(self.model_id)

    def __enter__(self) -> ManagedModelRunner:
        return self.runner

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


class ModelSupervisor:
    """Co-hosts multiple `ManagedModelRunner` plugins in one CUDA context with LRU sleep/wake VRAM eviction."""

    def __init__(self, device: torch.device | str = "cuda:0", *, safety_margin_mib: float = 1024.0) -> None:
        self.device = torch.device(device)
        self.safety_margin_mib = float(safety_margin_mib)
        self._lock = threading.RLock()
        self._factories: dict[str, tuple[float, Callable[[], ManagedModelRunner]]] = {}
        self._runners: dict[str, ManagedModelRunner] = {}
        self._last_used: dict[str, float] = {}
        self._leases: dict[str, int] = {}
        self._spec_signatures: dict[str, str] = {}
        self._shared_assets: dict[str, Any] = {}

    def get_shared_asset(self, key: str, builder: Callable[[], Any]) -> Any:
        with self._lock:
            hit = self._shared_assets.get(key)
            if hit is None:
                hit = builder()
                self._shared_assets[key] = hit
            return hit

    def register_factory(
        self,
        model_id: str,
        factory: Callable[[], ManagedModelRunner],
        *,
        estimated_footprint_mib: float = 4096.0,
        spec_signature: str | None = None,
    ) -> None:
        with self._lock:
            self._factories[model_id] = (float(estimated_footprint_mib), factory)
            if spec_signature is not None:
                self._spec_signatures[model_id] = spec_signature

    def register_runner(self, model_id: str, runner: ManagedModelRunner, *, spec_signature: str | None = None) -> None:
        with self._lock:
            self._runners[model_id] = runner
            self._last_used[model_id] = time.monotonic()
            if spec_signature is not None:
                self._spec_signatures[model_id] = spec_signature

    def get_spec_signature(self, model_id: str) -> str | None:
        with self._lock:
            return self._spec_signatures.get(model_id)

    def lease_count(self, model_id: str) -> int:
        with self._lock:
            return int(self._leases.get(model_id, 0))

    def is_model_busy(self, model_id: str) -> bool:
        with self._lock:
            if self._leases.get(model_id, 0) > 0:
                return True
            runner = self._runners.get(model_id)
            return bool(runner is not None and runner.active_requests > 0)

    def busy_models(self) -> list[str]:
        with self._lock:
            return sorted(mid for mid in self._runners if self.is_model_busy(mid))

    def _release_lease(self, model_id: str) -> None:
        with self._lock:
            cur = self._leases.get(model_id, 0)
            if cur <= 1:
                self._leases.pop(model_id, None)
            else:
                self._leases[model_id] = cur - 1
            if model_id in self._runners:
                self._last_used[model_id] = time.monotonic()

    def get_loaded(self, model_id: str) -> ManagedModelRunner | None:
        with self._lock:
            return self._runners.get(model_id)

    def registered_models(self) -> list[str]:
        with self._lock:
            return sorted(set(self._factories) | set(self._runners))

    def _evict_lru_until_free(self, need_free_mib: float, *, exclude: set[str]) -> float:
        mem = query_cuda_free_total_mib(self.device)
        if mem is None or mem[0] >= need_free_mib:
            return mem[0] if mem is not None else 0.0

        candidates = sorted(
            (
                (self._last_used.get(mid, 0.0), mid, r)
                for mid, r in self._runners.items()
                if mid not in exclude and not r.is_sleeping and not self.is_model_busy(mid)
            ),
            key=lambda item: item[0],
        )
        ram_avail = available_host_ram_gib()
        for _ts, mid, runner in candidates:
            est_gib = runner.footprint_mib() / 1024.0
            if ram_avail is None or ram_avail >= (est_gib + 2.0):
                try:
                    runner.sleep()
                    if ram_avail is not None:
                        ram_avail = max(0.0, ram_avail - est_gib)
                except Exception:
                    runner.stop()
                    self._runners.pop(mid, None)
            else:
                runner.stop()
                self._runners.pop(mid, None)
            mem = query_cuda_free_total_mib(self.device)
            if mem is not None and mem[0] >= need_free_mib:
                return mem[0]
        mem = query_cuda_free_total_mib(self.device)
        return mem[0] if mem is not None else 0.0

    def acquire(self, model_id: str) -> ManagedModelRunner:
        """Return an awake `ManagedModelRunner` for `model_id`, sleeping LRU idle peers if VRAM is tight."""
        with self._lock:
            runner = self._runners.get(model_id)
            if runner is not None:
                if runner.is_sleeping:
                    needed = runner.footprint_mib() + self.safety_margin_mib
                    self._evict_lru_until_free(needed, exclude={model_id})
                    runner.wake_up()
                self._last_used[model_id] = time.monotonic()
                return runner

            entry = self._factories.get(model_id)
            if entry is None:
                raise KeyError(f"Unknown model_id {model_id!r} in h3-serve")
            est_mib, factory = entry
            self._evict_lru_until_free(est_mib + self.safety_margin_mib, exclude={model_id})
            runner = factory()
            self._runners[model_id] = runner
            self._last_used[model_id] = time.monotonic()
            return runner

    def acquire_lease(self, model_id: str) -> RunnerLease:
        """Atomically acquire an awake runner and reserve an active request lease against eviction/unload."""
        with self._lock:
            runner = self.acquire(model_id)
            self._leases[model_id] = self._leases.get(model_id, 0) + 1
            return RunnerLease(self, model_id, runner)

    def lease(self, model_id: str) -> RunnerLease:
        return self.acquire_lease(model_id)

    def sleep_model(self, model_id: str) -> bool:
        with self._lock:
            runner = self._runners.get(model_id)
            if runner is None:
                return False
            if self.is_model_busy(model_id):
                raise RuntimeError(f"Cannot sleep {model_id!r} while requests are active.")
            runner.sleep()
            return True

    def wake_model(self, model_id: str) -> bool:
        with self._lock:
            runner = self._runners.get(model_id)
            if runner is None:
                return False
            if runner.is_sleeping:
                self._evict_lru_until_free(runner.footprint_mib() + self.safety_margin_mib, exclude={model_id})
                runner.wake_up()
            self._last_used[model_id] = time.monotonic()
            return True

    def unload_model(self, model_id: str, *, force: bool = False) -> bool:
        with self._lock:
            if model_id not in self._runners:
                return False
            if not force and self.is_model_busy(model_id):
                raise RuntimeError(f"Cannot unload {model_id!r} while requests are active.")
            runner = self._runners.pop(model_id, None)
            self._last_used.pop(model_id, None)
        if runner is None:
            return False
        runner.stop()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return True

    def sleep_all(self, *, exclude: set[str] | None = None) -> list[str]:
        excl = exclude or set()
        slept: list[str] = []
        with self._lock:
            for mid, runner in list(self._runners.items()):
                if mid in excl or runner.is_sleeping or self.is_model_busy(mid):
                    continue
                try:
                    runner.sleep()
                    slept.append(mid)
                except Exception:
                    pass
        return slept

    def release_vram(self, need_free_mib: float = 0.0, *, exclude: set[str] | None = None) -> dict[str, Any]:
        """Sleep or unload idle models to free at least `need_free_mib` (or sleep all idle when `<= 0`)."""
        excl = exclude or set()
        with self._lock:
            if need_free_mib <= 0:
                slept = self.sleep_all(exclude=excl)
                mem = query_cuda_free_total_mib(self.device)
                return {
                    "slept": slept,
                    "free_mib": round(mem[0], 1) if mem else None,
                    "total_mib": round(mem[1], 1) if mem else None,
                }
            free_after = self._evict_lru_until_free(need_free_mib, exclude=excl)
            mem = query_cuda_free_total_mib(self.device)
            return {
                "free_mib": round(free_after, 1) if mem else None,
                "total_mib": round(mem[1], 1) if mem else None,
            }

    def stop_all(self) -> None:
        with self._lock:
            runners = list(self._runners.values())
            self._runners.clear()
            self._last_used.clear()
            self._shared_assets.clear()
        for r in runners:
            try:
                r.stop()
            except Exception:
                pass
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            mem = query_cuda_free_total_mib(self.device)
            models_info: dict[str, Any] = {}
            for mid in self.registered_models():
                runner = self._runners.get(mid)
                if runner is None:
                    models_info[mid] = {"state": "unloaded"}
                else:
                    leases = self._leases.get(mid, 0)
                    models_info[mid] = {
                        "state": "sleeping" if runner.is_sleeping else "ready",
                        "active_requests": max(int(runner.active_requests), leases),
                        "active_leases": leases,
                        "footprint_mib": round(runner.footprint_mib(), 1),
                        **runner.stats(),
                    }
            return {
                "device": str(self.device),
                "free_vram_mib": round(mem[0], 1) if mem else None,
                "total_vram_mib": round(mem[1], 1) if mem else None,
                "models": models_info,
            }


__all__ = [
    "EngineOverloadedError",
    "HybridRecurrentPool",
    "ManagedModelRunner",
    "ModelSupervisor",
    "PagedKVPool",
    "PrefixKVSnapshot",
    "RecurrentPrefixSnapshot",
    "RunnerLease",
    "available_host_ram_gib",
    "offload_tensor_refs_to_cpu",
    "query_cuda_free_total_mib",
    "restore_tensor_refs_to_device",
]
