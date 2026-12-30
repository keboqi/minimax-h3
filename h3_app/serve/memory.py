"""Multi-model VRAM supervisor, Copy-on-Write PagedKVPool, HybridRecurrentPool, and `<0.5s` Pinned-RAM Sleep/Wake (`h3_app.serve.memory`)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from itertools import count
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator, Protocol

import torch

from .cache_pools import (
    EngineOverloadedError,
    HybridRecurrentPool,
    PagedKVPool,
    PrefixKVSnapshot,
    RecurrentPrefixSnapshot,
)


class ModelBusyError(RuntimeError):
    """A requested model change would interrupt an active request."""


# ---------------------------------------------------------------------------
# Host / Cgroup Available RAM Probe (for Safe Pinned-RAM Weight Offload)
# ---------------------------------------------------------------------------


from .host_ram import available_host_ram_bytes


def available_host_ram_gib(
    *,
    proc: Path = Path("/proc"),
    cgroup: Path = Path("/sys/fs/cgroup"),
) -> float | None:
    """Return available host/container RAM in GiB on Linux (cgroup v2/v1 aware), or `None` elsewhere."""
    avail_bytes = available_host_ram_bytes(proc=proc, cgroup=cgroup, strict_cgroup=False)
    if avail_bytes is None:
        return None
    return round(avail_bytes / float(1024**3), 2)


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


@dataclass
class _LoadedModel:
    """State that expires when a runner is unloaded, even if its factory remains."""

    runner: ManagedModelRunner
    last_used: int
    pools: tuple[PagedKVPool, ...] = ()
    leases: set[object] = field(default_factory=set)
    _weights_mib: float | None = None

    @property
    def busy(self) -> bool:
        return bool(self.leases) or self.runner.active_requests > 0

    def reclaim(self, stage: str) -> bool:
        if stage == "prefix":
            cache = getattr(self.runner, "_prefix_cache", None)
            if not cache:
                return False
            cache.clear()
            return True
        if stage == "kv":
            trimmed = False
            for pool in self.pools:
                trimmed |= pool.trim_idle()
            return trimmed
        if stage == "workspace":
            release = getattr(self.runner, "release_workspace", None)
            return release is not None and release()
        graphs = getattr(self.runner, "_graphs", None)
        if graphs is None or not graphs.captured:
            return False
        graphs.clear()
        return True

    def resident_weights_mib(self) -> float | None:
        """Storage behind the runner's offload list, including tied weights only once."""
        refs = getattr(self.runner, "weight_refs", None)
        if refs is None:
            return None
        if self.runner.is_sleeping:
            return 0.0
        if self._weights_mib is not None:
            return self._weights_mib
        sizes = {}
        for owner, attr in refs():
            tensor = owner[attr] if isinstance(attr, int) or isinstance(owner, dict) else getattr(owner, attr, None)
            if torch.is_tensor(tensor) and tensor.is_cuda:
                storage = tensor.untyped_storage()
                sizes[storage.data_ptr()] = storage.nbytes()
        self._weights_mib = round(sum(sizes.values()) / (1 << 20), 3)
        return self._weights_mib

    def snapshot(self) -> dict[str, Any]:
        ws = getattr(self.runner, "ws", None)
        workspace = sum(
            t.nbytes for t in getattr(ws, "__dict__", {}).values() if torch.is_tensor(t) and t.is_cuda
        )
        graphs = getattr(self.runner, "_graphs", None)
        return {
            "resident_weights_mib": self.resident_weights_mib(),
            "kv_capacity_mib": round(sum(p.page_bytes * p.num_pages for p in self.pools) / (1 << 20), 3),
            "workspace_mib": round(workspace / (1 << 20), 3),
            "graph_estimate_mib": round(getattr(graphs, "capture_bytes", 0) / (1 << 20), 3),
            "state": "sleeping" if self.runner.is_sleeping else "ready",
            "active_requests": max(int(self.runner.active_requests), len(self.leases)),
            "active_leases": len(self.leases),
            "footprint_mib": round(self.runner.footprint_mib(), 1),
            **self.runner.stats(),
        }


class RunnerLease:
    """Active request lease preventing sleep or unload of the acquired runner."""

    def __init__(self, supervisor: "ModelSupervisor", model_id: str, runner: ManagedModelRunner) -> None:
        self._supervisor = supervisor
        self.model_id = model_id
        self.runner = runner
        self._token = object()

    def release(self) -> None:
        self._supervisor._release_lease(self.model_id, self._token)

    def __enter__(self) -> ManagedModelRunner:
        return self.runner

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


class ModelSupervisor:
    """Co-hosts multiple `ManagedModelRunner` plugins in one CUDA context with LRU sleep/wake VRAM eviction."""

    def __init__(
        self, device: torch.device | str = "cuda:0", *,
        safety_margin_mib: float = 1024.0, prefill_reserve_mib: float = 256.0,
    ) -> None:
        self.device = torch.device(device)
        self.safety_margin_mib = max(0.0, float(safety_margin_mib))
        self.prefill_reserve_mib = max(0.0, float(prefill_reserve_mib))
        self._budget_lock = threading.Lock()
        self._pending_mib = 0.0
        self._lifecycle_depth = 0
        self._drain_until = 0.0
        self._lock = threading.RLock()
        self._tls = threading.local()
        self._factories: dict[str, tuple[float, Callable[[], ManagedModelRunner]]] = {}
        self._loaded: dict[str, _LoadedModel] = {}
        self._access_order = count()  # Strict LRU ordering even within one clock tick.
        self._spec_signatures: dict[str, str] = {}
        self._shared_assets: dict[str, Any] = {}
        self._shared_asset_owners: dict[str, set[str]] = {}

    @contextmanager
    def _lifecycle_locked(self) -> Iterator[None]:
        with self._lock:
            with self._budget_lock:
                self._lifecycle_depth += 1
            try:
                yield
            finally:
                with self._budget_lock:
                    self._lifecycle_depth -= 1

    def _try_acquire_for_eviction(self) -> bool:
        """Acquire `_lock` without blocking on a lifecycle mutation that could wait on the caller's runner."""
        deadline = time.monotonic() + 0.25
        while True:
            if self._lock.acquire(blocking=False):
                return True
            with self._budget_lock:
                if self._lifecycle_depth > 0:
                    return False
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.0005)

    @staticmethod
    def _module_shared_refs(module: torch.nn.Module) -> list[tuple[dict[str, Any], str, bool]]:
        refs: list[tuple[dict[str, Any], str, bool]] = []
        for sub in module.modules():
            for k, v in sub._parameters.items():
                if torch.is_tensor(v):
                    refs.append((sub._parameters, k, True))
            for k, v in sub._buffers.items():
                if torch.is_tensor(v):
                    refs.append((sub._buffers, k, False))
        return refs

    @classmethod
    def _shared_asset_is_offloaded(cls, asset: Any, device: torch.device) -> bool:
        if not isinstance(asset, torch.nn.Module):
            return False
        for container, key, _is_param in cls._module_shared_refs(asset):
            t = container[key]
            if t.device != device:
                return True
        return False

    @classmethod
    def _shared_asset_footprint_mib(cls, asset: Any) -> float:
        if not isinstance(asset, torch.nn.Module):
            return 0.0
        sizes: dict[int, int] = {}
        for container, key, _is_param in cls._module_shared_refs(asset):
            t = container[key]
            storage = t.untyped_storage()
            sizes[storage.data_ptr()] = storage.nbytes()
        return sum(sizes.values()) / float(1 << 20)

    def _offload_shared_asset(self, asset: Any) -> bool:
        clear_fn = getattr(asset, "clear_runtime_caches", None)
        if callable(clear_fn):
            clear_fn()
        if not isinstance(asset, torch.nn.Module):
            return False
        cpu_dev = torch.device("cpu")
        use_pin = self.device.type == "cuda"
        moved = False
        seen: dict[int, torch.Tensor] = {}
        for container, key, is_param in self._module_shared_refs(asset):
            t = container[key]
            if t.device.type == "cpu":
                continue
            moved = True
            ptr = t.data_ptr()
            cached = seen.get(ptr)
            if cached is None:
                cached = t.detach().to(cpu_dev, copy=True)
                if use_pin:
                    try:
                        cached = cached.pin_memory()
                    except RuntimeError:
                        pass
                seen[ptr] = cached
            container[key] = torch.nn.Parameter(cached, requires_grad=False) if is_param else cached
        if moved and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        return moved

    def _restore_shared_asset(self, asset: Any) -> None:
        if not isinstance(asset, torch.nn.Module):
            return
        non_blocking = self.device.type == "cuda"
        moved = False
        seen: dict[int, torch.Tensor] = {}
        for container, key, is_param in self._module_shared_refs(asset):
            t = container[key]
            if t.device == self.device:
                continue
            moved = True
            ptr = t.data_ptr()
            cached = seen.get(ptr)
            if cached is None:
                cached = t.to(self.device, non_blocking=non_blocking)
                seen[ptr] = cached
            container[key] = torch.nn.Parameter(cached, requires_grad=False) if is_param else cached
        if moved and non_blocking and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def _sync_shared_assets_locked(self) -> None:
        if not self._shared_assets:
            return
        evicted_cuda = False
        for key in list(self._shared_assets):
            asset = self._shared_assets[key]
            owners = self._shared_asset_owners.get(key)
            if owners:
                loaded_owners = [mid for mid in owners if mid in self._loaded]
                if not loaded_owners:
                    self._shared_assets.pop(key, None)
                    self._shared_asset_owners.pop(key, None)
                    clear_fn = getattr(asset, "clear_runtime_caches", None)
                    if callable(clear_fn):
                        clear_fn()
                    if isinstance(asset, torch.nn.Module):
                        asset.to("cpu")
                        evicted_cuda = True
                    del asset
                    continue
                if all(
                    self._loaded[mid].runner.is_sleeping and not self._loaded[mid].busy
                    for mid in loaded_owners
                ):
                    self._offload_shared_asset(asset)
            elif self._loaded and all(m.runner.is_sleeping and not m.busy for m in self._loaded.values()):
                self._offload_shared_asset(asset)
        if evicted_cuda and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _restore_shared_assets_for_model_locked(self, model_id: str) -> None:
        for key, asset in self._shared_assets.items():
            owners = self._shared_asset_owners.get(key)
            if owners and model_id not in owners:
                continue
            if self._shared_asset_is_offloaded(asset, self.device):
                self._restore_shared_asset(asset)

    def _offloaded_shared_mib_for_model_locked(self, model_id: str) -> float:
        extra_mib = 0.0
        for key, asset in self._shared_assets.items():
            owners = self._shared_asset_owners.get(key)
            if owners and model_id not in owners:
                continue
            if self._shared_asset_is_offloaded(asset, self.device):
                extra_mib += self._shared_asset_footprint_mib(asset)
        return extra_mib

    def get_shared_asset(
        self,
        key: str,
        builder: Callable[[], Any],
        *,
        owner_id: str | None = None,
    ) -> Any:
        with self._lock:
            eff_owner = owner_id if owner_id is not None else getattr(self._tls, "loading_model_id", None)
            hit = self._shared_assets.get(key)
            if hit is None:
                hit = builder()
                self._shared_assets[key] = hit
            elif self._shared_asset_is_offloaded(hit, self.device):
                self._restore_shared_asset(hit)
            if eff_owner:
                self._shared_asset_owners.setdefault(key, set()).add(str(eff_owner))
            return hit

    def register_factory(
        self,
        model_id: str,
        factory: Callable[[], ManagedModelRunner],
        *,
        estimated_footprint_mib: float = 4096.0,
        spec_signature: str | None = None,
        reconfigure: bool = False,
    ) -> None:
        """For hot registration, compare and replace without exposing the old factory to new requests."""
        estimate = float(estimated_footprint_mib)
        with self._lifecycle_locked():
            if reconfigure and model_id in self._loaded:
                if self._spec_signatures.get(model_id) == spec_signature:
                    return
                if self._loaded[model_id].busy:
                    raise ModelBusyError(
                        f"Model {model_id!r} is currently busy with active requests and cannot be reconfigured in-flight."
                    )
                self.unload_model(model_id)
            self._factories[model_id] = (estimate, factory)
            if spec_signature is not None:
                self._spec_signatures[model_id] = spec_signature

    def _track(self, model_id: str, runner: ManagedModelRunner) -> _LoadedModel:
        pool = getattr(runner, "kv_pool", None)
        pools = getattr(runner, "kv_pools", (pool,) if pool is not None else ())
        if self.device.type == "cuda":
            reserve = partial(self._reserve, model_id)
            for pool in pools:
                pool.reserve_growth = reserve
            scheduler = getattr(runner, "_scheduler", None)
            if self.prefill_reserve_mib and hasattr(scheduler, "reserve_prefill"):
                scheduler.reserve_prefill = partial(reserve, self.prefill_reserve_mib)
        return _LoadedModel(runner, next(self._access_order), pools)

    def register_runner(self, model_id: str, runner: ManagedModelRunner, *, spec_signature: str | None = None) -> None:
        with self._lock:
            current = self._loaded.get(model_id)
            if current is not None and current.runner is runner:
                current.last_used = next(self._access_order)
            else:
                self._loaded[model_id] = self._track(model_id, runner)
            if spec_signature is not None:
                self._spec_signatures[model_id] = spec_signature

    def get_spec_signature(self, model_id: str) -> str | None:
        with self._lock:
            return self._spec_signatures.get(model_id)

    def lease_count(self, model_id: str) -> int:
        with self._lock:
            model = self._loaded.get(model_id)
            return len(model.leases) if model else 0

    def is_model_busy(self, model_id: str) -> bool:
        with self._lock:
            model = self._loaded.get(model_id)
            return model is not None and model.busy

    def busy_models(self) -> list[str]:
        with self._lock:
            return sorted(mid for mid, model in self._loaded.items() if model.busy)

    def _release_lease(self, model_id: str, token: object) -> None:
        with self._lock:
            model = self._loaded.get(model_id)
            # Duplicate releases and leases from a prior load are harmless.
            if model is not None and token in model.leases:
                model.leases.remove(token)
                model.last_used = next(self._access_order)

    def get_loaded(self, model_id: str) -> ManagedModelRunner | None:
        with self._lock:
            model = self._loaded.get(model_id)
            return model.runner if model else None

    def registered_models(self) -> list[str]:
        with self._lock:
            return sorted(self._factories.keys() | self._loaded.keys())

    def _idle_models(self, exclude: set[str]) -> list[tuple[str, _LoadedModel]]:
        return [
            (mid, model)
            for mid, model in self._loaded.items()
            if mid not in exclude and not model.runner.is_sleeping and not model.busy
        ]

    def _try_reserve(self, minimum: float, preferred: float) -> float | None:
        with self._budget_lock:
            mem = query_cuda_free_total_mib(self.device)
            if mem is None:
                return None
            available = mem[0] - self._pending_mib - self.safety_margin_mib
            if available < minimum:
                return None
            granted = preferred if available >= preferred else minimum
            self._pending_mib += granted
            return granted

    @contextmanager
    def _reserve(self, model_id: str, minimum: float, preferred: float | None = None) -> Iterator[float]:
        minimum = max(0.0, minimum)
        preferred = max(minimum, preferred or minimum)
        if self.device.type != "cuda":
            yield preferred
            return
        granted = self._try_reserve(minimum, preferred)
        # Scheduler threads may hold a runner lock. Never block them on a
        # lifecycle operation that could itself be waiting for that runner,
        # while still riding out brief read-only status_snapshot() polls.
        if granted is None and self._try_acquire_for_eviction():
            try:
                with self._budget_lock:
                    target = minimum + self.safety_margin_mib + self._pending_mib
                self._evict_lru_until_free(target, exclude={model_id})
                granted = self._try_reserve(minimum, preferred)
            finally:
                self._lock.release()
        if granted is None:
            raise EngineOverloadedError(f"Cannot reserve {minimum:.1f} MiB of VRAM for {model_id}")
        try:
            yield granted
        except torch.cuda.OutOfMemoryError as exc:
            raise EngineOverloadedError(f"CUDA allocation failed for {model_id} despite VRAM reservation") from exc
        finally:
            with self._budget_lock:
                self._pending_mib -= granted

    def _evict_lru_until_free(self, need_free_mib: float, *, exclude: set[str]) -> float:
        mem = query_cuda_free_total_mib(self.device)
        if mem is None or mem[0] >= need_free_mib:
            return mem[0] if mem is not None else 0.0

        candidates = [mid for mid, _ in sorted(self._idle_models(exclude), key=lambda item: item[1].last_used)]
        # Return cached allocator blocks before disturbing an idle model.
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            mem = query_cuda_free_total_mib(self.device)
            if mem is None or mem[0] >= need_free_mib:
                return mem[0] if mem else 0.0
        for stage in ("prefix", "kv", "graphs", "workspace"):
            for mid in candidates:
                model = self._loaded[mid]
                if model.busy or not model.reclaim(stage):
                    continue
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                mem = query_cuda_free_total_mib(self.device)
                if mem is not None and mem[0] >= need_free_mib:
                    return mem[0]
        ram_avail = available_host_ram_gib()
        for mid in candidates:
            model = self._loaded[mid]
            if model.busy:
                continue
            runner = model.runner
            est_gib = runner.footprint_mib() / 1024.0
            can_offload = ram_avail is None or ram_avail >= (est_gib + 2.0)
            if can_offload:
                try:
                    runner.sleep()
                except Exception:
                    can_offload = False
                else:
                    if ram_avail is not None:
                        ram_avail = max(0.0, ram_avail - est_gib)
            if not can_offload:
                runner.stop()
                self._loaded.pop(mid, None)
                del model, runner
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            self._sync_shared_assets_locked()
            mem = query_cuda_free_total_mib(self.device)
            if mem is not None and mem[0] >= need_free_mib:
                return mem[0]
        self._sync_shared_assets_locked()
        mem = query_cuda_free_total_mib(self.device)
        return mem[0] if mem is not None else 0.0

    def _wake(self, model_id: str, model: _LoadedModel) -> None:
        shared_extra = self._offloaded_shared_mib_for_model_locked(model_id)
        if model.runner.is_sleeping:
            with self._reserve(model_id, model.runner.footprint_mib() + shared_extra):
                self._restore_shared_assets_for_model_locked(model_id)
                model.runner.wake_up()
                model._weights_mib = None
        elif shared_extra > 0.0:
            with self._reserve(model_id, shared_extra):
                self._restore_shared_assets_for_model_locked(model_id)
        model.last_used = next(self._access_order)

    def drain_if_idle(self) -> bool:
        """Fence new runner leases until the parent exits or its stop attempt expires."""
        with self._lock:
            if self._pending_mib or any(model.busy for model in self._loaded.values()):
                return False
            self._drain_until = time.monotonic() + 30.0
            return True

    def _check_draining(self) -> None:
        if time.monotonic() < self._drain_until:
            raise ModelBusyError("h3-serve is shutting down.")

    def _acquire_locked(self, model_id: str) -> _LoadedModel:
        self._check_draining()
        model = self._loaded.get(model_id)
        if model is not None:
            self._wake(model_id, model)
            return model

        entry = self._factories.get(model_id)
        if entry is None:
            raise KeyError(f"Unknown model_id {model_id!r} in h3-serve")
        est_mib, factory = entry
        prev_loading = getattr(self._tls, "loading_model_id", None)
        self._tls.loading_model_id = model_id
        try:
            with self._reserve(model_id, est_mib):
                model = self._track(model_id, factory())
        finally:
            self._tls.loading_model_id = prev_loading
        self._loaded[model_id] = model
        return model

    def acquire(self, model_id: str) -> ManagedModelRunner:
        """Return an awake runner, sleeping idle peers if VRAM is tight."""
        with self._lifecycle_locked():
            return self._acquire_locked(model_id).runner

    def acquire_lease(self, model_id: str) -> RunnerLease:
        """Reserve the runner before releasing the supervisor lock."""
        with self._lifecycle_locked():
            model = self._acquire_locked(model_id)
            lease = RunnerLease(self, model_id, model.runner)
            model.leases.add(lease._token)
            return lease

    def lease(self, model_id: str) -> RunnerLease:
        return self.acquire_lease(model_id)

    def sleep_model(self, model_id: str) -> bool:
        with self._lifecycle_locked():
            model = self._loaded.get(model_id)
            if model is None:
                return False
            if model.busy:
                raise RuntimeError(f"Cannot sleep {model_id!r} while requests are active.")
            model.runner.sleep()
            self._sync_shared_assets_locked()
            return True

    def wake_model(self, model_id: str) -> bool:
        with self._lifecycle_locked():
            self._check_draining()
            model = self._loaded.get(model_id)
            if model is None:
                return False
            self._wake(model_id, model)
            return True

    def unload_model(self, model_id: str, *, force: bool = False) -> bool:
        with self._lifecycle_locked():
            model = self._loaded.get(model_id)
            if model is None:
                return False
            if not force and model.busy:
                raise RuntimeError(f"Cannot unload {model_id!r} while requests are active.")
            del self._loaded[model_id]
        model.runner.stop()
        with self._lock:
            self._sync_shared_assets_locked()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return True

    def sleep_all(self, *, exclude: set[str] | None = None) -> list[str]:
        excl = exclude or set()
        slept: list[str] = []
        with self._lifecycle_locked():
            for mid, model in self._idle_models(excl):
                try:
                    model.runner.sleep()
                    slept.append(mid)
                except Exception:
                    pass
            self._sync_shared_assets_locked()
        return slept

    def release_vram(self, need_free_mib: float = 0.0, *, exclude: set[str] | None = None) -> dict[str, Any]:
        """Sleep or unload idle models to free at least `need_free_mib` (or sleep all idle when `<= 0`)."""
        excl = exclude or set()
        with self._lifecycle_locked():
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
        with self._lifecycle_locked():
            runners = [model.runner for model in self._loaded.values()]
            shared = list(self._shared_assets.values())
            self._loaded.clear()
            self._shared_assets.clear()
            self._shared_asset_owners.clear()
        for r in runners:
            try:
                r.stop()
            except Exception:
                pass
        for asset in shared:
            try:
                clear_fn = getattr(asset, "clear_runtime_caches", None)
                if callable(clear_fn):
                    clear_fn()
            except Exception:
                pass
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            mem = query_cuda_free_total_mib(self.device)
            models_info: dict[str, Any] = {}
            for mid in self.registered_models():
                model = self._loaded.get(mid)
                models_info[mid] = model.snapshot() if model else {"state": "unloaded"}
            return {
                "device": str(self.device),
                "pending_vram_mib": round(self._pending_mib, 3),
                "safety_margin_mib": self.safety_margin_mib,
                "prefill_reserve_mib": self.prefill_reserve_mib,
                "free_vram_mib": round(mem[0], 1) if mem else None,
                "total_vram_mib": round(mem[1], 1) if mem else None,
                "models": models_info,
            }


__all__ = [
    "EngineOverloadedError",
    "HybridRecurrentPool",
    "ManagedModelRunner",
    "ModelBusyError",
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
