"""Shared GPU memory queries, VRAM headroom reclamation, and Modal cache persistence."""

from __future__ import annotations

import logging
from dataclasses import dataclass
import os
import subprocess
import threading
from typing import Callable

from .errors import H3Error
from .jobs import JobCancelled


_COMMIT_LOCK = threading.Lock()
_COMMIT_RUNNING = False
_COMMIT_PENDING = False


def persist_caches() -> None:
    """Commit the Modal volume in the background so compile/model caches and exports outlive the container.

    Writes to a Modal volume are only kept once committed; without this, every
    container restart or redeploy loses uncommitted writes. Concurrent calls coalesce
    so back-to-back saves commit cleanly in order without overlapping volume commits.
    No-op elsewhere.
    """
    global _COMMIT_RUNNING, _COMMIT_PENDING
    name = os.getenv("H3_MODAL_COMMIT_VOLUME")
    if not name:
        return

    with _COMMIT_LOCK:
        _COMMIT_PENDING = True
        if _COMMIT_RUNNING:
            return
        _COMMIT_RUNNING = True

    def commit():
        global _COMMIT_RUNNING, _COMMIT_PENDING
        try:
            while True:
                with _COMMIT_LOCK:
                    if not _COMMIT_PENDING:
                        _COMMIT_RUNNING = False
                        return
                    _COMMIT_PENDING = False
                vol_name = os.getenv("H3_MODAL_COMMIT_VOLUME") or name
                if not vol_name:
                    continue
                try:
                    import modal

                    modal.Volume.from_name(vol_name).commit()
                    print("[h3-gpu] Committed caches to the Modal volume.", flush=True)
                except Exception as exc:  # never fail a job over cache persistence
                    print(f"[h3-gpu] Could not commit caches: {exc}", flush=True)
        except BaseException:
            with _COMMIT_LOCK:
                _COMMIT_RUNNING = False
            raise

    threading.Thread(target=commit, name="h3-cache-commit", daemon=True).start()


def gpu_memory(device: int | str | None = None) -> tuple[float, float, str] | None:
    """Resolve the first visible GPU unless a child overrides CUDA_VISIBLE_DEVICES."""
    device = _device(device)
    if device is None:
        return None
    try:
        query = (
            subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.free,memory.total",
                    "--format=csv,noheader,nounits",
                    "-i",
                    device,
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            )
            .stdout.strip()
            .splitlines()[0]
        )
        free, total = (float(part) for part in query.split(","))
        apps = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "-i",
                device,
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.strip()
        return free, total, "; ".join(line.strip() for line in apps.splitlines() if line.strip())
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def _device(device: int | str | None) -> str | None:
    value = str(device) if device is not None else os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    return value if value.isdecimal() or value.startswith("GPU-") else None


_VRAM_RELEASERS = {}
_LOCAL_WORKERS = {}
_WORKER_PROBES = {}
_RELEASERS_LOCK = threading.Lock()
_RECLAIM = threading.local()
_LOG = logging.getLogger(__name__)


def register_vram_releaser(releaser: Callable, *, name: str = "") -> None:
    with _RELEASERS_LOCK:
        _VRAM_RELEASERS[name or releaser] = releaser


def register_local_gpu_worker(name: str, stopper: Callable, *, probe=None) -> None:
    with _RELEASERS_LOCK:
        _LOCAL_WORKERS[name] = stopper
        if probe is not None:
            _WORKER_PROBES[name] = probe


def worker_states() -> dict[str, str]:
    with _RELEASERS_LOCK:
        probes = dict(_WORKER_PROBES)
    states = dict.fromkeys(("dub_tools", "lip_sync", "vidu_s3"), "unobserved")
    for name, probe in probes.items():
        try:
            states[name] = probe()
        except Exception:
            states[name] = "unavailable"
    return states


def _callbacks(registry, keep):
    with _RELEASERS_LOCK:
        return [
            (str(key) if isinstance(key, str) else callback.__module__, callback)
            for key, callback in registry.items()
            if key != keep
        ]


def _release(items, actions, errors, *, strict=False):
    active = getattr(_RECLAIM, "active", set())
    _RECLAIM.active = active
    for name, callback in items:
        if callback in active:
            continue
        active.add(callback)
        actions.append(name)
        try:
            callback()
        except JobCancelled:
            raise
        except Exception as exc:
            if strict:
                raise
            errors.append(f"{name}: {type(exc).__name__}")
            _LOG.warning("GPU release failed for %s (%s)", name, type(exc).__name__)
        finally:
            active.remove(callback)


def release_local_gpu_workers(*, keep: str = "", strict: bool = False) -> bool:
    actions, errors = [], []
    _release(_callbacks(_LOCAL_WORKERS, keep), actions, errors)
    if errors and strict:
        raise H3Error("Could not release GPU workers: " + ", ".join(errors))
    return bool(actions) and not errors


def release_idle_servers() -> None:
    _release(_callbacks(_VRAM_RELEASERS, ""), [], [])


@dataclass(frozen=True)
class ReclaimResult:
    device: str | None
    requested_mib: float
    free_mib: float | None
    actions: tuple[str, ...]
    errors: tuple[str, ...]

    @property
    def state(self) -> str:
        if self.free_mib is None:
            return "unknown"
        return "sufficient" if self.free_mib >= self.requested_mib else "insufficient"

    def require_capacity(self) -> None:
        if self.state == "insufficient":
            raise H3Error(
                f"GPU {self.device} has {self.free_mib:g} MiB free after reclaim, "
                f"{self.requested_mib:g} MiB required. " + ", ".join(self.errors)
            )
        if self.state == "unknown":
            _LOG.warning("GPU %s free memory unknown, proceeding with an estimate", self.device)


def reclaim_vram(
    headroom_mib: float,
    free_gpu: Callable[[], object] | None,
    *,
    keep_worker: str = "",
    device: int | str | None = None,
    first: Callable[[], object] | None = None,
    evict_servers: bool = True,
    last: Callable[[], object] | None = None,
) -> ReclaimResult:
    """Measure after every stage. A callback returning does not prove capacity."""
    actions, errors = [], []
    stages = [
        [(keep_worker + "/idle", first)] if first else [],
        _callbacks(_LOCAL_WORKERS, keep_worker),
        [("comfyui", free_gpu)] if free_gpu else [],
        _callbacks(_VRAM_RELEASERS, keep_worker) if evict_servers else [],
        [("fallback", last)] if last else [],
    ]

    def measure():
        return gpu_memory() if device is None else gpu_memory(device)

    memory = measure()
    for index, stage in enumerate(stages):
        if memory is None or memory[0] >= headroom_mib:
            break
        if stage:
            # A failed in-worker unload invalidates its state. Let WorkerSlot reap it.
            _release(stage, actions, errors, strict=index == 0)
            memory = measure()
    return ReclaimResult(
        _device(device), headroom_mib, memory[0] if memory else None, tuple(actions), tuple(errors)
    )


def make_vram_room(headroom_mib, free_gpu, **options) -> bool:
    """Compatibility API for callers that only need a yes/no decision."""
    result = reclaim_vram(headroom_mib, free_gpu, **options)
    if result.state == "unknown":
        result.require_capacity()
    return result.state != "insufficient"
