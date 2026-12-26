"""Shared GPU memory queries, VRAM headroom reclamation, and Modal cache persistence."""

from __future__ import annotations

import os
import subprocess
import threading
from typing import Callable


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


def gpu_memory() -> tuple[float, float, str] | None:
    """(free MiB, total MiB, holder summary) for GPU 0 from nvidia-smi, or None."""
    try:
        query = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits", "-i", "0"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.strip().splitlines()[0]
        free, total = (float(part) for part in query.split(","))
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.strip()
        return free, total, "; ".join(line.strip() for line in apps.splitlines() if line.strip())
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


_VRAM_RELEASERS: list[Callable[[], None]] = []
_LOCAL_WORKERS: dict[str, Callable[[], object]] = {}
_RELEASERS_LOCK = threading.Lock()


def register_vram_releaser(releaser: Callable[[], None]) -> None:
    """Register an idle GPU server releaser (idempotent by identity)."""
    with _RELEASERS_LOCK:
        if releaser not in _VRAM_RELEASERS:
            _VRAM_RELEASERS.append(releaser)


def register_local_gpu_worker(name: str, stopper: Callable[[], object]) -> None:
    """Register a resident lightweight GPU worker so peer workers can evict it when VRAM is tight."""
    with _RELEASERS_LOCK:
        _LOCAL_WORKERS[str(name)] = stopper


def release_local_gpu_workers(*, keep: str = "") -> bool:
    """Stop registered resident local-GPU workers except ``keep`` to reclaim VRAM on 12 GB cards."""
    with _RELEASERS_LOCK:
        items = [(name, fn) for name, fn in _LOCAL_WORKERS.items() if name != keep]
    if not items:
        return False
    for _name, stopper in items:
        try:
            stopper()
        except Exception:
            pass
    return True


def release_idle_servers() -> None:
    """Release VRAM held by registered persistent GPU servers (e.g., SGLang-Omni)."""
    with _RELEASERS_LOCK:
        releasers = list(_VRAM_RELEASERS)
    for releaser in releasers:
        releaser()


def make_vram_room(
    headroom_mib: float,
    free_gpu: Callable[[], object] | None,
    *,
    evict_servers: bool = True,
    keep_worker: str = "",
) -> bool:
    """Ensure at least ``headroom_mib`` free VRAM, freeing peer local workers, ComfyUI, then idle servers."""
    memory = gpu_memory()
    if memory is None or memory[0] >= headroom_mib:
        return True
    if release_local_gpu_workers(keep=keep_worker):
        memory = gpu_memory()
        if memory is not None and memory[0] >= headroom_mib:
            return True
    if free_gpu is not None:
        free_gpu()
    memory = gpu_memory()
    if memory is not None and memory[0] < headroom_mib:
        if not evict_servers:
            return False
        release_idle_servers()
    return True
