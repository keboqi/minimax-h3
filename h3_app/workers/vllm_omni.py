"""Shared vLLM-Omni 0.34+ helpers for Breeze-TTS-2 and Haru (env path, per-stage sleep/wake/resume)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Sequence

import requests


def shared_vllm_omni_venv(
    script_dir: Path,
    *,
    primary_env: str = "H3_VLLM_OMNI_VENV",
    fallback_env: str = "",
) -> Path:
    """Resolve the shared vLLM-Omni 0.34 venv path, honoring explicit env overrides first."""
    candidates = ("H3_VLLM_OMNI_VENV", primary_env, fallback_env)
    for name in candidates:
        if not name:
            continue
        configured = os.getenv(name, "").strip()
        if configured:
            return Path(configured)
    return Path(script_dir) / "h3" / "vllm-omni-venv"


def sleep_stage_overrides(stage_ids: Sequence[int]) -> str:
    """Build a ``--stage-overrides`` JSON string enabling sleep mode on each target stage."""
    payload = {str(int(sid)): {"enable_sleep_mode": True} for sid in stage_ids}
    return json.dumps(payload, separators=(",", ":"))


def _read_cgroup_stat(path: Path) -> dict[str, int]:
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


def _cgroup_v2_reclaimable_bytes(stat_path: Path) -> int:
    stats = _read_cgroup_stat(stat_path)
    if not stats:
        return 0
    # active_file + inactive_file are evictable file-backed LRU pages (shmem/tmpfs lives on the
    # anon LRU, never here). Subtract dirty/writeback pages and cap by (file - shmem) when present.
    file_lru = stats.get("inactive_file", 0) + stats.get("active_file", 0)
    reclaimable_file = max(0, file_lru - stats.get("file_dirty", 0) - stats.get("file_writeback", 0))
    if "file" in stats:
        non_shmem_file = max(0, stats["file"] - stats.get("shmem", 0))
        reclaimable_file = min(reclaimable_file, non_shmem_file)
    return reclaimable_file + stats.get("slab_reclaimable", 0)


def _cgroup_v1_reclaimable_bytes(stat_path: Path) -> int:
    stats = _read_cgroup_stat(stat_path)
    if not stats:
        return 0
    file_lru = (
        stats.get("total_inactive_file", stats.get("inactive_file", 0))
        + stats.get("total_active_file", stats.get("active_file", 0))
    )
    if "total_cache" in stats:
        non_shmem = max(0, stats["total_cache"] - stats.get("total_shmem", 0))
        file_lru = min(file_lru, non_shmem)
    elif "cache" in stats:
        non_shmem = max(0, stats["cache"] - stats.get("shmem", 0))
        file_lru = min(file_lru, non_shmem)
    return max(0, file_lru)


def available_host_ram_gib(
    *,
    proc: Path = Path("/proc"),
    cgroup: Path = Path("/sys/fs/cgroup"),
) -> float | None:
    """Return currently available host/container RAM in GiB on Linux, or ``None`` if unknown.

    Honors cgroup v2 and v1 memory limits while excluding reclaimable file page cache
    (e.g. cached safetensors checkpoints) from ``memory.current`` / ``memory.usage_in_bytes``
    so container headroom matches ``/proc/meminfo`` ``MemAvailable`` semantics.
    """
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
            if not rel_str:
                continue
            rel_path = Path(rel_str)
            if ".." in rel_path.parts:
                continue
            if controllers == "":
                nested = cgroup / rel_path
                while nested != cgroup:
                    if nested not in v2_dirs:
                        v2_dirs.append(nested)
                    nested = nested.parent
            elif "memory" in controllers.split(","):
                root_v1 = cgroup / "memory"
                nested = root_v1 / rel_path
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
        reclaimable = _cgroup_v2_reclaimable_bytes(cg_dir / "memory.stat")
        effective_used = max(0, cg_cur - reclaimable)
        mem_avail_bytes = min(mem_avail_bytes, max(0, cg_max - effective_used))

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
        reclaimable = _cgroup_v1_reclaimable_bytes(cg_dir / "memory.stat")
        effective_used = max(0, cg_cur - reclaimable)
        mem_avail_bytes = min(mem_avail_bytes, max(0, cg_max - effective_used))

    return round(mem_avail_bytes / float(1024 ** 3), 2)


def sleep_vllm_omni(
    base_url: str,
    *,
    stage_ids: Sequence[int],
    level: int = 1,
    timeout: float = 30.0,
    post: Callable[..., requests.Response] = requests.post,
) -> bool:
    """Put vLLM-Omni stage(s) into sleep mode via ``/v1/omni/sleep`` (falling back to ``/sleep`` on 404)."""
    root = base_url.rstrip("/")
    stages = [int(sid) for sid in stage_ids]
    try:
        resp = post(
            f"{root}/v1/omni/sleep",
            json={"stage_ids": stages, "level": int(level)},
            timeout=timeout,
        )
        if resp.status_code == 404:
            resp = post(f"{root}/sleep", params={"level": int(level)}, timeout=timeout)
    except requests.RequestException as exc:
        print(f"[vllm-omni] Sleep request failed for {root} (stages={stages}, level={level}): {exc}", flush=True)
        return False
    if not (200 <= resp.status_code < 300):
        detail = str(getattr(resp, "text", "") or "").strip()[:300]
        print(
            f"[vllm-omni] Sleep rejected by {root} (stages={stages}, level={level}, HTTP {resp.status_code}): {detail}",
            flush=True,
        )
        return False
    return True


def wake_vllm_omni(
    base_url: str,
    *,
    stage_ids: Sequence[int],
    timeout: float = 30.0,
    post: Callable[..., requests.Response] = requests.post,
) -> bool:
    """Wake vLLM-Omni stage(s) via ``/v1/omni/wakeup`` and clear AR admission pause via ``/resume``."""
    root = base_url.rstrip("/")
    stages = [int(sid) for sid in stage_ids]
    used_omni_endpoint = True
    try:
        resp = post(f"{root}/v1/omni/wakeup", json={"stage_ids": stages}, timeout=timeout)
        if resp.status_code == 404:
            used_omni_endpoint = False
            resp = post(f"{root}/wake_up", timeout=timeout)
    except requests.RequestException as exc:
        print(f"[vllm-omni] Wakeup request failed for {root} (stages={stages}): {exc}", flush=True)
        return False
    if not 200 <= resp.status_code < 300:
        detail = str(getattr(resp, "text", "") or "").strip()[:300]
        print(
            f"[vllm-omni] Wakeup rejected by {root} (stages={stages}, HTTP {resp.status_code}): {detail}",
            flush=True,
        )
        return False
    if used_omni_endpoint:
        # vLLM-Omni AR/LLM stages hold frontend admission paused after /v1/omni/wakeup
        # until /resume clears it (mounted when VLLM_SERVER_DEV_MODE=1).
        try:
            resume_resp = post(f"{root}/resume", timeout=timeout)
        except requests.RequestException as exc:
            print(f"[vllm-omni] Resume request failed after wakeup for {root}: {exc}", flush=True)
            return False
        if resume_resp.status_code != 404 and not 200 <= resume_resp.status_code < 300:
            detail = str(getattr(resume_resp, "text", "") or "").strip()[:300]
            print(
                f"[vllm-omni] Resume rejected after wakeup by {root} (HTTP {resume_resp.status_code}): {detail}",
                flush=True,
            )
            return False
    return True
