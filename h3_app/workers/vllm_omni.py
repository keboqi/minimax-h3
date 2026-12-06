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


def available_host_ram_gib() -> float | None:
    """Return currently available host/container RAM in GiB on Linux, or ``None`` if unknown."""
    mem_avail_bytes: int | None = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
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

    # Cap by cgroup v2 container memory headroom when running inside a memory-limited container (e.g. Modal/Docker).
    try:
        raw_max = Path("/sys/fs/cgroup/memory.max").read_text(encoding="utf-8").strip()
        if raw_max and raw_max != "max":
            cg_max = int(raw_max)
            cg_cur = int(Path("/sys/fs/cgroup/memory.current").read_text(encoding="utf-8").strip())
            cg_avail = max(0, cg_max - cg_cur)
            mem_avail_bytes = min(mem_avail_bytes, cg_avail)
    except (OSError, ValueError):
        pass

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
    except requests.RequestException:
        return False
    return 200 <= resp.status_code < 300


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
    except requests.RequestException:
        return False
    if not 200 <= resp.status_code < 300:
        return False
    if used_omni_endpoint:
        # vLLM-Omni AR/LLM stages hold frontend admission paused after /v1/omni/wakeup
        # until /resume clears it (mounted when VLLM_SERVER_DEV_MODE=1).
        try:
            resume_resp = post(f"{root}/resume", timeout=timeout)
        except requests.RequestException:
            return False
        if resume_resp.status_code != 404 and not 200 <= resume_resp.status_code < 300:
            return False
    return True
