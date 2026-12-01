"""Baidu Unlimited-SVG in an isolated resident worker with its own environment.

Unlimited-SVG (DeepSeek-OCR / MoE) requires transformers==4.46.3 and
tokenizers==0.20.3, so it never installs into ComfyUI's Python environment.
Weights download once (hf_xet) and the worker loads them offline. Other GPU
jobs and Unload stop the worker to reclaim VRAM.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import time

from h3_app import unlimited_svg_worker as layout
from h3_app.catalog import (
    UNLIMITED_SVG_DEFAULT_TEMPERATURE,
    UNLIMITED_SVG_MAX_TEMPERATURE,
)
from h3_app.errors import H3Error
from h3_app.workers import env as worker_env
from h3_app.workers.resident import RequestFailed, ResidentWorker as _ResidentWorker, WorkerSlot
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only
from h3_requirements import (
    UNLIMITED_SVG_READY_MARKER as READY_MARKER,
    unlimited_svg_fingerprint as fingerprint,
    unlimited_svg_install_commands as install_commands,
)

LABEL = "Unlimited-SVG"
LOAD_HEADROOM_MIB = 10 * 1024
WORKER = Path(__file__).with_name("unlimited_svg_worker.py")
__all__ = [
    "RequestFailed",
    "ResidentWorker",
    "loaded_models",
    "release_for_job",
    "run",
    "stop",
    "validate_unlimited_svg_temperature",
]


def validate_unlimited_svg_temperature(value: float | str | None) -> float:
    """Validate sampling temperature for Unlimited-SVG (0.0 greedy through 1.0)."""
    if value in (None, ""):
        return UNLIMITED_SVG_DEFAULT_TEMPERATURE
    try:
        temperature = float(value)
    except (TypeError, ValueError) as exc:
        raise H3Error("Unlimited-SVG temperature must be a number between 0.0 and 1.0.") from exc
    if not math.isfinite(temperature) or not 0.0 <= temperature <= UNLIMITED_SVG_MAX_TEMPERATURE:
        raise H3Error(
            f"Unlimited-SVG temperature must be between 0.0 and {UNLIMITED_SVG_MAX_TEMPERATURE:.1f}."
        )
    return round(temperature, 3)


def log_dir(runtime) -> Path:
    path = Path(os.getenv("H3_UNLIMITED_SVG_LOG_DIR") or runtime.output_dir / "unlimited_svg")
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir(runtime) -> Path:
    return (runtime.comfy_dir / "models").resolve()


def prepare(runtime, log: Path) -> Path:
    venv = Path(os.getenv("H3_UNLIMITED_SVG_VENV") or runtime.script_dir / "h3" / "unlimited-svg-venv")
    return worker_env.prepare_venv(
        venv,
        log,
        name="Unlimited-SVG",
        label=LABEL,
        fingerprint=fingerprint(),
        ready_marker=READY_MARKER,
        install_commands=install_commands,
        timeout=1800,
    )


def ensure_weights(runtime, python: Path, log: Path, *, hf_token: str | None = None) -> bool:
    """Download once, online; the resident worker itself never touches the Hub. Returns True if downloaded."""
    models = models_dir(runtime)
    if layout.weights_ready(models):
        return False
    env = {"HF_XET_HIGH_PERFORMANCE": "1", **({"HF_TOKEN": hf_token} if hf_token else {})}
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        env[key] = "0"
    worker_env.run_process(
        [str(python), str(WORKER), "download", str(models)],
        log,
        timeout=runtime.generation_timeout,
        env=env,
        label=f"{LABEL} download",
    )
    from h3_app.drama3.serving.server import persist_caches

    persist_caches()
    return True


class ResidentWorker(_ResidentWorker):
    """The offline Unlimited-SVG worker."""

    def __init__(self, python: Path, models: Path, log: Path):
        super().__init__(
            python,
            WORKER,
            models,
            log,
            label=LABEL,
            env={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )


_SLOT = WorkerSlot()


def stop() -> bool:
    """Exit the resident worker; process exit returns all of its VRAM. True if one was running."""
    return _SLOT.stop()


def loaded_models() -> set[str]:
    with _SLOT.lock:
        worker = _SLOT.running()
        return set(worker.loaded) if worker is not None else set()


def release_for_job(family: str) -> None:
    """Other GPU job families reclaim VRAM by stopping the worker."""
    if family != "unlimited_svg":
        stop()


def _make_room(free_gpu) -> None:
    from h3_app.drama3.serving.server import gpu_memory, release_all

    memory = gpu_memory()
    if memory is None or memory[0] >= LOAD_HEADROOM_MIB:
        return
    free_gpu()
    memory = gpu_memory()
    if memory is not None and memory[0] < LOAD_HEADROOM_MIB:
        release_all()


def run(
    *,
    input_path: Path | str,
    output_path: Path | str,
    temperature: float = UNLIMITED_SVG_DEFAULT_TEMPERATURE,
    seed: int = -1,
    runtime,
    free_gpu,
    force_offload: bool = False,
    hf_token: str | None = None,
) -> dict:
    """Convert one raster image into an editable SVG via the resident Unlimited-SVG worker."""
    if is_cpu_only():
        raise H3Error(CPU_ONLY_MESSAGE)
    checked_temp = validate_unlimited_svg_temperature(temperature)
    from h3_app.drama3.serving.server import persist_caches
    from h3_app.jobs import JOBS

    JOBS.add_gpu_claim_hook(release_for_job)
    with _SLOT.lock:
        logs = log_dir(runtime)
        worker = _SLOT.running()
        if worker is None:
            setup_log = logs / f"setup_{time.strftime('%Y%m%d-%H%M%S')}.log"
            python = prepare(runtime, setup_log)
            ensure_weights(runtime, python, setup_log, hf_token=hf_token)
            _SLOT.stop()
            if force_offload:
                free_gpu()
            _make_room(free_gpu)
            _SLOT.worker = ResidentWorker(
                python,
                models_dir(runtime),
                logs / f"worker_{time.strftime('%Y%m%d-%H%M%S')}.log",
            )
            worker = _SLOT.worker
        elif force_offload:
            free_gpu()
        reply = _SLOT.request(
            worker,
            {
                "op": "vectorize",
                "input_path": str(input_path),
                "output_path": str(output_path),
                "temperature": checked_temp,
                "seed": int(seed),
            },
            runtime.generation_timeout,
        )
    persist_caches()
    return reply
