"""Kandinsky ImageSR 2.0 in an isolated resident worker with its own environment.

Kandinsky ImageSR 2.0 requires diffusers>=0.41 and transformers>=5.20, so it never
installs into ComfyUI's Python environment. Weights download once (hf_xet) and the
worker loads them offline. Other GPU jobs and Unload stop the worker to reclaim VRAM.
"""

from __future__ import annotations

import os
from pathlib import Path
import time

from h3_app import kandinsky_imagesr_worker as layout
from h3_app.catalog import (
    KANDINSKY_IMAGESR_DEFAULT_CREATIVITY,
    KANDINSKY_IMAGESR_MAX_OUTPUT_SIDE,
    KANDINSKY_IMAGESR_OPTIONS,
)
from h3_app.errors import H3Error
from h3_app.workers import env as worker_env
from h3_app.workers.resident import RequestFailed, ResidentWorker as _ResidentWorker, WorkerSlot
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only
from h3_requirements import (
    KANDINSKY_IMAGESR_READY_MARKER as READY_MARKER,
    kandinsky_imagesr_fingerprint as fingerprint,
    kandinsky_imagesr_install_commands as install_commands,
)

LABEL = "Kandinsky ImageSR 2.0"
LOAD_HEADROOM_MIB = 12 * 1024
WORKER = Path(__file__).with_name("kandinsky_imagesr_worker.py")
__all__ = [
    "RequestFailed",
    "ResidentWorker",
    "check_kandinsky_imagesr_size",
    "loaded_models",
    "release_for_job",
    "run",
    "stop",
]


def check_kandinsky_imagesr_size(option: str, width: int, height: int) -> None:
    """Refuse an output over the maximum side limit before downloading models or using the GPU."""
    if option not in KANDINSKY_IMAGESR_OPTIONS:
        raise H3Error(f"Unknown Kandinsky ImageSR method: {option}")
    scale = KANDINSKY_IMAGESR_OPTIONS[option]
    if max(width, height) * scale > KANDINSKY_IMAGESR_MAX_OUTPUT_SIDE:
        raise H3Error(
            f"{option} would produce {width * scale}×{height * scale}, over the "
            f"{KANDINSKY_IMAGESR_MAX_OUTPUT_SIDE}-pixel limit. Use a lower scale or a smaller source."
        )


def log_dir(runtime) -> Path:
    path = Path(os.getenv("H3_KANDINSKY_IMAGESR_LOG_DIR") or runtime.output_dir / "kandinsky_imagesr")
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir(runtime) -> Path:
    return (runtime.comfy_dir / "models").resolve()


def prepare(runtime, log: Path) -> Path:
    venv = Path(os.getenv("H3_KANDINSKY_IMAGESR_VENV") or runtime.script_dir / "h3" / "kandinsky-imagesr-venv")
    return worker_env.prepare_venv(
        venv,
        log,
        name="Kandinsky ImageSR 2.0",
        label=LABEL,
        fingerprint=fingerprint(),
        ready_marker=READY_MARKER,
        install_commands=install_commands,
        timeout=1800,
    )


def ensure_weights(runtime, python: Path, log: Path, *, pruned: bool = True, hf_token: str | None = None) -> bool:
    """Download once, online; the resident worker itself never touches the Hub. Returns True if downloaded."""
    models = models_dir(runtime)
    if layout.weights_ready(models, pruned=pruned):
        return False
    env = {"HF_XET_HIGH_PERFORMANCE": "1", **({"HF_TOKEN": hf_token} if hf_token else {})}
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        env[key] = "0"
    worker_env.run_process(
        [str(python), str(WORKER), "download", str(models), "pruned" if pruned else "original"],
        log,
        timeout=runtime.generation_timeout,
        env=env,
        label=f"{LABEL} download",
    )
    from h3_app.drama3.serving.server import persist_caches

    persist_caches()
    return True


class ResidentWorker(_ResidentWorker):
    """The offline Kandinsky ImageSR 2.0 worker."""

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
    if family != "kandinsky_imagesr":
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
    upscale_factor: int,
    creativity: int = KANDINSKY_IMAGESR_DEFAULT_CREATIVITY,
    pruned: bool = True,
    runtime,
    free_gpu,
    force_offload: bool = False,
    hf_token: str | None = None,
) -> dict:
    """Upscale one image via the resident Kandinsky ImageSR 2.0 worker."""
    if is_cpu_only():
        raise H3Error(CPU_ONLY_MESSAGE)
    from h3_app.drama3.serving.server import persist_caches
    from h3_app.jobs import JOBS

    JOBS.add_gpu_claim_hook(release_for_job)
    with _SLOT.lock:
        logs = log_dir(runtime)
        worker = _SLOT.running()
        setup_log = logs / f"setup_{time.strftime('%Y%m%d-%H%M%S')}.log"
        if worker is None:
            python = prepare(runtime, setup_log)
        else:
            python = worker.python
        ensure_weights(runtime, python, setup_log, pruned=pruned, hf_token=hf_token)
        if worker is None:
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
                "op": "upscale",
                "input_path": str(input_path),
                "output_path": str(output_path),
                "upscale_factor": int(upscale_factor),
                "creativity": int(creativity),
                "pruned": pruned,
            },
            runtime.generation_timeout,
        )
    persist_caches()
    return reply
