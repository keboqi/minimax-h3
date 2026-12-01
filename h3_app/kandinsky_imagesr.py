"""Kandinsky ImageSR 2.0 in an isolated resident worker with its own environment."""

from __future__ import annotations

from pathlib import Path

from h3_app import kandinsky_imagesr_worker as layout
from h3_app.catalog import (
    KANDINSKY_IMAGESR_DEFAULT_CREATIVITY,
    KANDINSKY_IMAGESR_MAX_OUTPUT_SIDE,
    KANDINSKY_IMAGESR_OPTIONS,
)
from h3_app.errors import H3Error
from h3_app.workers.managed import RequestFailed, SingleBundleWorker, SingleBundleWorkerSpec
from h3_requirements import (
    KANDINSKY_IMAGESR_READY_MARKER as READY_MARKER,
    kandinsky_imagesr_fingerprint as fingerprint,
    kandinsky_imagesr_install_commands as install_commands,
)

LABEL = "Kandinsky ImageSR 2.0"
LOAD_HEADROOM_MIB = 12 * 1024
WORKER = Path(__file__).with_name("kandinsky_imagesr_worker.py")

_MANAGER = SingleBundleWorker(
    SingleBundleWorkerSpec(
        family="kandinsky_imagesr",
        name="Kandinsky ImageSR 2.0",
        label=LABEL,
        worker_script=WORKER,
        venv_env_var="H3_KANDINSKY_IMAGESR_VENV",
        default_venv_dirname="kandinsky-imagesr-venv",
        log_env_var="H3_KANDINSKY_IMAGESR_LOG_DIR",
        default_log_dirname="kandinsky_imagesr",
        load_headroom_mib=LOAD_HEADROOM_MIB,
        ready_marker=READY_MARKER,
        fingerprint=fingerprint,
        install_commands=install_commands,
        weights_ready=layout.weights_ready,
    )
)

ResidentWorker = _MANAGER.worker_cls
log_dir = _MANAGER.log_dir
models_dir = _MANAGER.models_dir
prepare = _MANAGER.prepare
ensure_weights = _MANAGER.ensure_weights
loaded_models = _MANAGER.loaded_models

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


def stop() -> bool:
    """Exit the resident worker; process exit returns all of its VRAM. True if one was running."""
    return _MANAGER.stop()


def release_for_job(family: str) -> None:
    """Other GPU job families reclaim VRAM by stopping the worker."""
    if family != "kandinsky_imagesr":
        stop()


def run(
    *,
    input_path: Path | str,
    output_path: Path | str,
    upscale_factor: int,
    creativity: int = KANDINSKY_IMAGESR_DEFAULT_CREATIVITY,
    runtime,
    free_gpu,
    force_offload: bool = False,
    hf_token: str | None = None,
) -> dict:
    """Upscale one image via the resident Kandinsky ImageSR 2.0 worker."""
    return _MANAGER.run_request(
        {
            "op": "upscale",
            "input_path": str(input_path),
            "output_path": str(output_path),
            "upscale_factor": int(upscale_factor),
            "creativity": int(creativity),
        },
        runtime=runtime,
        free_gpu=free_gpu,
        release_hook=release_for_job,
        force_offload=force_offload,
        hf_token=hf_token,
    )
