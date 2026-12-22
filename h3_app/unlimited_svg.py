"""Baidu Unlimited-SVG in an isolated resident worker with its own environment."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

from h3_app import unlimited_svg_worker as layout
from h3_app.catalog import (
    UNLIMITED_SVG_DEFAULT_TEMPERATURE,
    UNLIMITED_SVG_MAX_TEMPERATURE,
)
from h3_app.errors import H3Error
from h3_app.workers.managed import RequestFailed, SingleBundleWorker, SingleBundleWorkerSpec
from h3_requirements import (
    UNLIMITED_SVG_READY_MARKER as READY_MARKER,
    unlimited_svg_fingerprint as fingerprint,
    unlimited_svg_install_commands as install_commands,
)

LABEL = "Unlimited-SVG"
LOAD_HEADROOM_MIB = 10 * 1024
WORKER = Path(__file__).with_name("unlimited_svg_worker.py")

_MANAGER = SingleBundleWorker(
    SingleBundleWorkerSpec(
        family="unlimited_svg",
        name="Unlimited-SVG",
        label=LABEL,
        worker_script=WORKER,
        venv_env_var="H3_UNLIMITED_SVG_VENV",
        default_venv_dirname="unlimited-svg-venv",
        log_env_var="H3_UNLIMITED_SVG_LOG_DIR",
        default_log_dirname="unlimited_svg",
        load_headroom_mib=LOAD_HEADROOM_MIB,
        ready_marker=READY_MARKER,
        fingerprint=fingerprint,
        install_commands=install_commands,
        weights_ready=layout.weights_ready,
        local_gpu_capability="unlimited_svg",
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


def stop() -> bool:
    """Exit the resident worker; process exit returns all of its VRAM. True if one was running."""
    return _MANAGER.stop()


def release_for_job(family: str) -> None:
    """Other GPU job families reclaim VRAM by stopping the worker."""
    if family != "unlimited_svg":
        stop()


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
    report: Callable[[str], None] | None = None,
    preview_path: Path | str | None = None,
) -> dict:
    """Convert one raster image into an editable SVG via the resident Unlimited-SVG worker."""
    checked_temp = validate_unlimited_svg_temperature(temperature)
    payload = {
        "op": "vectorize",
        "input_path": str(input_path),
        "output_path": str(output_path),
        "temperature": checked_temp,
        "seed": int(seed),
    }
    if preview_path is not None:
        payload["preview_path"] = str(preview_path)
    return _MANAGER.run_request(
        payload,
        runtime=runtime,
        free_gpu=free_gpu,
        release_hook=release_for_job,
        force_offload=force_offload,
        hf_token=hf_token,
        report=report,
    )
