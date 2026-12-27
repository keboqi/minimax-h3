"""Baidu Unlimited-SVG client backed by the unified zero-`transformers` `h3-serve` runner."""

from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import threading
from typing import Any, Callable

from h3_app import unlimited_svg_worker as layout
from h3_app.catalog import (
    UNLIMITED_SVG_DEFAULT_TEMPERATURE,
    UNLIMITED_SVG_MAX_TEMPERATURE,
)
from h3_app.errors import H3Error
from h3_app.workers.resident import RequestFailed
from h3_gpu import CPU_ONLY_MESSAGE, supports_local_gpu

LABEL = "Unlimited-SVG"
FAMILY = "unlimited_svg"
LOAD_HEADROOM_MIB = 8.5 * 1024

__all__ = [
    "RequestFailed",
    "ensure_weights",
    "loaded_models",
    "log_dir",
    "models_dir",
    "release_for_job",
    "run",
    "stop",
    "validate_unlimited_svg_temperature",
]

_STATE_LOCK = threading.Lock()
_LOADED_MODELS: set[str] = set()
_LAST_RUNTIME = None


def log_dir(runtime) -> Path:
    path = Path(os.getenv("H3_UNLIMITED_SVG_LOG_DIR") or runtime.output_dir / "unlimited_svg")
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir(runtime) -> Path:
    return (runtime.comfy_dir / "models").resolve()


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


def loaded_models() -> set[str]:
    with _STATE_LOCK:
        return set(_LOADED_MODELS)


def stop() -> bool:
    """Sleep the Unlimited-SVG runner in `h3-serve` so its VRAM is reclaimed."""
    from h3_app.serve.client import shared_h3_serve

    with _STATE_LOCK:
        active = list(_LOADED_MODELS)
        rt = _LAST_RUNTIME
        _LOADED_MODELS.clear()
    if not active or rt is None:
        return False
    mgr = shared_h3_serve(rt)
    slept = False
    for mid in active:
        slept = mgr.sleep_model(mid) or slept
    return slept


def release_for_job(family: str) -> None:
    """Other GPU job families reclaim VRAM by sleeping the Unlimited-SVG runner."""
    if family != FAMILY:
        stop()


def ensure_weights(
    runtime,
    *,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> Path:
    models = models_dir(runtime)
    root = layout.bundle_dir(models)
    if layout.weights_ready(models):
        return root
    if report is not None:
        report(f"Downloading {LABEL} weights…")
    token = hf_token
    if not token:
        from h3_models import resolve_hf_token

        token = resolve_hf_token()
    prev_env = {k: os.environ.get(k) for k in ("HF_TOKEN", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    try:
        if token:
            os.environ["HF_TOKEN"] = token
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        layout.download(str(models))
    finally:
        for k, prev in prev_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
    from h3_app.gpu_runtime import persist_caches

    persist_caches()
    return root


def _save_svg_atomic(output_path: Path, svg: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(f"{output_path.stem}.tmp.svg")
    tmp.write_text(svg, encoding="utf-8")
    tmp.replace(output_path)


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
) -> dict[str, Any]:
    """Convert one raster image into an editable SVG via unified `h3-serve` (`POST /v1/vision/svg`)."""
    global _LAST_RUNTIME
    from h3_app.gpu_runtime import persist_caches, register_local_gpu_worker
    from h3_app.jobs import JOBS
    from h3_app.serve.client import shared_h3_serve

    checked_temp = validate_unlimited_svg_temperature(temperature)
    if not os.getenv("H3_SERVE_URL", "").strip() and not supports_local_gpu("unlimited_svg"):
        raise H3Error(CPU_ONLY_MESSAGE)

    src_path = Path(input_path).resolve()
    if not src_path.is_file():
        raise H3Error(f"Source image not found: {src_path}")
    out_file = Path(output_path)

    mgr = shared_h3_serve(runtime)
    if not mgr.settings.endpoint_url:
        root = ensure_weights(runtime, hf_token=hf_token, report=report)
        register_local_gpu_worker(FAMILY, stop)
        JOBS.add_gpu_claim_hook(release_for_job)
    else:
        root = Path(layout.UNLIMITED_SVG_ID)

    model_id = layout.UNLIMITED_SVG_ID
    mgr.ensure_model_ready(
        model_id=model_id,
        kind="unlimited_svg",
        model_path=root,
        estimated_footprint_mib=LOAD_HEADROOM_MIB,
        free_gpu=free_gpu,
        progress=report or (lambda _m: None),
        require_triton=False,
    )
    with _STATE_LOCK:
        _LAST_RUNTIME = runtime
        _LOADED_MODELS.add(model_id)

    req_body: dict[str, Any] = {
        "model": model_id,
        "image": base64.b64encode(src_path.read_bytes()).decode("ascii"),
        "temperature": checked_temp,
        "seed": int(seed),
        "max_new_tokens": layout.MAX_NEW_TOKENS,
        "image_size": layout.CANVAS_SIZE,
        "stream": report is not None,
    }
    if preview_path is not None and not mgr.settings.endpoint_url:
        req_body["preview_path"] = str(Path(preview_path).resolve())

    try:
        done_ev: dict[str, Any] | None = None
        if report is not None:
            report(f"Preparing `{src_path.name}` for Unlimited-SVG…")
            with mgr.post_json_stream("/v1/vision/svg", req_body, timeout=runtime.generation_timeout) as resp:
                if int(resp.status_code) >= 400:
                    raise H3Error(
                        f"h3-serve Unlimited-SVG failed (HTTP {resp.status_code}): {resp.text[:400]}"
                    )
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    ev = json.loads(data_str)
                    ev_type = ev.get("type")
                    if ev_type == "progress":
                        tokens = int(ev.get("tokens") or 0)
                        shapes = int(ev.get("shapes") or 0)
                        rate = float(ev.get("tok_per_s") or 0.0)
                        elapsed = float(ev.get("elapsed_s") or 0.0)
                        shape_note = f" · {shapes:,} shapes" if shapes > 0 else ""
                        report(
                            f"Drawing SVG · {tokens:,} tokens{shape_note} · {rate:.1f} tok/s · "
                            f"{layout._format_elapsed(elapsed)}"
                        )
                    elif ev_type == "error":
                        raise H3Error(f"Unlimited-SVG failed: {ev.get('error') or ev}")
                    elif ev_type == "done":
                        done_ev = ev
        else:
            resp = mgr.post_json("/v1/vision/svg", req_body, timeout=runtime.generation_timeout)
            if int(resp.status_code) >= 400:
                raise H3Error(
                    f"h3-serve Unlimited-SVG failed (HTTP {resp.status_code}): {resp.text[:400]}"
                )
            done_ev = resp.json()

        if not done_ev or not done_ev.get("svg"):
            raise H3Error("Unlimited-SVG did not return a completed SVG.")

        if report is not None:
            report("Validating and saving SVG…")
        svg_text = str(done_ev["svg"])
        _save_svg_atomic(out_file, svg_text)
        persist_caches()
        return {
            "output": str(out_file),
            "width": int(done_ev.get("width") or 0),
            "height": int(done_ev.get("height") or 0),
            "bytes": int(done_ev.get("bytes") or len(svg_text.encode("utf-8"))),
        }
    finally:
        if force_offload:
            stop()
