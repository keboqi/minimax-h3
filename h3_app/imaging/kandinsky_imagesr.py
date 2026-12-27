"""Unified `h3-serve` client wrapper for Kandinsky ImageSR 2.0 Flash (2B) without ComfyUI.

Runs through the shared single-process `h3-serve` daemon (`POST /v1/vision/upscale`) so switching
between ImageSR, ASR, TTS, and SVG vectorization reuses a single CUDA context with `<0.5s`
pinned-RAM `/sleep` and `/wake_up`. Weights are stored under `<comfy_dir>/models` using the
same filenames as ComfyUI Studio (`diffusion_models/kandinsky_imagesr_2.0_flash_bf16.safetensors`
and `vae/ae.safetensors`).
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Sequence
import os
from pathlib import Path
import subprocess
import threading
import uuid

from h3_app.errors import H3Error
from h3_app.imaging import kandinsky_imagesr_worker as layout
from h3_app.workers.resident import RequestFailed
from h3_gpu import CPU_ONLY_MESSAGE, supports_local_gpu

LABEL = "Kandinsky ImageSR 2.0 Flash"
FAMILY = "kandinsky_imagesr_flash"
LOAD_HEADROOM_MIB = 7 * 1024

__all__ = [
    "FAMILY",
    "LABEL",
    "RequestFailed",
    "loaded_models",
    "release_for_job",
    "stop",
    "upscale_images",
    "upscale_images_via_h3_serve",
]

_STATE_LOCK = threading.Lock()
_LOADED_MODELS: set[str] = set()
_LAST_RUNTIME = None


def log_dir(runtime) -> Path:
    path = Path(os.getenv("H3_KANDINSKY_FLASH_LOG_DIR") or runtime.output_dir / "kandinsky_flash")
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir(runtime) -> Path:
    return (runtime.comfy_dir / "models").resolve()


def stop() -> bool:
    """Sleep any loaded Kandinsky ImageSR runner in `h3-serve` so its VRAM is reclaimed."""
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


def loaded_models() -> set[str]:
    with _STATE_LOCK:
        return set(_LOADED_MODELS)


def release_for_job(family: str) -> None:
    if family != FAMILY:
        stop()


def _has_comfy_kitchen(python: Path) -> bool:
    try:
        res = subprocess.run(
            [str(python), "-c", "import comfy_kitchen"],
            capture_output=True,
            timeout=15,
        )
        return res.returncode == 0
    except Exception:
        return False


def _validate_precision(precision: str | None) -> str:
    resolved_prec = str(precision or "").strip().lower()
    if resolved_prec not in layout.DIT_VARIANTS:
        raise H3Error(
            f"Unsupported Kandinsky ImageSR 2.0 Flash precision: {precision!r}. "
            f"Choose one of: {', '.join(sorted(layout.DIT_VARIANTS))}."
        )
    return resolved_prec


def _ensure_weights(
    runtime,
    *,
    precision: str,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> None:
    models = models_dir(runtime)
    if layout.weights_ready(models, precision):
        return
    if report is not None:
        report(f"Downloading Kandinsky ImageSR 2.0 Flash 2B ({precision.upper()}) + FLUX.1 VAE weights…")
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
        layout.download(str(models), precision)
    finally:
        for k, prev in prev_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
    from h3_app.gpu_runtime import persist_caches

    persist_caches()


def _prepare_local_runtime(
    runtime,
    *,
    precision: str,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> str:
    from h3_app.serve.client import resolve_h3_serve_python, shared_h3_serve

    resolved_prec = _validate_precision(precision)
    mgr = shared_h3_serve(runtime)
    if not mgr.settings.endpoint_url:
        if not supports_local_gpu("kandinsky_imagesr_flash"):
            raise H3Error(CPU_ONLY_MESSAGE)
        if resolved_prec == "int8":
            python = resolve_h3_serve_python(
                Path(runtime.script_dir),
                mgr.settings.data_dir,
                report=report or (lambda _m: None),
            )
            if not _has_comfy_kitchen(python):
                raise H3Error(
                    "Kandinsky ImageSR 2.0 Flash INT8 ConvRot requires comfy-kitchen in the h3-serve environment. "
                    "Install comfy-kitchen or select Flash 2B BF16."
                )
        _ensure_weights(runtime, precision=resolved_prec, hf_token=hf_token, report=report)
    return resolved_prec


def upscale_images(
    items: Sequence[tuple[str, str | Path]],
    *,
    scale: float = 2.0,
    creativity: float = 4.0,
    precision: str = layout.DEFAULT_PRECISION,
    runtime,
    free_gpu: Callable[[], object] | None = None,
    hf_token: str | None = None,
    output_dir: Path | None = None,
    output_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> dict[str, Path]:
    """Upscale one or more `(slot_key, source_path)` images via unified `h3-serve` (`POST /v1/vision/upscale`)."""
    global _LAST_RUNTIME
    from h3_app.gpu_runtime import persist_caches, register_local_gpu_worker
    from h3_app.jobs import JOBS
    from h3_app.serve.client import shared_h3_serve
    from h3_app.serve.models.kandinsky_imagesr import DEFAULT_KANDINSKY_IMAGESR_MODEL_ID

    resolved_prec = _validate_precision(precision)
    if not os.getenv("H3_SERVE_URL", "").strip() and not supports_local_gpu("kandinsky_imagesr_flash"):
        # Allow pre-configured remote H3ServeManager mocks in unit tests when H3_CPU_ONLY is not active.
        raise H3Error(CPU_ONLY_MESSAGE)
    if not items:
        raise H3Error("Select at least one image to upscale.")

    dest_root = Path(output_dir) if output_dir is not None else (Path(runtime.output_dir) / "kandinsky_flash_out")
    dest_root.mkdir(parents=True, exist_ok=True)
    token = output_token or uuid.uuid4().hex

    req_images: list[dict[str, object]] = []
    keys: list[str] = []
    for slot_key, src in items:
        src_path = Path(src).resolve()
        if not src_path.is_file():
            raise H3Error(f"Source image not found: {src_path}")
        keys.append(str(slot_key))
        req_images.append({
            "image": base64.b64encode(src_path.read_bytes()).decode("ascii"),
            "scale": float(scale),
            "creativity": float(creativity),
        })

    mgr = shared_h3_serve(runtime)
    if not mgr.settings.endpoint_url:
        _prepare_local_runtime(runtime, precision=resolved_prec, hf_token=hf_token, report=report)
        register_local_gpu_worker(FAMILY, stop)
        JOBS.add_gpu_claim_hook(release_for_job)

    models = models_dir(runtime)
    dit_file = layout.dit_path(models, resolved_prec)
    vae_file = layout.vae_path(models)
    model_id = f"{DEFAULT_KANDINSKY_IMAGESR_MODEL_ID}:{resolved_prec}"
    mgr.ensure_model_ready(
        model_id=model_id,
        kind="kandinsky_imagesr",
        model_path=dit_file if not mgr.settings.endpoint_url else Path(DEFAULT_KANDINSKY_IMAGESR_MODEL_ID),
        options={"precision": resolved_prec, "vae_path": str(vae_file)},
        estimated_footprint_mib=4.5 * 1024.0 if resolved_prec == "int8" else 6.0 * 1024.0,
        free_gpu=free_gpu,
        progress=report or (lambda _m: None),
        require_triton=False,
    )
    with _STATE_LOCK:
        _LAST_RUNTIME = runtime
        _LOADED_MODELS.add(model_id)

    if report is not None:
        report(
            f"Upscaling {len(req_images)} image(s) with Kandinsky ImageSR 2.0 Flash "
            f"({resolved_prec.upper()} · {scale:g}× · h3-serve)…"
        )
    resp = mgr.post_json(
        "/v1/vision/upscale",
        {"model": model_id, "scale": float(scale), "creativity": float(creativity), "images": req_images},
        timeout=runtime.generation_timeout,
    )
    if int(resp.status_code) >= 400:
        raise H3Error(f"h3-serve Kandinsky ImageSR failed (HTTP {resp.status_code}): {resp.text[:400]}")

    body = resp.json()
    out_images = body.get("images") or []
    if len(out_images) != len(keys):
        raise H3Error(f"h3-serve Kandinsky ImageSR returned {len(out_images)} images for {len(keys)} inputs.")
    out: dict[str, Path] = {}
    for slot_key, entry in zip(keys, out_images):
        out_path = dest_root / f"{token}_{slot_key}.png"
        out_path.write_bytes(base64.b64decode(entry["png_base64"]))
        out[slot_key] = out_path
    persist_caches()
    return out


upscale_images_via_h3_serve = upscale_images
