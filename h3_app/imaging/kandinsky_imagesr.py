"""Resident local-GPU worker manager for Kandinsky ImageSR 2.0 Flash (2B) without ComfyUI.

Reuses the isolated CUDA environment from :mod:`h3_app.audio_tools` (``h3/audio-tools-venv``)
so no extra virtualenv is needed. Weights are stored under ``<comfy_dir>/models`` using the
same filenames as ComfyUI Studio (``diffusion_models/kandinsky_imagesr_2.0_flash_bf16.safetensors``
and ``vae/ae.safetensors``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import os
from pathlib import Path
import time
import uuid

from h3_app import audio_tools
from h3_app.errors import H3Error
from h3_app.imaging import kandinsky_imagesr_worker as layout
from h3_app.workers import env as worker_env
from h3_app.workers.resident import RequestFailed, ResidentWorker as _ResidentWorker, WorkerSlot
from h3_gpu import CPU_ONLY_MESSAGE, supports_local_gpu

LABEL = "Kandinsky ImageSR 2.0 Flash"
FAMILY = "kandinsky_imagesr_flash"
# 2B BF16 DiT (~4.0 GB) + FLUX.1 VAE (~0.35 GB) + tiled activations headroom.
LOAD_HEADROOM_MIB = 7 * 1024
WORKER = Path(__file__).with_name("kandinsky_imagesr_worker.py")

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


def log_dir(runtime) -> Path:
    path = Path(os.getenv("H3_KANDINSKY_FLASH_LOG_DIR") or runtime.output_dir / "kandinsky_flash")
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir(runtime) -> Path:
    return (runtime.comfy_dir / "models").resolve()


class ResidentWorker(_ResidentWorker):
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
    """Exit the resident worker and release all of its VRAM."""
    return _SLOT.stop()


def loaded_models() -> set[str]:
    with _SLOT.lock:
        worker = _SLOT.running()
        return set(worker.loaded) if worker is not None else set()


def release_for_job(family: str) -> None:
    if family != FAMILY:
        stop()


def _has_comfy_kitchen(python: Path) -> bool:
    import subprocess

    try:
        res = subprocess.run(
            [str(python), "-c", "import comfy_kitchen"],
            capture_output=True,
            timeout=15,
        )
        return res.returncode == 0
    except Exception:
        return False


def _ensure_weights(
    runtime, python: Path, log: Path, *, precision: str, hf_token: str | None = None, report=None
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
    env = {"HF_XET_HIGH_PERFORMANCE": "1", **({"HF_TOKEN": token} if token else {})}
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        env[key] = "0"
    worker_env.run_process(
        [str(python), str(WORKER), "download", str(models), precision],
        log,
        timeout=runtime.generation_timeout,
        env=env,
        label=f"{LABEL} download",
    )
    from h3_app.gpu_runtime import persist_caches

    persist_caches()


def _worker_for(
    runtime, *, precision: str, free_gpu, hf_token: str | None = None, report=None
) -> tuple[ResidentWorker, str]:
    from h3_app.gpu_runtime import make_vram_room

    resolved_prec = str(precision or "").strip().lower()
    if resolved_prec not in layout.DIT_VARIANTS:
        raise H3Error(
            f"Unsupported Kandinsky ImageSR 2.0 Flash precision: {precision!r}. "
            f"Choose one of: {', '.join(sorted(layout.DIT_VARIANTS))}."
        )

    logs = log_dir(runtime)
    worker = _SLOT.running()
    if worker is None:
        setup_log = logs / f"setup_{time.strftime('%Y%m%d-%H%M%S')}.log"
        if report is not None:
            report("Preparing local CUDA environment for Kandinsky ImageSR 2.0 Flash…")
        python = audio_tools.prepare(runtime, setup_log)
        if resolved_prec == "int8" and not _has_comfy_kitchen(python):
            raise H3Error(
                "Kandinsky ImageSR 2.0 Flash INT8 ConvRot requires comfy-kitchen in h3/audio-tools-venv. "
                "Install comfy-kitchen or select Flash 2B BF16."
            )
        _ensure_weights(runtime, python, setup_log, precision=resolved_prec, hf_token=hf_token, report=report)
        _SLOT.stop()
        make_vram_room(LOAD_HEADROOM_MIB, free_gpu, keep_worker=FAMILY)
        _SLOT.worker = ResidentWorker(
            python,
            models_dir(runtime),
            logs / f"worker_{time.strftime('%Y%m%d-%H%M%S')}.log",
        )
    else:
        if resolved_prec == "int8" and not _has_comfy_kitchen(worker.python):
            raise H3Error(
                "Kandinsky ImageSR 2.0 Flash INT8 ConvRot requires comfy-kitchen in h3/audio-tools-venv. "
                "Install comfy-kitchen or select Flash 2B BF16."
            )
        _ensure_weights(runtime, worker.python, worker.log_path, precision=resolved_prec, hf_token=hf_token, report=report)
    return _SLOT.worker, resolved_prec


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
    """Upscale one or more ``(slot_key, source_path)`` images with Kandinsky ImageSR 2.0 Flash."""
    if not supports_local_gpu("kandinsky_imagesr_flash"):
        raise H3Error(CPU_ONLY_MESSAGE)
    if not items:
        raise H3Error("Select at least one image to upscale.")

    from h3_app.gpu_runtime import persist_caches, register_local_gpu_worker
    from h3_app.jobs import JOBS

    register_local_gpu_worker(FAMILY, stop)
    JOBS.add_gpu_claim_hook(release_for_job)

    dest_root = Path(output_dir) if output_dir is not None else (Path(runtime.output_dir) / "kandinsky_flash_out")
    dest_root.mkdir(parents=True, exist_ok=True)
    token = output_token or uuid.uuid4().hex
    payload_items = []
    expected: dict[str, Path] = {}
    for slot_key, src in items:
        src_path = Path(src).resolve()
        if not src_path.is_file():
            raise H3Error(f"Source image not found: {src_path}")
        out_path = dest_root / f"{token}_{slot_key}.png"
        payload_items.append({
            "key": slot_key,
            "source": str(src_path),
            "output": str(out_path.resolve()),
            "scale": float(scale),
            "creativity": float(creativity),
        })
        expected[slot_key] = out_path

    out: dict[str, Path] = {}
    total = len(payload_items)
    with _SLOT.lock:
        worker, resolved_prec = _worker_for(
            runtime, precision=precision, free_gpu=free_gpu, hf_token=hf_token, report=report
        )
        for idx, item in enumerate(payload_items, 1):
            if report is not None:
                report(
                    f"Upscaling {idx}/{total} ({item['key']}) with Kandinsky ImageSR 2.0 Flash "
                    f"({resolved_prec.upper()} · {scale:g}×)…"
                )
            reply = _SLOT.request(
                worker,
                {
                    "op": "upscale",
                    "precision": resolved_prec,
                    "scale": float(item["scale"]),
                    "creativity": float(item["creativity"]),
                    "source": item["source"],
                    "output": item["output"],
                },
                runtime.generation_timeout,
            )
            path = Path((reply or {}).get("output") or item["output"])
            if path.is_file():
                out[str(item["key"])] = path
    persist_caches()
    missing = [k for k in expected if k not in out]
    if missing:
        raise H3Error(f"Kandinsky ImageSR 2.0 Flash did not produce output for: {', '.join(missing)}")
    return out


def upscale_images_via_h3_serve(
    items: Sequence[tuple[str, str | Path]],
    *,
    scale: float = 2.0,
    creativity: float = 4.0,
    precision: str = layout.DEFAULT_PRECISION,
    runtime,
    free_gpu: Callable[[], object] | None = None,
    output_dir: Path | None = None,
    output_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> dict[str, Path]:
    """Upscale one or more `(slot_key, source_path)` images via unified `h3-serve` (`POST /v1/vision/upscale`)."""
    import base64
    from h3_app.gpu_runtime import persist_caches
    from h3_app.serve.client import shared_h3_serve
    from h3_app.serve.models.kandinsky_imagesr import DEFAULT_KANDINSKY_IMAGESR_MODEL_ID

    if not items:
        raise H3Error("Select at least one image to upscale.")

    resolved_prec = layout.normalize_precision(precision)
    models = models_dir(runtime)
    dit_file = layout.dit_path(models, resolved_prec)
    vae_file = layout.vae_path(models)

    mgr = shared_h3_serve(runtime)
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
