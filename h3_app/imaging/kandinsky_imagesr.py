"""Unified `h3-serve` client and weight layout for Kandinsky ImageSR 2.0 (4B & Flash 2B) without ComfyUI.

Runs through the shared single-process `h3-serve` daemon (`POST /v1/vision/upscale`) so switching
between ImageSR, ASR, TTS, and SVG vectorization reuses a single CUDA context with `<0.5s`
pinned-RAM `/sleep` and `/wake_up`. Weights are stored under `<comfy_dir>/models` using the
same filenames as ComfyUI Studio (`diffusion_models/Kandinsky-ImageSR-2.0-*.safetensors`,
`diffusion_models/kandinsky_imagesr_2.0_*.safetensors`, and `vae/ae.safetensors`).
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Sequence
import math
import os
from pathlib import Path
import shutil
import subprocess
import threading
import uuid

from h3_app.errors import H3Error
from h3_app.workers.resident import RequestFailed
from h3_gpu import CPU_ONLY_MESSAGE, supports_local_gpu

LABEL = "Kandinsky ImageSR 2.0 Flash"
FAMILY = "kandinsky_imagesr_flash"
LOAD_HEADROOM_MIB = 7 * 1024

DIT_VARIANTS: dict[str, tuple[str, str, str, str]] = {
    "int8": (
        "kandinskylab/Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot",
        "b20680de1a5f756a0fa0c4f25683c656460263e2",
        "Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors",
        "Kandinsky-ImageSR-2.0-Flash-INT8-ConvRot.safetensors",
    ),
    "w4a8": (
        "kandinskylab/Kandinsky-ImageSR-2.0-Flash-W4A8-ConvRot",
        "1bea89bfd72162d39cb245c4d8bedba689372b71",
        "Kandinsky-ImageSR-2.0-Flash-W4A8-ConvRot.safetensors",
        "Kandinsky-ImageSR-2.0-Flash-W4A8-ConvRot.safetensors",
    ),
    "bf16": (
        "kandinskylab/Kandinsky-ImageSR-2.0-Flash",
        "18fa6a871d88c80bc02c92cfe36e8d8eaf98bff6",
        "transformer/diffusion_pytorch_model.safetensors",
        "kandinsky_imagesr_2.0_flash_bf16.safetensors",
    ),
    "4b_int8": (
        "kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot",
        "5e70a96166b13154cad9f773d1fc3d66a27f3946",
        "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors",
        "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors",
    ),
    "4b_w4a8": (
        "kandinskylab/Kandinsky-ImageSR-2.0-W4A8-ConvRot",
        "466774f4f160b1f1691599c878aa9bec888e33de",
        "Kandinsky-ImageSR-2.0-W4A8-ConvRot.safetensors",
        "Kandinsky-ImageSR-2.0-W4A8-ConvRot.safetensors",
    ),
    "4b_bf16": (
        "kandinskylab/Kandinsky-ImageSR-2.0",
        "124c46dec91d01085e2f13cb791bb8ca04ff5722",
        "transformer/diffusion_pytorch_model.safetensors",
        "kandinsky_imagesr_2.0_bf16.safetensors",
    ),
}
DIT_KEY_TO_PRECISION: dict[str, str] = {
    "kandinsky_imagesr_flash_int8": "int8",
    "kandinsky_imagesr_flash_w4a8": "w4a8",
    "kandinsky_imagesr_flash_bf16": "bf16",
    "kandinsky_imagesr_int8": "4b_int8",
    "kandinsky_imagesr_w4a8": "4b_w4a8",
    "kandinsky_imagesr_dit": "4b_bf16",
}
DEFAULT_PRECISION = "int8"


def is_4b_variant(precision: str | None) -> bool:
    return normalize_precision(precision).startswith("4b_")


def variant_requires_comfy_kitchen(precision: str | None) -> bool:
    prec = normalize_precision(precision)
    return "int8" in prec or "w4a8" in prec


def variant_footprint_mib(precision: str | None) -> float:
    prec = normalize_precision(precision)
    return {
        "int8": 4.5 * 1024.0,
        "w4a8": 3.2 * 1024.0,
        "bf16": 6.0 * 1024.0,
        "4b_int8": 5.5 * 1024.0,
        "4b_w4a8": 3.8 * 1024.0,
        "4b_bf16": 9.5 * 1024.0,
    }[prec]


def variant_label(precision: str | None) -> str:
    prec = normalize_precision(precision)
    if prec.startswith("4b_"):
        return f"Kandinsky ImageSR 2.0 (4B {prec[3:].upper()})"
    return f"Kandinsky ImageSR 2.0 Flash (2B {prec.upper()})"

VAE_REPO = "Comfy-Org/Lumina-Image-2"
VAE_REVISION = "5b072540ef86570fecb8249c505f23d5bdeb88cd"
VAE_REMOTE_FILE = "split_files/vae/ae.safetensors"
VAE_LOCAL_NAME = "ae.safetensors"

BAKED_TIMESTEPS: tuple[float, ...] = (
    0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1,
    0.118, 0.134, 0.15, 0.17, 0.18, 0.1885, 0.207, 0.21, 0.2255, 0.244,
    0.27, 0.278, 0.3, 0.312, 0.346, 0.38,
)

IMAGESR_CREATIVITY: dict[int, tuple[float, ...]] = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.3),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}

__all__ = [
    "BAKED_TIMESTEPS",
    "DEFAULT_PRECISION",
    "DIT_KEY_TO_PRECISION",
    "DIT_VARIANTS",
    "FAMILY",
    "IMAGESR_CREATIVITY",
    "LABEL",
    "RequestFailed",
    "VAE_LOCAL_NAME",
    "VAE_REMOTE_FILE",
    "VAE_REPO",
    "VAE_REVISION",
    "compute_sigma",
    "dit_path",
    "download",
    "is_4b_variant",
    "loaded_models",
    "log_dir",
    "models_dir",
    "normalize_precision",
    "release_for_job",
    "stop",
    "upscale_images",
    "upscale_images_via_h3_serve",
    "vae_path",
    "variant_footprint_mib",
    "variant_label",
    "variant_requires_comfy_kitchen",
    "weights_ready",
]

_STATE_LOCK = threading.Lock()
_LOADED_MODELS: set[str] = set()
_LAST_RUNTIME = None


def normalize_precision(precision: str | None) -> str:
    clean = str(precision or DEFAULT_PRECISION).strip().lower()
    return clean if clean in DIT_VARIANTS else DEFAULT_PRECISION


def dit_path(models_dir: Path, precision: str = DEFAULT_PRECISION) -> Path:
    _, _, _, local_name = DIT_VARIANTS[normalize_precision(precision)]
    return Path(models_dir) / "diffusion_models" / local_name


def vae_path(models_dir: Path) -> Path:
    return Path(models_dir) / "vae" / VAE_LOCAL_NAME


def weights_ready(models_dir: Path, precision: str = DEFAULT_PRECISION) -> bool:
    dit = dit_path(models_dir, precision)
    vae = vae_path(models_dir)
    return dit.is_file() and dit.stat().st_size > 1_000_000 and vae.is_file() and vae.stat().st_size > 1_000_000


def compute_sigma(scale: float, creativity: float) -> float:
    """Exact ``KandinskyImageSRScheduler`` single-step starting sigma."""
    s = min(max(float(scale), 1.0), 4.0)
    c = min(max(float(creativity), 0.0), 8.0)
    low = 1 if s < 2.0 else 2
    blend = math.log2(s / low)
    levels = [a + (b - a) * blend for a, b in zip(IMAGESR_CREATIVITY[low], IMAGESR_CREATIVITY[low * 2])]
    idx = min(int(c), len(levels) - 2)
    return float(levels[idx] + (levels[idx + 1] - levels[idx]) * (c - idx))


def download(models_dir: str, precision: str = DEFAULT_PRECISION) -> None:
    """Download Kandinsky ImageSR 2.0 Flash DiT (INT8 ConvRot or BF16) and FLUX.1 VAE into ``models_dir``."""
    from huggingface_hub import hf_hub_download

    prec = normalize_precision(precision)
    dit_repo, dit_rev, dit_remote, _ = DIT_VARIANTS[prec]
    root = Path(models_dir)
    targets = (
        (dit_repo, dit_rev, dit_remote, dit_path(root, prec)),
        (VAE_REPO, VAE_REVISION, VAE_REMOTE_FILE, vae_path(root)),
    )
    for repo_id, revision, filename, dest in targets:
        if dest.is_file() and dest.stat().st_size > 1_000_000:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        cached = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)
        tmp = dest.with_name(dest.name + ".part")
        try:
            shutil.copyfile(cached, tmp)
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    if not weights_ready(root, prec):
        raise RuntimeError(f"Kandinsky ImageSR 2.0 Flash ({prec}) download finished without required model files.")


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
    if resolved_prec not in DIT_VARIANTS:
        raise H3Error(
            f"Unsupported Kandinsky ImageSR 2.0 Flash precision: {precision!r}. "
            f"Choose one of: {', '.join(sorted(DIT_VARIANTS))}."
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
    if weights_ready(models, precision):
        return
    if report is not None:
        report(f"Downloading {variant_label(precision)} + FLUX.1 VAE weights…")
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
        download(str(models), precision)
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
        if variant_requires_comfy_kitchen(resolved_prec):
            python = resolve_h3_serve_python(
                Path(runtime.script_dir),
                mgr.settings.data_dir,
                report=report or (lambda _m: None),
            )
            if not _has_comfy_kitchen(python):
                raise H3Error(
                    f"{variant_label(resolved_prec)} ConvRot requires comfy-kitchen in the h3-serve environment. "
                    "Install comfy-kitchen or select a BF16 variant."
                )
        _ensure_weights(runtime, precision=resolved_prec, hf_token=hf_token, report=report)
    return resolved_prec


def upscale_images(
    items: Sequence[tuple[str, str | Path]],
    *,
    scale: float = 2.0,
    creativity: float = 4.0,
    precision: str = DEFAULT_PRECISION,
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

    DEFAULT_KANDINSKY_IMAGESR_MODEL_ID = "kandinskylab/Kandinsky-ImageSR-2.0-Flash"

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

    base_model_id = (
        "kandinskylab/Kandinsky-ImageSR-2.0"
        if is_4b_variant(resolved_prec)
        else "kandinskylab/Kandinsky-ImageSR-2.0-Flash"
    )
    models = models_dir(runtime)
    dit_file = dit_path(models, resolved_prec)
    vae_file = vae_path(models)
    model_id = f"{base_model_id}:{resolved_prec}"
    mgr.ensure_model_ready(
        model_id=model_id,
        kind="kandinsky_imagesr",
        model_path=dit_file if not mgr.settings.endpoint_url else Path(base_model_id),
        options={"precision": resolved_prec, "vae_path": str(vae_file)},
        estimated_footprint_mib=variant_footprint_mib(resolved_prec),
        free_gpu=free_gpu,
        progress=report or (lambda _m: None),
        require_triton=False,
    )
    with _STATE_LOCK:
        _LAST_RUNTIME = runtime
        _LOADED_MODELS.add(model_id)

    if report is not None:
        report(
            f"Upscaling {len(req_images)} image(s) with {variant_label(resolved_prec)} "
            f"({scale:g}× · h3-serve)…"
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
