"""Single-GPU isolated worker client & checkpoint provisioning for Vidu S3."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping, Sequence

from h3_app import gpu_runtime
from h3_app.errors import H3Error
from h3_app.vidu_s3 import policy
from h3_app.workers import env as worker_env
from h3_app.workers.resident import RequestFailed, ResidentWorker, WorkerSlot
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only
from h3_requirements import (
    VIDU_S3_READY_MARKER as READY_MARKER,
    vidu_s3_fingerprint as fingerprint,
    vidu_s3_install_commands as install_commands,
)

LABEL = "Vidu S3"
FAMILY = "vidu_s3"
WORKER = Path(__file__).with_name("worker.py")
SETUP_TIMEOUT = 2400

_SLOT = WorkerSlot()


class ViduS3ResidentWorker(ResidentWorker):
    def __init__(self, python: Path, models: Path, log: Path):
        super().__init__(
            python,
            WORKER,
            models,
            log,
            label=LABEL,
            env={"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
        )


def log_dir(runtime) -> Path:
    path = Path(os.getenv("H3_VIDU_S3_LOG_DIR") or runtime.output_dir / "vidu_s3")
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir(runtime) -> Path:
    return (runtime.comfy_dir / "models").resolve()


def venv_dir(runtime) -> Path:
    return Path(os.getenv("H3_VIDU_S3_VENV") or runtime.script_dir / "h3" / "vidu-s3-venv")


def prepare(runtime, log: Path, *, report: Callable[[str], None] | None = None) -> Path:
    return worker_env.prepare_venv(
        venv_dir(runtime),
        log,
        name=LABEL,
        label=LABEL,
        fingerprint=fingerprint(),
        ready_marker=READY_MARKER,
        install_commands=install_commands,
        timeout=SETUP_TIMEOUT,
        report=report,
    )


def ensure_weights(
    runtime,
    python: Path,
    log: Path,
    *,
    task: str,
    variant: str = policy.DEFAULT_VARIANT,
    precision: str = policy.PRECISION_QUANTIZED,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> bool:
    """Download the requested Vidu S3 task/variant checkpoints once, online."""
    models = models_dir(runtime)
    if policy.weights_ready(models, task, variant, precision):
        return False
    if report is not None:
        report(f"Downloading Vidu S3 {task.title()} ({variant.title()}) weights…")
    env = {"HF_XET_HIGH_PERFORMANCE": "1", **({"HF_TOKEN": hf_token} if hf_token else {})}
    env["HF_HUB_OFFLINE"] = "0"
    env["TRANSFORMERS_OFFLINE"] = "0"
    worker_env.run_process(
        [str(python), str(WORKER), "download", str(models), task, variant, precision],
        log,
        timeout=runtime.generation_timeout,
        env=env,
        label=f"{LABEL} {task}-{variant} download",
        report=report,
    )
    gpu_runtime.persist_caches()
    return True


def ensure_vidu_s3_models_local(
    models_root: Path | str,
    task: str,
    variant: str = policy.DEFAULT_VARIANT,
    precision: str = policy.PRECISION_QUANTIZED,
    *,
    token: str | None = None,
    log: Callable[[str], None] | None = None,
) -> None:
    """CPU-safe Workshop downloader: fetches Vidu S3 checkpoints directly with huggingface_hub."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from h3_requirements import (
        VIDU_S3_HF_REPO,
        VIDU_S3_TEXT_ENCODER_REPO,
        VIDU_S3_VIDEO_VAE_FILE,
        VIDU_S3_VIDEO_VAE_REPO,
        VIDU_S3_WAV2VEC_REPO,
    )

    task = policy.normalize_task(task)
    variant = policy.normalize_variant(variant)
    root = Path(models_root)
    repo_root = policy.repo_dir(root)
    repo_root.mkdir(parents=True, exist_ok=True)
    backbone_sub = "bf16" if precision == policy.PRECISION_BF16 else "quantized"
    patterns = [
        f"{task}-{variant}/backbone/{backbone_sub}/*",
        f"refiner/{task}/quantized/*",
        "lightvae/decoder.safetensors",
        "lightvae/config.json",
    ]
    if task == policy.TASK_AVATAR:
        patterns.extend(("audio_vae/config.json", "audio_vae/model.safetensors"))
    if log:
        log(f"Downloading {VIDU_S3_HF_REPO} ({task}-{variant}/{backbone_sub})…")
    snapshot_download(VIDU_S3_HF_REPO, allow_patterns=patterns, local_dir=str(repo_root), token=token)

    te_dir = policy.text_encoder_dir(root)
    if not ((te_dir / "config.json").is_file() and policy.has_safetensors_bundle(te_dir)):
        if log:
            log(f"Downloading {VIDU_S3_TEXT_ENCODER_REPO}…")
        te_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            VIDU_S3_TEXT_ENCODER_REPO,
            allow_patterns=["*.json", "*.model", "model*.safetensors"],
            local_dir=str(te_dir),
            token=token,
        )

    vae_file = policy.video_vae_path(root)
    if not vae_file.is_file():
        if log:
            log(f"Downloading {VIDU_S3_VIDEO_VAE_REPO}/{VIDU_S3_VIDEO_VAE_FILE}…")
        vae_file.parent.mkdir(parents=True, exist_ok=True)
        hf_hub_download(VIDU_S3_VIDEO_VAE_REPO, VIDU_S3_VIDEO_VAE_FILE, local_dir=str(vae_file.parent), token=token)

    if task == policy.TASK_AVATAR:
        w2v_dir = policy.wav2vec_dir(root)
        if not ((w2v_dir / "config.json").is_file() and policy.has_safetensors_bundle(w2v_dir)):
            if log:
                log(f"Downloading {VIDU_S3_WAV2VEC_REPO}…")
            w2v_dir.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                VIDU_S3_WAV2VEC_REPO,
                allow_patterns=["config.json", "preprocessor_config.json", "model*.safetensors"],
                local_dir=str(w2v_dir),
                token=token,
            )


def stop() -> bool:
    return _SLOT.stop()


def loaded_models() -> set[str]:
    with _SLOT.lock:
        worker = _SLOT.running()
        return set(worker.loaded) if worker is not None else set()


def release_for_job(family: str) -> None:
    if family not in {FAMILY, "remake", "vidu_s3_avatar", "vidu_s3_editing"}:
        stop()


def _emit_console(message: str) -> None:
    if not message:
        return
    try:
        print(f"[{LABEL}] {message}", flush=True)
    except UnicodeEncodeError:
        encoding = sys.stdout.encoding or "ascii"
        safe = message.encode(encoding, errors="replace").decode(encoding)
        print(f"[{LABEL}] {safe}", flush=True)


def _run_worker_request(
    payload: dict[str, Any],
    *,
    task: str,
    variant: str,
    precision: str,
    runtime,
    free_gpu: Callable[[], object],
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
    headroom_mib: float | None = None,
) -> dict[str, Any]:
    if is_cpu_only():
        raise H3Error(CPU_ONLY_MESSAGE)
    from h3_app.jobs import JOBS

    def worker_progress(message: str) -> None:
        _emit_console(message)
        if report is not None:
            report(message)

    JOBS.add_gpu_claim_hook(release_for_job)
    gpu_runtime.register_local_gpu_worker("vidu_s3", stop, probe=_SLOT.state)
    with _SLOT.lock:
        logs = log_dir(runtime)
        setup_log = logs / f"setup_{time.strftime('%Y%m%d-%H%M%S')}.log"
        worker = _SLOT.running()
        python: Path | None = None
        if worker is None or not policy.weights_ready(models_dir(runtime), task, variant, precision):
            python = prepare(runtime, setup_log, report=worker_progress)
            ensure_weights(
                runtime,
                python,
                setup_log,
                task=task,
                variant=variant,
                precision=precision,
                hf_token=hf_token,
                report=worker_progress,
            )
        # Always reclaim ComfyUI / Drama 3 / Haru VRAM before running a staged Vidu S3 job.
        headroom = headroom_mib if headroom_mib is not None else policy.load_headroom_mib(task, variant)
        gpu_runtime.reclaim_vram(headroom, free_gpu, keep_worker="vidu_s3").require_capacity()
        if worker is None:
            assert python is not None
            worker_progress(f"Starting {LABEL} single-GPU worker…")
            _SLOT.worker = ViduS3ResidentWorker(
                python,
                models_dir(runtime),
                logs / f"worker_{time.strftime('%Y%m%d-%H%M%S')}.log",
            )
            worker = _SLOT.worker
        reply = _SLOT.request(worker, payload, runtime.generation_timeout, report=worker_progress)
    gpu_runtime.persist_caches()
    return reply


def run_editing(
    *,
    video_path: Path | str,
    output_path: Path | str,
    prompt: str = "",
    reference_images: Sequence[Path | str] = (),
    edit_timeline: Sequence[Mapping[str, Any]] | None = None,
    variant: str = policy.DEFAULT_VARIANT,
    precision: str | None = None,
    resolution: str = policy.DEFAULT_RESOLUTION,
    duration: float | None = None,
    seed: int = 42,
    keep_audio: bool = True,
    draft: bool = False,
    draft_latent_path: Path | str | None = None,
    patch_draft_latent_path: Path | str | None = None,
    patch_segment_index: int | None = None,
    runtime,
    free_gpu: Callable[[], object],
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run local single-GPU Vidu S3-Editing with either a single prompt or timed segments (0–2 refs each)."""
    variant = policy.normalize_variant(variant)
    resolved_precision = policy.normalize_precision(precision, variant=variant)
    resolution = policy.normalize_resolution(resolution)
    refs = [str(Path(p)) for p in reference_images if p][:policy.MAX_EDITING_REFERENCES]
    normalized_timeline = (
        policy.normalize_editing_timeline(edit_timeline, duration, fallback_references=refs)
        if edit_timeline
        else None
    )
    payload: dict[str, Any] = {
        "op": "editing",
        "video_path": str(video_path),
        "output_path": str(output_path),
        "prompt": str(prompt or (normalized_timeline[0]["prompt"] if normalized_timeline else "")),
        "reference_images": refs,
        "variant": variant,
        "precision": resolved_precision,
        "resolution": resolution,
        "duration": duration,
        "seed": int(seed),
        "keep_audio": bool(keep_audio),
        "draft": bool(draft),
    }
    if draft_latent_path:
        payload["draft_latent_path"] = str(draft_latent_path)
    if patch_draft_latent_path and patch_segment_index is not None:
        payload["patch_draft_latent_path"] = str(patch_draft_latent_path)
        payload["patch_segment_index"] = int(patch_segment_index)
    if normalized_timeline:
        payload["edit_timeline"] = normalized_timeline
    return _run_worker_request(
        payload,
        task=policy.TASK_EDITING,
        variant=variant,
        precision=resolved_precision,
        runtime=runtime,
        free_gpu=free_gpu,
        hf_token=hf_token,
        report=report,
    )


def refine_editing(
    *,
    draft_latent_path: Path | str,
    video_path: Path | str,
    output_path: Path | str,
    keep_audio: bool = True,
    audio_start: float = 0.0,
    seed: int | None = None,
    variant: str = policy.DEFAULT_VARIANT,
    runtime,
    free_gpu: Callable[[], object],
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run Stage 4 (2× HD Refiner + LightVAE) on a cached Vidu S3-Editing draft latent bundle."""
    variant = policy.normalize_variant(variant)
    resolved_precision = policy.normalize_precision("auto", variant=variant)
    payload: dict[str, Any] = {
        "op": "refine_editing",
        "draft_latent_path": str(draft_latent_path),
        "video_path": str(video_path),
        "output_path": str(output_path),
        "keep_audio": bool(keep_audio),
        "audio_start": float(audio_start or 0.0),
    }
    if seed is not None:
        payload["seed"] = int(seed)
    return _run_worker_request(
        payload,
        task=policy.TASK_EDITING,
        variant=variant,
        precision=resolved_precision,
        runtime=runtime,
        free_gpu=free_gpu,
        hf_token=hf_token,
        report=report,
        headroom_mib=policy.refiner_headroom_mib(policy.TASK_EDITING),
    )


def run_avatar(
    *,
    image_path: Path | str,
    audio_path: Path | str,
    output_path: Path | str,
    prompt_timeline: str | Sequence[dict[str, Any]],
    duration: float,
    reference_timeline: Sequence[dict[str, Any]] | None = None,
    mux_audio_path: Path | str | None = None,
    variant: str = policy.DEFAULT_VARIANT,
    precision: str | None = None,
    resolution: str = policy.DEFAULT_RESOLUTION,
    seed: int = 42,
    draft: bool = False,
    draft_latent_path: Path | str | None = None,
    save_checkpoints: bool = False,
    kv_checkpoint_dir: Path | str | None = None,
    resume_kv_path: Path | str | None = None,
    resume_draft_latent_path: Path | str | None = None,
    resume_from_kv_dir: Path | str | None = None,
    runtime,
    free_gpu: Callable[[], object],
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run local single-GPU Vidu S3-Avatar on a portrait + driving audio + timelines."""
    variant = policy.normalize_variant(variant)
    resolved_precision = policy.normalize_precision(precision, variant=variant)
    resolution = policy.normalize_resolution(resolution)
    resolved_duration = policy.normalize_avatar_duration(duration)
    normalized_prompts = policy.normalize_prompt_timeline(prompt_timeline, resolved_duration)
    normalized_refs = policy.normalize_reference_timeline(reference_timeline, resolved_duration)
    payload: dict[str, Any] = {
        "op": "avatar",
        "image_path": str(image_path),
        "audio_path": str(audio_path),
        "mux_audio_path": str(mux_audio_path) if mux_audio_path else None,
        "output_path": str(output_path),
        "prompt_timeline": normalized_prompts,
        "reference_timeline": normalized_refs,
        "duration": resolved_duration,
        "variant": variant,
        "precision": resolved_precision,
        "resolution": resolution,
        "seed": int(seed),
        "draft": bool(draft),
        "save_checkpoints": bool(save_checkpoints),
    }
    if draft_latent_path:
        payload["draft_latent_path"] = str(draft_latent_path)
    if kv_checkpoint_dir:
        payload["kv_checkpoint_dir"] = str(kv_checkpoint_dir)
    if resume_kv_path and resume_draft_latent_path:
        payload["resume_kv_path"] = str(resume_kv_path)
        payload["resume_draft_latent_path"] = str(resume_draft_latent_path)
        if resume_from_kv_dir:
            payload["resume_from_kv_dir"] = str(resume_from_kv_dir)
    return _run_worker_request(
        payload,
        task=policy.TASK_AVATAR,
        variant=variant,
        precision=resolved_precision,
        runtime=runtime,
        free_gpu=free_gpu,
        hf_token=hf_token,
        report=report,
    )


def refine_avatar(
    *,
    draft_latent_path: Path | str,
    output_path: Path | str,
    mux_audio_path: Path | str | None = None,
    seed: int | None = None,
    variant: str = policy.DEFAULT_VARIANT,
    runtime,
    free_gpu: Callable[[], object],
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run Stage 4 (2× HD Refiner + LightVAE) on a cached Vidu S3-Avatar draft latent bundle."""
    variant = policy.normalize_variant(variant)
    resolved_precision = policy.normalize_precision("auto", variant=variant)
    payload: dict[str, Any] = {
        "op": "refine_avatar",
        "draft_latent_path": str(draft_latent_path),
        "output_path": str(output_path),
        "mux_audio_path": str(mux_audio_path) if mux_audio_path else None,
    }
    if seed is not None:
        payload["seed"] = int(seed)
    return _run_worker_request(
        payload,
        task=policy.TASK_AVATAR,
        variant=variant,
        precision=resolved_precision,
        runtime=runtime,
        free_gpu=free_gpu,
        hf_token=hf_token,
        report=report,
        headroom_mib=policy.refiner_headroom_mib(policy.TASK_AVATAR),
    )


__all__ = [
    "FAMILY",
    "LABEL",
    "RequestFailed",
    "ViduS3ResidentWorker",
    "ensure_vidu_s3_models_local",
    "ensure_weights",
    "loaded_models",
    "log_dir",
    "models_dir",
    "prepare",
    "refine_avatar",
    "refine_editing",
    "release_for_job",
    "run_avatar",
    "run_editing",
    "stop",
    "venv_dir",
]
