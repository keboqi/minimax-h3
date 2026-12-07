"""Managed vLLM-Omni (`haru_vllm`) and GGUF (`haru_llama`) Haru dual-stem full-duplex serving."""

from __future__ import annotations

import atexit
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextvars
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import socket
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import requests
import websocket
import yaml

from h3_app import audio_tools, gpu_runtime
from h3_app.audio import pcm
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.jobs import JOBS, JobCancelled, check_cancelled
from h3_app.workers import env as worker_env
from h3_app.workers import vllm_omni as omni_worker
from h3_gpu import (
    CPU_ONLY_MESSAGE,
    HARU_DEFAULT_CONTEXT_TOKENS,
    LARGE_VRAM_PROFILES,
    clamp_haru_context_tokens,
    gpu_profile,
    haru_max_context_tokens,
    is_cpu_only,
    is_large_vram_gpu,
    normalize_haru_context_tokens,
)
from h3_requirements import (
    TORCH_INDEX,
    VLLM_OMNI_PYTHON,
    VLLM_OMNI_READY_MARKER,
    VLLM_OMNI_REF as _DEFAULT_VLLM_OMNI_REF,
    VLLM_OMNI_REPO,
    VLLM_OMNI_SMOKE,
    VLLM_OMNI_VERSION,
    vllm_omni_fingerprint,
    vllm_omni_install_commands,
    vllm_omni_ref,
)

from .schema import (
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_PARALLEL_SCENES,
    DEFAULT_SCENE_DURATION_S,
    DEFAULT_SERVING_BACKEND,
    FADE_MS,
    FRAME_SAMPLES,
    GUIDANCE_RANGE,
    MAX_PARALLEL_SCENES,
    MAX_PARALLEL_TAKES,
    MUTUAL_PAD_FRAMES,
    SAMPLE_RATE_NATIVE,
    SCENE_DURATION_RANGE_S,
    SERVING_BACKENDS,
    archive_current_scene_take,
    clamp,
    default_serving,
    resolve_project_file,
    resolve_scene_index,
    save_archived_scene_take,
)
from .speakers import (
    chain_reference_samples,
    check_language_mismatches,
    compile_continuation_cards,
    compile_scene_cards,
    compile_wrap_up_cards,
    load_mono_24k,
    resolve_preset_audio,
    rms,
)

HARU_DEFAULT_PORT = 8098
HARU_DEFAULT_MODEL = "higurashi-ai/Haru-122B-A10B-Preview-NVFP4"
HARU_STAGE_INIT_TIMEOUT_S = int(os.getenv("H3_PODCAST_HARU_STARTUP_TIMEOUT", "1800") or "1800")
HARU_COMPLETE_MARKER = ".h3-complete"

# Live dead-air stall guards inside the 7.5 Hz duplex tick loop (1 frame = 133.3 ms).
DEAD_AIR_STARTUP_ABORT_FRAMES = 45  # ~6.0 s of zero speech from either host from tick 0
DEAD_AIR_MID_ABORT_FRAMES = 60  # ~8.0 s of unbroken mutual silence mid-chapter

# Serializes the heavy 20s reference-audio prefill (`session.update` + frame 0) across
# concurrent parallel workers so Stage-0 is not slammed by 4-8 simultaneous prefills.
_HARU_PREFILL_LOCK = threading.Lock()

HARU_CHECKPOINTS: dict[str, tuple[str, str, float]] = {
    "nvfp4": ("higurashi-ai/Haru-122B-A10B-Preview-NVFP4", "haru_122b_nvfp4", 76.5),
    "4b": ("higurashi-ai/Haru-4B", "haru_4b", 10.0),
    "bf16": ("higurashi-ai/Haru-122B-A10B-Preview", "haru_122b", 244.0),
}


def haru_models_root(models_root: Path | None = None) -> Path:
    """Return the persistent directory holding pre-downloaded Haru checkpoints."""
    configured = os.getenv("H3_PODCAST_HARU_MODELS", "").strip()
    if configured:
        return Path(configured)
    base = Path(models_root) if models_root is not None else Path("models")
    return base / "haru_serving"


def resolve_haru_checkpoint_key(model_path_or_key: str | None = None) -> str | None:
    """Resolve a Haru checkpoint alias or HF repo ID to a `HARU_CHECKPOINTS` key."""
    raw = str(
        model_path_or_key if model_path_or_key is not None else os.getenv("H3_PODCAST_HARU_MODEL", HARU_DEFAULT_MODEL)
    ).strip()
    if not raw:
        return "nvfp4"
    low = raw.lower()
    if low in HARU_CHECKPOINTS:
        return low
    for key, (repo_id, _folder, _gb) in HARU_CHECKPOINTS.items():
        if low == repo_id.lower():
            return key
    return None


def haru_checkpoint_dir(model_path_or_key: str, models_root: Path | None = None) -> Path | None:
    """Map a Haru checkpoint key or HF repo ID to its persistent local directory."""
    raw = str(model_path_or_key or "").strip()
    if not raw:
        return None
    root = haru_models_root(models_root)
    key = resolve_haru_checkpoint_key(raw)
    if key is not None:
        return root / HARU_CHECKPOINTS[key][1]
    return None


def haru_checkpoint_ready(model_path_or_key: str, models_root: Path | None = None) -> bool:
    """True when a persistent Haru checkpoint directory completed download."""
    target = haru_checkpoint_dir(model_path_or_key, models_root)
    return bool(target is not None and (target / HARU_COMPLETE_MARKER).is_file())


def ensure_haru_checkpoint_local(
    checkpoint_key: str,
    models_root: Path,
    *,
    token: str | None = None,
    log: Callable[[str], None] = lambda _m: None,
    ram: bool = False,
) -> Path:
    """Download a Haru checkpoint into `<models_root>/haru_serving/<name>` on CPU or GPU.

    With ``ram=True`` (``h3_prepare``'s preload) and ``H3_RAM_MODELS_DIR`` set, it downloads
    into RAM behind a symlink while there is room, off the disk; an unfinished RAM download
    resumes there either way while the rest fits. See ``h3_models.ram_directory``.
    """
    from h3_models import hub_snapshot_bytes, ram_directory

    key = resolve_haru_checkpoint_key(checkpoint_key) or checkpoint_key
    repo_id, folder, download_gb = HARU_CHECKPOINTS[key]
    target = haru_models_root(models_root) / folder
    marker = target / HARU_COMPLETE_MARKER
    if marker.is_file():
        return target
    # run_h3.sh's background model preparation may be fetching the same checkpoint.
    target.parent.mkdir(parents=True, exist_ok=True)
    with worker_env.setup_lock(target.parent / f".{target.name}.lock"):
        if marker.is_file():
            return target
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        from huggingface_hub import snapshot_download

        size = hub_snapshot_bytes(repo_id, None, token) or int(download_gb * 1e9)
        with ram_directory(target, size, log=log, new=ram):
            target.mkdir(parents=True, exist_ok=True)
            log(f"[haru-serving] Downloading {repo_id} (~{download_gb:.0f} GB, first use only).")
            snapshot_download(
                repo_id=repo_id,
                local_dir=str(target),
                token=token or None,
            )
            marker.write_text(f"{repo_id}\n", encoding="utf-8")
    return target

HARU_VLLM_PYTHON = VLLM_OMNI_PYTHON
HARU_VLLM_VERSION = VLLM_OMNI_VERSION
HARU_VLLM_REF = os.getenv("H3_VLLM_OMNI_REF", _DEFAULT_VLLM_OMNI_REF)
HARU_VLLM_READY_MARKER = VLLM_OMNI_READY_MARKER
HARU_VLLM_SMOKE = VLLM_OMNI_SMOKE
HARU_SLEEP_STAGE_OVERRIDES = omni_worker.sleep_stage_overrides((0,))

MIN_SCENE_FRAMES = 75  # ~10.0 s absolute floor before checking natural wrap-up
GRACE_WRAP_UP_SECONDS = 18.0  # generous wrap-up grace past target_duration_s so closing exchanges aren't chopped
EARLY_LANDING_RATIO = 0.72  # allow clean stop from 72% onward once the final beat / closing cue has already landed
CLEAN_CUT_MIN_RATIO = 0.70  # minimum chapter ratio when rolling back to a bookmarked clean sentence boundary
WRAP_UP_MAX_SECONDS = 14.0  # bounded closing turn length for seamless wrap-up continuation
WRAP_UP_ANCHOR_SECONDS = 12.0  # faster anchor prefill for seamless closing turn (matches Live Studio hot-pivots)
WRAP_UP_CROSSFADE_MS = 30
# Long chapters (>95 s, e.g. 120–300 s) are split into ~60–75 s seamless crossfaded legs so Haru
# never wraps up prematurely at ~50 s or stalls into dead air waiting for a 180 s timer.
LONG_CHAPTER_LEG_THRESHOLD_S = 95
LONG_CHAPTER_TARGET_LEG_S = 75.0
EARLY_CLOSING_PAUSE_FRAMES = 15  # ~2.0 s silence after a completed closing beat -> clean stop instead of 8 s dead-air fail
NON_FINAL_LEG_PAUSE_FRAMES = 22  # ~2.9 s silence on a non-final leg -> hand off cleanly to the next continuation leg

HARD_MAX_SCENE_FRAMES = int(round((SCENE_DURATION_RANGE_S[1] + GRACE_WRAP_UP_SECONDS + 5.0) * SAMPLE_RATE_NATIVE / FRAME_SAMPLES))
PAD_RMS_THRESHOLD = 0.012  # VibeVoice codec room tone sits around 0.004–0.010
OPENING_EOP_BIAS = float(os.getenv("H3_PODCAST_HARU_EOP_BIAS", "0.25") or "0.25")
AUDIO_EVENT_TYPES = frozenset({"response.output_audio.delta", "response.audio.delta", "output_audio_frame"})
_TRANSCRIPT_EVENT_TYPES = frozenset({"response.output_audio_transcript.delta", "response.output_text.delta"})
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_STARTUP_POLL_SECONDS = 1.0


def select_deploy_config_name(model_path: str) -> str:
    """Pick the matching bundled `vllm_omni/deploy` preset for `Haru-122B-NVFP4`, `Haru-122B`, or `Haru-4B`."""
    low = str(model_path or "").lower()
    if "122b" in low and "nvfp4" in low:
        return "haru_122b_nvfp4"
    if "122b" in low:
        return "haru_122b"
    return "haru"


def _haru_vllm_env(venv: Path) -> dict[str, str]:
    env = worker_env.worker_env()
    env["PATH"] = str(Path(venv) / "bin") + os.pathsep + os.environ.get("PATH", "")
    env["VLLM_OMNI_TARGET_DEVICE"] = "cuda"
    env.update(worker_env.compiler_env(env))
    return env


def _haru_vllm_install_commands(venv: Path, uv: str | list[str] = "uv") -> list[list[str]]:
    ref = vllm_omni_ref(os.getenv("H3_VLLM_OMNI_REF", HARU_VLLM_REF))
    return vllm_omni_install_commands(venv, uv=uv, omni_ref=ref)


def prepare_haru_vllm_env(runtime: RuntimeConfig, log_path: Path, *, report: Callable[[str], None] = print) -> Path:
    """Ensure the shared vLLM-Omni (`vllm-omni-venv`) environment is installed and ready."""
    return _prepare_haru_vllm_venv(runtime, log_path, report=report)


def _prepare_haru_vllm_venv(runtime: RuntimeConfig, log_path: Path, *, report: Callable[[str], None]) -> Path:
    venv = omni_worker.shared_vllm_omni_venv(
        runtime.script_dir,
        primary_env="H3_PODCAST_HARU_VENV",
        fallback_env="H3_BREEZE_OMNI_VENV",
    )
    ref = vllm_omni_ref(os.getenv("H3_VLLM_OMNI_REF", HARU_VLLM_REF))
    worker_env.prepare_venv(
        venv,
        log_path,
        name="vllm_omni",
        label="vLLM-Omni (Breeze + Haru)",
        fingerprint=vllm_omni_fingerprint(omni_ref=ref),
        ready_marker=HARU_VLLM_READY_MARKER,
        install_commands=_haru_vllm_install_commands,
        timeout=2400,
        env=_haru_vllm_env(venv),
        report=report,
    )
    return venv


def _haru_model_weight_gib(model_path: str) -> float:
    """Estimated GPU weight footprint in GiB that Level-1 sleep offloads to CPU RAM."""
    key = resolve_haru_checkpoint_key(model_path)
    if key is not None and key in HARU_CHECKPOINTS:
        return float(HARU_CHECKPOINTS[key][2])
    low = str(model_path or "").lower()
    if "4b" in low:
        return 10.0
    if "122b" in low and "nvfp4" in low:
        return 76.5
    if "122b" in low:
        return 244.0
    return 16.0


def _can_sleep_in_host_ram(model_path: str) -> bool:
    """True when available host/container RAM can safely hold Level-1 offloaded Haru weights."""
    avail_gib = omni_worker.available_host_ram_gib()
    if avail_gib is None:
        return True
    weight_gib = _haru_model_weight_gib(model_path)
    required_gib = weight_gib + max(8.0, weight_gib * 0.12)
    return avail_gib >= required_gib


def current_gpu_total_gib() -> float | None:
    """Return total local GPU VRAM in GiB when available, else ``None``."""
    mem = gpu_runtime.gpu_memory()
    return round(mem[1] / 1024.0, 1) if mem else None


def current_gpu_max_context_tokens(*, gpu_total_gib: float | None = None) -> int:
    """Return the active GPU's maximum safe Haru ``max_model_len``."""
    total_gib = current_gpu_total_gib() if gpu_total_gib is None else gpu_total_gib
    return haru_max_context_tokens(gpu_total_gib=total_gib)


def effective_haru_max_model_len(
    requested: int | None = None,
    *,
    gpu_total_gib: float | None = None,
    remote: bool = False,
) -> int:
    """Resolve effective Haru ``max_model_len`` (peaked by local GPU unless targeting a remote URL)."""
    env_raw = os.getenv("H3_PODCAST_HARU_MAX_MODEL_LEN", "").strip()
    raw_val: Any = env_raw if env_raw else (requested if requested is not None else HARU_DEFAULT_CONTEXT_TOKENS)
    if remote:
        return normalize_haru_context_tokens(raw_val)
    total_gib = current_gpu_total_gib() if gpu_total_gib is None else gpu_total_gib
    return clamp_haru_context_tokens(raw_val, gpu_total_gib=total_gib, enforce_gpu_cap=True)


DEFAULT_HARU_KV_CACHE_GIB = 8.0
DEFAULT_HARU_KV_CACHE_BYTES = int(DEFAULT_HARU_KV_CACHE_GIB * (1024 ** 3))


def _env_kv_cache_bytes() -> int | None:
    env_kv_gib = os.getenv("H3_PODCAST_HARU_KV_CACHE_GIB", "").strip()
    if not env_kv_gib:
        return None
    try:
        gib_val = float(env_kv_gib)
        if gib_val >= 4.0:
            return int(round(gib_val * (1024 ** 3)))
    except ValueError:
        return None
    return None


def _kv_cache_bytes_for_gpu(
    gpu_total_gib: float | None,
    *,
    max_model_len: int | None = None,
) -> int | None:
    """Select an expanded KV-cache pool on high-VRAM GPUs while preserving stock 8 GiB on 96 GB cards."""
    env_bytes = _env_kv_cache_bytes()
    if env_bytes is not None:
        return env_bytes
    if gpu_total_gib is None:
        return None
    eff_ctx = int(max_model_len or HARU_DEFAULT_CONTEXT_TOKENS)
    if gpu_total_gib >= 220.0:
        return (48 if eff_ctx >= 262144 else 32) * (1024 ** 3)
    if gpu_total_gib >= 175.0:
        return (32 if eff_ctx >= 262144 else 24) * (1024 ** 3)
    if gpu_total_gib >= 130.0:
        return 24 * (1024 ** 3)
    return None


def _estimate_stage_gpu_memory_utilization(
    *,
    model_hint: str,
    kv_cache_bytes: int,
    gpu_total_gib: float | None,
    tensor_parallel_size: int = 1,
    orig_util: float | None = None,
) -> float | None:
    """Compute a realistic startup `gpu_memory_utilization` threshold when `kv_cache_memory_bytes` bounds KV cache.

    In vLLM v1, setting `kv_cache_memory_bytes` allocates only that fixed KV-cache pool (ignoring
    `gpu_memory_utilization` for KV sizing) and disables extensible KV auto-sizing, while
    `request_memory()` still verifies `free_memory >= total_memory * gpu_memory_utilization` at
    worker init (defaulting to 0.92 if omitted). Sizing `gpu_memory_utilization` to Haru's actual
    per-GPU footprint prevents large-VRAM GPUs (H200/B200/B300) from demanding 92-95% of VRAM to be
    free on startup.
    """
    if gpu_total_gib is None or gpu_total_gib <= 0:
        return None
    tp = max(1, int(tensor_parallel_size or 1))
    low = str(model_hint or "").lower()
    if "4b" in low or low in {"haru", "haru.yaml"}:
        weight_gib = 10.0
        overhead_gib = 3.0
    elif "122b" in low and "nvfp4" not in low:
        weight_gib = 244.0
        overhead_gib = 6.0
    else:
        weight_gib = 76.5
        overhead_gib = 6.0
    kv_gib = max(0.0, float(kv_cache_bytes) / float(1024 ** 3))
    needed_gib = (weight_gib / tp) + kv_gib + overhead_gib
    cap = min(0.92, float(orig_util)) if (orig_util is not None and 0 < orig_util <= 1.0) else 0.92
    return round(max(0.10, min(cap, needed_gib / float(gpu_total_gib))), 2)


def build_parallel_deploy_config(
    base_yaml: Path,
    target_yaml: Path,
    *,
    max_parallel_scenes: int = MAX_PARALLEL_SCENES,
    gpu_total_gib: float | None = None,
    max_model_len: int | None = None,
    model_path: str | None = None,
) -> Path:
    """Tune a bundled `vllm_omni` Haru deploy YAML for parallel sessions, context window, and bounded VRAM.

    Always sets an explicit `kv_cache_memory_bytes` pool (8 GiB on 96 GB GPUs, 24–48 GiB on
    `H200` / `B200` / `B300`) and sizes `gpu_memory_utilization` to Haru's actual per-GPU footprint
    so native presets (`haru_122b_nvfp4.yaml` / `haru_122b.yaml` with `gpu_memory_utilization: 0.95`)
    do not claim all GPU VRAM (e.g. ~170 GiB on a 180 GiB B200). On high-VRAM GPUs, also unlocks
    larger context windows (up to 128K on H200 and 256K on B200/B300) and reserves 2× CFG sequence
    slots so parallel duplex batches do not suffer KV/DeltaNet preemption or silent PAD stalls.
    """
    par = max(1, min(MAX_PARALLEL_SCENES, int(max_parallel_scenes)))
    env_max_len = os.getenv("H3_PODCAST_HARU_MAX_MODEL_LEN", "").strip()
    custom_max_len: int | None = None
    if env_max_len or max_model_len is not None:
        raw_ctx: Any = env_max_len if env_max_len else max_model_len
        custom_max_len = clamp_haru_context_tokens(raw_ctx, gpu_total_gib=gpu_total_gib, enforce_gpu_cap=True)

    env_kv_bytes = _env_kv_cache_bytes()
    custom_kv_bytes = _kv_cache_bytes_for_gpu(gpu_total_gib, max_model_len=custom_max_len)

    data = yaml.safe_load(Path(base_yaml).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return base_yaml

    stages = data.get("stages")
    has_unbounded_kv = isinstance(stages, list) and any(
        isinstance(stage, dict) and not stage.get("kv_cache_memory_bytes")
        for stage in stages
    )
    if par <= 1 and custom_max_len is None and custom_kv_bytes is None and not has_unbounded_kv:
        return base_yaml

    target_sessions = par * 2
    # On large-VRAM GPUs (H200/B200/B300), reserve 2× CFG slots per duplex session so Stage-0 schedules
    # conditional + unconditional passes in lockstep without splitting or preempting active streams.
    target_num_seqs = target_sessions * 2 if (gpu_total_gib is not None and gpu_total_gib >= 130.0) else target_sessions

    raised_context = False
    if isinstance(stages, list):
        for stage in stages:
            if not isinstance(stage, dict):
                continue
            orig_max_len = int(stage.get("max_model_len") or 0)
            if custom_max_len is not None and orig_max_len > 0 and custom_max_len > orig_max_len:
                raised_context = True

    duplex = data.setdefault("duplex_session", {})
    if isinstance(duplex, dict):
        orig_sessions = int(duplex.get("max_sessions") or 2)
        # Native vllm-omni 122B presets default to 96-128 concurrent 4K-8K sessions; cap oversized
        # session slots to our active concurrency so Mamba/GDN states and CUDA graphs stay bounded.
        cap_sessions = raised_context or orig_sessions > MAX_PARALLEL_SCENES * 2
        duplex["max_sessions"] = target_sessions if (cap_sessions and orig_sessions > target_sessions) else max(orig_sessions, target_sessions)

    model_hint = str(model_path or Path(base_yaml).stem)
    if isinstance(stages, list):
        for stage in stages:
            if not isinstance(stage, dict):
                continue
            orig_seqs = max(1, int(stage.get("max_num_seqs") or 2))
            cap_seqs = raised_context or orig_seqs > MAX_PARALLEL_SCENES * 2
            if cap_seqs and orig_seqs > target_num_seqs:
                stage["max_num_seqs"] = target_num_seqs
            elif target_num_seqs > orig_seqs:
                stage["max_num_seqs"] = target_num_seqs
            if custom_max_len is not None:
                stage["max_model_len"] = custom_max_len

            # Native vllm-omni haru_122b_nvfp4.yaml / haru_122b.yaml omit kv_cache_memory_bytes and
            # set gpu_memory_utilization=0.95/0.90, which makes vLLM pre-allocate ~95% of total VRAM
            # (e.g. ~170 GiB on a 180 GiB B200). Always write an explicit kv_cache_memory_bytes cap.
            orig_kv = int(stage.get("kv_cache_memory_bytes") or 0)
            if env_kv_bytes is not None:
                stage["kv_cache_memory_bytes"] = env_kv_bytes
            elif custom_kv_bytes is not None:
                stage["kv_cache_memory_bytes"] = max(orig_kv, custom_kv_bytes)
            elif orig_kv <= 0:
                stage["kv_cache_memory_bytes"] = DEFAULT_HARU_KV_CACHE_BYTES

            final_kv = int(stage.get("kv_cache_memory_bytes") or 0)
            if final_kv > 0:
                raw_util = stage.get("gpu_memory_utilization")
                orig_util = float(raw_util) if isinstance(raw_util, (int, float)) else None
                sized_util = _estimate_stage_gpu_memory_utilization(
                    model_hint=model_hint,
                    kv_cache_bytes=final_kv,
                    gpu_total_gib=gpu_total_gib,
                    tensor_parallel_size=int(stage.get("tensor_parallel_size") or 1),
                    orig_util=orig_util,
                )
                if sized_util is not None:
                    stage["gpu_memory_utilization"] = sized_util
                else:
                    stage.pop("gpu_memory_utilization", None)

    target_yaml = Path(target_yaml)
    target_yaml.parent.mkdir(parents=True, exist_ok=True)
    target_yaml.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return target_yaml


def _resolve_deploy_config_path(
    venv: Path,
    model_path: str,
    *,
    logs_dir: Path | None = None,
    max_model_len: int | None = None,
) -> Path:
    override = os.getenv("H3_PODCAST_HARU_DEPLOY_CONFIG", "").strip()
    if override:
        path = Path(override)
        if not path.is_file():
            raise H3Error(f"Custom Haru deploy config not found: {path}")
        return path
    deploy_name = select_deploy_config_name(model_path)
    python = str(venv / "bin" / "python")
    resolve_script = (
        "import pathlib, vllm_omni; "
        f"print(pathlib.Path(vllm_omni.__file__).resolve().parent / 'deploy' / {deploy_name + '.yaml'!r})"
    )
    try:
        out = subprocess.check_output(
            [python, "-c", resolve_script],
            env=_haru_vllm_env(venv),
            text=True,
            timeout=30,
        ).strip()
    except Exception as exc:
        raise H3Error(f"Could not resolve vllm_omni deploy config '{deploy_name}': {exc}") from exc
    path = Path(out)
    if not path.is_file():
        raise H3Error(f"vllm_omni deploy config not found at {path}")

    raw_max_par = os.getenv("H3_PODCAST_HARU_MAX_PARALLEL", str(MAX_PARALLEL_SCENES)).strip()
    try:
        max_par = max(1, min(MAX_PARALLEL_SCENES, int(raw_max_par)))
    except ValueError:
        max_par = MAX_PARALLEL_SCENES
    gpu_total_gib = current_gpu_total_gib()
    eff_ctx = effective_haru_max_model_len(max_model_len, gpu_total_gib=gpu_total_gib, remote=False)
    needs_tuning = (
        max_par > 1
        or deploy_name != "haru"
        or eff_ctx != HARU_DEFAULT_CONTEXT_TOKENS
        or (gpu_total_gib is not None and gpu_total_gib >= 130.0)
        or bool(os.getenv("H3_PODCAST_HARU_MAX_MODEL_LEN", "").strip())
        or bool(os.getenv("H3_PODCAST_HARU_KV_CACHE_GIB", "").strip())
    )
    if needs_tuning and logs_dir is not None:
        tier = f"_vram{int(gpu_total_gib)}g" if (gpu_total_gib is not None and gpu_total_gib >= 130.0) else ""
        ctx_tag = f"_ctx{eff_ctx}" if eff_ctx != HARU_DEFAULT_CONTEXT_TOKENS else ""
        tuned = logs_dir / f"{path.stem}_parallel{max_par}{tier}{ctx_tag}.yaml"
        return build_parallel_deploy_config(
            path,
            tuned,
            max_parallel_scenes=max_par,
            gpu_total_gib=gpu_total_gib,
            max_model_len=eff_ctx,
            model_path=model_path,
        )
    return path


def _ensure_haru_checkpoint(
    venv: Path,
    model_path: str,
    log_path: Path,
    *,
    models_root: Path | None = None,
    hf_token: str | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> str:
    """Resolve a pre-downloaded Haru checkpoint or download it before `vllm serve` starts."""
    from contextlib import nullcontext
    from h3_models import hub_snapshot_bytes, ram_directory

    if Path(model_path).is_dir():
        return str(Path(model_path).resolve())
    key = resolve_haru_checkpoint_key(model_path)
    repo_id = HARU_CHECKPOINTS[key][0] if key is not None else model_path
    persistent = haru_checkpoint_dir(repo_id, models_root)
    if persistent is not None:
        if persistent.is_symlink() and not persistent.exists():
            persistent.unlink()
        if (persistent / HARU_COMPLETE_MARKER).is_file():
            report(f"Using cached Haru checkpoint at {persistent}")
            return str(persistent.resolve())

    # Only redirect downloads to `local_dir` when `H3_PODCAST_HARU_MODELS` is explicitly
    # configured (e.g. Modal where `HF_HOME=/tmp/hf` is ephemeral), or when resuming a
    # partial background RAM-disk preload into `persistent`. On regular hosts, keep using
    # the standard HF Hub cache so existing cached checkpoints are never re-downloaded.
    use_persistent_dir = bool(os.getenv("H3_PODCAST_HARU_MODELS", "").strip()) and persistent is not None
    has_bg_activity = bool(
        persistent is not None
        and (persistent.is_symlink() or (persistent.parent / f".{persistent.name}.lock").exists())
    )

    def _run_download(use_local: bool) -> str:
        python = str(venv / "bin" / "python")
        with tempfile.NamedTemporaryFile(prefix="haru-snap-", suffix=".txt", delete=False) as tf:
            out_marker = Path(tf.name)
        try:
            env = _haru_vllm_env(venv)
            env["HF_XET_HIGH_PERFORMANCE"] = "1"
            env["HF_HUB_OFFLINE"] = "0"
            env["TRANSFORMERS_OFFLINE"] = "0"
            if hf_token:
                env["HF_TOKEN"] = hf_token
            if use_local and persistent is not None:
                persistent.mkdir(parents=True, exist_ok=True)
                marker_file = persistent / HARU_COMPLETE_MARKER
                script = (
                    "from pathlib import Path; "
                    "from huggingface_hub import snapshot_download; "
                    f"p = snapshot_download(repo_id={repo_id!r}, local_dir={str(persistent)!r}); "
                    f"Path({str(marker_file)!r}).write_text({repo_id!r} + '\\n', encoding='utf-8'); "
                    f"Path({str(out_marker)!r}).write_text(p, encoding='utf-8'); "
                    "print('Snapshot ready:', p, flush=True)"
                )
            else:
                script = (
                    "from pathlib import Path; "
                    "from huggingface_hub import snapshot_download; "
                    f"p = snapshot_download(repo_id={repo_id!r}); "
                    f"Path({str(out_marker)!r}).write_text(p, encoding='utf-8'); "
                    "print('Snapshot ready:', p, flush=True)"
                )
            label = repo_id.rsplit("/", 1)[-1] or "Haru"
            report(f"Downloading / verifying {label} checkpoint from Hugging Face…")
            worker_env.run_process(
                [python, "-c", script],
                log_path,
                timeout=3600,
                env=env,
                label=f"Haru download ({label})",
                report=report,
            )
            resolved = out_marker.read_text(encoding="utf-8").strip()
            if resolved and Path(resolved).is_dir():
                return resolved
            return repo_id
        finally:
            out_marker.unlink(missing_ok=True)

    if persistent is not None and (use_persistent_dir or has_bg_activity):
        persistent.parent.mkdir(parents=True, exist_ok=True)
        with worker_env.setup_lock(persistent.parent / f".{persistent.name}.lock"):
            if persistent.is_symlink() and not persistent.exists():
                persistent.unlink()
            if (persistent / HARU_COMPLETE_MARKER).is_file():
                report(f"Using cached Haru checkpoint at {persistent}")
                return str(persistent.resolve())
            resuming_ram = persistent.is_symlink()
            if resuming_ram and key is not None:
                download_gb = HARU_CHECKPOINTS[key][2]
                size = hub_snapshot_bytes(repo_id, None, hf_token) or int(download_gb * 1e9)
                ram_ctx = ram_directory(persistent, size, log=report, new=False)
            else:
                ram_ctx = nullcontext()
            with ram_ctx:
                return _run_download(use_persistent_dir or resuming_ram)

    return _run_download(False)


def _vllm_serve_command(
    vllm_bin: str | Path,
    model_path: str,
    deploy_yaml: str | Path,
    port: int,
    *,
    stage_init_timeout: int = HARU_STAGE_INIT_TIMEOUT_S,
    enable_sleep_mode: bool = False,
) -> list[str]:
    timeout = max(300, int(stage_init_timeout))
    cmd = [
        str(vllm_bin),
        "serve",
        str(model_path),
        "--omni",
        "--deploy-config",
        str(deploy_yaml),
        "--stage-init-timeout",
        str(timeout),
        "--init-timeout",
        str(timeout),
        "--host",
        "127.0.0.1",
        "--port",
        str(int(port)),
    ]
    if enable_sleep_mode:
        cmd.extend(["--stage-overrides", HARU_SLEEP_STAGE_OVERRIDES])
    return cmd


COEXISTING_FAMILIES = frozenset({"podcast_render", "podcast_haru"})


@dataclass(frozen=True)
class HaruServerConfig:
    backend: str = DEFAULT_SERVING_BACKEND  # "haru_vllm" | "haru_llama"
    endpoint_url: str = ""
    port: int = HARU_DEFAULT_PORT
    model_path: str = HARU_DEFAULT_MODEL
    sleep_mode: str = "auto"
    max_model_len: int = HARU_DEFAULT_CONTEXT_TOKENS

    @classmethod
    def from_project(cls, project: dict[str, Any]) -> "HaruServerConfig":
        base = default_serving()
        serving = project.get("serving") if isinstance(project.get("serving"), dict) else {}
        backend = str(serving.get("backend") or base["backend"]).strip()
        if backend not in SERVING_BACKENDS:
            backend = DEFAULT_SERVING_BACKEND
        endpoint_url = str(serving.get("endpoint_url") or base["endpoint_url"]).strip()
        raw_ctx = serving.get("max_model_len")
        ctx_tokens = effective_haru_max_model_len(
            raw_ctx if raw_ctx is not None else base["max_model_len"],
            remote=bool(endpoint_url),
        )
        return cls(
            backend=backend,
            endpoint_url=endpoint_url,
            port=int(serving.get("port") or base["port"]),
            model_path=str(serving.get("model_path") or base["model_path"]).strip(),
            sleep_mode="off" if str(serving.get("sleep_mode") or base["sleep_mode"]).lower() == "off" else "auto",
            max_model_len=ctx_tokens,
        )

    @property
    def base_url(self) -> str:
        if self.endpoint_url:
            return self.endpoint_url.rstrip("/")
        return f"http://127.0.0.1:{self.port}"

    @property
    def realtime_ws_urls(self) -> tuple[str, ...]:
        parsed = urlsplit(self.base_url)
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        root = urlunsplit((ws_scheme, parsed.netloc, "", "", ""))
        if self.backend == "haru_vllm":
            return (f"{root}/v1/realtime?duplex=1", f"{root}/v1/realtime")
        return (f"{root}/ws/full_duplex", f"{root}/v1/realtime?duplex=1", f"{root}/v1/realtime")


class ManagedHaruServer:
    """Manages local `vllm serve ... --omni --deploy-config ...` (`haru_vllm`) or connects to a remote endpoint."""

    def __init__(self, runtime: RuntimeConfig, config: HaruServerConfig):
        self.runtime = runtime
        self.config = config
        self.process: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self._log = None
        self._lock = threading.RLock()
        self.sleeping = False
        self._sleep_enabled = False

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def healthy(self, timeout: float = 2.0) -> bool:
        for path in ("/health", "/v1/models"):
            try:
                resp = requests.get(f"{self.config.base_url}{path}", timeout=timeout)
                if resp.status_code == 200:
                    return True
            except requests.RequestException:
                continue
        return False

    def last_log_line(self) -> str:
        """The latest meaningful server log line (ANSI-stripped), matching Drama 3 startup progress."""
        try:
            with self.log_path.open("rb") as stream:  # type: ignore[union-attr]
                end = stream.seek(0, os.SEEK_END)
                stream.seek(max(0, end - 8192))
                tail = stream.read().decode("utf-8", errors="replace")
        except (OSError, AttributeError):
            return ""
        lines = [_ANSI_RE.sub("", line).strip() for line in re.split(r"[\r\n]+", tail)]
        lines = [line for line in lines if line]
        return lines[-1][-180:] if lines else ""

    def log_tail(self, lines: int = 25) -> str:
        try:
            text = _ANSI_RE.sub("", self.log_path.read_text(encoding="utf-8", errors="replace")) if self.log_path else ""
            cleaned = [ln for ln in re.split(r"[\r\n]+", text) if ln.strip()]
            return "\n".join(cleaned[-lines:]) or "(empty log)"
        except OSError:
            return "(no log)"

    def startup_error_excerpt(self, lines: int = 60) -> str:
        """Return the EngineCore/WorkerProc root-cause traceback when present, otherwise the last ``lines`` of the log."""
        try:
            text = _ANSI_RE.sub("", self.log_path.read_text(encoding="utf-8", errors="replace")) if self.log_path else ""
            cleaned = [ln for ln in re.split(r"[\r\n]+", text) if ln.strip()]
        except OSError:
            return "(no log)"
        if not cleaned:
            return "(empty log)"
        markers = (
            "WorkerProc hit an exception",
            "StageEngineCoreProc failed to start",
            "EngineCore failed to start",
            "EngineCore encountered a fatal error",
        )
        for idx, line in enumerate(cleaned):
            if any(m in line for m in markers):
                end = min(len(cleaned), idx + lines)
                return "\n".join(cleaned[idx:end])
        return "\n".join(cleaned[-lines:])

    def ensure_ready(
        self,
        free_gpu: Callable[[], None],
        *,
        hf_token: str | None = None,
        report: Callable[[str], None] = lambda _m: None,
        evict_others: bool = True,
    ) -> None:
        """Ensure the configured Haru server is warm and reachable, evicting other GPU workers first."""
        if is_cpu_only() and not self.config.endpoint_url:
            raise H3Error(CPU_ONLY_MESSAGE)

        if self.sleeping:
            if self.running() or self.config.endpoint_url:
                if self.wake(report=report):
                    return
                if self.config.endpoint_url:
                    raise H3Error(f"Could not wake Haru server at {self.config.base_url}.")
                print("[podcast:haru] Stopping unresponsive sleeping haru_vllm before restart", flush=True)
                self.stop()
            else:
                self.sleeping = False

        if self.healthy():
            self.sleeping = False
            return

        if self.config.endpoint_url or self.config.backend != "haru_vllm":
            raise H3Error(
                f"Haru {self.config.backend} server is not reachable at {self.config.base_url}. "
                "Start the server (or switch to managed haru_vllm on Linux) and retry."
            )

        # Managed local vLLM-Omni (`haru_vllm`) launch on Linux/Colab.
        with self._lock:
            if self.healthy():
                return
            if os.name != "posix":
                raise H3Error(
                    f"Managed local haru_vllm requires Linux; configure a remote haru_vllm / haru_llama URL "
                    f"(currently {self.config.base_url}) to render from this host."
                )

            if evict_others:
                report("Freeing VRAM from ComfyUI, Voice Design, Drama 3, and Breeze-TTS-2 before loading Haru")
                free_gpu()
                audio_tools.stop()
                from h3_app.audio.serving import omni_client as breeze_omni
                from h3_app.drama3.serving import server as drama_server

                drama_server.release_all()
                breeze_omni.release_breeze_for_job("podcast_haru")

            logs_dir = (self.runtime.output_dir / "podcast_serving").resolve()
            logs_dir.mkdir(parents=True, exist_ok=True)
            setup_log = logs_dir / f"haru-vllm-setup-{time.strftime('%Y%m%d-%H%M%S')}.log"
            report("Preparing vLLM-Omni (haru_vllm) environment for Haru")
            venv = _prepare_haru_vllm_venv(self.runtime, setup_log, report=report)
            vllm_bin = venv / "bin" / "vllm"
            if not vllm_bin.is_file():
                raise H3Error(f"vLLM CLI not found at {vllm_bin}.")

            deploy_yaml = _resolve_deploy_config_path(
                venv,
                self.config.model_path,
                logs_dir=logs_dir,
                max_model_len=self.config.max_model_len,
            )
            download_log = logs_dir / f"haru-download-{time.strftime('%Y%m%d-%H%M%S')}.log"
            resolved_model = _ensure_haru_checkpoint(
                venv,
                self.config.model_path,
                download_log,
                models_root=self.runtime.comfy_dir / "models",
                hf_token=hf_token,
                report=report,
            )

            self.log_path = logs_dir / f"haru-vllm-{time.strftime('%Y%m%d-%H%M%S')}.log"
            self._log = self.log_path.open("ab", buffering=0)

            sleep_enabled = self.config.sleep_mode == "auto" and _can_sleep_in_host_ram(self.config.model_path)
            if self.config.sleep_mode == "auto" and not sleep_enabled:
                avail_gib = omni_worker.available_host_ram_gib()
                need_gib = _haru_model_weight_gib(self.config.model_path)
                print(
                    f"[podcast:haru] Disabling vLLM-Omni Level-1 sleep: {avail_gib:.1f} GiB host RAM available, "
                    f"model needs ~{need_gib:.0f} GiB; will stop server on evict instead.",
                    flush=True,
                )

            stage_timeout = max(300, int(os.getenv("H3_PODCAST_HARU_STARTUP_TIMEOUT", str(HARU_STAGE_INIT_TIMEOUT_S)) or HARU_STAGE_INIT_TIMEOUT_S))
            cmd = _vllm_serve_command(
                vllm_bin,
                resolved_model,
                deploy_yaml,
                self.config.port,
                stage_init_timeout=stage_timeout,
                enable_sleep_mode=sleep_enabled,
            )

            env = _haru_vllm_env(venv)
            env["HF_XET_HIGH_PERFORMANCE"] = "1"
            if sleep_enabled:
                env["VLLM_SERVER_DEV_MODE"] = "1"
            if Path(resolved_model).is_dir():
                env["HF_HUB_OFFLINE"] = "1"
            else:
                env["HF_HUB_OFFLINE"] = "0"
                env["TRANSFORMERS_OFFLINE"] = "0"
            if hf_token:
                env["HF_TOKEN"] = hf_token

            model_label = self.config.model_path.rsplit("/", 1)[-1] or "Haru"
            print(f"[podcast:haru] Launching: {' '.join(cmd)}", flush=True)
            print(f"[podcast:haru] Server log: {self.log_path}", flush=True)
            report(f"Starting haru_vllm {model_label} ({deploy_yaml.stem}) on port {self.config.port}…")
            self.process = subprocess.Popen(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=self._log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self._sleep_enabled = sleep_enabled

            started = time.monotonic()
            last_console_report = 0.0
            deadline = started + max(stage_timeout + 120.0, 1800.0)
            while time.monotonic() < deadline:
                check_cancelled()
                if self.process.poll() is not None:
                    tail = self.startup_error_excerpt(60)
                    raise H3Error(
                        f"haru_vllm {model_label} server exited early (code {self.process.returncode}).\n"
                        f"Log ({self.log_path}):\n{tail}"
                    )
                if self.healthy(timeout=1.5):
                    self.sleeping = False
                    elapsed = time.monotonic() - started
                    print(f"[podcast:haru] {model_label} ready after {elapsed:.0f}s at {self.config.base_url}/v1/realtime?duplex=1", flush=True)
                    report(f"haru_vllm {model_label} ready after {elapsed:.0f}s")
                    return
                elapsed = time.monotonic() - started
                latest = self.last_log_line()
                msg = f"Starting haru_vllm {model_label} ({elapsed:.0f}s): {latest}" if latest else f"Starting haru_vllm {model_label} ({elapsed:.0f}s)…"
                report(msg)
                if elapsed - last_console_report >= 15.0:
                    print(f"[podcast:haru] {msg}", flush=True)
                    last_console_report = elapsed
                time.sleep(_STARTUP_POLL_SECONDS)
            self.stop()
            raise H3Error(f"Timed out waiting for haru_vllm {model_label} server.\n{self.log_tail(30)}")

    def sleep(self, *, report: Callable[[str], None] = lambda _m: None) -> bool:
        """Offload Haru weights to host RAM via vLLM-Omni sleep when enabled and RAM allows, else stop cleanly."""
        with self._lock:
            if self.sleeping:
                return True
            if self.running() and not self.config.endpoint_url:
                if (
                    self.config.sleep_mode == "auto"
                    and self._sleep_enabled
                    and _can_sleep_in_host_ram(self.config.model_path)
                ):
                    if omni_worker.sleep_vllm_omni(
                        self.config.base_url,
                        stage_ids=(0,),
                        level=1,
                        timeout=60.0,
                        post=requests.post,
                    ):
                        self.sleeping = True
                        _invalidate_health_cache(self.config.base_url)
                        report("Haru weights offloaded to host RAM (vLLM-Omni sleep)")
                        return True
                    self._sleep_enabled = False
                self.stop()
                _invalidate_health_cache(self.config.base_url)
                report("Stopped managed haru_vllm server and freed VRAM (weights stay cached on disk)")
                return True
            if self.config.endpoint_url and self.config.sleep_mode != "off":
                if omni_worker.sleep_vllm_omni(
                    self.config.base_url,
                    stage_ids=(0,),
                    level=1,
                    timeout=30.0,
                    post=requests.post,
                ):
                    self.sleeping = True
                    _invalidate_health_cache(self.config.base_url)
                    report("Remote Haru server offloaded to host RAM (sleep mode)")
                    return True
            if self.running():
                self.stop()
                report("Stopped managed haru_vllm server and freed VRAM")
                return True
            return False

    def wake(self, *, report: Callable[[str], None] = lambda _m: None) -> bool:
        with self._lock:
            if omni_worker.wake_vllm_omni(
                self.config.base_url,
                stage_ids=(0,),
                timeout=60.0,
                post=requests.post,
            ):
                self.sleeping = False
                _invalidate_health_cache(self.config.base_url)
                report("Woke Haru server from host RAM")
                return True
            return False

    def stop(self) -> None:
        with self._lock:
            proc = self.process
            self.process = None
            self.sleeping = False
            self._sleep_enabled = False
            _invalidate_health_cache(self.config.base_url)
            if proc is not None:
                pgid = proc.pid if (os.name == "posix" and isinstance(proc.pid, int) and proc.pid > 0) else None
                if proc.poll() is None:
                    try:
                        if pgid is not None:
                            os.killpg(pgid, signal.SIGTERM)
                        else:
                            proc.terminate()
                        proc.wait(timeout=15)
                    except Exception:
                        try:
                            if pgid is not None:
                                os.killpg(pgid, signal.SIGKILL)
                            else:
                                proc.kill()
                            proc.wait(timeout=5)
                        except Exception:
                            pass
                # Wait for vLLM-Omni child Stage-0/Stage-1 workers in the process group to exit
                # and release CUDA VRAM so a restarted server cannot overlap the old one.
                if pgid is not None:
                    _wait_process_group_gone(pgid, grace_s=10.0, kill_wait_s=5.0)
                if not self.config.endpoint_url:
                    _wait_local_port_closed(self.config.port, timeout_s=5.0)
            if self._log is not None:
                try:
                    self._log.close()
                except OSError:
                    pass
                self._log = None


def _wait_process_group_gone(pgid: int, *, grace_s: float = 10.0, kill_wait_s: float = 5.0) -> None:
    """Wait for every worker in POSIX process group ``pgid`` to exit, escalating to SIGKILL if stuck."""
    if os.name != "posix" or pgid <= 0:
        return
    deadline = time.monotonic() + max(0.0, float(grace_s))
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        except OSError:
            return
        if time.monotonic() >= deadline:
            break
        time.sleep(0.15)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        return
    kill_deadline = time.monotonic() + max(0.0, float(kill_wait_s))
    while time.monotonic() < kill_deadline:
        try:
            os.killpg(pgid, 0)
        except OSError:
            return
        time.sleep(0.15)


def _wait_local_port_closed(port: int, *, timeout_s: float = 5.0) -> None:
    """Wait briefly for a local managed port to stop accepting connections after server teardown."""
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while True:
        try:
            with socket.create_connection(("127.0.0.1", int(port)), timeout=0.15):
                pass
        except OSError:
            return
        if time.monotonic() >= deadline:
            return
        time.sleep(0.15)


def _server_satisfies_config(
    srv: ManagedHaruServer | None,
    config: HaruServerConfig,
    *,
    is_active: bool | None = None,
) -> bool:
    """True if an existing managed Haru server can serve ``config`` without restarting.

    On large-VRAM GPUs (H200/B200/B300), a warm server with a larger ``max_model_len``
    already satisfies projects requesting a smaller context window, avoiding unnecessary
    restarts when switching episodes.
    """
    if srv is None:
        return False
    if srv.config == config:
        return True
    if (
        srv.config.backend == config.backend == "haru_vllm"
        and not srv.config.endpoint_url
        and not config.endpoint_url
        and srv.config.port == config.port
        and srv.config.model_path == config.model_path
        and srv.config.sleep_mode == config.sleep_mode
        and keep_haru_vram_resident()
        and srv.config.max_model_len >= config.max_model_len
    ):
        active = (srv.running() or srv.healthy(timeout=0.5)) if is_active is None else bool(is_active)
        if active:
            return True
    return False


_HARU_SERVER: ManagedHaruServer | None = None
_HARU_LOCK = threading.Lock()


def shared_haru_server(runtime: RuntimeConfig, config: HaruServerConfig) -> ManagedHaruServer:
    global _HARU_SERVER
    JOBS.add_gpu_claim_hook(_release_for_job)
    with _HARU_LOCK:
        if _HARU_SERVER is None or not _server_satisfies_config(_HARU_SERVER, config):
            if _HARU_SERVER is not None:
                _HARU_SERVER.stop()
            _HARU_SERVER = ManagedHaruServer(runtime, config)
        return _HARU_SERVER


def _release_for_job(family: str) -> None:
    if family == "unload":
        stop_haru_server()
    elif family not in COEXISTING_FAMILIES:
        evict_haru_server()


LARGE_VRAM_MIN_MIB = 130 * 1024  # H200 (141 GiB), B200 (180 GiB), B300 (288 GiB)


def keep_haru_vram_resident() -> bool:
    """True on large-VRAM servers (H200, B200, B300) where haru_vllm should stay warm."""
    profile = gpu_profile()
    if profile in LARGE_VRAM_PROFILES:
        return True
    if profile != "default":
        return False
    mem = gpu_runtime.gpu_memory()
    return mem is not None and mem[1] >= LARGE_VRAM_MIN_MIB


def evict_haru_server(
    *,
    config: HaruServerConfig | None = None,
    report: Callable[[str], None] = lambda _m: None,
    force: bool = False,
) -> bool:
    """Sleep or stop Haru to reclaim VRAM for Step 4 Stem ASR + SFX or other GPU tasks.

    On large-VRAM servers (H200, B200, B300), automatic eviction is skipped for ``haru_vllm``
    unless ``force=True`` (explicit user eviction / unload).
    """
    if not force and keep_haru_vram_resident():
        with _HARU_LOCK:
            srv = _HARU_SERVER
            is_vllm = (srv is not None and srv.config.backend == "haru_vllm") or (
                config is not None and config.backend == "haru_vllm"
            )
        if is_vllm:
            label = gpu_profile().upper() if is_large_vram_gpu() else "large-VRAM GPU"
            report(f"Keeping haru_vllm warm in VRAM ({label})")
            return False
    with _HARU_LOCK:
        if _HARU_SERVER is not None:
            if _HARU_SERVER.sleep(report=report):
                return True
    if config is not None and config.endpoint_url and config.sleep_mode != "off":
        if omni_worker.sleep_vllm_omni(
            config.base_url,
            stage_ids=(0,),
            level=1,
            timeout=30.0,
            post=requests.post,
        ):
            report(f"Offloaded remote Haru server ({config.base_url}) to host RAM")
            return True
    return False


def stop_haru_server() -> None:
    with _HARU_LOCK:
        if _HARU_SERVER is not None:
            _HARU_SERVER.stop()


def active_server_log_tail(lines: int = 10) -> str:
    """Return the latest ANSI-stripped log lines of the managed Haru server, if running."""
    with _HARU_LOCK:
        srv = _HARU_SERVER
        if srv is None or srv.log_path is None:
            return ""
        tail = srv.log_tail(lines)
        return "" if tail in {"(empty log)", "(no log)"} else tail


_HEALTH_CACHE_TTL_S = 2.5
_HEALTH_CACHE: dict[str, tuple[float, bool]] = {}


def _invalidate_health_cache(base_url: str | None = None) -> None:
    if base_url is None:
        _HEALTH_CACHE.clear()
    else:
        _HEALTH_CACHE.pop(base_url.rstrip("/"), None)


def vram_lifecycle_status(project: dict[str, Any] | None = None, *, fresh: bool = False) -> dict[str, Any]:
    """Summarize single-GPU VRAM availability and Haru / Audio Tools residency for the topbar VRAM pill."""
    mem = gpu_runtime.gpu_memory()
    cfg = HaruServerConfig.from_project(project or {})
    with _HARU_LOCK:
        srv = _HARU_SERVER
        managed_running = srv is not None and srv.running()
        sleeping = srv is not None and srv.sleeping
    endpoint_healthy = False
    now = time.monotonic()
    cached = None if fresh else _HEALTH_CACHE.get(cfg.base_url)
    if cached is not None and (now - cached[0]) <= _HEALTH_CACHE_TTL_S and not sleeping:
        endpoint_healthy = cached[1]
    elif srv is not None and not sleeping:
        endpoint_healthy = srv.healthy(timeout=0.5)
        _HEALTH_CACHE[cfg.base_url] = (now, endpoint_healthy)
    elif cfg.endpoint_url:
        try:
            endpoint_healthy = requests.get(f"{cfg.base_url}/health", timeout=0.4).ok
        except requests.RequestException:
            endpoint_healthy = False
        _HEALTH_CACHE[cfg.base_url] = (now, endpoint_healthy)

    audio_loaded = sorted(audio_tools.loaded_models())
    free_gib = round(mem[0] / 1024.0, 1) if mem else None
    total_gib = round(mem[1] / 1024.0, 1) if mem else None
    used_gib = round((mem[1] - mem[0]) / 1024.0, 1) if mem else None

    if endpoint_healthy and not sleeping:
        haru_state = "warm"
    elif sleeping:
        haru_state = "sleeping"
    elif managed_running:
        haru_state = "starting"
    else:
        haru_state = "evicted"

    gpu_peak_ctx = haru_max_context_tokens(gpu_total_gib=total_gib)
    eff_ctx = effective_haru_max_model_len(
        cfg.max_model_len,
        gpu_total_gib=total_gib,
        remote=bool(cfg.endpoint_url),
    )
    is_live_managed = bool(srv is not None and (managed_running or endpoint_healthy) and not sleeping)
    running_ctx = srv.config.max_model_len if is_live_managed else None
    restart_needed = bool(
        is_live_managed and not _server_satisfies_config(srv, cfg, is_active=True)
    )
    active_ctx_for_est = running_ctx if (running_ctx is not None and not restart_needed) else eff_ctx

    if cfg.backend == "haru_llama":
        est_gib = 18.0
    elif "4b" in cfg.model_path.lower():
        est_gib = 10.0
    else:
        kv_bytes = _kv_cache_bytes_for_gpu(total_gib, max_model_len=active_ctx_for_est)
        kv_gib = (kv_bytes / (1024 ** 3)) if kv_bytes is not None else 8.0
        est_gib = round(76.5 + kv_gib + 1.5, 1)

    return {
        "backend": cfg.backend,
        "endpoint_url": cfg.base_url,
        "model_path": cfg.model_path,
        "haru_state": haru_state,
        "audio_tools_loaded": audio_loaded,
        "free_gib": free_gib,
        "used_gib": used_gib,
        "total_gib": total_gib,
        "estimated_haru_gib": est_gib,
        "gpu_profile": gpu_profile(),
        "context_tokens": eff_ctx,
        "running_context_tokens": running_ctx,
        "restart_needed": restart_needed,
        "max_context_tokens": gpu_peak_ctx,
        "cpu_only": is_cpu_only(),
    }


gpu_runtime.register_vram_releaser(lambda: evict_haru_server())
atexit.register(stop_haru_server)


# ---------------------------------------------------------------------------
# Cross-wired 7.5 Hz dual-session frame loop & boundary conditioning
# ---------------------------------------------------------------------------

def apply_boundary_pad_and_fade(
    stem_a: np.ndarray,
    stem_b: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE_NATIVE,
    pad_frames: int = MUTUAL_PAD_FRAMES,
    fade_ms: int = FADE_MS,
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure identical `N * 3200` sample length, 4–5 mutual PAD frames at the tail, and a 30 ms cosine fade."""
    a = np.asarray(stem_a, dtype=np.float32).reshape(-1)
    b = np.asarray(stem_b, dtype=np.float32).reshape(-1)
    target = max(len(a), len(b), FRAME_SAMPLES)
    # Quantize up to exact 7.5 Hz frame multiple (N * 3200 samples).
    frames = int(math.ceil(target / float(FRAME_SAMPLES)))
    aligned_len = frames * FRAME_SAMPLES
    if len(a) < aligned_len:
        a = np.pad(a, (0, aligned_len - len(a)))
    if len(b) < aligned_len:
        b = np.pad(b, (0, aligned_len - len(b)))

    # Count trailing mutual PAD frames already present.
    trailing_pad = 0
    for idx in range(frames - 1, -1, -1):
        sl = slice(idx * FRAME_SAMPLES, (idx + 1) * FRAME_SAMPLES)
        if rms(a[sl]) < PAD_RMS_THRESHOLD and rms(b[sl]) < PAD_RMS_THRESHOLD:
            trailing_pad += 1
        else:
            break

    # Apply a 30 ms cosine fade-out on the actual audio tail BEFORE appending trailing pad zeros
    # so abrupt mid-speech endings never leave a hard click where audio meets zero padding.
    a = a.copy()
    b = b.copy()
    fade_samples = min(len(a) // 4, max(1, int(round(fade_ms * sample_rate / 1000.0))))
    ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_samples, dtype=np.float32)))
    if trailing_pad == 0:
        a[-fade_samples:] *= ramp_out
        b[-fade_samples:] *= ramp_out
    else:
        voiced_end = max(fade_samples, (frames - trailing_pad) * FRAME_SAMPLES)
        if voiced_end <= len(a):
            a[voiced_end - fade_samples : voiced_end] *= ramp_out
            b[voiced_end - fade_samples : voiced_end] *= ramp_out

    missing_pad = max(0, pad_frames - trailing_pad)
    if missing_pad > 0:
        extra = np.zeros(missing_pad * FRAME_SAMPLES, dtype=np.float32)
        a = np.concatenate([a, extra])
        b = np.concatenate([b, extra])

    # Also taper the final boundary and apply a gentle 10 ms fade-in.
    a[-fade_samples:] *= ramp_out
    b[-fade_samples:] *= ramp_out

    fade_in = min(len(a) // 8, max(1, int(round(0.010 * sample_rate))))
    ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_in, dtype=np.float32)))
    a[:fade_in] *= ramp_in
    b[:fade_in] *= ramp_in
    return a, b


def _pcm16_b64_to_float(b64_audio: str) -> np.ndarray:
    raw = base64.b64decode(b64_audio)
    if not raw:
        return np.zeros(FRAME_SAMPLES, dtype=np.float32)
    if raw[:4] == b"RIFF":
        samples, rate = pcm.decode_wav(raw, keep_channels=False)
        if rate != SAMPLE_RATE_NATIVE:
            samples = pcm.resample_audio(samples, rate, SAMPLE_RATE_NATIVE)
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    else:
        arr = np.frombuffer(raw[: (len(raw) // 2) * 2], dtype="<i2").astype(np.float32) / 32768.0
    if len(arr) < FRAME_SAMPLES:
        arr = np.pad(arr, (0, FRAME_SAMPLES - len(arr)))
    elif len(arr) > FRAME_SAMPLES:
        arr = arr[:FRAME_SAMPLES]
    return arr


def _float_to_f32le_b64(frame: np.ndarray) -> str:
    arr = np.asarray(frame, dtype="<f4").reshape(-1)
    if len(arr) < FRAME_SAMPLES:
        arr = np.pad(arr, (0, FRAME_SAMPLES - len(arr)))
    elif len(arr) > FRAME_SAMPLES:
        arr = arr[:FRAME_SAMPLES]
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _open_duplex_ws(config: HaruServerConfig, timeout: float = 60.0) -> websocket.WebSocket:
    last_error: Exception | None = None
    for url in config.realtime_ws_urls:
        try:
            ws = websocket.create_connection(url, timeout=timeout)
            return ws
        except Exception as exc:
            last_error = exc
    raise H3Error(f"Could not connect to Haru full-duplex WebSocket ({config.base_url}): {last_error}")


def _format_realtime_error(label: str, msg: str) -> str:
    """Detect crashed vLLM-Omni Stage-0 replicas, stop the orphaned frontend, and include the server log tail."""
    low = str(msg or "").lower()
    is_dead_replica = (
        "no live replica" in low
        or "enginedead" in low
        or "engine dead" in low
        or ("stage-0" in low and ("died" in low or "terminated" in low))
    )
    if not is_dead_replica:
        return f"Haru realtime error ({label}): {msg}"

    log_tail = ""
    stopped = False
    with _HARU_LOCK:
        if _HARU_SERVER is not None:
            if _HARU_SERVER.log_path is not None:
                excerpt = _HARU_SERVER.startup_error_excerpt(40)
                if excerpt not in {"(empty log)", "(no log)"}:
                    log_tail = excerpt
            if _HARU_SERVER.running():
                _HARU_SERVER.stop()
                stopped = True
    if not log_tail:
        log_tail = active_server_log_tail(20)
    parts = [f"Haru realtime error ({label}): {msg}"]
    if stopped:
        parts.append(
            "Stopped the orphaned haru_vllm frontend process automatically — retry Render or Go Live to spawn a fresh Stage-0 worker "
            "(if the log below shows CUDA OOM, lower Parallel Chapters to 1× or 2×)."
        )
    if log_tail:
        parts.append(f"Stage-0 server log tail:\n{log_tail}")
    return "\n".join(parts)


def _ws_read_event(
    ws: websocket.WebSocket,
    target_types: set[str] | frozenset[str],
    *,
    label: str,
    collect_transcript: bool = False,
    poll_timeout_s: float = 1.5,
) -> tuple[dict[str, Any], str]:
    """Read JSON events from a `haru_vllm` realtime socket until one of `target_types` arrives.

    Uses a short per-recv poll timeout inside the socket's overall deadline so user Interrupt /
    cancellation is honored within ~1.5 s instead of blocking up to 120 s on `ws.recv()`.
    """
    transcript_parts: list[str] = []
    orig_timeout = ws.gettimeout() if hasattr(ws, "gettimeout") else None
    total_budget = float(orig_timeout) if isinstance(orig_timeout, (int, float)) and orig_timeout > 0 else 120.0
    deadline = time.monotonic() + total_budget
    can_set_timeout = hasattr(ws, "settimeout")
    try:
        for _ in range(128):
            raw = None
            while True:
                check_cancelled()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise H3Error(f"Timed out waiting for {sorted(target_types)} from Haru ({label}).")
                if can_set_timeout:
                    try:
                        ws.settimeout(min(poll_timeout_s, max(0.2, remaining)))
                    except Exception:
                        pass
                try:
                    raw = ws.recv()
                    break
                except (websocket.WebSocketTimeoutException, TimeoutError):
                    continue
            if not raw:
                raise H3Error(f"Haru WebSocket closed unexpectedly ({label}).")
            event = json.loads(raw)
            etype = str(event.get("type") or "")
            if etype == "error":
                err = event.get("error")
                msg = err.get("message") if isinstance(err, dict) else str(err or event)
                raise H3Error(_format_realtime_error(label, msg))
            if etype == "session.closed" and "session.closed" not in target_types:
                raise H3Error(f"Haru session closed early ({label}): {event}")
            if collect_transcript and etype in _TRANSCRIPT_EVENT_TYPES:
                delta_txt = str(event.get("delta") or "")
                if delta_txt:
                    transcript_parts.append(delta_txt)
                continue
            if etype in target_types:
                return event, "".join(transcript_parts)
    finally:
        if can_set_timeout and orig_timeout is not None:
            try:
                ws.settimeout(orig_timeout)
            except Exception:
                pass
    raise H3Error(f"Timed out waiting for {sorted(target_types)} from Haru ({label}).")


def _vllm_session_update_payload(
    card: dict[str, Any],
    ref_b64: str,
    *,
    guidance_scale: float,
    speak_first: bool,
    temperature: float = 0.7,
    top_k: int = 25,
    top_p: float = 1.0,
    seed: int | None = None,
) -> dict[str, Any]:
    """Build the exact `session.update` payload expected by `haru_vllm` (`VllmConversation.start`)."""
    instructions = str(card.get("instructions") or f"{card.get('persona', '')}\n{card.get('situation', '')}").strip()
    extra_body: dict[str, Any] = {
        "auto_response": True,
        "guidance_scale": float(guidance_scale),
        "top_k": int(top_k),
        "top_p": float(top_p),
        "eop_bias": OPENING_EOP_BIAS if speak_first else 0.0,
        "speak_first": bool(speak_first),
        "dry": True,
    }
    if seed is not None:
        extra_body["seed"] = int(seed)
    session: dict[str, Any] = {
        "modalities": ["audio", "text"],
        "instructions": instructions,
        "input_audio_format": "pcm_f32le",
        "output_audio_format": "pcm16",
        "sample_rate_hz": SAMPLE_RATE_NATIVE,
        "audio": {
            "input": {"sample_rate_hz": SAMPLE_RATE_NATIVE},
            "output": {"sample_rate_hz": SAMPLE_RATE_NATIVE},
        },
        "turn_detection": None,
        "temperature": float(temperature),
        "extra_body": extra_body,
    }
    if ref_b64:
        session["ref_audio"] = f"data:audio/wav;base64,{ref_b64}"
    return {"type": "session.update", "session": session}


def _vllm_append_payload(frame: np.ndarray) -> str:
    return json.dumps({
        "type": "input_audio_buffer.append",
        "audio": _float_to_f32le_b64(frame),
        "format": "pcm_f32le",
        "sample_rate_hz": SAMPLE_RATE_NATIVE,
    })


@dataclass(frozen=True)
class DuplexTick:
    frame_a: np.ndarray
    frame_b: np.ndarray
    text_a: str
    text_b: str
    msg_a: dict[str, Any]
    msg_b: dict[str, Any]


class HaruDuplexPair:
    """Paired cross-wired `/v1/realtime?duplex=1` WebSocket sessions shared by batch render and Live Studio."""

    def __init__(self, ws_a: websocket.WebSocket, ws_b: websocket.WebSocket, *, label_prefix: str = "host") -> None:
        self._ws_a: websocket.WebSocket | None = ws_a
        self._ws_b: websocket.WebSocket | None = ws_b
        self._label_prefix = label_prefix

    @classmethod
    def open(
        cls,
        config: HaruServerConfig,
        *,
        card_a: dict[str, Any],
        card_b: dict[str, Any],
        ref_a_b64: str,
        ref_b_b64: str,
        guidance_scale: float,
        speak_first_a: bool,
        temperature: float = 0.7,
        top_k: int = 25,
        top_p: float = 1.0,
        seed_a: int | None = None,
        seed_b: int | None = None,
        timeout: float = 120.0,
        label_prefix: str = "host",
        serialize_prefill: bool = True,
    ) -> tuple["HaruDuplexPair", DuplexTick]:
        def _open_and_prefill() -> tuple["HaruDuplexPair", DuplexTick]:
            ws_a = _open_duplex_ws(config, timeout=timeout)
            try:
                ws_b = _open_duplex_ws(config, timeout=timeout)
            except Exception:
                ws_a.close()
                raise

            pair = cls(ws_a, ws_b, label_prefix=label_prefix)
            try:
                ws_a.send(json.dumps(_vllm_session_update_payload(
                    card_a,
                    ref_a_b64,
                    guidance_scale=guidance_scale,
                    speak_first=speak_first_a,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    seed=seed_a,
                )))
                ws_b.send(json.dumps(_vllm_session_update_payload(
                    card_b,
                    ref_b_b64,
                    guidance_scale=guidance_scale,
                    speak_first=not speak_first_a,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    seed=seed_b,
                )))
                _ws_read_event(ws_a, {"session.created", "session.updated"}, label=f"{label_prefix}_a")
                _ws_read_event(ws_b, {"session.created", "session.updated"}, label=f"{label_prefix}_b")

                silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
                tick0 = pair.step(silence, silence, tick_label="frame 0")
                return pair, tick0
            except Exception:
                pair.close()
                raise

        if serialize_prefill:
            with _HARU_PREFILL_LOCK:
                check_cancelled()
                return _open_and_prefill()
        return _open_and_prefill()

    def step(self, feed_a: np.ndarray, feed_b: np.ndarray, *, tick_label: str = "tick") -> DuplexTick:
        if self._ws_a is None or self._ws_b is None:
            raise H3Error("Haru duplex WebSocket pair is closed.")
        self._ws_a.send(_vllm_append_payload(feed_a))
        self._ws_b.send(_vllm_append_payload(feed_b))
        msg_a, txt_a = _ws_read_event(
            self._ws_a,
            AUDIO_EVENT_TYPES,
            label=f"{self._label_prefix}_a {tick_label}",
            collect_transcript=True,
        )
        msg_b, txt_b = _ws_read_event(
            self._ws_b,
            AUDIO_EVENT_TYPES,
            label=f"{self._label_prefix}_b {tick_label}",
            collect_transcript=True,
        )
        out_a = _pcm16_b64_to_float(str(msg_a.get("delta") or msg_a.get("audio") or ""))
        out_b = _pcm16_b64_to_float(str(msg_b.get("delta") or msg_b.get("audio") or ""))
        return DuplexTick(frame_a=out_a, frame_b=out_b, text_a=txt_a, text_b=txt_b, msg_a=msg_a, msg_b=msg_b)

    def close(self) -> None:
        ws_a, ws_b = self._ws_a, self._ws_b
        self._ws_a = None
        self._ws_b = None
        for sock in (ws_a, ws_b):
            if sock is None:
                continue
            try:
                sock.send(json.dumps({"type": "session.close"}))
            except Exception:
                pass
            # Briefly drain any final server frame / session.closed ack so vLLM-Omni doesn't
            # log "Duplex transport send failed" from an abrupt client socket disconnect.
            if hasattr(sock, "settimeout"):
                try:
                    sock.settimeout(0.25)
                    for _ in range(4):
                        raw = sock.recv()
                        if not raw or '"session.closed"' in str(raw):
                            break
                except Exception:
                    pass
            try:
                sock.close()
            except Exception:
                pass

    def __enter__(self) -> "HaruDuplexPair":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def _sampling_for_guidance(guidance_scale: float) -> tuple[float, int, float]:
    """Map Haru guidance_scale (1.5–1.9) to lively sampling controls matching Live Studio's energy."""
    g = clamp(float(guidance_scale), *GUIDANCE_RANGE)
    # 1.50 -> temp 0.82 (freer banter), 1.70 -> temp 0.77 (balanced, close to Live Studio 0.80), 1.90 -> temp 0.72
    temp = round(0.82 - ((g - GUIDANCE_RANGE[0]) / max(0.01, GUIDANCE_RANGE[1] - GUIDANCE_RANGE[0])) * 0.10, 2)
    return temp, 40, 0.92


_CLOSING_STRIP_CHARS = " \t\r\n'\"”’」』)）]】》"
_TRAILING_CLAUSE_RE = re.compile(r"(?:\.{2,}|…|[,，、;；:：—–\-])$")
_CJK_QUESTION_SUFFIX_RE = re.compile(r"(?:吗|呢|对吧|对不对|是不是|怎么看|为什么|好不好)$")
_LATIN_TOKEN_RE = re.compile(r"[a-z0-9]{4,}")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+")
_BEAT_STOPWORDS = frozenset({
    "that", "this", "with", "from", "they", "them", "what", "when", "where", "have", "been",
    "will", "just", "like", "about", "into", "your", "more", "very", "some", "also", "then",
    "than", "here", "there", "yeah", "well", "really", "actually", "going", "think", "right",
    "because", "could", "would", "should", "their", "these", "those", "which", "being", "other",
})
_FINAL_SIGNOFF_RE = re.compile(
    r"(?:thanks?\s+for\s+listening|thank\s+you\s+for\s+listening|see\s+you\s+next|"
    r"until\s+next\s+time|that\s+wraps\s+up|that'?s\s+(?:our|the)\s+show|catch\s+you\s+next|"
    r"\bgoodbye\b|\bbye\s+everyone\b|感谢收听|下期再见|下期见|今天就聊到这|咱们下期|拜拜|"
    r"また次回|ありがとうございました|다음\s*시간에|들어주셔서\s*감사|"
    r"gracias\s+por\s+escuchar|hasta\s+la\s+pr[oó]xima|merci\s+d'avoir\s+[eé]cout[eé]|"
    r"[àa]\s+bient[oô]t|danke\s+f[üu]rs\s+zuh[öo]ren|bis\s+zum\s+n[äa]chsten\s+mal|"
    r"obrigado\s+por\s+ouvir|at[eé]\s+a\s+pr[oó]xima|спасибо\s+за\s+прослушивание|до\s+новых\s+встреч)",
    re.IGNORECASE,
)
_BRIDGE_WRAP_RE = re.compile(
    r"(?:next\s+up|that\s+brings\s+us\s+to|which\s+leads\s+(?:us\s+)?(?:into|to)|speaking\s+of|"
    r"let'?s\s+(?:move\s+on|dive\s+into|talk\s+about)|in\s+the\s+next\s+(?:part|chapter)|"
    r"接下来|说到这儿|说到这个|顺着这个|这就引出|咱们接着聊|总而言之|归根结底|"
    r"次は|続いて|では次|다음으로|그래서\s+다음)",
    re.IGNORECASE,
)


def classify_utterance_ending(text: str) -> str:
    """Classify the end of a spoken turn: `empty`, `complete`, `question`, `trailing_clause`, or `unpunctuated`."""
    raw = str(text or "").strip()
    if not raw:
        return "empty"
    stripped = raw.rstrip(_CLOSING_STRIP_CHARS)
    if not stripped:
        return "empty"
    if stripped.endswith(("?", "？")):
        return "question"
    if _TRAILING_CLAUSE_RE.search(stripped):
        return "trailing_clause"
    if stripped.endswith((".", "!", "。", "！")):
        return "complete"
    if _CJK_QUESTION_SUFFIX_RE.search(stripped):
        return "question"
    return "unpunctuated"


def _is_short_backchannel(text: str) -> bool:
    """True for brief listener interjections (`mm-hmm.`, `right.`, `对。`, `哈哈`) that shouldn't mask an unfinished turn."""
    clean = " ".join(str(text or "").split()).strip()
    if not clean:
        return True
    cjk_n = sum(len(m.group(0)) for m in _CJK_RUN_RE.finditer(clean))
    if cjk_n > 0:
        return cjk_n <= 4
    words = re.findall(r"[A-Za-z0-9']+", clean)
    return len(words) <= 2 and len(clean) <= 14


def _extract_content_tokens(text: str) -> set[str]:
    """Extract language-agnostic content tokens (Latin words >= 4 chars + CJK bigrams) for live beat matching."""
    low = str(text or "").lower()
    tokens = {tok for tok in _LATIN_TOKEN_RE.findall(low) if tok not in _BEAT_STOPWORDS}
    for run in _CJK_RUN_RE.findall(low):
        if len(run) == 1:
            tokens.add(run)
        else:
            for i in range(len(run) - 1):
                tokens.add(run[i : i + 2])
    return tokens


def _final_beat_landed(recent_text: str, final_beat_text: str) -> bool:
    """Return True when the recent transcript clearly covers the chapter's planned final beat."""
    beat_tokens = _extract_content_tokens(final_beat_text)
    if len(beat_tokens) < 2:
        return False
    recent_tokens = _extract_content_tokens(recent_text[-700:])
    if not recent_tokens:
        return False
    overlap = len(beat_tokens & recent_tokens)
    needed = max(2, int(math.ceil(len(beat_tokens) * 0.35)))
    return overlap >= needed


def _has_closing_cue(recent_text: str, *, is_final_chapter: bool, next_chapter_title: str = "") -> bool:
    """Detect natural closing/sign-off/chapter-bridge phrasing near the end of recent speech."""
    tail = str(recent_text or "")[-220:]
    if not tail.strip():
        return False
    if _FINAL_SIGNOFF_RE.search(tail):
        return True
    if not is_final_chapter:
        if _BRIDGE_WRAP_RE.search(tail):
            return True
        if next_chapter_title:
            next_tokens = _extract_content_tokens(next_chapter_title)
            if len(next_tokens) >= 2:
                tail_tokens = _extract_content_tokens(tail)
                if len(next_tokens & tail_tokens) >= 2:
                    return True
    return False


def _conversation_ending_state(
    buf_a: str,
    buf_b: str,
    *,
    last_active_speaker: str,
    last_voiced_tick_a: int,
    last_voiced_tick_b: int,
    cur_tick: int,
) -> str:
    """Determine whether the live two-host exchange is at a clean sentence end, unanswered question, or mid-clause."""
    sa = classify_utterance_ending(buf_a)
    sb = classify_utterance_ending(buf_b)
    if sa == "empty" and sb == "empty":
        return "empty"

    recent_a = (cur_tick - last_voiced_tick_a) <= 18
    recent_b = (cur_tick - last_voiced_tick_b) <= 18

    # If both hosts were actively overlapping within ~1.6s and either substantive turn is mid-clause, never cut.
    if (cur_tick - last_voiced_tick_a) <= 12 and (cur_tick - last_voiced_tick_b) <= 12:
        if (sa == "trailing_clause" and not _is_short_backchannel(buf_a)) or (
            sb == "trailing_clause" and not _is_short_backchannel(buf_b)
        ):
            return "trailing_clause"

    if last_active_speaker == "host_a" and sa != "empty":
        # Don't let a tiny backchannel ("mm-hmm.") mask Partner B's unanswered question or mid-clause pause.
        if _is_short_backchannel(buf_a) and recent_b and sb in {"question", "trailing_clause", "unpunctuated"}:
            return sb
        return sa
    if last_active_speaker == "host_b" and sb != "empty":
        if _is_short_backchannel(buf_b) and recent_a and sa in {"question", "trailing_clause", "unpunctuated"}:
            return sa
        return sb
    return sa if sa != "empty" else sb


def _crossfade_concat(base: np.ndarray, tail: np.ndarray, *, crossfade_ms: int = WRAP_UP_CROSSFADE_MS) -> np.ndarray:
    """Splice `tail` onto `base` with a smooth cosine crossfade so no click or energy step occurs."""
    a = np.asarray(base, dtype=np.float32).reshape(-1)
    b = np.asarray(tail, dtype=np.float32).reshape(-1)
    if len(a) == 0:
        return b
    if len(b) == 0:
        return a
    xf = min(len(a), len(b), max(1, int(round(crossfade_ms * SAMPLE_RATE_NATIVE / 1000.0))))
    if xf <= 1:
        return np.concatenate([a, b])
    fade = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, xf, dtype=np.float32)))
    blended = a[-xf:] * (1.0 - fade) + b[:xf] * fade
    return np.concatenate([a[:-xf], blended, b[xf:]]).astype(np.float32)


def _trim_trailing_silence(
    stem_a: np.ndarray,
    stem_b: np.ndarray,
    *,
    keep_pad_frames: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Trim trailing mutual silence frames before splicing a seamless continuation leg."""
    a = np.asarray(stem_a, dtype=np.float32).reshape(-1)
    b = np.asarray(stem_b, dtype=np.float32).reshape(-1)
    n = min(len(a), len(b))
    frames = n // FRAME_SAMPLES
    if frames <= keep_pad_frames:
        return a[:n], b[:n]
    last_voiced = -1
    for idx in range(frames - 1, -1, -1):
        sl = slice(idx * FRAME_SAMPLES, (idx + 1) * FRAME_SAMPLES)
        if rms(a[sl]) >= PAD_RMS_THRESHOLD or rms(b[sl]) >= PAD_RMS_THRESHOLD:
            last_voiced = idx
            break
    if last_voiced < 0:
        return a[:n], b[:n]
    keep_frames = min(frames, last_voiced + 1 + max(0, int(keep_pad_frames)))
    end = keep_frames * FRAME_SAMPLES
    return a[:end], b[:end]


def _run_crosswired_websocket_scene(
    config: HaruServerConfig,
    *,
    ref_a_b64: str,
    ref_b_b64: str,
    card_a: dict[str, Any],
    card_b: dict[str, Any],
    guidance_scale: float,
    target_duration_s: float = DEFAULT_SCENE_DURATION_S,
    max_frames: int | None = None,
    final_beat_text: str = "",
    is_final_chapter: bool = False,
    next_chapter_title: str = "",
    allow_early_closing: bool = True,
    report_offset_s: float = 0.0,
    report_total_s: float | None = None,
    transcript_out: dict[str, str] | None = None,
    meta_out: dict[str, Any] | None = None,
    on_frame_progress: Callable[[float, float], None] | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-wire two concurrent `haru_vllm` `/v1/realtime?duplex=1` sessions with closing-aware boundary detection."""
    eff_target_s = clamp(float(target_duration_s or DEFAULT_SCENE_DURATION_S), float(SCENE_DURATION_RANGE_S[0]), float(SCENE_DURATION_RANGE_S[1]))
    target_frames = int(round(eff_target_s * SAMPLE_RATE_NATIVE / FRAME_SAMPLES))
    grace_frames = int(round(GRACE_WRAP_UP_SECONDS * SAMPLE_RATE_NATIVE / FRAME_SAMPLES))
    if max_frames is None:
        # Allow generous graceful wrap-up after target window so hosts finish their closing thought cleanly.
        eff_max_frames = min(HARD_MAX_SCENE_FRAMES, target_frames + grace_frames)
    else:
        eff_max_frames = max(2, int(max_frames))
    early_stop_frames = min(eff_max_frames, max(MIN_SCENE_FRAMES, int(round(target_frames * EARLY_LANDING_RATIO))))
    min_stop_frames = min(eff_max_frames, max(MIN_SCENE_FRAMES, int(round(target_frames * 0.85))))
    late_grace_frames = min(eff_max_frames, target_frames + int(round(6.0 * SAMPLE_RATE_NATIVE / FRAME_SAMPLES)))

    speak_first_a = bool(card_a.get("is_first_speaker", True))
    temp, top_k, top_p = _sampling_for_guidance(guidance_scale)
    seed_a = random.randint(1, 2_147_483_000)
    seed_b = (seed_a + random.randint(17, 99991)) % 2_147_483_000 + 1
    pair, tick0 = HaruDuplexPair.open(
        config,
        card_a=card_a,
        card_b=card_b,
        ref_a_b64=ref_a_b64,
        ref_b_b64=ref_b_b64,
        guidance_scale=guidance_scale,
        speak_first_a=speak_first_a,
        temperature=temp,
        top_k=top_k,
        top_p=top_p,
        seed_a=seed_a,
        seed_b=seed_b,
        timeout=120.0,
        label_prefix="host",
    )
    with pair:
        last_a, last_b = tick0.frame_a, tick0.frame_b
        frames_a: list[np.ndarray] = [last_a]
        frames_b: list[np.ndarray] = [last_b]
        a_transcript: list[str] = [tick0.text_a] if tick0.text_a else []
        b_transcript: list[str] = [tick0.text_b] if tick0.text_b else []
        chrono_tx: list[str] = []
        if tick0.text_a.strip():
            chrono_tx.append(tick0.text_a)
        if tick0.text_b.strip():
            chrono_tx.append(tick0.text_b)

        a_spoke_frames = 1 if (tick0.text_a.strip() or rms(last_a) >= PAD_RMS_THRESHOLD) else 0
        b_spoke_frames = 1 if (tick0.text_b.strip() or rms(last_b) >= PAD_RMS_THRESHOLD) else 0
        mutual_pad_run = 0 if (a_spoke_frames or b_spoke_frames) else 1
        max_mutual_pad_run = mutual_pad_run
        total_mutual_pad_frames = mutual_pad_run
        dead_air_stall = False

        # Live turn tracking for sentence-complete / unanswered-question / beat-landing awareness.
        buf_a = tick0.text_a
        buf_b = tick0.text_b
        quiet_a = 0 if a_spoke_frames else 1
        quiet_b = 0 if b_spoke_frames else 1
        last_voiced_tick_a = 0 if a_spoke_frames else -100
        last_voiced_tick_b = 0 if b_spoke_frames else -100
        last_active_speaker = "host_a" if a_spoke_frames else ("host_b" if b_spoke_frames else ("host_a" if speak_first_a else "host_b"))

        best_clean_cut: dict[str, Any] | None = None
        stopped_naturally = False
        stop_reason = "hard_cap"
        trimmed_to_clean = False
        final_ending_state = "empty"

        for tick in range(1, eff_max_frames):
            check_cancelled()
            # Cross-wire: feed Host B's previous 133 ms frame into session A, and Host A's into session B.
            step = pair.step(last_b, last_a, tick_label=f"tick {tick}")
            frames_a.append(step.frame_a)
            frames_b.append(step.frame_b)
            last_a, last_b = step.frame_a, step.frame_b

            speaking_a = bool(step.text_a.strip()) or (not bool(step.msg_a.get("is_pad")) and rms(step.frame_a) >= PAD_RMS_THRESHOLD)
            speaking_b = bool(step.text_b.strip()) or (not bool(step.msg_b.get("is_pad")) and rms(step.frame_b) >= PAD_RMS_THRESHOLD)

            if step.text_a:
                if quiet_a >= 3 and classify_utterance_ending(buf_a) in {"complete", "question"}:
                    buf_a = ""
                buf_a += step.text_a
                a_transcript.append(step.text_a)
                if step.text_a.strip():
                    chrono_tx.append(step.text_a)
            if step.text_b:
                if quiet_b >= 3 and classify_utterance_ending(buf_b) in {"complete", "question"}:
                    buf_b = ""
                buf_b += step.text_b
                b_transcript.append(step.text_b)
                if step.text_b.strip():
                    chrono_tx.append(step.text_b)

            if speaking_a:
                a_spoke_frames += 1
                quiet_a = 0
                last_voiced_tick_a = tick
            else:
                quiet_a += 1
            if speaking_b:
                b_spoke_frames += 1
                quiet_b = 0
                last_voiced_tick_b = tick
            else:
                quiet_b += 1

            if speaking_a and not speaking_b:
                last_active_speaker = "host_a"
            elif speaking_b and not speaking_a:
                last_active_speaker = "host_b"
            elif speaking_a and speaking_b:
                if step.text_a.strip() and not step.text_b.strip():
                    last_active_speaker = "host_a"
                elif step.text_b.strip() and not step.text_a.strip():
                    last_active_speaker = "host_b"

            if speaking_a or speaking_b:
                mutual_pad_run = 0
            else:
                mutual_pad_run += 1
                total_mutual_pad_frames += 1
                if mutual_pad_run > max_mutual_pad_run:
                    max_mutual_pad_run = mutual_pad_run

            if tick % 15 == 0:
                elapsed_audio_s = (tick + 1) * FRAME_SAMPLES / float(SAMPLE_RATE_NATIVE)
                shown_elapsed_s = float(report_offset_s) + elapsed_audio_s
                shown_total_s = float(report_total_s) if report_total_s is not None else eff_target_s
                if on_frame_progress is not None:
                    on_frame_progress(shown_elapsed_s, shown_total_s)
                report(
                    f"Streaming 7.5 Hz dual stems · {shown_elapsed_s:.1f}s / {shown_total_s:.0f}s "
                    f"(A:{a_spoke_frames}f B:{b_spoke_frames}f)"
                )

            if step.msg_a.get("done") and step.msg_b.get("done"):
                stopped_naturally = True
                stop_reason = "model_done"
                final_ending_state = _conversation_ending_state(
                    buf_a, buf_b,
                    last_active_speaker=last_active_speaker,
                    last_voiced_tick_a=last_voiced_tick_a,
                    last_voiced_tick_b=last_voiced_tick_b,
                    cur_tick=tick,
                )
                break

            both_exchanged = a_spoke_frames >= 4 and b_spoke_frames >= 4

            # Prevent false dead-air aborts when hosts land their closing beat early and pause quietly
            # before early_stop_frames (or when a non-final long-chapter leg naturally pauses).
            if both_exchanged and tick >= MIN_SCENE_FRAMES and mutual_pad_run >= EARLY_CLOSING_PAUSE_FRAMES:
                has_early_tx = bool(a_transcript or b_transcript)
                early_ending = _conversation_ending_state(
                    buf_a, buf_b,
                    last_active_speaker=last_active_speaker,
                    last_voiced_tick_a=last_voiced_tick_a,
                    last_voiced_tick_b=last_voiced_tick_b,
                    cur_tick=tick,
                )
                early_recent = "".join(chrono_tx[-80:])
                early_beat_hit = _final_beat_landed(early_recent, final_beat_text) if final_beat_text else False
                early_closing_hit = _has_closing_cue(
                    early_recent,
                    is_final_chapter=is_final_chapter,
                    next_chapter_title=next_chapter_title,
                )
                if allow_early_closing and has_early_tx and early_ending == "complete" and (early_beat_hit or early_closing_hit):
                    trim_excess = max(0, mutual_pad_run - MUTUAL_PAD_FRAMES)
                    if trim_excess > 0 and len(frames_a) > trim_excess:
                        frames_a = frames_a[:-trim_excess]
                        frames_b = frames_b[:-trim_excess]
                        total_mutual_pad_frames = max(0, total_mutual_pad_frames - trim_excess)
                        max_mutual_pad_run = min(max_mutual_pad_run, MUTUAL_PAD_FRAMES)
                    stopped_naturally = True
                    stop_reason = "early_closing_pause"
                    final_ending_state = "complete"
                    break
                if (not allow_early_closing) and mutual_pad_run >= NON_FINAL_LEG_PAUSE_FRAMES and early_ending == "complete":
                    trim_excess = max(0, mutual_pad_run - 2)
                    if trim_excess > 0 and len(frames_a) > trim_excess:
                        frames_a = frames_a[:-trim_excess]
                        frames_b = frames_b[:-trim_excess]
                        total_mutual_pad_frames = max(0, total_mutual_pad_frames - trim_excess)
                        max_mutual_pad_run = min(max_mutual_pad_run, 2)
                    stopped_naturally = True
                    stop_reason = "leg_early_pause"
                    final_ending_state = "complete"
                    break

            # Abort early if both hosts stall into unbroken dead air instead of streaming silent frames to max cap.
            startup_stalled = (a_spoke_frames == 0 and b_spoke_frames == 0 and mutual_pad_run >= DEAD_AIR_STARTUP_ABORT_FRAMES)
            mid_stalled = mutual_pad_run >= DEAD_AIR_MID_ABORT_FRAMES
            if startup_stalled or mid_stalled:
                dead_air_stall = True
                stop_reason = "dead_air_stall"
                gap_s = mutual_pad_run * FRAME_SAMPLES / float(SAMPLE_RATE_NATIVE)
                print(
                    f"[podcast:haru] Aborting stalled chapter at tick {tick} after {gap_s:.1f}s continuous dead air "
                    f"(A:{a_spoke_frames}f B:{b_spoke_frames}f)",
                    flush=True,
                )
                break

            if not both_exchanged or mutual_pad_run == 0 or tick < early_stop_frames:
                continue

            has_transcript = bool(a_transcript or b_transcript)
            ending_state = _conversation_ending_state(
                buf_a, buf_b,
                last_active_speaker=last_active_speaker,
                last_voiced_tick_a=last_voiced_tick_a,
                last_voiced_tick_b=last_voiced_tick_b,
                cur_tick=tick,
            )
            final_ending_state = ending_state
            recent_combined = "".join(chrono_tx[-80:])
            beat_landed = _final_beat_landed(recent_combined, final_beat_text) if final_beat_text else False
            closing_hit = _has_closing_cue(
                recent_combined,
                is_final_chapter=is_final_chapter,
                next_chapter_title=next_chapter_title,
            )
            semantic_done = beat_landed or closing_hit

            # Bookmark every clean completed-sentence pause in the closing zone as a safe rollback point.
            clean_bookmark_ok = (
                (has_transcript and ending_state == "complete" and (mutual_pad_run >= 2 or tick >= target_frames))
                or (not has_transcript and mutual_pad_run >= 3)
            )
            if clean_bookmark_ok:
                base_score = 100 if closing_hit else (70 if beat_landed else 30)
                gap_bonus = 25 if mutual_pad_run >= 3 else (15 if mutual_pad_run >= 2 else 0)
                dist_ratio = abs(tick - target_frames) / float(max(1, target_frames))
                prox_bonus = int(round(max(0.0, 1.0 - dist_ratio * 2.5) * 20.0))
                cand_score = base_score + gap_bonus + prox_bonus
                if best_clean_cut is None or cand_score >= best_clean_cut["score"] - 5:
                    best_clean_cut = {
                        "cut_frame": tick + 1,
                        "score": cand_score,
                        "tx_a_len": len(a_transcript),
                        "tx_b_len": len(b_transcript),
                        "semantic_done": semantic_done,
                        "last_speaker": last_active_speaker,
                    }

            if has_transcript:
                if ending_state == "complete":
                    # 1) Early clean landing: hosts already finished the final beat / closing cue and paused.
                    if semantic_done and mutual_pad_run >= 4:
                        stopped_naturally = True
                        stop_reason = "beat_landed_early" if tick < min_stop_frames else "beat_landed"
                        break
                    # 2) Inside target window once final beat / closing cue landed: 400 ms clean pause suffices.
                    if semantic_done and tick >= min_stop_frames and mutual_pad_run >= 3:
                        stopped_naturally = True
                        stop_reason = "beat_landed"
                        break
                    # 3) Standard target window: complete sentence + full mutual pause (667 ms).
                    if tick >= min_stop_frames and mutual_pad_run >= MUTUAL_PAD_FRAMES:
                        stopped_naturally = True
                        stop_reason = "clean_pause"
                        break
                    # 4) Past target_duration_s: complete sentence + clear 400 ms pause (3 frames).
                    if tick >= target_frames and mutual_pad_run >= 3:
                        stopped_naturally = True
                        stop_reason = "target_clean_pause"
                        break
                    # 5) Late grace window (+6s past target): take any 267 ms (2-frame) completed-sentence pause.
                    if tick >= late_grace_frames and mutual_pad_run >= 2:
                        stopped_naturally = True
                        stop_reason = "grace_clean_pause"
                        break
                elif ending_state == "unpunctuated":
                    # Require a genuinely long pause (~1.07 s) past target before trusting unpunctuated text.
                    if tick >= target_frames and mutual_pad_run >= 8:
                        stopped_naturally = True
                        stop_reason = "unpunctuated_long_pause"
                        break
                else:
                    # Never stop on short pauses after an unanswered question (`?`) or mid-clause (`,`, `—`).
                    # Only concede if silence drags >= 1.6 s in the late grace window.
                    if tick >= late_grace_frames and mutual_pad_run >= 12:
                        stopped_naturally = True
                        stop_reason = f"conceded_{ending_state}"
                        break
            else:
                # Audio-only fallback when the server emits no transcript deltas.
                if tick >= min_stop_frames and mutual_pad_run >= MUTUAL_PAD_FRAMES:
                    stopped_naturally = True
                    stop_reason = "acoustic_pause"
                    break
                if tick >= target_frames and mutual_pad_run >= max(4, MUTUAL_PAD_FRAMES - 1):
                    stopped_naturally = True
                    stop_reason = "acoustic_target_pause"
                    break

        if not stopped_naturally and not dead_air_stall:
            final_ending_state = _conversation_ending_state(
                buf_a, buf_b,
                last_active_speaker=last_active_speaker,
                last_voiced_tick_a=last_voiced_tick_a,
                last_voiced_tick_b=last_voiced_tick_b,
                cur_tick=len(frames_a) - 1,
            )

        # Tier 1 safety net: if we hit the grace cap mid-thought, roll back to the best bookmarked clean sentence pause.
        needs_wrap_up = False
        if not stopped_naturally and not dead_air_stall and max_frames is None:
            min_rollback_frame = max(MIN_SCENE_FRAMES, int(round(target_frames * CLEAN_CUT_MIN_RATIO)))
            if best_clean_cut is not None and best_clean_cut["cut_frame"] >= min_rollback_frame:
                cut_n = int(best_clean_cut["cut_frame"])
                frames_a = frames_a[:cut_n]
                frames_b = frames_b[:cut_n]
                a_transcript = a_transcript[: int(best_clean_cut["tx_a_len"])]
                b_transcript = b_transcript[: int(best_clean_cut["tx_b_len"])]
                last_active_speaker = str(best_clean_cut.get("last_speaker") or last_active_speaker)
                trimmed_to_clean = True
                stopped_naturally = True
                final_ending_state = "complete"
                if best_clean_cut.get("semantic_done"):
                    stop_reason = "rollback_clean_beat"
                    needs_wrap_up = False
                else:
                    stop_reason = "rollback_clean_sentence"
                    # They stopped cleanly on a sentence, not a closing beat — request a brief closing turn.
                    needs_wrap_up = True
            else:
                needs_wrap_up = bool(a_spoke_frames >= 4 or b_spoke_frames >= 4)
        elif stopped_naturally and not dead_air_stall and max_frames is None:
            if final_ending_state in {"question", "trailing_clause"}:
                needs_wrap_up = True

        full_a = " ".join("".join(a_transcript).split()).strip()
        full_b = " ".join("".join(b_transcript).split()).strip()
        if transcript_out is not None:
            transcript_out["host_a"] = full_a[:4000]
            transcript_out["host_b"] = full_b[:4000]
        if meta_out is not None:
            meta_out["hit_hard_cap"] = (not stopped_naturally) and (not dead_air_stall) and (mutual_pad_run == 0)
            meta_out["dead_air_stall"] = dead_air_stall
            meta_out["max_gap_s"] = round(max_mutual_pad_run * FRAME_SAMPLES / float(SAMPLE_RATE_NATIVE), 2)
            meta_out["dead_air_ratio"] = round(total_mutual_pad_frames / float(max(1, len(frames_a))), 3)
            meta_out["a_spoke_frames"] = a_spoke_frames
            meta_out["b_spoke_frames"] = b_spoke_frames
            meta_out["stop_reason"] = stop_reason
            meta_out["ending_state"] = final_ending_state
            meta_out["trimmed_to_clean_boundary"] = trimmed_to_clean
            meta_out["needs_wrap_up"] = needs_wrap_up
            meta_out["last_speaker"] = last_active_speaker
        print(
            f"[podcast:haru] Streamed {len(frames_a)} frames ({len(frames_a) * FRAME_SAMPLES / SAMPLE_RATE_NATIVE:.1f}s) "
            f"[{stop_reason} · {final_ending_state}] | "
            f"A({a_spoke_frames}f): {full_a[:120]!r} | B({b_spoke_frames}f): {full_b[:120]!r}",
            flush=True,
        )
        return np.concatenate(frames_a), np.concatenate(frames_b)


def _run_seamless_wrap_up(
    config: HaruServerConfig,
    *,
    project: dict[str, Any],
    scene_index: int,
    preset_a_path: Path,
    preset_b_path: Path,
    raw_a: np.ndarray,
    raw_b: np.ndarray,
    tx_buf: dict[str, str],
    last_speaker: str,
    guidance_scale: float,
    language_override: str | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Append a short, seamless closing turn (crossfaded onto `raw_a`/`raw_b`) when a chapter hits cap mid-thought."""
    closing_speaker = "host_b" if last_speaker == "host_a" else "host_a"
    card_a, card_b, _lang = compile_wrap_up_cards(
        project,
        scene_index,
        recent_transcript=tx_buf,
        closing_speaker=closing_speaker,
        language_override=language_override,
    )
    ref_a_b64 = base64.b64encode(
        pcm.encode_wav(
            chain_reference_samples(preset_a_path, raw_a, anchor_seconds=WRAP_UP_ANCHOR_SECONDS),
            SAMPLE_RATE_NATIVE,
        )
    ).decode("ascii")
    ref_b_b64 = base64.b64encode(
        pcm.encode_wav(
            chain_reference_samples(preset_b_path, raw_b, anchor_seconds=WRAP_UP_ANCHOR_SECONDS),
            SAMPLE_RATE_NATIVE,
        )
    ).decode("ascii")

    max_wrap_frames = max(16, int(round(WRAP_UP_MAX_SECONDS * SAMPLE_RATE_NATIVE / FRAME_SAMPLES)))
    temp, top_k, top_p = _sampling_for_guidance(guidance_scale)
    seed_a = random.randint(1, 2_147_483_000)
    seed_b = (seed_a + random.randint(17, 99991)) % 2_147_483_000 + 1

    sid = str((project.get("scenes") or [{}])[scene_index].get("scene_id") or f"sc_{scene_index + 1:02d}")
    report(f"Landing seamless closing wrap-up for {sid}…")
    pair, tick0 = HaruDuplexPair.open(
        config,
        card_a=card_a,
        card_b=card_b,
        ref_a_b64=ref_a_b64,
        ref_b_b64=ref_b_b64,
        guidance_scale=min(GUIDANCE_RANGE[1], guidance_scale + 0.05),
        speak_first_a=(closing_speaker == "host_a"),
        temperature=min(0.68, temp),
        top_k=top_k,
        top_p=top_p,
        seed_a=seed_a,
        seed_b=seed_b,
        timeout=90.0,
        label_prefix="wrap",
    )
    with pair:
        last_a, last_b = tick0.frame_a, tick0.frame_b
        w_frames_a: list[np.ndarray] = [last_a]
        w_frames_b: list[np.ndarray] = [last_b]
        w_tx_a: list[str] = [tick0.text_a] if tick0.text_a else []
        w_tx_b: list[str] = [tick0.text_b] if tick0.text_b else []
        buf_a, buf_b = tick0.text_a, tick0.text_b
        voiced_a = 1 if (tick0.text_a.strip() or rms(last_a) >= PAD_RMS_THRESHOLD) else 0
        voiced_b = 1 if (tick0.text_b.strip() or rms(last_b) >= PAD_RMS_THRESHOLD) else 0
        last_va = 0 if voiced_a else -100
        last_vb = 0 if voiced_b else -100
        active_spk = "host_a" if voiced_a else ("host_b" if voiced_b else closing_speaker)
        pad_run = 0 if (voiced_a or voiced_b) else 1
        clean_cut: tuple[int, int, int] | None = None
        ended_cleanly = False

        for tick in range(1, max_wrap_frames):
            check_cancelled()
            step = pair.step(last_b, last_a, tick_label=f"wrap {tick}")
            w_frames_a.append(step.frame_a)
            w_frames_b.append(step.frame_b)
            last_a, last_b = step.frame_a, step.frame_b

            sp_a = bool(step.text_a.strip()) or (not bool(step.msg_a.get("is_pad")) and rms(step.frame_a) >= PAD_RMS_THRESHOLD)
            sp_b = bool(step.text_b.strip()) or (not bool(step.msg_b.get("is_pad")) and rms(step.frame_b) >= PAD_RMS_THRESHOLD)
            if step.text_a:
                buf_a += step.text_a
                w_tx_a.append(step.text_a)
            if step.text_b:
                buf_b += step.text_b
                w_tx_b.append(step.text_b)
            if sp_a:
                voiced_a += 1
                last_va = tick
            if sp_b:
                voiced_b += 1
                last_vb = tick
            if sp_a and not sp_b:
                active_spk = "host_a"
            elif sp_b and not sp_a:
                active_spk = "host_b"

            if sp_a or sp_b:
                pad_run = 0
            else:
                pad_run += 1

            total_voiced = voiced_a + voiced_b
            if step.msg_a.get("done") and step.msg_b.get("done"):
                ended_cleanly = total_voiced >= 6
                break
            if pad_run >= 30:  # ~4 s unbroken dead air -> abort wrap-up cleanly
                break

            w_state = _conversation_ending_state(
                buf_a, buf_b,
                last_active_speaker=active_spk,
                last_voiced_tick_a=last_va,
                last_voiced_tick_b=last_vb,
                cur_tick=tick,
            )
            has_w_tx = bool(w_tx_a or w_tx_b)
            if total_voiced >= 10 and pad_run >= 2 and (w_state == "complete" or not has_w_tx):
                clean_cut = (tick + 1, len(w_tx_a), len(w_tx_b))
            if total_voiced >= 10 and pad_run >= 3 and (w_state == "complete" or (not has_w_tx and pad_run >= 4)):
                ended_cleanly = True
                break
            if total_voiced >= 10 and pad_run >= 7 and w_state != "question":
                ended_cleanly = True
                break

        if not ended_cleanly and clean_cut is not None:
            cut_n, tx_a_n, tx_b_n = clean_cut
            w_frames_a = w_frames_a[:cut_n]
            w_frames_b = w_frames_b[:cut_n]
            w_tx_a = w_tx_a[:tx_a_n]
            w_tx_b = w_tx_b[:tx_b_n]
            ended_cleanly = True

        if not ended_cleanly or (voiced_a + voiced_b) < 6:
            return raw_a, raw_b, False

        wrap_a = np.concatenate(w_frames_a)
        wrap_b = np.concatenate(w_frames_b)
        merged_a = _crossfade_concat(raw_a, wrap_a)
        merged_b = _crossfade_concat(raw_b, wrap_b)
        add_a = " ".join("".join(w_tx_a).split()).strip()
        add_b = " ".join("".join(w_tx_b).split()).strip()
        if add_a:
            tx_buf["host_a"] = f"{tx_buf.get('host_a', '').strip()} {add_a}".strip()[:4000]
        if add_b:
            tx_buf["host_b"] = f"{tx_buf.get('host_b', '').strip()} {add_b}".strip()[:4000]
        print(
            f"[podcast:haru] Appended seamless wrap-up ({len(w_frames_a) * FRAME_SAMPLES / SAMPLE_RATE_NATIVE:.1f}s) "
            f"for {sid}: A={add_a[:80]!r} | B={add_b[:80]!r}",
            flush=True,
        )
        return merged_a, merged_b, True


def _plan_chapter_legs(
    target_duration_s: int,
    beats: list[dict[str, Any]],
) -> list[tuple[int, list[dict[str, Any]]]]:
    """Split long chapters (>95 s) into ~60–75 s seamless legs so Haru fills the full target duration."""
    dur = max(SCENE_DURATION_RANGE_S[0], min(SCENE_DURATION_RANGE_S[1], int(target_duration_s)))
    if dur <= LONG_CHAPTER_LEG_THRESHOLD_S:
        return [(dur, list(beats))]
    num_legs = max(2, min(4, int(math.ceil(dur / LONG_CHAPTER_TARGET_LEG_S))))
    base_dur = dur // num_legs
    rem_dur = dur - base_dur * num_legs
    leg_durs = [base_dur + (1 if i < rem_dur else 0) for i in range(num_legs)]

    if not beats:
        return [(d, []) for d in leg_durs]

    # Distribute beats in order across legs, always reserving the final beat for the final leg.
    if len(beats) == 1:
        chunks: list[list[dict[str, Any]]] = [[] for _ in range(num_legs)]
        chunks[-1] = [beats[0]]
        return list(zip(leg_durs, chunks))

    closing_beat = beats[-1]
    body_beats = beats[:-1]
    chunks = [[] for _ in range(num_legs)]
    for i, beat in enumerate(body_beats):
        leg_idx = min(num_legs - 1, int(i * num_legs / max(1, len(body_beats))))
        # Keep the final leg focused on closing when body_beats <= num_legs - 1.
        if len(body_beats) < num_legs:
            leg_idx = min(num_legs - 2, i)
        chunks[leg_idx].append(beat)
    chunks[-1].append(closing_beat)
    return list(zip(leg_durs, chunks))


def render_dual_stem_scene(
    project: dict[str, Any],
    project_dir: Path,
    scene_index: int,
    runtime: RuntimeConfig,
    *,
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    guidance_scale: float | None = None,
    director_tweak: str | None = None,
    target_duration_s: int | None = None,
    language_override: str | None = None,
    chain_prev_scene: bool = True,
    ensure_server_ready: bool = True,
    auto_qc: bool = True,
    max_auto_retries: int = 1,
    min_score_to_replace: int | None = None,
    num_takes: int = 1,
    on_frame_progress: Callable[[float, float], None] | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    """Render (or ripple-safely regenerate up to 4 parallel takes of) one podcast chapter into isolated Host A & Host B WAV stems."""
    from . import decision as podcast_decision

    scene = resolve_scene_index(project, scene_index)
    scenes = project["scenes"]
    sid = scene["scene_id"]
    eff_takes = max(1, min(MAX_PARALLEL_TAKES, int(num_takes or 1)))

    cfg = HaruServerConfig.from_project(project)
    if ensure_server_ready:
        server = shared_haru_server(runtime, cfg)
        server.ensure_ready(free_gpu, hf_token=hf_token, report=report)

    host_a_cfg = project["speakers"]["host_a"]
    host_b_cfg = project["speakers"]["host_b"]
    preset_a_path = resolve_preset_audio(host_a_cfg.get("preset_id") or "", runtime)
    preset_b_path = resolve_preset_audio(host_b_cfg.get("preset_id") or "", runtime)

    prev_a = (
        resolve_project_file(project_dir, scenes[scene_index - 1]["stems"]["host_a_wav"])
        if chain_prev_scene and scene_index > 0
        else None
    )
    prev_b = (
        resolve_project_file(project_dir, scenes[scene_index - 1]["stems"]["host_b_wav"])
        if chain_prev_scene and scene_index > 0
        else None
    )

    eff_guidance = clamp(
        float(guidance_scale if guidance_scale is not None else scene.get("guidance_scale", DEFAULT_GUIDANCE_SCALE)),
        *GUIDANCE_RANGE,
    )
    eff_tweak = str(director_tweak if director_tweak is not None else scene.get("director_tweak", "")).strip()
    eff_duration_s = int(
        round(
            clamp(
                float(target_duration_s if target_duration_s is not None else scene.get("target_duration_s", DEFAULT_SCENE_DURATION_S)),
                float(SCENE_DURATION_RANGE_S[0]),
                float(SCENE_DURATION_RANGE_S[1]),
            )
        )
    )

    lang_warnings = check_language_mismatches(project, runtime)
    for w in lang_warnings:
        print(f"[podcast:haru] WARNING: {w}", flush=True)

    prev_a_samples = load_mono_24k(prev_a) if prev_a is not None and prev_a.is_file() else None
    prev_b_samples = load_mono_24k(prev_b) if prev_b is not None and prev_b.is_file() else None
    ref_a_b64 = base64.b64encode(pcm.encode_wav(chain_reference_samples(preset_a_path, prev_a_samples), SAMPLE_RATE_NATIVE)).decode("ascii")
    ref_b_b64 = base64.b64encode(pcm.encode_wav(chain_reference_samples(preset_b_path, prev_b_samples), SAMPLE_RATE_NATIVE)).decode("ascii")

    beats = [b for b in (scene.get("display_script") or []) if isinstance(b, dict) and str(b.get("text") or "").strip()]
    final_beat_text = str(beats[-1].get("text") or "").strip() if beats else ""
    is_final_chapter = scene_index >= len(scenes) - 1
    next_scene = scenes[scene_index + 1] if not is_final_chapter else None
    next_chapter_title = str(next_scene.get("title") or next_scene.get("scene_id") or "") if next_scene else ""

    def _run_attempt(
        attempt_tweak: str,
        attempt_guidance: float,
        attempt_num: int,
        *,
        take_tag: str = "",
        frame_progress_cb: Callable[[float, float], None] | None = on_frame_progress,
        report_cb: Callable[[str], None] = report,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, str], dict[str, Any], str]:
        # Run a single continuous Haru session for the full target window (just like Live Studio)
        # so progress always reflects `eff_duration_s` and Haru keeps natural flow without artificial splits.
        # Only if the session stalls mid-chapter or finishes far short of `eff_duration_s` do we
        # seamlessly continue on demand with a 3.5 s audio tail and the quieter host taking the lead.
        card_a, card_b, lang_code = compile_scene_cards(
            project,
            scene_index,
            director_tweak=attempt_tweak,
            target_duration_s=eff_duration_s,
            language_override=language_override,
            include_closing=True,
        )
        if take_tag:
            prefix = f"Rendering {sid} {take_tag} [{lang_code.upper()}]"
        else:
            prefix = f"Auto-retry {sid} [{lang_code.upper()}]" if attempt_num > 1 else f"Rendering {sid} [{lang_code.upper()}]"
        report_cb(f"{prefix} via {cfg.backend} · {eff_duration_s}s window · cfg {attempt_guidance:.2f}")

        tx_buf: dict[str, str] = {"host_a": "", "host_b": ""}
        meta_buf: dict[str, Any] = {}
        raw_a, raw_b = _run_crosswired_websocket_scene(
            cfg,
            ref_a_b64=ref_a_b64,
            ref_b_b64=ref_b_b64,
            card_a=card_a,
            card_b=card_b,
            guidance_scale=attempt_guidance,
            target_duration_s=eff_duration_s,
            final_beat_text=final_beat_text,
            is_final_chapter=is_final_chapter,
            next_chapter_title=next_chapter_title,
            allow_early_closing=True,
            report_offset_s=0.0,
            report_total_s=float(eff_duration_s),
            transcript_out=tx_buf,
            meta_out=meta_buf,
            on_frame_progress=frame_progress_cb,
            report=report_cb,
        )

        # On-demand seamless continuation: if Haru stalled after real speech OR ended far short of a long
        # target window (< 65% with >= 25s remaining), trim any trailing silence, hand the mic to the
        # quieter host, and seamlessly continue until reaching `eff_duration_s` (at most 2 continuations).
        max_continuations = 2
        for cont_idx in range(1, max_continuations + 1):
            voiced_a_total = int(meta_buf.get("a_spoke_frames") or 0)
            voiced_b_total = int(meta_buf.get("b_spoke_frames") or 0)
            if (voiced_a_total + voiced_b_total) < 8:
                # Pure startup silence — don't chain off empty audio; let QC / retry handle cleanly.
                break
            trimmed_a, trimmed_b = _trim_trailing_silence(raw_a, raw_b, keep_pad_frames=2)
            elapsed_s = len(trimmed_a) / float(SAMPLE_RATE_NATIVE)
            remaining_s = float(eff_duration_s) - elapsed_s
            stalled_mid = bool(meta_buf.get("dead_air_stall"))
            short_long_chapter = (
                eff_duration_s >= 90
                and elapsed_s < float(eff_duration_s) * 0.65
                and remaining_s >= 25.0
            )
            if not ((stalled_mid and remaining_s >= 15.0) or short_long_chapter):
                break

            raw_a, raw_b = trimmed_a, trimmed_b
            leg_target_s = int(round(clamp(remaining_s, 20.0, float(SCENE_DURATION_RANGE_S[1]))))
            # If one host stayed quiet during the stall (e.g. A:3f vs B:63f), give the floor to the quieter host!
            if stalled_mid and voiced_a_total != voiced_b_total:
                next_spk = "host_a" if voiced_a_total < voiced_b_total else "host_b"
            else:
                last_spk = str(meta_buf.get("last_speaker") or "host_a")
                next_spk = "host_b" if last_spk == "host_a" else "host_a"

            cont_a, cont_b, _ = compile_continuation_cards(
                project,
                scene_index,
                recent_transcript=tx_buf,
                remaining_beats=beats[-2:] if len(beats) >= 2 else beats,
                target_duration_s=leg_target_s,
                is_final_leg=True,
                next_speaker=next_spk,
                director_tweak=attempt_tweak,
                language_override=language_override,
            )
            cont_ref_a = base64.b64encode(
                pcm.encode_wav(
                    chain_reference_samples(preset_a_path, raw_a, anchor_seconds=WRAP_UP_ANCHOR_SECONDS),
                    SAMPLE_RATE_NATIVE,
                )
            ).decode("ascii")
            cont_ref_b = base64.b64encode(
                pcm.encode_wav(
                    chain_reference_samples(preset_b_path, raw_b, anchor_seconds=WRAP_UP_ANCHOR_SECONDS),
                    SAMPLE_RATE_NATIVE,
                )
            ).decode("ascii")

            reason_lbl = "recovering pause" if stalled_mid else "continuing"
            report_cb(
                f"{prefix} · {reason_lbl} ({elapsed_s:.0f}s / {eff_duration_s}s)…"
            )
            leg_tx: dict[str, str] = {"host_a": "", "host_b": ""}
            leg_meta: dict[str, Any] = {}
            seg_a, seg_b = _run_crosswired_websocket_scene(
                cfg,
                ref_a_b64=cont_ref_a,
                ref_b_b64=cont_ref_b,
                card_a=cont_a,
                card_b=cont_b,
                guidance_scale=attempt_guidance,
                target_duration_s=leg_target_s,
                final_beat_text=final_beat_text,
                is_final_chapter=is_final_chapter,
                next_chapter_title=next_chapter_title,
                allow_early_closing=True,
                report_offset_s=elapsed_s,
                report_total_s=float(eff_duration_s),
                transcript_out=leg_tx,
                meta_out=leg_meta,
                on_frame_progress=frame_progress_cb,
                report=report_cb,
            )
            leg_voiced = int(leg_meta.get("a_spoke_frames") or 0) + int(leg_meta.get("b_spoke_frames") or 0)
            if leg_meta.get("dead_air_stall") and leg_voiced < 4:
                meta_buf["dead_air_stall"] = True
                break
            raw_a = _crossfade_concat(raw_a, seg_a)
            raw_b = _crossfade_concat(raw_b, seg_b)
            if leg_tx.get("host_a"):
                tx_buf["host_a"] = f"{tx_buf.get('host_a', '').strip()} {leg_tx['host_a']}".strip()[:4000]
            if leg_tx.get("host_b"):
                tx_buf["host_b"] = f"{tx_buf.get('host_b', '').strip()} {leg_tx['host_b']}".strip()[:4000]
            meta_buf["hit_hard_cap"] = bool(leg_meta.get("hit_hard_cap"))
            meta_buf["dead_air_stall"] = bool(leg_meta.get("dead_air_stall"))
            meta_buf["max_gap_s"] = float(leg_meta.get("max_gap_s") or 0.0)
            meta_buf["a_spoke_frames"] = voiced_a_total + int(leg_meta.get("a_spoke_frames") or 0)
            meta_buf["b_spoke_frames"] = voiced_b_total + int(leg_meta.get("b_spoke_frames") or 0)
            meta_buf["stop_reason"] = leg_meta.get("stop_reason") or meta_buf.get("stop_reason")
            meta_buf["ending_state"] = leg_meta.get("ending_state") or meta_buf.get("ending_state")
            meta_buf["needs_wrap_up"] = bool(leg_meta.get("needs_wrap_up"))
            meta_buf["last_speaker"] = str(leg_meta.get("last_speaker") or next_spk)
            meta_buf["continuations"] = cont_idx

        if meta_buf.get("needs_wrap_up") and not meta_buf.get("dead_air_stall"):
            try:
                raw_a, raw_b, wrapped = _run_seamless_wrap_up(
                    cfg,
                    project=project,
                    scene_index=scene_index,
                    preset_a_path=preset_a_path,
                    preset_b_path=preset_b_path,
                    raw_a=raw_a,
                    raw_b=raw_b,
                    tx_buf=tx_buf,
                    last_speaker=str(meta_buf.get("last_speaker") or "host_a"),
                    guidance_scale=attempt_guidance,
                    language_override=language_override,
                    report=report_cb,
                )
                if wrapped:
                    meta_buf["wrap_up_appended"] = True
                    meta_buf["hit_hard_cap"] = False
                    meta_buf["ending_state"] = "complete"
                    meta_buf["needs_wrap_up"] = False
            except Exception as exc:
                print(f"[podcast:haru] Seamless wrap-up skipped for {sid} ({exc})", flush=True)
        st_a, st_b = apply_boundary_pad_and_fade(raw_a, raw_b)
        return st_a, st_b, tx_buf, meta_buf, lang_code

    alternate_takes: list[dict[str, Any]] = []
    kept_take = 1
    generated_takes = 1

    if eff_takes == 1:
        stem_a, stem_b, captured_tx, run_meta, script_lang = _run_attempt(eff_tweak, eff_guidance, 1)
        best_guidance = eff_guidance
        decision_verdict: dict[str, Any] | None = None
        attempts_used = 1

        if auto_qc:
            qc_label = "Gemini Decision" if podcast_decision.available() else "local QC"
            report(f"Scoring {sid} take 1 with {qc_label}…")
            decision_verdict = podcast_decision.evaluate_chapter_take(
                project,
                project_dir,
                scene_index,
                stem_a=stem_a,
                stem_b=stem_b,
                transcript=captured_tx,
                hit_hard_cap=bool(run_meta.get("hit_hard_cap")),
                dead_air_stall=bool(run_meta.get("dead_air_stall")),
                ending_state=str(run_meta.get("ending_state") or ""),
                preset_a_path=preset_a_path,
                preset_b_path=preset_b_path,
            )
            if decision_verdict.get("should_retry") and max(0, int(max_auto_retries)) > 0:
                retry_tweak, retry_guidance = podcast_decision.build_retry_plan(
                    decision_verdict,
                    base_guidance=eff_guidance,
                    base_tweak=eff_tweak,
                    lang=script_lang,
                )
                flags_summary = "; ".join(decision_verdict.get("flags") or []) or f"score {decision_verdict.get('score')}/100"
                print(
                    f"[podcast:decision] {sid} take 1 failed QC ({flags_summary}) — auto-retrying once (cfg {retry_guidance:.2f})",
                    flush=True,
                )
                report(f"{sid} QC flagged ({flags_summary}) · auto-retrying take 2…")
                attempts_used = 2
                cand_a, cand_b, cand_tx, cand_meta, _ = _run_attempt(retry_tweak, retry_guidance, 2)
                report(f"Scoring {sid} take 2 with {qc_label}…")
                cand_verdict = podcast_decision.evaluate_chapter_take(
                    project,
                    project_dir,
                    scene_index,
                    stem_a=cand_a,
                    stem_b=cand_b,
                    transcript=cand_tx,
                    hit_hard_cap=bool(cand_meta.get("hit_hard_cap")),
                    dead_air_stall=bool(cand_meta.get("dead_air_stall")),
                    ending_state=str(cand_meta.get("ending_state") or ""),
                    preset_a_path=preset_a_path,
                    preset_b_path=preset_b_path,
                )
                # Keep whichever take scored higher so an auto-retry can never regress quality.
                prev_score = int(decision_verdict.get("score") or 0)
                new_score = int(cand_verdict.get("score") or 0)
                if new_score >= prev_score:
                    stem_a, stem_b, captured_tx = cand_a, cand_b, cand_tx
                    best_guidance = retry_guidance
                    decision_verdict = {**cand_verdict, "attempts": attempts_used, "kept_attempt": 2, "previous_score": prev_score}
                else:
                    decision_verdict = {**decision_verdict, "attempts": attempts_used, "kept_attempt": 1, "retry_score": new_score}
            elif decision_verdict is not None:
                decision_verdict = {**decision_verdict, "attempts": attempts_used, "kept_attempt": 1}
    else:
        take_workers = eff_takes if cfg.backend == "haru_vllm" else 1
        mode_lbl = f"{take_workers}× parallel" if take_workers > 1 else "sequential"
        takes_lock = threading.Lock()
        active_take_status: dict[int, str] = {}
        active_take_fracs: dict[int, float] = {}
        done_takes = 0

        def _emit_takes_status() -> None:
            bits = [f"T{k}: {st}" for k, st in sorted(active_take_status.items())[:take_workers]]
            tail = " | ".join(bits)
            base_msg = f"Regenerating {sid} · {eff_takes} takes ({mode_lbl}, {done_takes}/{eff_takes} done)"
            report(f"{base_msg} · {tail}" if tail else base_msg)
            if on_frame_progress is not None:
                in_flight = sum(max(0.0, min(0.96, f)) for f in active_take_fracs.values())
                frac = min(0.98, (done_takes + in_flight) / float(eff_takes)) if done_takes < eff_takes else 0.99
                on_frame_progress(frac * float(eff_duration_s), float(eff_duration_s))

        def _take_worker(take_num: int) -> dict[str, Any]:
            check_cancelled()
            with takes_lock:
                active_take_status[take_num] = "starting…"
                active_take_fracs[take_num] = 0.02
                _emit_takes_status()

            def _take_report(msg: str) -> None:
                short = msg.replace("Streaming 7.5 Hz dual stems · ", "").strip()
                with takes_lock:
                    active_take_status[take_num] = short
                    _emit_takes_status()

            def _take_prog(elapsed_s: float, target_s: float) -> None:
                with takes_lock:
                    active_take_fracs[take_num] = min(0.96, elapsed_s / max(1.0, target_s))
                    _emit_takes_status()

            st_a, st_b, tx_b, m_b, l_code = _run_attempt(
                eff_tweak,
                eff_guidance,
                1,
                take_tag=f"take {take_num}/{eff_takes}",
                frame_progress_cb=_take_prog,
                report_cb=_take_report,
            )
            return {
                "take_num": take_num,
                "stem_a": st_a,
                "stem_b": st_b,
                "tx": tx_b,
                "meta": m_b,
                "lang": l_code,
                "guidance": eff_guidance,
                "decision": None,
            }

        report(
            f"Launching {eff_takes} takes for {sid} ({mode_lbl}"
            + (f" · {take_workers * 2} vLLM-Omni duplex sessions" if take_workers > 1 else "")
            + ")…"
        )
        candidates: list[dict[str, Any]] = []
        first_err: Exception | None = None
        with ThreadPoolExecutor(max_workers=take_workers, thread_name_prefix="haru-take") as pool:
            futures = {
                pool.submit(contextvars.copy_context().run, _take_worker, k): k
                for k in range(1, eff_takes + 1)
            }
            try:
                for fut in as_completed(futures):
                    take_num = futures[fut]
                    try:
                        cand = fut.result()
                    except JobCancelled:
                        for pending_fut in futures:
                            pending_fut.cancel()
                        raise
                    except Exception as exc:
                        if first_err is None:
                            first_err = exc
                        print(f"[podcast:haru] {sid} take {take_num}/{eff_takes} failed: {exc}", flush=True)
                        with takes_lock:
                            active_take_status.pop(take_num, None)
                            active_take_fracs.pop(take_num, None)
                            done_takes += 1
                            _emit_takes_status()
                        continue
                    candidates.append(cand)
                    with takes_lock:
                        active_take_status.pop(take_num, None)
                        active_take_fracs.pop(take_num, None)
                        done_takes += 1
                        _emit_takes_status()
            except Exception:
                for pending_fut in futures:
                    pending_fut.cancel()
                raise

        if not candidates:
            if first_err is not None:
                raise first_err
            raise H3Error(f"All {eff_takes} parallel takes failed for {sid}.")

        candidates.sort(key=lambda c: int(c["take_num"]))
        generated_takes = len(candidates)
        attempts_used = generated_takes
        best_guidance = eff_guidance
        decision_verdict = None

        if auto_qc:
            qc_label = "Gemini Decision" if podcast_decision.available() else "local QC"
            report(f"Scoring {generated_takes} take(s) for {sid} with {qc_label}…")

            def _score_candidate(cand: dict[str, Any]) -> tuple[int, dict[str, Any]]:
                check_cancelled()
                verdict = podcast_decision.evaluate_chapter_take(
                    project,
                    project_dir,
                    scene_index,
                    stem_a=cand["stem_a"],
                    stem_b=cand["stem_b"],
                    transcript=cand["tx"],
                    hit_hard_cap=bool(cand["meta"].get("hit_hard_cap")),
                    dead_air_stall=bool(cand["meta"].get("dead_air_stall")),
                    ending_state=str(cand["meta"].get("ending_state") or ""),
                    preset_a_path=preset_a_path,
                    preset_b_path=preset_b_path,
                )
                return int(cand["take_num"]), verdict

            verdicts_by_num: dict[int, dict[str, Any]] = {}
            with ThreadPoolExecutor(max_workers=min(generated_takes, MAX_PARALLEL_TAKES), thread_name_prefix="haru-qc") as qc_pool:
                qc_futs = {
                    qc_pool.submit(contextvars.copy_context().run, _score_candidate, cand): int(cand["take_num"])
                    for cand in candidates
                }
                for qc_fut in as_completed(qc_futs):
                    t_num, verdict = qc_fut.result()
                    verdicts_by_num[t_num] = verdict
            for cand in candidates:
                cand["decision"] = verdicts_by_num.get(int(cand["take_num"]))

            ranked = sorted(
                candidates,
                key=lambda c: (
                    bool((c.get("decision") or {}).get("pass", False)),
                    int((c.get("decision") or {}).get("score") or 0),
                    -int(c["take_num"]),
                ),
                reverse=True,
            )
            winner = ranked[0]
            alternate_takes = ranked[1:]
            kept_take = int(winner["take_num"])
            if isinstance(winner.get("decision"), dict):
                decision_verdict = {
                    **winner["decision"],
                    "attempts": generated_takes,
                    "kept_attempt": kept_take,
                    "parallel_takes": generated_takes,
                    "kept_take": kept_take,
                }
        else:
            winner = candidates[0]
            alternate_takes = candidates[1:]
            kept_take = int(winner["take_num"])

        stem_a = winner["stem_a"]
        stem_b = winner["stem_b"]
        captured_tx = winner["tx"]
        run_meta = winner["meta"]
        script_lang = winner["lang"]

    # If a caller supplied `min_score_to_replace` (e.g. post-wave sequential recovery),
    # avoid overwriting an existing better-scoring take on disk.
    if (
        min_score_to_replace is not None
        and decision_verdict is not None
        and int(decision_verdict.get("score") or 0) < int(min_score_to_replace)
    ):
        return {
            "scene_id": sid,
            "replaced": False,
            "score": int(decision_verdict.get("score") or 0),
            "decision": decision_verdict,
        }

    # Archive any previously rendered take for A/B rollback before overwriting active stems.
    archive_current_scene_take(project_dir, scene)

    out_a = resolve_project_file(project_dir, scene["stems"]["host_a_wav"])
    out_b = resolve_project_file(project_dir, scene["stems"]["host_b_wav"])
    pcm.write_wav(stem_a, SAMPLE_RATE_NATIVE, out_a)
    pcm.write_wav(stem_b, SAMPLE_RATE_NATIVE, out_b)

    # Save alternate takes from a multi-take parallel pass at the top of take_history for instant A/B compare.
    if alternate_takes:
        for alt in reversed(alternate_takes):
            save_archived_scene_take(
                project_dir,
                scene,
                stem_a=alt["stem_a"],
                stem_b=alt["stem_b"],
                guidance_scale=float(alt.get("guidance") or eff_guidance),
                director_tweak=eff_tweak,
                render_transcript=alt.get("tx"),
                decision=alt.get("decision"),
                label=f"Take {int(alt['take_num'])}/{generated_takes}",
            )

    scene["duration_samples"] = int(len(stem_a))
    scene["target_duration_s"] = eff_duration_s
    scene["guidance_scale"] = round(best_guidance, 2)
    scene["director_tweak"] = eff_tweak
    scene["render_transcript"] = captured_tx
    scene["take_pinned"] = False
    # Invalidate stale alignment from any prior take of this chapter.
    scene["words"] = []
    scene["aligned_stems_sig"] = ""
    if decision_verdict is not None:
        scene["decision"] = decision_verdict
    needs_retake = bool(decision_verdict is not None and not decision_verdict.get("pass", True))
    scene["needs_retake"] = needs_retake
    if language_override is not None:
        scene["language"] = language_override

    # If Track 3 SFX cues already exist on disk for this scene, keep sfx.wav length sample-locked.
    if any(resolve_project_file(project_dir, c["file"]).is_file() for c in scene.get("sfx_cues") or []):
        from . import post

        post.composite_scene_sfx(project, project_dir, scene_index)
    return {
        "scene_id": sid,
        "language": script_lang,
        "duration_samples": int(len(stem_a)),
        "target_duration_s": eff_duration_s,
        "guidance_scale": round(best_guidance, 2),
        "director_tweak": eff_tweak,
        "render_transcript": captured_tx,
        "decision": decision_verdict,
        "needs_retake": needs_retake,
        "take_pinned": False,
        "take_history": list(scene.get("take_history") or []),
        "attempts": attempts_used,
        "num_takes": generated_takes,
        "kept_take": kept_take,
        "frames": int(len(stem_a) // FRAME_SAMPLES),
        "duration_s": round(len(stem_a) / float(SAMPLE_RATE_NATIVE), 3),
        "host_a_wav": str(out_a),
        "host_b_wav": str(out_b),
    }


def render_dual_stem_scenes_batch(
    project: dict[str, Any],
    project_dir: Path,
    scene_indices: list[int],
    runtime: RuntimeConfig,
    *,
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    parallel_scenes: int | None = None,
    num_takes: int = 1,
    guidance_scale: float | None = None,
    director_tweak: str | None = None,
    target_duration_s: int | None = None,
    language_override: str | None = None,
    auto_qc: bool = True,
    on_scene_done: Callable[[int, dict[str, Any]], None] | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> list[dict[str, Any]]:
    """Render 1 or more podcast chapters, running up to `parallel_scenes` chapters or `num_takes` parallel takes on vLLM-Omni (`haru_vllm`)."""
    if not scene_indices:
        return []
    cfg = HaruServerConfig.from_project(project)
    serving_cfg = project.get("serving") if isinstance(project.get("serving"), dict) else {}
    eff_takes = max(1, min(MAX_PARALLEL_TAKES, int(num_takes or 1)))
    req_par = parallel_scenes if parallel_scenes is not None else int(serving_cfg.get("parallel_scenes") or DEFAULT_PARALLEL_SCENES)
    max_ch_par = max(1, MAX_PARALLEL_SCENES // eff_takes)
    eff_parallel = (
        1
        if len(scene_indices) <= 1 or cfg.backend != "haru_vllm"
        else max(1, min(max_ch_par, int(req_par), len(scene_indices)))
    )
    total = len(scene_indices)

    def _push_progress(done_n: int, active_fracs: dict[str, float], stage: str = "Rendering chapters") -> None:
        if on_progress is None:
            return
        in_flight_sum = sum(max(0.0, min(0.98, f)) for f in active_fracs.values())
        pct = int(round(min(99.0, max(0.0, ((done_n + in_flight_sum) / float(total)) * 100.0)))) if done_n < total else 100
        on_progress({
            "stage": stage,
            "current": done_n,
            "total": total,
            "percent": pct,
            "active_scenes": sorted(active_fracs.keys()),
        })

    if eff_parallel == 1:
        results: list[dict[str, Any]] = []
        for step_num, idx in enumerate(scene_indices, start=1):
            sid = project["scenes"][idx]["scene_id"]
            stage_lbl = f"Regenerating {sid} ({eff_takes}× takes)" if eff_takes > 1 else f"Rendering {sid}"
            _push_progress(step_num - 1, {sid: 0.02}, stage=stage_lbl)
            if eff_takes > 1:
                report(f"Regenerating {sid} ({eff_takes} takes · {step_num}/{total})…")
            else:
                report(f"Rendering {sid} ({step_num}/{total})…")

            def _seq_frame_prog(elapsed_s: float, target_s: float, _sid=sid, _done=step_num - 1, _stage=stage_lbl) -> None:
                frac = min(0.96, elapsed_s / max(1.0, target_s))
                _push_progress(_done, {_sid: frac}, stage=_stage)

            res = render_dual_stem_scene(
                project,
                project_dir,
                idx,
                runtime,
                free_gpu=free_gpu,
                hf_token=hf_token,
                guidance_scale=guidance_scale,
                director_tweak=director_tweak,
                target_duration_s=target_duration_s,
                language_override=language_override,
                chain_prev_scene=True,
                ensure_server_ready=(step_num == 1),
                auto_qc=auto_qc,
                num_takes=eff_takes,
                on_frame_progress=_seq_frame_prog,
                report=report,
            )
            results.append(res)
            _push_progress(step_num, {}, stage=f"Finished {sid}")
            if on_scene_done is not None:
                on_scene_done(idx, res)
        return results

    # Warm the shared vLLM-Omni server ONCE before launching concurrent duplex chapter workers.
    _push_progress(0, {}, stage="Warming Haru server")
    server = shared_haru_server(runtime, cfg)
    server.ensure_ready(free_gpu, hf_token=hf_token, report=report)

    # Track completed predecessors dynamically under lock: pre-existing chapters outside this batch
    # PLUS any chapter in an earlier wave that finishes before its successor launches!
    batch_set = set(scene_indices)
    completed_stems: set[int] = {
        idx
        for idx, sc in enumerate(project.get("scenes") or [])
        if idx not in batch_set
        and resolve_project_file(project_dir, sc["stems"]["host_a_wav"]).is_file()
        and resolve_project_file(project_dir, sc["stems"]["host_b_wav"]).is_file()
    }

    progress_lock = threading.Lock()
    active_status: dict[str, str] = {}
    active_fracs: dict[str, float] = {}
    done_count = 0
    results_by_idx: dict[int, dict[str, Any]] = {}

    def _emit_batch_status() -> None:
        running_bits = [f"{sid}: {st}" for sid, st in sorted(active_status.items())]
        tail = " | ".join(running_bits[:eff_parallel])
        if tail:
            report(f"vLLM-Omni {eff_parallel}× parallel ({done_count}/{total} done) · {tail}")
        else:
            report(f"vLLM-Omni {eff_parallel}× parallel ({done_count}/{total} done)")
        _push_progress(done_count, dict(active_fracs), stage=f"Rendering {eff_parallel}× parallel")

    def _worker(idx: int) -> tuple[int, dict[str, Any]]:
        sid = project["scenes"][idx]["scene_id"]
        with progress_lock:
            can_chain_prev = (idx - 1) in completed_stems
            active_status[sid] = "starting…"
            active_fracs[sid] = 0.02
            _emit_batch_status()

        def _scene_report(msg: str) -> None:
            short = msg.replace("Streaming 7.5 Hz dual stems · ", "").strip()
            with progress_lock:
                active_status[sid] = short
                _emit_batch_status()

        def _par_frame_prog(elapsed_s: float, target_s: float) -> None:
            with progress_lock:
                active_fracs[sid] = min(0.96, elapsed_s / max(1.0, target_s))
                _push_progress(done_count, dict(active_fracs), stage=f"Rendering {eff_parallel}× parallel")

        # Defer auto-retries out of the concurrent wave (`max_auto_retries=0`) so any
        # chapter that fails QC is re-rendered cleanly at 1× sequential with zero batch contention.
        res = render_dual_stem_scene(
            project,
            project_dir,
            idx,
            runtime,
            free_gpu=free_gpu,
            hf_token=hf_token,
            guidance_scale=guidance_scale,
            director_tweak=director_tweak,
            target_duration_s=target_duration_s,
            language_override=language_override,
            chain_prev_scene=can_chain_prev,
            ensure_server_ready=False,
            auto_qc=auto_qc,
            max_auto_retries=0,
            num_takes=eff_takes,
            on_frame_progress=_par_frame_prog,
            report=_scene_report,
        )
        with progress_lock:
            completed_stems.add(idx)
            if isinstance(res.get("render_transcript"), dict):
                project["scenes"][idx]["render_transcript"] = dict(res["render_transcript"])
        return idx, res

    report(f"Launching {total} chapters in {eff_parallel}× parallel ({eff_parallel * 2} vLLM-Omni duplex sessions)…")
    with ThreadPoolExecutor(max_workers=eff_parallel, thread_name_prefix="haru-scene") as pool:
        futures = {
            pool.submit(contextvars.copy_context().run, _worker, idx): idx
            for idx in scene_indices
        }
        try:
            for fut in as_completed(futures):
                idx, res = fut.result()
                sid = project["scenes"][idx]["scene_id"]
                with progress_lock:
                    active_status.pop(sid, None)
                    active_fracs.pop(sid, None)
                    done_count += 1
                    results_by_idx[idx] = res
                    _emit_batch_status()
                if on_scene_done is not None:
                    on_scene_done(idx, res)
        except Exception:
            for pending_fut in futures:
                pending_fut.cancel()
            raise

    # Clean isolated 1× sequential recovery pass for any chapter flagged during the parallel wave.
    if auto_qc:
        from . import decision as podcast_decision

        flagged_indices = [
            idx
            for idx in scene_indices
            if idx in results_by_idx
            and isinstance(results_by_idx[idx].get("decision"), dict)
            and bool(results_by_idx[idx]["decision"].get("should_retry"))
        ]
        for rec_num, idx in enumerate(flagged_indices, start=1):
            check_cancelled()
            prev_res = results_by_idx[idx]
            prev_verdict = prev_res["decision"]
            prev_score = int(prev_verdict.get("score") or 0)
            sid = project["scenes"][idx]["scene_id"]
            base_g = float(prev_res.get("guidance_scale") or guidance_scale or DEFAULT_GUIDANCE_SCALE)
            base_tw = str(prev_res.get("director_tweak") or director_tweak or "")
            lang_code = str(prev_res.get("language") or "en")
            retry_tweak, retry_guidance = podcast_decision.build_retry_plan(
                prev_verdict,
                base_guidance=base_g,
                base_tweak=base_tw,
                lang=lang_code,
            )
            flags_summary = "; ".join(prev_verdict.get("flags") or []) or f"score {prev_score}/100"
            print(
                f"[podcast:haru] Sequential 1× recovery for {sid} ({rec_num}/{len(flagged_indices)}): "
                f"{flags_summary} (cfg {retry_guidance:.2f})",
                flush=True,
            )
            report(f"Recovering {sid} cleanly at 1× ({rec_num}/{len(flagged_indices)}: {flags_summary})…")
            _push_progress(max(0, total - 1), {sid: 0.05}, stage=f"1× Recovery · {sid}")

            def _rec_prog(elapsed_s: float, target_s: float, _sid=sid) -> None:
                _push_progress(max(0, total - 1), {_sid: min(0.96, elapsed_s / max(1.0, target_s))}, stage=f"1× Recovery · {_sid}")

            rec_res = render_dual_stem_scene(
                project,
                project_dir,
                idx,
                runtime,
                free_gpu=free_gpu,
                hf_token=hf_token,
                guidance_scale=retry_guidance,
                director_tweak=retry_tweak,
                target_duration_s=target_duration_s,
                language_override=language_override,
                chain_prev_scene=True,
                ensure_server_ready=False,
                auto_qc=True,
                max_auto_retries=0,
                min_score_to_replace=prev_score,
                on_frame_progress=_rec_prog,
                report=report,
            )
            if rec_res.get("replaced", True) is False:
                updated_verdict = {
                    **prev_verdict,
                    "attempts": 2,
                    "kept_attempt": 1,
                    "retry_score": int(rec_res.get("score") or 0),
                    "recovery": "sequential_1x",
                }
                prev_res["decision"] = updated_verdict
                prev_res["attempts"] = 2
                project["scenes"][idx]["decision"] = updated_verdict
            else:
                rec_verdict = rec_res.get("decision") if isinstance(rec_res.get("decision"), dict) else {}
                updated_verdict = {
                    **rec_verdict,
                    "attempts": 2,
                    "kept_attempt": 2,
                    "previous_score": prev_score,
                    "recovery": "sequential_1x",
                }
                rec_res["decision"] = updated_verdict
                rec_res["attempts"] = 2
                project["scenes"][idx]["decision"] = updated_verdict
                results_by_idx[idx] = rec_res
            if on_scene_done is not None:
                on_scene_done(idx, results_by_idx[idx])
        if flagged_indices:
            _push_progress(total, {}, stage="Finished with 1× recovery")

    return [results_by_idx[idx] for idx in scene_indices if idx in results_by_idx]
