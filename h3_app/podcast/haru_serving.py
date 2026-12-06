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
from h3_app.jobs import JOBS, check_cancelled
from h3_app.workers import env as worker_env
from h3_gpu import CPU_ONLY_MESSAGE, LARGE_VRAM_PROFILES, gpu_profile, is_cpu_only, is_large_vram_gpu
from h3_requirements import TORCH_INDEX

from .schema import (
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_PARALLEL_SCENES,
    DEFAULT_SCENE_DURATION_S,
    DEFAULT_SERVING_BACKEND,
    FADE_MS,
    FRAME_SAMPLES,
    GUIDANCE_RANGE,
    MAX_PARALLEL_SCENES,
    MUTUAL_PAD_FRAMES,
    SAMPLE_RATE_NATIVE,
    SCENE_DURATION_RANGE_S,
    SERVING_BACKENDS,
    archive_current_scene_take,
    clamp,
    default_serving,
    resolve_project_file,
    resolve_scene_index,
)
from .speakers import (
    chain_reference_samples,
    check_language_mismatches,
    compile_scene_cards,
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

HARU_VLLM_PYTHON = "3.12"
HARU_VLLM_VERSION = "0.32.0"
HARU_VLLM_REPO = "https://github.com/higurashi-ai/Haru.git"
HARU_VLLM_REF = os.getenv("H3_PODCAST_HARU_REF", "main")
HARU_VLLM_READY_MARKER = "h3-haru-vllm-ready.txt"
HARU_VLLM_SMOKE = (
    "import torch, vllm, vllm_omni, haru, haru_vllm; "
    "assert torch.version.cuda, 'haru_vllm installed CPU-only Torch'"
)

MIN_SCENE_FRAMES = 75  # ~10.0 s absolute floor before checking natural wrap-up
HARD_MAX_SCENE_FRAMES = int(round((SCENE_DURATION_RANGE_S[1] + 15.0) * SAMPLE_RATE_NATIVE / FRAME_SAMPLES))
PAD_RMS_THRESHOLD = 0.012  # VibeVoice codec room tone sits around 0.004–0.010
OPENING_EOP_BIAS = float(os.getenv("H3_PODCAST_HARU_EOP_BIAS", "0.25") or "0.25")
AUDIO_EVENT_TYPES = frozenset({"response.output_audio.delta", "response.audio.delta", "output_audio_frame"})
_TRANSCRIPT_EVENT_TYPES = frozenset({"response.output_audio_transcript.delta", "response.output_text.delta"})
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_STARTUP_POLL_SECONDS = 1.0


def select_deploy_config_name(model_path: str) -> str:
    """Pick the matching bundled `haru_vllm.deploy` preset for `Haru-122B-NVFP4`, `Haru-122B`, or `Haru-4B`."""
    low = str(model_path or "").lower()
    if "122b" in low and "nvfp4" in low:
        return "haru_122b_nvfp4"
    if "122b" in low:
        return "haru_122b"
    return "haru"


def _haru_vllm_env(venv: Path) -> dict[str, str]:
    env = worker_env.worker_env()
    env["PATH"] = str(Path(venv) / "bin") + os.pathsep + os.environ.get("PATH", "")
    env.update(worker_env.compiler_env(env))
    return env


def _haru_vllm_install_commands(venv: Path, uv: str | list[str] = "uv") -> list[list[str]]:
    python = str(venv / "bin" / "python")
    uv_cmd = [uv] if isinstance(uv, str) else list(uv)
    ref = os.getenv("H3_PODCAST_HARU_REF", HARU_VLLM_REF).strip() or "main"
    requirements = (
        f"vllm=={HARU_VLLM_VERSION}",
        f"vllm-omni=={HARU_VLLM_VERSION}",
        "hf-xet>=1.1",
        "soundfile>=0.13",
        f"haru-speech @ git+{HARU_VLLM_REPO}@{ref}#subdirectory=haru",
        f"haru-speech-vllm @ git+{HARU_VLLM_REPO}@{ref}#subdirectory=haru_vllm",
    )
    return [
        [*uv_cmd, "venv", "--python", HARU_VLLM_PYTHON, "--seed", str(venv)],
        [
            *uv_cmd,
            "pip",
            "install",
            "--python",
            python,
            "--extra-index-url",
            TORCH_INDEX,
            "--index-strategy",
            "unsafe-best-match",
            *requirements,
        ],
        [python, "-c", HARU_VLLM_SMOKE],
    ]


def prepare_haru_vllm_env(runtime: RuntimeConfig, log_path: Path, *, report: Callable[[str], None] = print) -> Path:
    """Ensure the isolated `haru_vllm` venv is installed and ready (used by startup prepare and server launch)."""
    return _prepare_haru_vllm_venv(runtime, log_path, report=report)


def _prepare_haru_vllm_venv(runtime: RuntimeConfig, log_path: Path, *, report: Callable[[str], None]) -> Path:
    configured = os.getenv("H3_PODCAST_HARU_VENV", "").strip()
    venv = Path(configured) if configured else (runtime.script_dir / "h3" / "haru-vllm-venv")
    ref = os.getenv("H3_PODCAST_HARU_REF", HARU_VLLM_REF).strip() or "main"
    worker_env.prepare_venv(
        venv,
        log_path,
        name="haru_vllm",
        label="vLLM-Omni (haru_vllm)",
        fingerprint=f"haru-vllm|{HARU_VLLM_PYTHON}|vllm={HARU_VLLM_VERSION}|{HARU_VLLM_REPO}@{ref}|{TORCH_INDEX}",
        ready_marker=HARU_VLLM_READY_MARKER,
        install_commands=_haru_vllm_install_commands,
        timeout=2400,
        env=_haru_vllm_env(venv),
        report=report,
    )
    return venv


def build_parallel_deploy_config(
    base_yaml: Path,
    target_yaml: Path,
    *,
    max_parallel_scenes: int = MAX_PARALLEL_SCENES,
    gpu_total_gib: float | None = None,
) -> Path:
    """Tune a bundled `haru_vllm` deploy YAML so up to `max_parallel_scenes` chapters (2× sessions) run in one GPU batch.

    Preserves stock `max_model_len` (32,768 tokens) and `kv_cache_memory_bytes` (8 GiB) on 96 GB GPUs.
    On high-VRAM GPUs (`gpu_total_gib >= 140`, e.g. H200 / B200 / B300), expands `kv_cache_memory_bytes`
    (24–32 GiB) and `max_num_seqs` (2× CFG headroom per session) so parallel duplex batches do not suffer
    KV/DeltaNet preemption or silent PAD stalls.
    """
    par = max(1, min(MAX_PARALLEL_SCENES, int(max_parallel_scenes)))
    if par <= 1:
        return base_yaml
    data = yaml.safe_load(Path(base_yaml).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return base_yaml

    target_sessions = par * 2
    duplex = data.setdefault("duplex_session", {})
    if isinstance(duplex, dict):
        duplex["max_sessions"] = max(int(duplex.get("max_sessions") or 2), target_sessions)

    env_max_len = os.getenv("H3_PODCAST_HARU_MAX_MODEL_LEN", "").strip()
    custom_max_len = int(env_max_len) if env_max_len.isdigit() and int(env_max_len) >= 4096 else None

    env_kv_gib = os.getenv("H3_PODCAST_HARU_KV_CACHE_GIB", "").strip()
    custom_kv_bytes: int | None = None
    if env_kv_gib:
        try:
            gib_val = float(env_kv_gib)
            if gib_val >= 4.0:
                custom_kv_bytes = int(round(gib_val * (1024 ** 3)))
        except ValueError:
            custom_kv_bytes = None
    elif gpu_total_gib is not None and gpu_total_gib >= 220.0:
        custom_kv_bytes = 32 * (1024 ** 3)
    elif gpu_total_gib is not None and gpu_total_gib >= 140.0:
        custom_kv_bytes = 24 * (1024 ** 3)

    # On large-VRAM GPUs (B200/B300), reserve 2× CFG slots per duplex session so Stage-0 schedules
    # conditional + unconditional passes in lockstep without splitting or preempting active streams.
    target_num_seqs = target_sessions * 2 if (gpu_total_gib is not None and gpu_total_gib >= 140.0) else target_sessions

    stages = data.get("stages")
    if isinstance(stages, list):
        for stage in stages:
            if not isinstance(stage, dict):
                continue
            orig_seqs = max(1, int(stage.get("max_num_seqs") or 2))
            if target_num_seqs > orig_seqs:
                stage["max_num_seqs"] = target_num_seqs
            if custom_max_len is not None:
                stage["max_model_len"] = custom_max_len
            if custom_kv_bytes is not None and "kv_cache_memory_bytes" in stage:
                orig_kv = int(stage.get("kv_cache_memory_bytes") or 0)
                if custom_kv_bytes > orig_kv:
                    stage["kv_cache_memory_bytes"] = custom_kv_bytes

    target_yaml = Path(target_yaml)
    target_yaml.parent.mkdir(parents=True, exist_ok=True)
    target_yaml.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return target_yaml


def _resolve_deploy_config_path(venv: Path, model_path: str, *, logs_dir: Path | None = None) -> Path:
    override = os.getenv("H3_PODCAST_HARU_DEPLOY_CONFIG", "").strip()
    if override:
        path = Path(override)
        if not path.is_file():
            raise H3Error(f"Custom Haru deploy config not found: {path}")
        return path
    deploy_name = select_deploy_config_name(model_path)
    python = str(venv / "bin" / "python")
    try:
        out = subprocess.check_output(
            [python, "-m", "haru_vllm.deploy", deploy_name],
            env=_haru_vllm_env(venv),
            text=True,
            timeout=30,
        ).strip()
    except Exception as exc:
        raise H3Error(f"Could not resolve haru_vllm deploy config '{deploy_name}': {exc}") from exc
    path = Path(out)
    if not path.is_file():
        raise H3Error(f"haru_vllm deploy config not found at {path}")

    raw_max_par = os.getenv("H3_PODCAST_HARU_MAX_PARALLEL", str(MAX_PARALLEL_SCENES)).strip()
    try:
        max_par = max(1, min(MAX_PARALLEL_SCENES, int(raw_max_par)))
    except ValueError:
        max_par = MAX_PARALLEL_SCENES
    if max_par > 1 and logs_dir is not None:
        mem = gpu_runtime.gpu_memory()
        gpu_total_gib = round(mem[1] / 1024.0, 1) if mem else None
        tier = f"_vram{int(gpu_total_gib)}g" if (gpu_total_gib is not None and gpu_total_gib >= 140.0) else ""
        tuned = logs_dir / f"{path.stem}_parallel{max_par}{tier}.yaml"
        return build_parallel_deploy_config(path, tuned, max_parallel_scenes=max_par, gpu_total_gib=gpu_total_gib)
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
) -> list[str]:
    timeout = max(300, int(stage_init_timeout))
    return [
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


COEXISTING_FAMILIES = frozenset({"podcast_render", "podcast_haru"})


@dataclass(frozen=True)
class HaruServerConfig:
    backend: str = DEFAULT_SERVING_BACKEND  # "haru_vllm" | "haru_llama"
    endpoint_url: str = ""
    port: int = HARU_DEFAULT_PORT
    model_path: str = HARU_DEFAULT_MODEL
    sleep_mode: str = "auto"

    @classmethod
    def from_project(cls, project: dict[str, Any]) -> "HaruServerConfig":
        base = default_serving()
        serving = project.get("serving") if isinstance(project.get("serving"), dict) else {}
        backend = str(serving.get("backend") or base["backend"]).strip()
        if backend not in SERVING_BACKENDS:
            backend = DEFAULT_SERVING_BACKEND
        return cls(
            backend=backend,
            endpoint_url=str(serving.get("endpoint_url") or base["endpoint_url"]).strip(),
            port=int(serving.get("port") or base["port"]),
            model_path=str(serving.get("model_path") or base["model_path"]).strip(),
            sleep_mode="off" if str(serving.get("sleep_mode") or base["sleep_mode"]).lower() == "off" else "auto",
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

        if self.sleeping and self.running():
            if self.wake(report=report):
                return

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
                report("Freeing VRAM from ComfyUI, Voice Design, and Drama 3 before loading Haru")
                free_gpu()
                audio_tools.stop()
                from h3_app.drama3.serving import server as drama_server

                drama_server.release_all()

            logs_dir = (self.runtime.output_dir / "podcast_serving").resolve()
            logs_dir.mkdir(parents=True, exist_ok=True)
            setup_log = logs_dir / f"haru-vllm-setup-{time.strftime('%Y%m%d-%H%M%S')}.log"
            report("Preparing vLLM-Omni (haru_vllm) environment for Haru")
            venv = _prepare_haru_vllm_venv(self.runtime, setup_log, report=report)
            vllm_bin = venv / "bin" / "vllm"
            if not vllm_bin.is_file():
                raise H3Error(f"vLLM CLI not found at {vllm_bin}.")

            deploy_yaml = _resolve_deploy_config_path(venv, self.config.model_path, logs_dir=logs_dir)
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

            stage_timeout = max(300, int(os.getenv("H3_PODCAST_HARU_STARTUP_TIMEOUT", str(HARU_STAGE_INIT_TIMEOUT_S)) or HARU_STAGE_INIT_TIMEOUT_S))
            cmd = _vllm_serve_command(
                vllm_bin,
                resolved_model,
                deploy_yaml,
                self.config.port,
                stage_init_timeout=stage_timeout,
            )

            env = _haru_vllm_env(venv)
            env["HF_XET_HIGH_PERFORMANCE"] = "1"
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

            started = time.monotonic()
            last_console_report = 0.0
            deadline = started + max(stage_timeout + 120.0, 1800.0)
            while time.monotonic() < deadline:
                check_cancelled()
                if self.process.poll() is not None:
                    tail = self.log_tail(30)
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
        """Stop managed local `haru_vllm` cleanly to free 100% VRAM (avoids vLLM-Omni 0.32 CuMem sleep/wake crashes).

        Only calls remote `/sleep` endpoints when talking to an external `endpoint_url`.
        """
        with self._lock:
            if self.running() and not self.config.endpoint_url:
                self.stop()
                _invalidate_health_cache(self.config.base_url)
                report("Stopped managed haru_vllm server and freed VRAM (weights stay cached on disk)")
                return True
            if self.config.endpoint_url and self.config.sleep_mode != "off":
                for endpoint in ("/sleep", "/v1/sleep"):
                    try:
                        resp = requests.post(f"{self.config.base_url}{endpoint}", json={"level": 1}, timeout=15.0)
                        if resp.ok:
                            self.sleeping = True
                            _invalidate_health_cache(self.config.base_url)
                            report("Remote Haru server offloaded to host RAM (sleep mode)")
                            return True
                    except requests.RequestException:
                        continue
            if self.running():
                self.stop()
                report("Stopped managed haru_vllm server and freed VRAM")
                return True
            return False

    def wake(self, *, report: Callable[[str], None] = lambda _m: None) -> bool:
        with self._lock:
            for endpoint in ("/wake_up", "/v1/wake_up"):
                try:
                    resp = requests.post(f"{self.config.base_url}{endpoint}", json={}, timeout=30.0)
                    if resp.ok:
                        self.sleeping = False
                        report("Woke Haru server from host RAM")
                        return True
                except requests.RequestException:
                    continue
            return False

    def stop(self) -> None:
        with self._lock:
            proc = self.process
            self.process = None
            self.sleeping = False
            _invalidate_health_cache(self.config.base_url)
            if proc is not None and proc.poll() is None:
                try:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGTERM)
                    else:
                        proc.terminate()
                    proc.wait(timeout=15)
                except Exception:
                    try:
                        if os.name == "posix":
                            os.killpg(proc.pid, signal.SIGKILL)
                        else:
                            proc.kill()
                        proc.wait(timeout=5)
                    except Exception:
                        pass
            if self._log is not None:
                try:
                    self._log.close()
                except OSError:
                    pass
                self._log = None


_HARU_SERVER: ManagedHaruServer | None = None
_HARU_LOCK = threading.Lock()


def shared_haru_server(runtime: RuntimeConfig, config: HaruServerConfig) -> ManagedHaruServer:
    global _HARU_SERVER
    JOBS.add_gpu_claim_hook(_release_for_job)
    with _HARU_LOCK:
        if _HARU_SERVER is None or _HARU_SERVER.config != config:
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
        for endpoint in ("/sleep", "/v1/sleep"):
            try:
                resp = requests.post(f"{config.base_url}{endpoint}", json={"level": 1}, timeout=10.0)
                if resp.ok:
                    report(f"Offloaded remote Haru server ({config.base_url}) to host RAM")
                    return True
            except requests.RequestException:
                continue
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

    if cfg.backend == "haru_llama":
        est_gib = 18.0
    elif "4b" in cfg.model_path.lower():
        est_gib = 10.0
    else:
        est_gib = 76.5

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

    log_tail = active_server_log_tail(20)
    stopped = False
    with _HARU_LOCK:
        if _HARU_SERVER is not None and _HARU_SERVER.running():
            _HARU_SERVER.stop()
            stopped = True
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
            try:
                sock.close()
            except Exception:
                pass

    def __enter__(self) -> "HaruDuplexPair":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def _sampling_for_guidance(guidance_scale: float) -> tuple[float, int, float]:
    """Map Haru guidance_scale (1.5–1.9) to paired sampling controls so higher CFG tracks beats tightly."""
    g = clamp(float(guidance_scale), *GUIDANCE_RANGE)
    # 1.50 -> temp 0.74 (freer banter), 1.70 -> temp 0.68 (balanced), 1.90 -> temp 0.62 (disciplined beats)
    temp = round(0.74 - ((g - GUIDANCE_RANGE[0]) / max(0.01, GUIDANCE_RANGE[1] - GUIDANCE_RANGE[0])) * 0.12, 2)
    return temp, 30, 0.92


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
    transcript_out: dict[str, str] | None = None,
    meta_out: dict[str, Any] | None = None,
    on_frame_progress: Callable[[float, float], None] | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-wire two concurrent `haru_vllm` `/v1/realtime?duplex=1` sessions over a conversational time window."""
    eff_target_s = clamp(float(target_duration_s or DEFAULT_SCENE_DURATION_S), float(SCENE_DURATION_RANGE_S[0]), float(SCENE_DURATION_RANGE_S[1]))
    target_frames = int(round(eff_target_s * SAMPLE_RATE_NATIVE / FRAME_SAMPLES))
    if max_frames is None:
        # Allow up to +10 s graceful wrap-up after target window so neither host is cut mid-sentence.
        eff_max_frames = min(HARD_MAX_SCENE_FRAMES, target_frames + int(round(10.0 * SAMPLE_RATE_NATIVE / FRAME_SAMPLES)))
    else:
        eff_max_frames = max(2, int(max_frames))
    # Let both hosts talk organically for at least 85% of the requested window before wrapping on a natural pause.
    min_stop_frames = min(eff_max_frames, max(MIN_SCENE_FRAMES, int(round(target_frames * 0.85))))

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
        a_spoke_frames = 1 if (tick0.text_a.strip() or rms(last_a) >= PAD_RMS_THRESHOLD) else 0
        b_spoke_frames = 1 if (tick0.text_b.strip() or rms(last_b) >= PAD_RMS_THRESHOLD) else 0
        mutual_pad_run = 0 if (a_spoke_frames or b_spoke_frames) else 1
        max_mutual_pad_run = mutual_pad_run
        total_mutual_pad_frames = mutual_pad_run
        dead_air_stall = False

        stopped_naturally = False
        for tick in range(1, eff_max_frames):
            check_cancelled()
            # Cross-wire: feed Host B's previous 133 ms frame into session A, and Host A's into session B.
            step = pair.step(last_b, last_a, tick_label=f"tick {tick}")
            frames_a.append(step.frame_a)
            frames_b.append(step.frame_b)
            last_a, last_b = step.frame_a, step.frame_b

            if step.text_a:
                a_transcript.append(step.text_a)
            if step.text_b:
                b_transcript.append(step.text_b)

            speaking_a = bool(step.text_a.strip()) or (not bool(step.msg_a.get("is_pad")) and rms(step.frame_a) >= PAD_RMS_THRESHOLD)
            speaking_b = bool(step.text_b.strip()) or (not bool(step.msg_b.get("is_pad")) and rms(step.frame_b) >= PAD_RMS_THRESHOLD)
            if speaking_a:
                a_spoke_frames += 1
            if speaking_b:
                b_spoke_frames += 1

            if speaking_a or speaking_b:
                mutual_pad_run = 0
            else:
                mutual_pad_run += 1
                total_mutual_pad_frames += 1
                if mutual_pad_run > max_mutual_pad_run:
                    max_mutual_pad_run = mutual_pad_run

            if tick % 15 == 0:
                elapsed_audio_s = (tick + 1) * FRAME_SAMPLES / float(SAMPLE_RATE_NATIVE)
                if on_frame_progress is not None:
                    on_frame_progress(elapsed_audio_s, eff_target_s)
                report(
                    f"Streaming 7.5 Hz dual stems · {elapsed_audio_s:.1f}s / {eff_target_s:.0f}s "
                    f"(A:{a_spoke_frames}f B:{b_spoke_frames}f)"
                )

            if step.msg_a.get("done") and step.msg_b.get("done"):
                stopped_naturally = True
                break
            # Abort early if both hosts stall into unbroken dead air instead of streaming silent frames to max cap.
            startup_stalled = (a_spoke_frames == 0 and b_spoke_frames == 0 and mutual_pad_run >= DEAD_AIR_STARTUP_ABORT_FRAMES)
            mid_stalled = mutual_pad_run >= DEAD_AIR_MID_ABORT_FRAMES
            if startup_stalled or mid_stalled:
                dead_air_stall = True
                gap_s = mutual_pad_run * FRAME_SAMPLES / float(SAMPLE_RATE_NATIVE)
                print(
                    f"[podcast:haru] Aborting stalled chapter at tick {tick} after {gap_s:.1f}s continuous dead air "
                    f"(A:{a_spoke_frames}f B:{b_spoke_frames}f)",
                    flush=True,
                )
                break
            both_exchanged = a_spoke_frames >= 4 and b_spoke_frames >= 4
            if both_exchanged and tick >= min_stop_frames and mutual_pad_run >= MUTUAL_PAD_FRAMES:
                stopped_naturally = True
                break
            # After reaching the target window, wrap cleanly on any brief natural pause.
            if tick >= target_frames and mutual_pad_run >= max(4, MUTUAL_PAD_FRAMES - 1):
                stopped_naturally = True
                break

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
        print(
            f"[podcast:haru] Streamed {len(frames_a)} frames ({len(frames_a) * FRAME_SAMPLES / SAMPLE_RATE_NATIVE:.1f}s) | "
            f"A({a_spoke_frames}f): {full_a[:120]!r} | B({b_spoke_frames}f): {full_b[:120]!r}",
            flush=True,
        )
        return np.concatenate(frames_a), np.concatenate(frames_b)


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
    on_frame_progress: Callable[[float, float], None] | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    """Render (or ripple-safely regenerate) one podcast chapter into isolated Host A & Host B WAV stems."""
    from . import decision as podcast_decision

    scene = resolve_scene_index(project, scene_index)
    scenes = project["scenes"]
    sid = scene["scene_id"]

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

    def _run_attempt(attempt_tweak: str, attempt_guidance: float, attempt_num: int) -> tuple[np.ndarray, np.ndarray, dict[str, str], dict[str, Any], str]:
        card_a, card_b, lang_code = compile_scene_cards(
            project,
            scene_index,
            director_tweak=attempt_tweak,
            target_duration_s=eff_duration_s,
            language_override=language_override,
        )
        prefix = f"Auto-retry {sid} [{lang_code.upper()}]" if attempt_num > 1 else f"Rendering {sid} [{lang_code.upper()}]"
        report(f"{prefix} via {cfg.backend} · {eff_duration_s}s window · cfg {attempt_guidance:.2f}")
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
            transcript_out=tx_buf,
            meta_out=meta_buf,
            on_frame_progress=on_frame_progress,
            report=report,
        )
        st_a, st_b = apply_boundary_pad_and_fade(raw_a, raw_b)
        return st_a, st_b, tx_buf, meta_buf, lang_code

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

    scene["duration_samples"] = int(len(stem_a))
    scene["target_duration_s"] = eff_duration_s
    scene["guidance_scale"] = round(best_guidance, 2)
    scene["director_tweak"] = eff_tweak
    scene["render_transcript"] = captured_tx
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
        "take_history": list(scene.get("take_history") or []),
        "attempts": attempts_used,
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
    guidance_scale: float | None = None,
    director_tweak: str | None = None,
    target_duration_s: int | None = None,
    language_override: str | None = None,
    auto_qc: bool = True,
    on_scene_done: Callable[[int, dict[str, Any]], None] | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> list[dict[str, Any]]:
    """Render 1 or more podcast chapters, running up to `parallel_scenes` concurrently on vLLM-Omni (`haru_vllm`)."""
    if not scene_indices:
        return []
    cfg = HaruServerConfig.from_project(project)
    serving_cfg = project.get("serving") if isinstance(project.get("serving"), dict) else {}
    req_par = parallel_scenes if parallel_scenes is not None else int(serving_cfg.get("parallel_scenes") or DEFAULT_PARALLEL_SCENES)
    eff_parallel = (
        1
        if len(scene_indices) <= 1 or cfg.backend != "haru_vllm"
        else max(1, min(MAX_PARALLEL_SCENES, int(req_par), len(scene_indices)))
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
            _push_progress(step_num - 1, {sid: 0.02}, stage=f"Rendering {sid}")
            report(f"Rendering {sid} ({step_num}/{total})…")

            def _seq_frame_prog(elapsed_s: float, target_s: float, _sid=sid, _done=step_num - 1) -> None:
                frac = min(0.96, elapsed_s / max(1.0, target_s))
                _push_progress(_done, {_sid: frac}, stage=f"Rendering {_sid}")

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
