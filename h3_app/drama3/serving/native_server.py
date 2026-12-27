"""Managed single-process Native `drama3-serve` server & client (`dangvansam/drama-3-nvfp4` default).

Shares the same local Drama 3 checkpoint storage (`ComfyUI/models/drama3_serving`) and
OpenAI-compatible `/v1/audio/speech` contract as `SglangOmniServer`, while cutting:
- Process count from 4+ SGLang-Omni IPC stage workers down to 1 lightweight Python/CUDA process.
- Environment setup from a 10-minute `sglang-omni` venv build to zero-install reuse of the host
  Studio CUDA Python interpreter (with automatic `.venvs/drama3-serve` fallback on minimal hosts).
- Cold/warm startup from 65–90+ seconds down to ~3–8 seconds via `Drama3BulkLoader` contiguous
  768-slice NVFP4 slabs, folded `codec_folded.safetensors`, and lean bucketed CUDA graphs.
- Total VRAM on `dangvansam/drama-3-nvfp4` down to ~28.5 GiB (leaving ~67 GiB free on a 96 GiB
  RTX PRO 6000 so image generation jobs run alongside `drama3-serve` without sleeping/evicting it).
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
import os
import subprocess
import sys
import sysconfig
import threading
import time
from typing import Callable

import requests

from h3_app.errors import H3Error
from h3_app.workers import env as worker_env
from h3_gpu import CPU_ONLY_MESSAGE, default_drama3_checkpoint, gpu_profile, is_a100, is_cpu_only
from h3_requirements import (
    DRAMA3_NATIVE_READY_MARKER,
    drama3_native_fingerprint,
    drama3_native_install_commands,
)

from . import checkpoint
from .drama3_native import DEFAULT_DRAMA3_NATIVE_PORT
from .server import (
    CHECKPOINTS,
    CUDA_CACHE_MAXSIZE_BYTES,
    Drama3Checkpoint,
    FALLBACK_GPU_GIB,
    NO_AUDIO_FRAMES,
    SNAPSHOT_CAPTURE,
    SglangOmniServer,
    SpeechRequestError,
)

NATIVE_CHECKPOINTS = ("nvfp4", "fp8")
# KV pool (46 KiB/token * 32k tokens ≈ 1.44 GiB) + 30-layer GatedDeltaNet state (16 streams ≈ 0.96 GiB)
# + folded Modded-DAC codec (~1.0 GiB) + VoicePrefixCache + CUDA graph pool (~1.3 GiB).
NATIVE_HEADROOM_GIB = 4.7

_PROBED_PYTHON_CACHE: dict[str, bool] = {}


def _python_supports_drama3_native(python_bin: str | Path) -> bool:
    # Preserve venv symlinks (`.../venv/bin/python`) via `abspath` instead of `.resolve()`,
    # because `.resolve()` dereferences into the base Python dir and loses `pyvenv.cfg` / `site-packages`!
    key = os.path.abspath(os.fspath(python_bin))
    cached = _PROBED_PYTHON_CACHE.get(key)
    if cached is not None:
        return cached
    is_current = key == os.path.abspath(sys.executable)
    if is_current:
        # Fast in-process check (<1 ms): avoids spawning a throwaway subprocess that cold-imports
        # `torch + triton + fastapi + uvicorn` (6-10s on fresh Modal container filesystems) twice!
        required = ("torch", "triton", "safetensors", "tokenizers", "fastapi", "uvicorn", "numpy")
        has_headers = any(
            bool(sysconfig.get_path(k)) and (Path(sysconfig.get_path(k)) / "Python.h").is_file()
            for k in ("include", "platinclude")
        )
        has_pkgs = all(importlib.util.find_spec(mod) is not None for mod in required)
        if has_headers and has_pkgs:
            if "torch" in sys.modules:
                ok = bool(getattr(sys.modules["torch"].version, "cuda", None))
            else:
                # Confirm CUDA build via `torch/version.py` without importing `libtorch_cuda.so` into Gradio
                spec = importlib.util.find_spec("torch")
                ver_file = Path(spec.origin).with_name("version.py") if (spec and spec.origin) else None
                ok = bool(ver_file and ver_file.is_file() and "cuda = None" not in ver_file.read_text(encoding="utf-8", errors="ignore"))
            if ok:
                _PROBED_PYTHON_CACHE[key] = True
                return True

    probe = (
        "import pathlib, sysconfig, torch, triton, safetensors, tokenizers, fastapi, uvicorn, numpy; "
        "assert bool(torch.version.cuda); "
        "assert any((pathlib.Path(sysconfig.get_path(k) or '') / 'Python.h').is_file() for k in ('include', 'platinclude'))"
    )
    try:
        subprocess.run(
            [key, "-c", probe],
            env=worker_env.worker_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
            check=True,
        )
        ok = True
    except (OSError, subprocess.SubprocessError):
        ok = False
    _PROBED_PYTHON_CACHE[key] = ok
    return ok


def resolve_drama3_native_python(
    script_dir: Path,
    data_dir: Path,
    *,
    report: Callable[[str], None] = lambda _m: None,
) -> Path:
    """Return the CUDA Python interpreter for `drama3-serve` (zero-install host reuse or fallback venv)."""
    if is_cpu_only():
        raise H3Error(CPU_ONLY_MESSAGE)
    if not sys.platform.startswith("linux"):
        raise H3Error("Native drama3-serve requires Linux with an NVIDIA CUDA GPU.")
    explicit_venv = os.getenv("H3_DRAMA3_NATIVE_VENV", "").strip()
    if not explicit_venv and _python_supports_drama3_native(sys.executable):
        return Path(os.path.abspath(sys.executable))
    if explicit_venv:
        venv_dir = Path(os.path.abspath(explicit_venv))
    elif os.getenv("H3_MODAL_COMMIT_VOLUME", "").strip():
        venv_dir = Path(os.path.abspath(Path(data_dir) / "venv"))
    else:
        venv_dir = Path(os.path.abspath(Path(script_dir) / ".venvs" / "drama3-serve"))
    return worker_env.prepare_venv(
        venv_dir,
        data_dir / "native_install.log",
        name="drama3_serve",
        label="Drama 3 (Native drama3-serve)",
        fingerprint=drama3_native_fingerprint(),
        ready_marker=DRAMA3_NATIVE_READY_MARKER,
        install_commands=drama3_native_install_commands,
        timeout=1800,
        env=worker_env.compiler_env(),
        report=report,
    )


@dataclass(frozen=True)
class NativeServerSettings:
    """Settings for the managed single-process Native `drama3-serve` server."""

    script_dir: Path
    data_dir: Path
    model_root: Path
    port: int = DEFAULT_DRAMA3_NATIVE_PORT
    checkpoint: str = field(default_factory=default_drama3_checkpoint)
    endpoint_url: str = ""
    max_seqs: int = 16
    max_seq_len: int = 4096
    prefix_cache_entries: int = 8
    start_timeout: float = 600.0
    request_timeout: float = 600.0
    sleep_mode: str = "auto"
    image_room_gib: float = 48.0
    cuda_graphs: bool = True
    cache_root: Path | None = None

    def __post_init__(self) -> None:
        if self.sleep_mode not in {"auto", "off"}:
            raise ValueError("H3_DRAMA3_NATIVE_SLEEP must be auto or off")
        if self.checkpoint not in NATIVE_CHECKPOINTS:
            raise ValueError(f"Native drama3-serve checkpoint must be one of {', '.join(NATIVE_CHECKPOINTS)}")

    @classmethod
    def from_environment(cls, runtime, *, checkpoint_override: str | None = None) -> "NativeServerSettings":
        from .config import has_persisted_native_checkpoint

        env = os.environ
        persisted = has_persisted_native_checkpoint()
        raw_ckpt = (
            checkpoint_override
            or persisted
            or env.get("H3_DRAMA3_NATIVE_CHECKPOINT")
            or env.get("H3_DRAMA3_CHECKPOINT")
            or default_drama3_checkpoint()
        ).strip().lower()
        if raw_ckpt not in NATIVE_CHECKPOINTS:
            raw_ckpt = "nvfp4"
        raw_graphs = env.get("H3_DRAMA3_NATIVE_CUDA_GRAPHS", "1").strip().lower()
        raw_cache = env.get("H3_DRAMA3_CACHE", "").strip()
        return cls(
            script_dir=Path(runtime.script_dir),
            data_dir=Path(env.get("H3_DRAMA3_NATIVE_DATA") or env.get("H3_DRAMA3_SGLANG_DATA") or runtime.comfy_dir.parent / "drama3-serving"),
            model_root=Path(env.get("H3_DRAMA3_MODELS") or env.get("H3_DRAMA3_SGLANG_MODELS") or runtime.comfy_dir / "models" / "drama3_serving"),
            port=int(env.get("H3_DRAMA3_NATIVE_PORT", str(DEFAULT_DRAMA3_NATIVE_PORT)) or DEFAULT_DRAMA3_NATIVE_PORT),
            checkpoint=raw_ckpt,
            endpoint_url=env.get("H3_DRAMA3_NATIVE_URL", "").strip().rstrip("/"),
            max_seqs=max(1, min(32, int(env.get("H3_DRAMA3_NATIVE_MAX_STREAMS", "16") or "16"))),
            max_seq_len=max(1024, min(16384, int(env.get("H3_DRAMA3_NATIVE_MAX_SEQ_LEN", "4096") or "4096"))),
            prefix_cache_entries=max(0, min(32, int(env.get("H3_DRAMA3_NATIVE_PREFIX_CACHE", "8") or "8"))),
            sleep_mode=env.get("H3_DRAMA3_NATIVE_SLEEP", "auto").strip().lower() or "auto",
            image_room_gib=float(env.get("H3_DRAMA3_IMAGE_ROOM_GIB", "48")),
            cuda_graphs=raw_graphs not in {"0", "false", "no", "off"},
            cache_root=Path(raw_cache) if raw_cache else None,
        )

    @property
    def pin(self) -> Drama3Checkpoint:
        return CHECKPOINTS[self.checkpoint]

    @property
    def model_dir(self) -> Path:
        pin = self.pin
        target = self.model_root / f"{pin.repo.replace('/', '--')}--{pin.revision[:12]}"
        if not target.exists():
            candidates = sorted(self.model_root.parent.glob(f"*/{target.name}"))
            for candidate in candidates:
                marker = candidate / ".h3-complete"
                if marker.is_file() and marker.read_text(encoding="utf-8").strip() == pin.revision:
                    return candidate
        return target

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def runtime_dir(self) -> Path:
        return self.data_dir

    @property
    def cache_dir(self) -> Path:
        """GPU-agnostic persistent cache root (`codec_folded_*.safetensors`, `ref_codes/`, `cuda-checkpoint/`)."""
        return self.cache_root if self.cache_root is not None else (self.runtime_dir / "native-cache")

    @property
    def compile_cache_dir(self) -> Path:
        """GPU-profile-isolated compile cache (`triton/`, `cuda/`, `torchinductor/`, `xdg/`, `drama3_hot_files.json`)."""
        profile = gpu_profile()
        base = self.cache_dir
        return (base / profile) if profile != "default" else base

    def footprint_mib(self, total_mib: float | None = None) -> float:
        del total_mib
        return (self.pin.weights_gib + NATIVE_HEADROOM_GIB) * 1024.0


class Drama3NativeServer(SglangOmniServer):
    """Managed single-process Native `drama3-serve` server (or remote `drama3-serve` client)."""

    label = "drama3-serve"
    health_path = "/health"
    log_prefix = "drama3-serve"
    log_name = "drama3-serve"
    cuda_workers = 1
    memory_settings = "H3_DRAMA3_NATIVE_CHECKPOINT / H3_DRAMA3_NATIVE_MAX_STREAMS"
    cuda_checkpoint = True
    startup_poll_seconds = 0.15

    def __init__(self, settings: NativeServerSettings):
        super().__init__(settings)  # type: ignore[arg-type]
        self.settings: NativeServerSettings = settings
        self.max_workers = int(settings.max_seqs)
        self._python_bin: Path | None = None
        self._atexit_registered = False

    @property
    def take_engine_id(self) -> str:
        return f"drama3_serve:{self.settings.checkpoint}"

    @property
    def _unified_manager(self):
        if self.settings.endpoint_url:
            return None
        if os.getenv("H3_SERVE_UNIFIED", "1").strip().lower() in {"0", "false", "no", "off"}:
            return None
        if os.getenv("H3_DRAMA3_NATIVE_PORT", "").strip():
            return None
        from h3_app.serve.client import H3ServeSettings, shared_h3_serve
        from types import SimpleNamespace

        rt = SimpleNamespace(script_dir=self.settings.script_dir, comfy_dir=self.settings.model_root.parent)
        return shared_h3_serve(rt, H3ServeSettings.from_environment(rt))

    @property
    def base_url(self) -> str:
        if self.settings.endpoint_url:
            return self.settings.endpoint_url
        mgr = self._unified_manager
        if mgr is not None:
            return mgr.base_url
        return f"http://127.0.0.1:{self.settings.port}"

    def stage_reference(self, path: str | Path) -> Path:
        from . import generate

        return generate.stage_reference(str(path), self.settings.media_dir)

    def server_env(self) -> dict[str, str]:
        shared_cache = self.settings.cache_dir
        compile_cache = self.settings.compile_cache_dir
        (shared_cache / "ref_codes").mkdir(parents=True, exist_ok=True)
        for sub in ("triton", "cuda", "torchinductor", "xdg"):
            (compile_cache / sub).mkdir(parents=True, exist_ok=True)
        env = worker_env.worker_env()
        # Modal's standalone Python names `clang` in sysconfig; ensure `CC=gcc` and host `CUDA_HOME` are visible for Triton JIT.
        env.update(worker_env.compiler_env(env))
        venv_hint = self._python_bin.parent.parent if (self._python_bin is not None and self._python_bin.parent.name == "bin") else None
        env.update(worker_env.cuda_toolkit_env(env, venv=venv_hint))
        env.update(
            PYTHONNOUSERSITE="1",
            PYTHONUNBUFFERED="1",
            HF_HUB_OFFLINE="1",
            H3_DRAMA3_CACHE=str(shared_cache),
            H3_DRAMA3_COMPILE_CACHE=str(compile_cache),
            TRITON_CACHE_DIR=str(compile_cache / "triton"),
            CUDA_CACHE_PATH=str(compile_cache / "cuda"),
            CUDA_CACHE_MAXSIZE=os.getenv("CUDA_CACHE_MAXSIZE", CUDA_CACHE_MAXSIZE_BYTES),
            TORCHINDUCTOR_CACHE_DIR=str(compile_cache / "torchinductor"),
            XDG_CACHE_HOME=str(compile_cache / "xdg"),
        )
        repo_root = str(self.settings.script_dir.resolve())
        existing_pp = env.get("PYTHONPATH", "").strip()
        env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
        return env

    def command(self) -> list[str]:
        python_bin = self._python_bin or Path(sys.executable)
        cmd = [
            str(python_bin),
            "-m",
            "h3_app.serve",
            "--model-kind",
            "drama3",
            "--model-path",
            str(self.settings.model_dir),
            "--model-id",
            self.settings.pin.repo,
            "--host",
            "127.0.0.1",
            "--port",
            str(int(self.settings.port)),
            "--max-streams",
            str(int(self.settings.max_seqs)),
            "--max-seq-len",
            str(int(self.settings.max_seq_len)),
            "--prefix-cache-entries",
            str(int(self.settings.prefix_cache_entries)),
            "--cache-dir",
            str(self.settings.cache_dir),
            "--allowed-media-dir",
            str(self.settings.media_dir),
        ]
        if not self.settings.cuda_graphs:
            cmd.append("--no-cuda-graphs")
        return cmd

    def _start(self) -> None:
        settings = self.settings
        settings.media_dir.mkdir(parents=True, exist_ok=True)
        logs = settings.runtime_dir / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        self.log_path = logs / f"{self.log_name}-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.log"
        self._log = self.log_path.open("ab", buffering=0)
        command = self.command()
        env = self.server_env()
        self._checkpoint_helper = None
        self._checkpoint_baseline = 0
        is_modal_container = bool(os.getenv("H3_MODAL_COMMIT_VOLUME", "").strip())
        if (
            not SNAPSHOT_CAPTURE.is_set()
            and not is_modal_container
            and self.cuda_checkpoint
            and settings.sleep_mode == "auto"
            and not self._sleep_disabled
        ):
            try:
                helper, ipc = checkpoint.prepare_helper(settings.cache_dir)
                self._checkpoint_baseline = checkpoint.device_memory()[0]
                self._checkpoint_helper = helper
                if ipc:
                    command = [str(helper), "--launch-job", *command]
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, requests.RequestException) as exc:
                self._sleep_disabled = True
                self.log_line(f"Sleep unavailable; using fast stop/restart: {exc}")
        self._uncertain_request = False
        self.log_line(f"Starting {self.label} ({settings.pin.repo}): {' '.join(command)}")
        from .server import StartupTimeline

        self._timeline = StartupTimeline(self.log_path, self._log.tell())
        self.process = subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            start_new_session=(os.name == "posix"),
        )
        if not self._atexit_registered:
            atexit.register(self.stop)
            self._atexit_registered = True

    def running(self) -> bool:
        mgr = self._unified_manager
        if mgr is not None:
            return mgr.running() or mgr.healthy(timeout=0.5)
        return super().running()

    def release(self) -> None:
        mgr = self._unified_manager
        if mgr is not None:
            if self.settings.sleep_mode == "auto":
                mgr.sleep_model(self.settings.pin.repo)
            else:
                mgr.release_vram(unload=True)
            return
        super().release()

    def stop(self) -> None:
        mgr = self._unified_manager
        if mgr is not None and self.process is None:
            mgr.release_vram(unload=True)
            return
        super().stop()

    def ensure_ready(
        self,
        free_gpu: Callable[[], None],
        progress: Callable[[str], None] = lambda _m: None,
        *,
        evict: bool = True,
    ) -> None:
        if self.settings.endpoint_url:
            if self.healthy():
                return
            raise H3Error(f"{self.label} endpoint is not reachable at {self.base_url}.")
        if is_cpu_only():
            raise H3Error(CPU_ONLY_MESSAGE)
        if is_a100() and self.settings.checkpoint == "fp8":
            raise H3Error(
                "Drama 3's FP8 checkpoint requires an SM89+ GPU and cannot run on A100. "
                "Switch to NVFP4 (dangvansam/drama-3-nvfp4) in System -> Drama 3."
            )
        mgr = self._unified_manager
        if mgr is not None:
            from .server import ensure_model

            progress(f"Checking Drama 3 ({self.settings.pin.repo}) checkpoint")
            ensure_model(self.settings, log=progress)
            self.settings.media_dir.mkdir(parents=True, exist_ok=True)
            mgr.ensure_model_ready(
                model_id=self.settings.pin.repo,
                kind="drama3",
                model_path=self.settings.model_dir,
                estimated_footprint_mib=self.settings.footprint_mib(),
                free_gpu=free_gpu if evict else None,
                progress=progress,
                options={
                    "max_streams": int(self.settings.max_seqs),
                    "max_seq_len": int(self.settings.max_seq_len),
                    "prefix_cache_entries": int(self.settings.prefix_cache_entries),
                    "cuda_graphs": bool(self.settings.cuda_graphs),
                    "cache_dir": str(self.settings.cache_dir),
                },
                allowed_media_dir=self.settings.media_dir,
                require_triton=True,
            )
            return
        if self._python_bin is None:
            self._python_bin = resolve_drama3_native_python(
                self.settings.script_dir,
                self.settings.data_dir,
                report=progress,
            )
        super().ensure_ready(free_gpu, progress, evict=evict)

    def payload(self, *, text, reference, transcript, max_new_tokens, sampling) -> dict:
        from h3_app.drama3.phonemes import normalize_trailing_colon, to_phoneme_tags

        params = dict(sampling or {})
        raw_seed = params.pop("seed", None)
        if params.get("top_k") == 0:
            params["top_k"] = 0
        references = [] if reference is None else [{"audio_path": str(Path(reference).resolve()), "text": transcript}]
        body: dict = {
            "model": self.settings.pin.repo,
            "input": to_phoneme_tags(normalize_trailing_colon(text)),
            "response_format": "wav",
            "max_new_tokens": int(max_new_tokens),
            **params,
            "references": references,
        }
        if raw_seed is not None:
            try:
                seed_val = int(raw_seed)
                if seed_val >= 0:
                    body["seed"] = seed_val
            except (TypeError, ValueError):
                pass
        return body


_NATIVE_SERVER: Drama3NativeServer | None = None
_NATIVE_LOCK = threading.Lock()


def shared_native_server(settings: NativeServerSettings) -> Drama3NativeServer:
    """Reuse the app's Native `drama3-serve` server while its settings stay unchanged."""
    global _NATIVE_SERVER
    from h3_app.jobs import JOBS
    from .server import release_for_job

    JOBS.add_gpu_claim_hook(release_for_job)
    with _NATIVE_LOCK:
        if _NATIVE_SERVER is None or _NATIVE_SERVER.settings != settings:
            if _NATIVE_SERVER is not None:
                _NATIVE_SERVER.stop()
            _NATIVE_SERVER = Drama3NativeServer(settings)
        return _NATIVE_SERVER


def image_room_beside_native() -> bool:
    with _NATIVE_LOCK:
        return _NATIVE_SERVER is not None and _NATIVE_SERVER.leaves_image_room()


def native_server_ready() -> bool:
    with _NATIVE_LOCK:
        return (
            _NATIVE_SERVER is not None
            and _NATIVE_SERVER.running()
            and not _NATIVE_SERVER.sleeping
            and _NATIVE_SERVER.healthy()
        )


def release_native() -> None:
    with _NATIVE_LOCK:
        if _NATIVE_SERVER is not None:
            _NATIVE_SERVER.release()


def stop_native() -> None:
    with _NATIVE_LOCK:
        if _NATIVE_SERVER is not None:
            _NATIVE_SERVER.stop()


__all__ = [
    "Drama3NativeServer",
    "NATIVE_CHECKPOINTS",
    "NO_AUDIO_FRAMES",
    "NativeServerSettings",
    "SpeechRequestError",
    "image_room_beside_native",
    "native_server_ready",
    "release_native",
    "resolve_drama3_native_python",
    "shared_native_server",
    "stop_native",
]
