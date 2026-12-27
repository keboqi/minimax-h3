"""Managed single-process Native `moss-serve` server & client (`OpenMOSS-Team/MOSS-Transcribe-Diarize`).

Replaces multi-process SGLang-Omni (`sgl-omni serve`) as the default MOSS backend while keeping
the exact same `/v1/audio/transcriptions` (`verbose_json`) contract and checkpoint storage:
- Zero-install reuse of the host Studio CUDA Python interpreter (or existing `drama3-serve` venv),
  with automatic `.venvs/moss-serve` fallback on minimal hosts.
- ~2–4s cold startup and ~4.0–4.5 GiB typical VRAM footprint (vs SGLang's fixed ~19–21 GiB) via
  pre-fused BF16 weights and dynamic `PAGE_SIZE = 64` Paged KV Cache expanding on demand up to
  `131,072` tokens (90-minute recordings).
- Concurrent multi-stream continuous batching (`max_seqs = 8` default) with shared-pool bucketed
  decode CUDA graphs.
- Fast <0.5s cross-platform `/sleep` & `/wake_up` moving weights to pinned host RAM and dropping
  idle KV pages without requiring `cuda-checkpoint`.
"""

from __future__ import annotations

import atexit
import concurrent.futures
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import threading
import time
from typing import Any, Callable

import requests

from h3_app.drama3.serving import checkpoint as cuda_ckpt
from h3_app.drama3.serving.server import (
    CUDA_CACHE_MAXSIZE_BYTES,
    SglangOmniServer,
    StartupTimeline,
    gpu_memory,
    reclaim_audio_tools,
)
from h3_app.errors import H3Error
from h3_app.workers import env as worker_env
from h3_gpu import CPU_ONLY_MESSAGE, gpu_profile, is_cpu_only
from h3_requirements import (
    MOSS_NATIVE_READY_MARKER,
    moss_native_fingerprint,
    moss_native_install_commands,
)

from .moss_native import DEFAULT_MOSS_NATIVE_MODEL, DEFAULT_MOSS_NATIVE_PORT

# 1.80 GiB BF16 weights + 1.75 GiB initial 256-page KV pool + ~0.95 GiB CUDA context & workspace.
MOSS_NATIVE_BASE_FOOTPRINT_GIB = 4.5
MOSS_WEIGHTS_GIB = 1.9
MOSS_SLEEP_RAM_MARGIN_GIB = 2.0

_PROBED_PYTHON_CACHE: dict[str, bool] = {}


def _venv_python_path(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _python_supports_moss_native(python_bin: str | Path) -> bool:
    key = os.path.abspath(os.fspath(python_bin))
    cached = _PROBED_PYTHON_CACHE.get(key)
    if cached is not None:
        return cached
    if not os.path.isfile(key):
        return False

    required = ("torch", "safetensors", "tokenizers", "fastapi", "uvicorn", "numpy")
    need_headers = sys.platform.startswith("linux")
    is_current = key == os.path.abspath(sys.executable)
    if is_current:
        has_headers = (not need_headers) or any(
            bool(sysconfig.get_path(k)) and (Path(sysconfig.get_path(k)) / "Python.h").is_file()
            for k in ("include", "platinclude")
        )
        has_pkgs = all(importlib.util.find_spec(mod) is not None for mod in required)
        if has_headers and has_pkgs:
            if "torch" in sys.modules:
                ok = bool(getattr(sys.modules["torch"].version, "cuda", None))
            else:
                spec = importlib.util.find_spec("torch")
                ver_file = Path(spec.origin).with_name("version.py") if (spec and spec.origin) else None
                ok = bool(
                    ver_file
                    and ver_file.is_file()
                    and "cuda = None" not in ver_file.read_text(encoding="utf-8", errors="ignore")
                )
            if ok:
                _PROBED_PYTHON_CACHE[key] = True
                return True

    header_assert = (
        "; assert any((pathlib.Path(sysconfig.get_path(k) or '') / 'Python.h').is_file() for k in ('include', 'platinclude'))"
        if need_headers
        else ""
    )
    probe = (
        "import pathlib, sysconfig, torch, safetensors, tokenizers, fastapi, uvicorn, numpy; "
        f"assert bool(torch.version.cuda){header_assert}"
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


def resolve_moss_native_python(
    script_dir: Path,
    data_dir: Path,
    *,
    report: Callable[[str], None] = lambda _m: None,
) -> Path:
    """Return the CUDA Python interpreter for `moss-serve` (host/drama3-serve reuse or fallback venv)."""
    if is_cpu_only():
        raise H3Error(CPU_ONLY_MESSAGE)
    explicit_py = os.getenv("H3_MOSS_NATIVE_PYTHON", "").strip()
    if explicit_py:
        p = Path(os.path.abspath(explicit_py))
        if p.is_file():
            return p
        raise H3Error(f"Configured H3_MOSS_NATIVE_PYTHON does not exist: {explicit_py}")

    explicit_venv = os.getenv("H3_MOSS_NATIVE_VENV", "").strip()
    if not explicit_venv:
        if _python_supports_moss_native(sys.executable):
            return Path(os.path.abspath(sys.executable))
        # Zero-install reuse of `drama3-serve`'s fallback venv if already present on disk
        for cand_venv in (
            os.getenv("H3_DRAMA3_NATIVE_VENV", "").strip(),
            str(Path(script_dir) / ".venvs" / "drama3-serve"),
        ):
            if not cand_venv:
                continue
            cand_py = _venv_python_path(Path(cand_venv))
            if _python_supports_moss_native(cand_py):
                return Path(os.path.abspath(cand_py))

    if explicit_venv:
        venv_dir = Path(os.path.abspath(explicit_venv))
    elif os.getenv("H3_MODAL_COMMIT_VOLUME", "").strip():
        venv_dir = Path(os.path.abspath(Path(data_dir) / "venv"))
    else:
        venv_dir = Path(os.path.abspath(Path(script_dir) / ".venvs" / "moss-serve"))

    return worker_env.prepare_venv(
        venv_dir,
        Path(data_dir) / "native_install.log",
        name="moss_serve",
        label="MOSS (Native moss-serve)",
        fingerprint=moss_native_fingerprint(),
        ready_marker=MOSS_NATIVE_READY_MARKER,
        install_commands=moss_native_install_commands,
        timeout=1800,
        env=worker_env.compiler_env(),
        report=report,
    )


@dataclass(frozen=True)
class MossNativeSettings:
    """Settings for the managed single-process Native `moss-serve` server."""

    script_dir: Path
    data_dir: Path
    model_root: Path
    model_repo: str = DEFAULT_MOSS_NATIVE_MODEL
    model_revision: str = ""
    port: int = DEFAULT_MOSS_NATIVE_PORT
    endpoint_url: str = ""
    max_seqs: int = 8
    max_context_tokens: int = 131072
    initial_kv_pages: int = 256
    audio_cache_entries: int = 16
    start_timeout: float = 600.0
    request_timeout: float = 3600.0
    sleep_mode: str = "auto"
    cuda_graphs: bool = True
    cache_root: Path | None = None

    def __post_init__(self) -> None:
        if self.sleep_mode not in {"auto", "off"}:
            raise ValueError("H3_MOSS_NATIVE_SLEEP must be auto or off")

    @classmethod
    def from_environment(cls, runtime, model=None) -> "MossNativeSettings":
        from . import moss

        resolved_model = model or moss.MODELS[moss.DEFAULT_MODEL]
        env = os.environ
        drama3_data = Path(
            env.get("H3_DRAMA3_NATIVE_DATA")
            or env.get("H3_DRAMA3_SGLANG_DATA")
            or runtime.comfy_dir.parent / "drama3-serving"
        )
        raw_graphs = env.get("H3_MOSS_NATIVE_CUDA_GRAPHS", "1").strip().lower()
        raw_cache = env.get("H3_MOSS_CACHE", "").strip()
        raw_sleep = (
            env.get("H3_MOSS_NATIVE_SLEEP")
            or env.get("H3_MOSS_SGLANG_SLEEP")
            or "auto"
        ).strip().lower()
        if raw_sleep not in {"auto", "off"}:
            raw_sleep = "auto"
        port = int(
            env.get("H3_MOSS_NATIVE_PORT")
            or env.get("H3_MOSS_SGLANG_PORT")
            or str(DEFAULT_MOSS_NATIVE_PORT)
        )
        return cls(
            script_dir=Path(runtime.script_dir),
            data_dir=Path(env.get("H3_MOSS_NATIVE_DATA") or env.get("H3_MOSS_SGLANG_DATA") or drama3_data / "moss"),
            model_root=moss.model_root(runtime),
            model_repo=resolved_model.repo,
            model_revision=resolved_model.revision,
            port=port,
            endpoint_url=env.get("H3_MOSS_NATIVE_URL", "").strip().rstrip("/"),
            max_seqs=max(1, min(32, int(env.get("H3_MOSS_NATIVE_MAX_STREAMS", "8") or "8"))),
            max_context_tokens=max(4096, min(131072, int(env.get("H3_MOSS_NATIVE_MAX_CONTEXT", "131072") or "131072"))),
            initial_kv_pages=max(16, min(2048, int(env.get("H3_MOSS_NATIVE_INITIAL_KV_PAGES", "256") or "256"))),
            audio_cache_entries=max(0, min(64, int(env.get("H3_MOSS_NATIVE_AUDIO_CACHE", "16") or "16"))),
            sleep_mode=raw_sleep,
            cuda_graphs=raw_graphs not in {"0", "false", "no", "off"},
            cache_root=Path(raw_cache) if raw_cache else None,
        )

    @property
    def model_dir(self) -> Path:
        return self.model_root / f"{self.model_repo.replace('/', '--')}--{self.model_revision[:12]}"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def runtime_dir(self) -> Path:
        return self.data_dir

    @property
    def cache_dir(self) -> Path:
        return self.cache_root if self.cache_root is not None else (self.runtime_dir / "native-cache")

    @property
    def compile_cache_dir(self) -> Path:
        profile = gpu_profile()
        base = self.cache_dir
        return (base / profile) if profile != "default" else base

    def footprint_mib(self, total_mib: float = 0.0, *, duration_s: float = 0.0) -> float:
        del total_mib
        # Dynamic KV estimate: ~25 tokens/s total (12.5 audio + ~12.5 output) * 112 KiB/token ≈ 2.73 MiB/s
        kv_gib = max(self.initial_kv_pages * 7.0 / 1024.0, (float(duration_s) * 2.8) / 1024.0)
        kv_gib = min(14.0, kv_gib)
        return max(MOSS_NATIVE_BASE_FOOTPRINT_GIB, MOSS_WEIGHTS_GIB + 0.9 + kv_gib) * 1024.0


class MossNativeServer(SglangOmniServer):
    """Managed single-process Native `moss-serve` server (or remote OpenAI-compatible client)."""

    label = "MOSS (moss-serve)"
    health_path = "/health"
    log_prefix = "moss-serve"
    log_name = "moss-serve"
    cuda_workers = 1
    memory_settings = "H3_MOSS_NATIVE_INITIAL_KV_PAGES / H3_MOSS_NATIVE_MAX_STREAMS"
    cuda_checkpoint = False  # `moss-serve` natively implements fast <0.5s `/sleep` & `/wake_up`
    startup_poll_seconds = 0.15

    def __init__(self, settings: MossNativeSettings):
        super().__init__(settings)  # type: ignore[arg-type]
        self.settings: MossNativeSettings = settings
        self.max_workers = int(settings.max_seqs)
        self._python_bin: Path | None = None
        self._atexit_registered = False
        self._asleep = False

    @property
    def _unified_manager(self):
        if self.settings.endpoint_url:
            return None
        if os.getenv("H3_SERVE_UNIFIED", "1").strip().lower() in {"0", "false", "no", "off"}:
            return None
        if os.getenv("H3_MOSS_NATIVE_PORT", "").strip():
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

    @property
    def sleeping(self) -> bool:
        return self._asleep

    def _engine_post(self, path: str, *, timeout: float = 120.0) -> dict[str, Any]:
        resp = requests.post(f"{self.base_url}{path}", timeout=timeout)
        if not resp.ok:
            raise RuntimeError(f"{path} answered HTTP {resp.status_code}: {resp.text[:200]}")
        return resp.json() if resp.content else {}

    def _query_sleeping(self) -> bool:
        resp = requests.get(f"{self.base_url}/is_sleeping", timeout=10)
        resp.raise_for_status()
        return bool(resp.json().get("is_sleeping"))

    def server_env(self) -> dict[str, str]:
        shared_cache = self.settings.cache_dir
        compile_cache = self.settings.compile_cache_dir
        shared_cache.mkdir(parents=True, exist_ok=True)
        for sub in ("triton", "cuda", "torchinductor", "xdg"):
            (compile_cache / sub).mkdir(parents=True, exist_ok=True)
        env = worker_env.worker_env()
        env.update(worker_env.compiler_env(env))
        venv_hint = (
            self._python_bin.parent.parent
            if (self._python_bin is not None and self._python_bin.parent.name in ("bin", "Scripts"))
            else None
        )
        env.update(worker_env.cuda_toolkit_env(env, venv=venv_hint))
        env.update(
            PYTHONNOUSERSITE="1",
            PYTHONUNBUFFERED="1",
            HF_HUB_OFFLINE="1",
            H3_MOSS_CACHE=str(shared_cache),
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
            "moss",
            "--model-path",
            str(self.settings.model_dir),
            "--model-id",
            self.settings.model_repo,
            "--host",
            "127.0.0.1",
            "--port",
            str(int(self.settings.port)),
            "--max-streams",
            str(int(self.settings.max_seqs)),
            "--max-seq-len",
            str(int(self.settings.max_context_tokens)),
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
        self._uncertain_request = False
        self._asleep = False
        self.log_line(f"Starting {self.label} ({settings.model_repo}): {' '.join(command)}")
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

        mgr = self._unified_manager
        if mgr is not None:
            self.settings.media_dir.mkdir(parents=True, exist_ok=True)
            mgr.ensure_model_ready(
                model_id=self.settings.model_repo,
                kind="moss",
                model_path=self.settings.model_dir,
                estimated_footprint_mib=self.settings.footprint_mib(),
                free_gpu=free_gpu if evict else None,
                progress=progress,
                options={
                    "max_streams": int(self.settings.max_seqs),
                    "max_context_tokens": int(self.settings.max_context_tokens),
                    "initial_kv_pages": int(self.settings.initial_kv_pages),
                    "audio_cache_entries": int(self.settings.audio_cache_entries),
                    "cuda_graphs": bool(self.settings.cuda_graphs),
                },
                allowed_media_dir=self.settings.media_dir,
                require_triton=False,
            )
            self._asleep = False
            return

        freed: list[bool] = []

        def free_once() -> None:
            if not freed:
                freed.append(True)
                free_gpu()

        with self._lock:
            if self.running() and self._uncertain_request and self._active_requests == 0:
                self.log_line(f"{self.label} had an interrupted request; restarting cleanly.")
                self.stop()

            if self._asleep and self.running():
                needed = self.settings.footprint_mib() - 512.0
                self._free_comfy_if_short(free_once, needed)
                memory = gpu_memory()
                if memory is not None and memory[0] < needed and evict:
                    memory = reclaim_audio_tools() or memory
                if memory is not None and memory[0] < needed:
                    raise H3Error(f"Not enough free GPU memory to wake {self.label}; unload other models and retry.")
                started = time.monotonic()
                progress(f"Waking {self.label} from host RAM")
                try:
                    self._engine_post("/wake_up")
                    if self._query_sleeping() or not self.healthy(timeout=10):
                        raise RuntimeError("server did not report awake after /wake_up")
                    self._asleep = False
                    self.log_line(f"{self.label} awake after {time.monotonic() - started:.2f}s")
                    return
                except (OSError, RuntimeError, ValueError, requests.RequestException) as exc:
                    self.log_line(f"Wake failed; restarting: {exc}")
                    self.stop()

            if self._python_bin is None:
                self._python_bin = resolve_moss_native_python(
                    self.settings.script_dir,
                    self.settings.data_dir,
                    report=progress,
                )
            super().ensure_ready(free_once, progress, evict=evict)

    def release(self) -> None:
        """Sleep an idle server (weights to host RAM, KV pages dropped), or stop it."""
        if self.settings.endpoint_url:
            return
        mgr = self._unified_manager
        if mgr is not None and self.process is None:
            if self._active_requests > 0:
                raise H3Error(f"{self.label} is still transcribing; GPU release was refused.")
            if self.settings.sleep_mode == "auto":
                mgr.sleep_model(self.settings.model_repo)
                self._asleep = True
            return
        with self._lock:
            if self._active_requests > 0:
                raise H3Error(f"{self.label} is still transcribing; GPU release was refused.")
            if self._asleep and self.running():
                return
            if self.running() and self.settings.sleep_mode == "auto" and not self._uncertain_request:
                can_sleep = True
                if sys.platform.startswith("linux"):
                    try:
                        needed_ram = int((MOSS_WEIGHTS_GIB + MOSS_SLEEP_RAM_MARGIN_GIB) * (1 << 30))
                        if cuda_ckpt.available_ram() < needed_ram:
                            can_sleep = False
                    except Exception:
                        pass
                if can_sleep:
                    started = time.monotonic()
                    try:
                        self._engine_post("/sleep")
                        if self._query_sleeping():
                            self._asleep = True
                            self.log_line(f"{self.label} asleep in host RAM after {time.monotonic() - started:.2f}s")
                            return
                    except (OSError, RuntimeError, ValueError, requests.RequestException) as exc:
                        self.log_line(f"Sleep failed; stopping instead: {exc}")
            self.stop()

    def stop(self) -> None:
        if self.settings.endpoint_url:
            return
        with self._lock:
            super().stop()
            self._asleep = False

    def transcribe(
        self,
        audio: Path,
        *,
        prompt: str = "",
        language: str = "auto",
        temperature: float = 0.0,
        max_new_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Submit `audio` to `/v1/audio/transcriptions` (thread-safe for concurrent batching)."""
        with self._lock:
            if self._asleep:
                raise H3Error("MOSS is asleep; wake it before transcribing.")
            self._active_requests += 1
        try:
            data: dict[str, str] = {
                "model": self.settings.model_repo,
                "response_format": "verbose_json",
                "temperature": str(float(temperature)),
            }
            if prompt:
                data["prompt"] = prompt
            if language and language != "auto":
                data["language"] = language
            if max_new_tokens is not None:
                data["max_new_tokens"] = str(int(max_new_tokens))

            audio_path = Path(audio)
            with audio_path.open("rb") as stream:
                response = self.http().post(
                    f"{self.base_url}/v1/audio/transcriptions",
                    data=data,
                    files={"file": (audio_path.name, stream, "audio/wav")},
                    timeout=self.settings.request_timeout,
                )
            if not response.ok:
                raise H3Error(
                    f"{self.label} transcription failed (HTTP {response.status_code}): {response.text[:500]}"
                )
            return response.json()
        except requests.RequestException:
            with self._lock:
                self._uncertain_request = True
            raise
        finally:
            with self._lock:
                self._active_requests -= 1

    def transcribe_batch(
        self,
        audios: list[Path],
        *,
        prompt: str = "",
        language: str = "auto",
        temperature: float = 0.0,
        max_new_tokens: int | None = None,
    ) -> list[dict[str, Any]]:
        """Transcribe multiple recordings concurrently via `MossNativeEngine` continuous batching."""
        if not audios:
            return []
        if len(audios) == 1:
            return [
                self.transcribe(
                    audios[0],
                    prompt=prompt,
                    language=language,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                )
            ]
        workers = max(1, min(self.max_workers, len(audios)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(
                    self.transcribe,
                    path,
                    prompt=prompt,
                    language=language,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                )
                for path in audios
            ]
            return [f.result() for f in futs]


_NATIVE_SERVER: MossNativeServer | None = None
_NATIVE_SERVER_LOCK = threading.Lock()


def shared_native_server(settings: MossNativeSettings) -> MossNativeServer:
    """Reuse the app's Native `moss-serve` server while its settings stay unchanged."""
    global _NATIVE_SERVER
    from h3_app.jobs import JOBS
    from . import moss

    JOBS.add_gpu_claim_hook(moss.release_for_job)
    with _NATIVE_SERVER_LOCK:
        if _NATIVE_SERVER is None or _NATIVE_SERVER.settings != settings:
            if _NATIVE_SERVER is not None:
                _NATIVE_SERVER.stop()
            _NATIVE_SERVER = MossNativeServer(settings)
        return _NATIVE_SERVER


def release_native() -> None:
    with _NATIVE_SERVER_LOCK:
        server = _NATIVE_SERVER
    if server is not None and server.running():
        try:
            server.release()
        except H3Error:
            server.stop()


def stop_native() -> None:
    with _NATIVE_SERVER_LOCK:
        server = _NATIVE_SERVER
    if server is not None:
        server.stop()


__all__ = [
    "MOSS_NATIVE_BASE_FOOTPRINT_GIB",
    "MossNativeServer",
    "MossNativeSettings",
    "release_native",
    "resolve_moss_native_python",
    "shared_native_server",
    "stop_native",
]
