"""Managed single-process `h3-serve` daemon & HTTP/WebSocket client (`h3_app.serve.client`).

Coordinates one local `h3-serve` daemon (`127.0.0.1:8090` default, or remote `H3_SERVE_URL`)
across registered audio, speech, vision, translation, and duplex model runners so switching
models reuses a single CUDA context with `<0.5s` pinned-RAM `/sleep` & `/wake_up`.
"""

from __future__ import annotations

import atexit
import contextlib
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
import sysconfig
import threading
import time
from typing import Any, Callable
import urllib.parse

import requests
from requests.adapters import HTTPAdapter

from h3_app import gpu_runtime
from h3_app.errors import H3Error
from h3_app.jobs import JOBS, check_cancelled
from h3_app.workers import env as worker_env
from h3_gpu import CPU_ONLY_MESSAGE, gpu_profile, is_cpu_only

from . import DEFAULT_H3_SERVE_HOST, DEFAULT_H3_SERVE_PORT

CUDA_CACHE_MAXSIZE_BYTES = str(4 * 1024 * 1024 * 1024)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_PROBED_PYTHON_CACHE: dict[str, bool] = {}

# Job families that run through `h3-serve` and therefore share its `ModelSupervisor` LRU pool
# without prematurely evicting the daemon.
H3_SERVE_FAMILIES = frozenset({
    "drama3",
    "drama3_voice",
    "drama3_sound",
    "drama3_prepare",
    "drama3_preload",
    "drama3_words",
    "s2_pro",
    "dubbing",
    "dubbing_lines",
    "dubbing_analyze",
    "dubbing_words",
    "moss",
    "audio_tts",
    "audio_align",
    "audio_translate",
    "storyboard_subtitles",
    "soundstage_geometry",
    "soundstage_depth",
    "soundstage_normal",
    "soundstage_sam31",
    "kandinsky_imagesr_flash",
    "kandinsky3d",
    "kandinsky3d_geo",
    "kandinsky3d_tex",
    "unlimited_svg",
    "cohere_transcribe",
    "diarization",
    "voice_design",
    "stable_audio",
    "zonos3",
    "podcast_render",
    "podcast_haru",
    "fish_realtime",
    "minicpm_o",
})


def python_supports_h3_serve(python_bin: str | Path, *, require_triton: bool = False) -> bool:
    key = f"{os.path.abspath(os.fspath(python_bin))}|triton={int(require_triton)}"
    cached = _PROBED_PYTHON_CACHE.get(key)
    if cached is not None:
        return cached
    exe_path = os.path.abspath(os.fspath(python_bin))
    if not os.path.isfile(exe_path):
        return False

    required = ["torch", "safetensors", "tokenizers", "fastapi", "uvicorn", "numpy", "scipy", "PIL"]
    if require_triton and sys.platform.startswith("linux"):
        required.append("triton")
    need_headers = bool(require_triton and sys.platform.startswith("linux"))

    if exe_path == os.path.abspath(sys.executable):
        has_headers = (not need_headers) or any(
            bool(sysconfig.get_path(k)) and (Path(sysconfig.get_path(k)) / "Python.h").is_file()
            for k in ("include", "platinclude")
        )
        has_pkgs = all(importlib.util.find_spec(mod) is not None for mod in required)
        has_ws = (
            importlib.util.find_spec("wsproto") is not None
            or importlib.util.find_spec("websockets") is not None
        )
        if has_headers and has_pkgs and has_ws:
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

    imports_csv = ", ".join(["importlib.util", "pathlib", "sysconfig", *required])
    ws_assert = "; assert (importlib.util.find_spec('wsproto') is not None or importlib.util.find_spec('websockets') is not None)"
    header_assert = (
        "; assert any((pathlib.Path(sysconfig.get_path(k) or '') / 'Python.h').is_file() for k in ('include', 'platinclude'))"
        if need_headers
        else ""
    )
    probe = f"import {imports_csv}; assert bool(torch.version.cuda){ws_assert}{header_assert}"
    try:
        subprocess.run(
            [exe_path, "-c", probe],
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


def resolve_h3_serve_python(
    script_dir: Path,
    data_dir: Path,
    *,
    require_triton: bool = False,
    report: Callable[[str], None] = lambda _m: None,
) -> Path:
    """Return the host Studio CUDA Python interpreter (zero-install) or fallback `.venvs/h3-serve`."""
    if is_cpu_only():
        raise H3Error(CPU_ONLY_MESSAGE)
    explicit_py = os.getenv("H3_SERVE_PYTHON", "").strip()
    if explicit_py:
        p = Path(os.path.abspath(explicit_py))
        if p.is_file():
            return p
        raise H3Error(f"Configured H3_SERVE_PYTHON does not exist: {explicit_py}")

    explicit_venv = os.getenv("H3_SERVE_VENV", "").strip()
    if not explicit_venv and python_supports_h3_serve(sys.executable, require_triton=require_triton):
        return Path(os.path.abspath(sys.executable))

    from h3_requirements import (
        DRAMA3_NATIVE_READY_MARKER,
        drama3_native_fingerprint,
        drama3_native_install_commands,
    )

    if explicit_venv:
        venv_dir = Path(os.path.abspath(explicit_venv))
    elif os.getenv("H3_MODAL_COMMIT_VOLUME", "").strip():
        venv_dir = Path(os.path.abspath(Path(data_dir) / "venv"))
    else:
        venv_dir = Path(os.path.abspath(Path(script_dir) / ".venvs" / "h3-serve"))

    return worker_env.prepare_venv(
        venv_dir,
        Path(data_dir) / "h3_serve_install.log",
        name="h3_serve",
        label="Unified h3-serve Engine",
        fingerprint=drama3_native_fingerprint(),
        ready_marker=DRAMA3_NATIVE_READY_MARKER,
        install_commands=drama3_native_install_commands,
        timeout=1800,
        env=worker_env.compiler_env(),
        report=report,
    )


@dataclass(frozen=True)
class H3ServeSettings:
    script_dir: Path
    data_dir: Path
    host: str = DEFAULT_H3_SERVE_HOST
    port: int = DEFAULT_H3_SERVE_PORT
    endpoint_url: str = ""
    cuda_device: int | None = None
    start_timeout: float = 600.0
    request_timeout: float = 600.0
    cache_root: Path | None = None

    @classmethod
    def from_environment(
        cls,
        runtime,
        *,
        port: int | None = None,
        endpoint_url: str | None = None,
        cuda_device: int | None = None,
    ) -> "H3ServeSettings":
        env = os.environ
        resolved_port = (
            int(port)
            if port is not None
            else int(env.get("H3_SERVE_PORT", str(DEFAULT_H3_SERVE_PORT)) or DEFAULT_H3_SERVE_PORT)
        )
        resolved_url = (
            str(endpoint_url).strip().rstrip("/")
            if endpoint_url is not None
            else env.get("H3_SERVE_URL", "").strip().rstrip("/")
        )
        raw_cache = env.get("H3_SERVE_CACHE") or env.get("H3_DRAMA3_CACHE") or ""
        data_dir = Path(env.get("H3_SERVE_DATA") or (runtime.comfy_dir.parent / "h3-serve"))
        return cls(
            script_dir=Path(runtime.script_dir),
            data_dir=data_dir,
            port=resolved_port,
            endpoint_url=resolved_url,
            cuda_device=cuda_device,
            cache_root=Path(raw_cache) if raw_cache.strip() else None,
        )

    @property
    def base_url(self) -> str:
        if self.endpoint_url:
            return self.endpoint_url.rstrip("/")
        return f"http://{self.host}:{int(self.port)}"

    @property
    def ws_base_url(self) -> str:
        base = self.base_url
        if base.startswith("https://"):
            return "wss://" + base[len("https://") :]
        if base.startswith("http://"):
            return "ws://" + base[len("http://") :]
        return f"ws://{base}"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def cache_dir(self) -> Path:
        return self.cache_root if self.cache_root is not None else (self.data_dir / "cache")

    @property
    def compile_cache_dir(self) -> Path:
        profile = gpu_profile()
        base = self.cache_dir
        return (base / profile) if profile != "default" else base


class H3ServeManager:
    """Lifecycle manager & HTTP client for the unified `h3-serve` daemon."""

    label = "h3-serve"

    def __init__(self, settings: H3ServeSettings) -> None:
        self.settings = settings
        self.process: subprocess.Popen[bytes] | None = None
        self.log_path: Path | None = None
        self._log_handle = None
        self._python_bin: Path | None = None
        self._lock = threading.RLock()
        self._session: requests.Session | None = None
        self._active_lock = threading.Lock()
        self._active_requests = 0
        self._control_token = secrets.token_hex(32)

    @property
    def base_url(self) -> str:
        return self.settings.base_url

    @property
    def ws_base_url(self) -> str:
        return self.settings.ws_base_url

    def http(self) -> requests.Session:
        with self._lock:
            if self._session is None:
                sess = requests.Session()
                adapter = HTTPAdapter(pool_connections=32, pool_maxsize=64)
                sess.mount("http://", adapter)
                sess.mount("https://", adapter)
                self._session = sess
            return self._session

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def health_info(self, *, model_id: str | None = None, timeout: float = 2.0) -> dict[str, Any] | None:
        params = {"model": model_id} if model_id else None
        try:
            resp = self.http().get(f"{self.base_url}/health", params=params, timeout=timeout)
            if resp.ok:
                data = resp.json()
                return data if isinstance(data, dict) else {"status": "ok"}
        except Exception:
            return None
        return None

    def healthy(self, timeout: float = 2.0) -> bool:
        return self.health_info(timeout=timeout) is not None

    def stage_reference(self, path: str | Path, *, media_dir: Path | None = None) -> Path:
        source = Path(path)
        if not source.is_file():
            raise H3Error(f"Reference audio clip not found: {source}")
        root = media_dir if media_dir is not None else self.settings.media_dir
        digest = hashlib.sha256(source.read_bytes()).hexdigest()[:24]
        target = root / "references" / f"{digest}{source.suffix.lower() or '.wav'}"
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        return target

    def server_env(self) -> dict[str, str]:
        shared_cache = self.settings.cache_dir
        compile_cache = self.settings.compile_cache_dir
        (shared_cache / "ref_codes").mkdir(parents=True, exist_ok=True)
        for sub in ("triton", "cuda", "torchinductor", "torch_extensions", "xdg"):
            (compile_cache / sub).mkdir(parents=True, exist_ok=True)
        env = worker_env.worker_env()
        env.update(worker_env.compiler_env(env))
        venv_hint = (
            self._python_bin.parent.parent
            if (self._python_bin is not None and self._python_bin.parent.name in {"bin", "Scripts"})
            else None
        )
        env.update(worker_env.cuda_toolkit_env(env, venv=venv_hint))
        existing_pp = env.get("PYTHONPATH", "").strip()
        repo_str = str(self.settings.script_dir)
        env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_pp}" if existing_pp else repo_str
        env.update(
            PYTHONNOUSERSITE="1",
            PYTHONUNBUFFERED="1",
            HF_HUB_OFFLINE="1",
            H3_SERVE_CONTROL_TOKEN=self._control_token,
            H3_SERVE_CACHE=str(shared_cache),
            H3_SERVE_COMPILE_CACHE=str(compile_cache),
            TRITON_CACHE_DIR=str(compile_cache / "triton"),
            CUDA_CACHE_PATH=str(compile_cache / "cuda"),
            CUDA_CACHE_MAXSIZE=os.getenv("CUDA_CACHE_MAXSIZE", CUDA_CACHE_MAXSIZE_BYTES),
            TORCHINDUCTOR_CACHE_DIR=str(compile_cache / "torchinductor"),
            TORCH_EXTENSIONS_DIR=str(compile_cache / "torch_extensions"),
            XDG_CACHE_HOME=str(compile_cache / "xdg"),
        )
        if self.settings.cuda_device is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(int(self.settings.cuda_device))
        return env

    def command(
        self,
        *,
        initial_spec: tuple[str, str, Path] | None = None,
        initial_options: dict[str, Any] | None = None,
        estimated_footprint_mib: float = 0.0,
        allowed_media_dir: Path | None = None,
    ) -> list[str]:
        py = self._python_bin or Path(sys.executable)
        cmd = [
            str(py),
            "-m",
            "h3_app.serve",
            "--host",
            self.settings.host,
            "--port",
            str(int(self.settings.port)),
            "--cache-dir",
            str(self.settings.cache_dir),
            "--allowed-media-dir",
            str(self.settings.media_dir),
        ]
        if allowed_media_dir is not None and allowed_media_dir.resolve() != self.settings.media_dir.resolve():
            cmd.extend(["--allowed-media-dir", str(allowed_media_dir)])
        if initial_spec is not None:
            kind, model_id, model_path = initial_spec
            cmd.extend([
                "--model-kind",
                kind,
                "--model-id",
                model_id,
                "--model-path",
                str(model_path),
            ])
            if initial_options:
                cmd.extend(["--model-options", json.dumps(initial_options, sort_keys=True)])
            if float(estimated_footprint_mib) > 0.0:
                cmd.extend(["--estimated-footprint-mib", str(float(estimated_footprint_mib))])
        return cmd

    def log_tail(self, lines: int = 25) -> str:
        try:
            text = _ANSI_RE.sub("", self.log_path.read_text(encoding="utf-8", errors="replace")) if self.log_path else ""
            cleaned = [ln for ln in re.split(r"[\r\n]+", text) if ln.strip()]
            return "\n".join(cleaned[-lines:]) or "(empty log)"
        except OSError:
            return "(no log)"

    def ensure_daemon_running(
        self,
        *,
        require_triton: bool = False,
        initial_spec: tuple[str, str, Path] | None = None,
        initial_options: dict[str, Any] | None = None,
        estimated_footprint_mib: float = 0.0,
        allowed_media_dir: Path | None = None,
        progress: Callable[[str], None] = lambda _m: None,
    ) -> None:
        if is_cpu_only() and not self.settings.endpoint_url:
            raise H3Error(CPU_ONLY_MESSAGE)
        if self.settings.endpoint_url:
            if self.healthy(timeout=3.0):
                return
            raise H3Error(f"{self.label} endpoint is not reachable at {self.base_url}.")

        with self._lock:
            if self.running() and self.healthy(timeout=1.5):
                return
            # Also adopt an already-running external local `h3-serve` process on the configured port
            if self.process is None and self.healthy(timeout=1.0):
                return
            if self.process is not None:
                self.stop()

            self._python_bin = resolve_h3_serve_python(
                self.settings.script_dir,
                self.settings.data_dir,
                require_triton=require_triton,
                report=progress,
            )
            self.settings.media_dir.mkdir(parents=True, exist_ok=True)
            if allowed_media_dir is not None:
                allowed_media_dir.mkdir(parents=True, exist_ok=True)
            logs_dir = self.settings.data_dir / "logs"
            logs_dir.mkdir(parents=True, exist_ok=True)
            self.log_path = logs_dir / f"h3-serve-{time.strftime('%Y%m%d-%H%M%S')}.log"
            self._log_handle = self.log_path.open("ab", buffering=0)

            cmd = self.command(
                initial_spec=initial_spec,
                initial_options=initial_options,
                estimated_footprint_mib=estimated_footprint_mib,
                allowed_media_dir=allowed_media_dir,
            )
            env = self.server_env()
            print(f"[h3-serve] Starting daemon: {' '.join(cmd)}", flush=True)
            progress(f"Starting {self.label} on :{self.settings.port}…")
            self.process = subprocess.Popen(
                cmd,
                cwd=str(self.settings.script_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=(os.name == "posix"),
            )

            started = time.monotonic()
            deadline = started + max(60.0, float(self.settings.start_timeout))
            try:
                while time.monotonic() < deadline:
                    check_cancelled()
                    if self.healthy(timeout=1.0):
                        elapsed = time.monotonic() - started
                        print(f"[h3-serve] Daemon ready in {elapsed:.2f}s on {self.base_url}", flush=True)
                        gpu_runtime.persist_caches()
                        return
                    if self.process.poll() is not None:
                        raise H3Error(
                            f"{self.label} exited during startup (code {self.process.returncode}).\n"
                            f"Last log lines:\n{self.log_tail(30)}"
                        )
                    time.sleep(0.15)
            except BaseException:
                self.stop()
                raise
            self.stop()
            raise H3Error(
                f"{self.label} did not become ready in {self.settings.start_timeout:.0f}s.\n"
                f"Last log lines:\n{self.log_tail(30)}"
            )

    def ensure_model_ready(
        self,
        *,
        model_id: str,
        kind: str,
        model_path: Path,
        estimated_footprint_mib: float,
        free_gpu: Callable[[], object] | None = None,
        progress: Callable[[str], None] = lambda _m: None,
        options: dict[str, Any] | None = None,
        allowed_media_dir: Path | None = None,
        require_triton: bool = False,
    ) -> None:
        """Ensure `h3-serve` is running and `model_id` is registered and awake in VRAM."""
        if self.settings.endpoint_url:
            if not self.healthy(timeout=3.0):
                raise H3Error(f"Remote {self.label} is not reachable at {self.base_url}.")
            return

        with self._lock:
            verified_map: dict[str, str] = getattr(self, "_verified_specs", None) or {}
            self._verified_specs = verified_map
            client_sig = json.dumps(
                [
                    kind,
                    str(Path(model_path).resolve()),
                    options or {},
                    str(Path(allowed_media_dir).resolve()) if allowed_media_dir is not None else "",
                ],
                sort_keys=True,
            )
            # Fast path: daemon already running and model already awake with verified spec
            info = self.health_info(model_id=model_id, timeout=1.5) if (self.running() or self.healthy(timeout=0.5)) else None
            if info is not None and info.get("state") == "ready" and verified_map.get(model_id) == client_sig:
                return

            # Ensure ComfyUI / external local workers leave enough VRAM before loading/waking
            if estimated_footprint_mib > 0 and not (info and info.get("state") == "ready"):
                # Reconfiguration replaces existing weights under the supervisor lock.
                def release_peers():
                    self.release_vram(need_free_mib=estimated_footprint_mib, exclude=[model_id])

                def release_comfy():
                    progress(f"Reclaiming ComfyUI VRAM for {model_id}")
                    free_gpu()

                gpu_runtime.reclaim_vram(
                    estimated_footprint_mib, release_comfy if free_gpu else None,
                    first=release_peers, keep_worker="h3-serve", device=self.settings.cuda_device,
                    evict_servers=False,
                ).require_capacity()

            if not self.running() and not self.healthy(timeout=0.5):
                # Cold boot: pass full spec + options directly to CLI so `ColdPrefetcher` overlaps `import torch`!
                self.ensure_daemon_running(
                    require_triton=require_triton,
                    initial_spec=(kind, model_id, model_path),
                    initial_options=options or {},
                    estimated_footprint_mib=estimated_footprint_mib,
                    allowed_media_dir=allowed_media_dir,
                    progress=progress,
                )
                verified_map[model_id] = client_sig
                return

            progress(f"Activating {model_id} in {self.label}…")
            self._register_remote(
                model_id=model_id,
                kind=kind,
                model_path=model_path,
                estimated_footprint_mib=estimated_footprint_mib,
                options=options or {},
                allowed_media_dir=allowed_media_dir,
                load=True,
            )
            verified_map[model_id] = client_sig
            gpu_runtime.persist_caches()

    def _register_remote(
        self,
        *,
        model_id: str,
        kind: str,
        model_path: Path,
        estimated_footprint_mib: float,
        options: dict[str, Any],
        allowed_media_dir: Path | None,
        load: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model_id": model_id,
            "kind": kind,
            "model_path": str(Path(model_path).resolve()),
            "estimated_footprint_mib": float(estimated_footprint_mib),
            "options": dict(options),
            "load": bool(load),
        }
        if allowed_media_dir is not None:
            payload["allowed_media_dir"] = str(Path(allowed_media_dir).resolve())
        resp = self.http().post(
            f"{self.base_url}/v1/models/register",
            json=payload,
            timeout=self.settings.start_timeout,
        )
        if not resp.ok:
            raise H3Error(
                f"Failed to load {model_id} into {self.label} (HTTP {resp.status_code}): {resp.text[:500]}"
            )
        return resp.json()

    def post_json(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> requests.Response:
        with self._active_lock:
            self._active_requests += 1
        try:
            return self.http().post(
                f"{self.base_url}{path}",
                json=payload,
                timeout=timeout or self.settings.request_timeout,
            )
        finally:
            with self._active_lock:
                self._active_requests -= 1

    @contextlib.contextmanager
    def post_json_stream(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        timeout: float | None = None,
    ):
        with self._active_lock:
            self._active_requests += 1
        try:
            with self.http().post(
                f"{self.base_url}{path}",
                json=payload,
                timeout=timeout or self.settings.request_timeout,
                stream=True,
            ) as resp:
                yield resp
        finally:
            with self._active_lock:
                self._active_requests -= 1

    def _local_daemon_active(self, *, timeout: float = 1.0) -> bool:
        if self.settings.endpoint_url:
            return False
        if self.running():
            return self.healthy(timeout=timeout)
        return self.healthy(timeout=timeout)

    def sleep_model(self, model_id: str) -> bool:
        if not self._local_daemon_active(timeout=1.0):
            return False
        try:
            resp = self.http().post(f"{self.base_url}/sleep", params={"model": model_id}, timeout=30.0)
            return resp.ok
        except requests.RequestException:
            return False

    def wake_model(self, model_id: str) -> bool:
        if self.settings.endpoint_url:
            if not self.healthy(timeout=1.0):
                return False
        elif not self._local_daemon_active(timeout=1.0):
            return False
        try:
            resp = self.http().post(f"{self.base_url}/wake_up", params={"model": model_id}, timeout=120.0)
            return resp.ok
        except requests.RequestException:
            return False

    def unload_model(self, model_id: str) -> bool:
        if not self._local_daemon_active(timeout=1.0):
            return False
        encoded_id = urllib.parse.quote(str(model_id), safe="/")
        try:
            resp = self.http().post(f"{self.base_url}/v1/models/{encoded_id}/unload", timeout=30.0)
            return resp.ok
        except requests.RequestException:
            return False

    def sleep_all(self) -> bool:
        if self.settings.endpoint_url:
            return False
        with self._active_lock:
            if self._active_requests > 0:
                return False
        if not self._local_daemon_active(timeout=1.0):
            return False
        try:
            resp = self.http().post(f"{self.base_url}/sleep", timeout=30.0)
            return resp.ok
        except requests.RequestException:
            return False

    def stop_idle(self) -> str:
        with self._lock, self._active_lock:
            if self.settings.endpoint_url or not self.running():
                return "unowned"
            if self._active_requests:
                return "busy"
            try:
                response = self.http().post(
                    f"{self.base_url}/internal/drain", headers={"X-H3-Control": self._control_token},
                    timeout=2.0, allow_redirects=False,
                )
            except requests.RequestException:
                return "unavailable"
            if response.status_code == 409:
                return "busy"
            if response.status_code != 204:
                return "unavailable"
            proc = self.process
            self.stop()
            return "ok" if proc.poll() is not None else "unavailable"

    def release_vram(self, need_free_mib: float = 0.0, *, exclude: list[str] | None = None,
                     unload: bool = False) -> bool:
        return self.release_details(need_free_mib, exclude=exclude, unload=unload) is not None

    def release_details(
        self,
        need_free_mib: float = 0.0,
        *,
        exclude: list[str] | None = None,
        unload: bool = False,
    ) -> dict[str, Any] | None:
        if not self._local_daemon_active(timeout=1.0):
            return None
        try:
            resp = self.http().post(
                f"{self.base_url}/release",
                json={"need_free_mib": float(need_free_mib), "exclude": exclude or [], "unload": bool(unload)},
                timeout=30.0,
            )
            data = resp.json() if resp.ok else None
            if not isinstance(data, dict):
                return None
            if unload and (data.get("status") not in {"unloaded", "partial_busy"}
                           or not isinstance(data.get("unloaded"), list) or not isinstance(data.get("busy"), list)):
                return None
            return data
        except (requests.RequestException, ValueError):
            return None

    def stop(self) -> None:
        with self._lock:
            if hasattr(self, "_verified_specs"):
                self._verified_specs.clear()
            proc = self.process
            self.process = None
            if proc is not None:
                print(f"[h3-serve] Stopping {self.label}", flush=True)
                try:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGTERM)
                        proc.wait(timeout=15)
                    else:
                        worker_env.reap(proc)
                except Exception:
                    try:
                        if os.name == "posix":
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait(timeout=5)
                        else:
                            proc.kill()
                            proc.wait(timeout=5)
                    except Exception:
                        pass
            if self._session is not None:
                try:
                    self._session.close()
                except Exception:
                    pass
                self._session = None
            if self._log_handle is not None:
                try:
                    self._log_handle.close()
                except OSError:
                    pass
                self._log_handle = None


_MANAGER: H3ServeManager | None = None
_MANAGER_LOCK = threading.Lock()


def _same_daemon_target(a: H3ServeSettings, b: H3ServeSettings) -> bool:
    return (
        a.host == b.host
        and int(a.port) == int(b.port)
        and a.endpoint_url == b.endpoint_url
        and a.cuda_device == b.cuda_device
    )


def active_h3_serve() -> H3ServeManager | None:
    """Return the active shared `h3-serve` manager if initialized, without creating one."""
    with _MANAGER_LOCK:
        return _MANAGER


def shared_h3_serve(runtime, settings: H3ServeSettings | None = None) -> H3ServeManager:
    """Return the shared local `h3-serve` manager for the Studio process."""
    global _MANAGER
    cfg = settings or H3ServeSettings.from_environment(runtime)
    JOBS.add_gpu_claim_hook(release_h3_serve_for_job)
    with _MANAGER_LOCK:
        if _MANAGER is None or not _same_daemon_target(_MANAGER.settings, cfg):
            if _MANAGER is not None:
                _MANAGER.stop()
            _MANAGER = H3ServeManager(cfg)
        return _MANAGER


def release_h3_serve_for_job(family: str) -> None:
    with _MANAGER_LOCK:
        mgr = _MANAGER
    if mgr is None:
        return
    if family == "unload":
        if mgr.stop_idle() in {"busy", "unavailable"}:
            raise H3Error("Cannot unload h3-serve while busy or unreachable.")
    elif family not in H3_SERVE_FAMILIES:
        # The daemon skips busy runners, including streams from other clients.
        mgr.release_vram(need_free_mib=0.0, unload=False)


def stop_h3_serve() -> None:
    with _MANAGER_LOCK:
        if _MANAGER is not None:
            _MANAGER.stop()


gpu_runtime.register_vram_releaser(lambda: release_h3_serve_for_job("external_vram_reclaim"), name="h3-serve")
atexit.register(stop_h3_serve)


__all__ = [
    "H3ServeManager",
    "H3ServeSettings",
    "H3_SERVE_FAMILIES",
    "active_h3_serve",
    "python_supports_h3_serve",
    "release_h3_serve_for_job",
    "resolve_h3_serve_python",
    "shared_h3_serve",
    "stop_h3_serve",
]
