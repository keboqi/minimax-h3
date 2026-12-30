"""Managed Basalt local LLM server with auto-provisioning, sleep/wake, and multimodal chat completions.

Supports Qwen4-35B-A3B NVFP4 model packs (default: Official-NVFP4-Basalt) on NVIDIA Blackwell
GPUs via `jesdga95/basalt`. Integrates with H3's GPU coordinator so ComfyUI / TTS / Podcast jobs
automatically put Basalt to sleep (`POST /sleep` on Linux, clean stop/unload fallback elsewhere)
and the next LLM request wakes or starts Basalt on demand.
"""

from __future__ import annotations

import atexit
import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from typing import Any, Callable, Sequence
from urllib.parse import urlparse
from urllib.request import Request as UrlRequest, urlopen
import zipfile

import requests

from h3_app import gpu_runtime
from h3_app.config import RuntimeConfig
from h3_app.errors import H3Error
from h3_app.jobs import JOBS
from h3_app.workers import env as worker_env
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only
from h3_models import (
    BASALT_LLM_ALIASES,
    BASALT_LLM_MODELS,
    DEFAULT_BASALT_LLM_MODEL,
    MODEL_SPECS,
    resolve_hf_token,
    route_to_ram,
    sync_models,
)
from h3_requirements import (
    BASALT_READY_MARKER,
    BASALT_REQUIREMENTS,
    BASALT_VERSION,
    basalt_fingerprint,
    basalt_platform_key,
    basalt_release_url,
    basalt_venv_install_commands,
)

from . import media_type
from .config import (
    DEFAULT_BASALT_IDLE_SLEEP_SECONDS,
    DEFAULT_BASALT_MAX_CONTEXT,
    DEFAULT_BASALT_PORT,
    LLMGlobalSettings,
    load_llm_settings,
)

BASALT_STARTUP_TIMEOUT_S = int(os.getenv("H3_BASALT_STARTUP_TIMEOUT", "600") or "600")
BASALT_REQUEST_TIMEOUT_S = float(os.getenv("H3_BASALT_REQUEST_TIMEOUT", "600") or "600")
# Minimum free VRAM (MiB) requested before waking or launching local Basalt packs;
# Basalt spills excess experts to RAM on smaller cards, so 24 GiB headroom fits 35B
# packs and 16 GiB headroom fits Muse-Glimmer-1.5-30B-NVFP4 (~14.6 GiB weights).
BASALT_HEADROOM_MIB = float(os.getenv("H3_BASALT_HEADROOM_MIB", "24576") or "24576")
BASALT_MUSE_GLIMMER_HEADROOM_MIB = 16384.0


def basalt_headroom_mib(model_key: str) -> float:
    """Return requested free VRAM headroom (MiB) for ``model_key``."""
    if os.getenv("H3_BASALT_HEADROOM_MIB", "").strip():
        return BASALT_HEADROOM_MIB
    if model_key == "basalt_muse_glimmer_15_30b":
        return BASALT_MUSE_GLIMMER_HEADROOM_MIB
    return BASALT_HEADROOM_MIB
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
THINK_TAG_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


def default_basalt_dir(script_dir: Path | None = None) -> Path:
    configured = os.getenv("H3_BASALT_DIR", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    root = (script_dir or Path(__file__).resolve().parents[2]).resolve()
    return root / "h3" / "basalt"


def basalt_binary_path(basalt_dir: Path, *, binary_override: str = "") -> Path:
    override = str(binary_override or os.getenv("H3_BASALT_BIN", "")).strip()
    if override:
        return Path(override).expanduser().resolve()
    name = "basalt.exe" if os.name == "nt" else "basalt"
    return Path(basalt_dir) / "bin" / name


def basalt_install_is_ready(basalt_dir: Path, *, binary_override: str = "") -> bool:
    override = str(binary_override or os.getenv("H3_BASALT_BIN", "")).strip()
    if override:
        return Path(override).expanduser().is_file()
    binary = basalt_binary_path(basalt_dir)
    if not binary.is_file():
        return False
    marker = Path(basalt_dir) / BASALT_READY_MARKER
    try:
        return marker.read_text(encoding="utf-8").strip() == basalt_fingerprint()
    except (OSError, RuntimeError):
        return False


def _extract_release_archive(archive_path: Path, dest_dir: Path) -> None:
    """Extract a Basalt release archive into ``dest_dir``, stripping any single top-level wrapper folder."""
    with tempfile.TemporaryDirectory(prefix="h3-basalt-extract-") as tmp_str:
        tmp = Path(tmp_str)
        if archive_path.suffix.lower() == ".zip":
            with zipfile.ZipFile(archive_path) as zf:
                zf.extractall(tmp)
        else:
            with tarfile.open(archive_path, "r:*") as tf:
                try:
                    tf.extractall(tmp, filter="data")
                except TypeError:
                    tf.extractall(tmp)
        entries = [entry for entry in tmp.iterdir() if entry.name != "__MACOSX"]
        source_root = entries[0] if len(entries) == 1 and entries[0].is_dir() else tmp
        dest_dir.mkdir(parents=True, exist_ok=True)
        for item in source_root.iterdir():
            target = dest_dir / item.name
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            elif target.exists() or target.is_symlink():
                target.unlink()
            shutil.move(str(item), str(target))


def prepare_basalt_runtime(
    runtime: RuntimeConfig,
    *,
    binary_override: str = "",
    log: Callable[[str], None] = lambda msg: print(f"[basalt] {msg}", flush=True),
    force: bool = False,
) -> Path:
    """Ensure the pinned Basalt binary archive and its lightweight `.venv` are installed."""
    override = str(binary_override or os.getenv("H3_BASALT_BIN", "")).strip()
    if override:
        candidate = Path(override).expanduser().resolve()
        if not candidate.is_file():
            raise H3Error(f"Configured Basalt binary not found: {candidate}")
        return candidate

    basalt_dir = default_basalt_dir(runtime.script_dir)
    if not force and basalt_install_is_ready(basalt_dir):
        return basalt_binary_path(basalt_dir)

    basalt_dir.parent.mkdir(parents=True, exist_ok=True)
    with worker_env.setup_lock(basalt_dir.parent / f".{basalt_dir.name}.lock"):
        if not force and basalt_install_is_ready(basalt_dir):
            return basalt_binary_path(basalt_dir)
        platform_key = basalt_platform_key()
        url = basalt_release_url(platform_key, BASALT_VERSION)
        binary = basalt_binary_path(basalt_dir)
        marker = basalt_dir / BASALT_READY_MARKER
        marker.unlink(missing_ok=True)

        has_manifest = (
            (basalt_dir / "pyproject.toml").is_file()
            or (basalt_dir / "requirements.txt").is_file()
        )
        if force or not binary.is_file() or not has_manifest:
            log(f"Downloading Basalt {BASALT_VERSION} ({platform_key}) from {url}…")
            suffix = ".zip" if url.endswith(".zip") else ".tar.gz"
            with tempfile.NamedTemporaryFile(prefix="h3-basalt-", suffix=suffix, delete=False) as tmp_file:
                archive_path = Path(tmp_file.name)
            try:
                req = UrlRequest(url, headers={"User-Agent": "minimax-h3"})
                with urlopen(req, timeout=300) as resp, archive_path.open("wb") as out:
                    shutil.copyfileobj(resp, out)
                log(f"Extracting Basalt {BASALT_VERSION} into {basalt_dir}…")
                _extract_release_archive(archive_path, basalt_dir)
            except Exception as exc:
                raise H3Error(
                    f"Could not download/extract Basalt {BASALT_VERSION} ({platform_key}): {exc}. "
                    "You can install Basalt manually and set its path in System -> LLM."
                ) from exc
            finally:
                archive_path.unlink(missing_ok=True)

        if not binary.is_file():
            raise H3Error(f"Basalt archive extracted without expected binary at {binary}.")
        if os.name == "posix":
            binary.chmod(binary.stat().st_mode | 0o755)
            for sibling in (basalt_dir / "bin").glob("basalt*"):
                if sibling.is_file():
                    sibling.chmod(sibling.stat().st_mode | 0o755)

        venv_dir = basalt_dir / ".venv"
        venv_python = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        log("Preparing Basalt Python server environment…")
        uv = worker_env.uv_command()
        if uv:
            for cmd in basalt_venv_install_commands(basalt_dir, uv):
                subprocess.run(cmd, check=True)
        else:
            if not venv_python.is_file():
                subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
            subprocess.run(
                [str(venv_python), "-m", "pip", "install", *BASALT_REQUIREMENTS],
                check=True,
            )
        marker.write_text(basalt_fingerprint(platform_key, BASALT_VERSION), encoding="utf-8")
        log(f"Basalt {BASALT_VERSION} ready at {binary}.")
        return binary


def basalt_model_path(model_key: str, runtime: RuntimeConfig) -> Path:
    """Resolve the local `.basalt` pack path under `<comfy_dir>/models/basalt/`."""
    key = model_key if model_key in BASALT_LLM_MODELS else DEFAULT_BASALT_LLM_MODEL
    spec = MODEL_SPECS[key]
    return (runtime.comfy_dir / "models" / spec.folder / spec.local_name).resolve()


def basalt_model_ready(model_key: str, runtime: RuntimeConfig) -> bool:
    path = basalt_model_path(model_key, runtime)
    try:
        return path.is_file() and path.stat().st_size > 1024 * 1024
    except OSError:
        return False


def ensure_basalt_model(
    model_key: str,
    runtime: RuntimeConfig,
    *,
    token: str | None = None,
    log: Callable[[str], None] = lambda msg: print(f"[basalt] {msg}", flush=True),
) -> Path:
    """Download the chosen `.basalt` model pack once using the shared H3 model manifest lock."""
    key = model_key if model_key in BASALT_LLM_MODELS else DEFAULT_BASALT_LLM_MODEL
    target = basalt_model_path(key, runtime)
    if basalt_model_ready(key, runtime):
        return target
    log(f"Downloading {BASALT_LLM_MODELS[key]} (first use only)…")
    route_to_ram((key,))
    sync_models(
        root=runtime.comfy_dir / "models",
        manifest_path=runtime.models_config.with_name("h3_model_manifest.json"),
        token=token if token is not None else resolve_hf_token(),
        log_prefix="[basalt]",
        model_keys=(key,),
    )
    if not basalt_model_ready(key, runtime):
        raise H3Error(f"Basalt model file was not ready after download: {target}")
    gpu_runtime.persist_caches()
    return target


@dataclass(frozen=True)
class BasaltServerConfig:
    model_key: str = DEFAULT_BASALT_LLM_MODEL
    port: int = DEFAULT_BASALT_PORT
    endpoint_url: str = ""
    binary_override: str = ""
    sleep_mode: str = "auto"
    idle_sleep_seconds: int = DEFAULT_BASALT_IDLE_SLEEP_SECONDS
    max_context: int = DEFAULT_BASALT_MAX_CONTEXT
    reasoning: str = "off"

    @classmethod
    def from_settings(cls, settings: LLMGlobalSettings | None = None) -> BasaltServerConfig:
        cfg = settings or load_llm_settings()
        return cls(
            model_key=cfg.basalt_model,
            port=cfg.basalt_port,
            endpoint_url=cfg.basalt_url.strip().rstrip("/"),
            binary_override=cfg.basalt_bin.strip(),
            sleep_mode=cfg.basalt_sleep_mode,
            idle_sleep_seconds=cfg.basalt_idle_sleep_seconds,
            max_context=cfg.basalt_max_context,
            reasoning=cfg.basalt_reasoning,
        )

    @property
    def alias(self) -> str:
        return BASALT_LLM_ALIASES.get(self.model_key, self.model_key)

    @property
    def base_url(self) -> str:
        if self.endpoint_url:
            return self.endpoint_url
        return f"http://127.0.0.1:{int(self.port)}"

    @property
    def is_remote(self) -> bool:
        return bool(self.endpoint_url)

    @property
    def is_loopback(self) -> bool:
        host = (urlparse(self.base_url).hostname or "").lower()
        return host in {"127.0.0.1", "localhost", "::1"}

    def runtime_key(self) -> tuple[Any, ...]:
        """Fields that require restarting a managed Basalt server when changed."""
        return (
            self.model_key,
            self.port,
            self.endpoint_url,
            self.binary_override,
            self.sleep_mode,
            self.idle_sleep_seconds,
            self.max_context,
        )


def build_basalt_v2_config(
    config: BasaltServerConfig,
    model_path: Path,
    *,
    is_posix: bool | None = None,
) -> dict[str, Any]:
    """Generate a Basalt version-2 JSON configuration for single-model lazy + auto-sleep serving."""
    posix = (os.name == "posix") if is_posix is None else bool(is_posix)
    engine: dict[str, Any] = {
        "kv": "int8",
        "max-context": int(config.max_context),
        "vision": "dynamic",
        "fit-max-tokens": True,
        "vram-reserve-mib": 512,
    }
    if config.sleep_mode == "auto" and int(config.idle_sleep_seconds) > 0:
        if posix:
            engine["idle-sleep"] = int(config.idle_sleep_seconds)
        else:
            engine["idle-unload"] = int(config.idle_sleep_seconds)
    return {
        "version": 2,
        "server": {
            "host": "127.0.0.1",
            "port": int(config.port),
            "lazy": True,
        },
        "engine": engine,
        "models": [
            {
                "alias": config.alias,
                "model": str(model_path),
            }
        ],
    }


def _wait_local_port_closed(port: int, *, timeout_s: float = 5.0) -> None:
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


class ManagedBasaltServer:
    """Lifecycle manager and HTTP client for a managed local (or remote) Basalt server."""

    def __init__(self, runtime: RuntimeConfig, config: BasaltServerConfig):
        self.runtime = runtime
        self.config = config
        self.process: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self._log = None
        self._lock = threading.RLock()
        self._active_lock = threading.Lock()
        self._active_requests = 0
        self.externally_sleeping = False
        self._session = requests.Session()

    @property
    def data_dir(self) -> Path:
        root = Path(os.getenv("H3_BASALT_DATA") or self.runtime.comfy_dir.parent / "basalt-serving")
        root.mkdir(parents=True, exist_ok=True)
        return root

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def healthy(self, *, timeout: float = 1.0) -> bool:
        try:
            resp = self._session.get(f"{self.config.base_url}/health", timeout=timeout)
            return resp.ok
        except requests.RequestException:
            return False

    def server_status(self, *, timeout: float = 1.0) -> dict[str, Any] | None:
        try:
            resp = self._session.get(f"{self.config.base_url}/v1/status", timeout=timeout)
            if resp.ok:
                data = resp.json()
                return data if isinstance(data, dict) else None
        except (requests.RequestException, ValueError):
            pass
        return None

    def log_tail(self, lines: int = 20) -> str:
        if self.log_path is None:
            return ""
        try:
            text = ANSI_RE.sub("", self.log_path.read_text(encoding="utf-8", errors="replace"))
            return "\n".join(text.splitlines()[-lines:])
        except OSError:
            return ""

    def _post_control(self, route: str, *, timeout: float = 60.0) -> requests.Response | None:
        headers = {"Content-Type": "application/json"}
        deadline = time.monotonic() + timeout
        for attempt in range(8):
            remaining = max(2.0, deadline - time.monotonic())
            try:
                resp = self._session.post(
                    f"{self.config.base_url}{route}",
                    headers=headers,
                    json={},
                    timeout=remaining,
                )
            except requests.RequestException:
                return None
            if resp.status_code != 409 or attempt == 7 or time.monotonic() >= deadline:
                return resp
            time.sleep(min(1.5, 0.4 * (attempt + 1)))
        return None

    def _free_gpu_for_basalt(self, free_gpu: Callable[[], object] | None = None) -> None:
        if self.config.is_remote:
            return
        if free_gpu is None:
            from .runtime import services

            free_gpu = services.free_gpu
        gpu_runtime.reclaim_vram(
            basalt_headroom_mib(self.config.model_key), free_gpu, keep_worker="basalt"
        ).require_capacity()

    def _start_locked(self, *, free_gpu: Callable[[], object] | None = None, report: Callable[[str], None] = lambda _m: None) -> None:
        if is_cpu_only():
            raise H3Error(CPU_ONLY_MESSAGE)
        binary = prepare_basalt_runtime(self.runtime, binary_override=self.config.binary_override, log=report)
        model_path = ensure_basalt_model(self.config.model_key, self.runtime, log=report)
        self._free_gpu_for_basalt(free_gpu)

        cfg_doc = build_basalt_v2_config(self.config, model_path)
        cfg_path = self.data_dir / "basalt_config.json"
        cfg_path.write_text(json.dumps(cfg_doc, indent=2), encoding="utf-8")

        logs_dir = self.data_dir / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = logs_dir / f"basalt_{time.strftime('%Y%m%d-%H%M%S')}.log"
        self._log = self.log_path.open("a", encoding="utf-8")

        cmd = [str(binary), "serve", "--config", str(cfg_path)]
        popen_kwargs: dict[str, Any] = {
            "cwd": str(binary.parent.parent),
            "stdout": self._log,
            "stderr": subprocess.STDOUT,
            "env": dict(os.environ),
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        elif hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        report(f"Starting Basalt ({self.config.alias}) on port {self.config.port}…")
        self.process = subprocess.Popen(cmd, **popen_kwargs)
        self.externally_sleeping = False

        deadline = time.monotonic() + BASALT_STARTUP_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                code = self.process.returncode
                tail = self.log_tail(25)
                self.stop()
                raise H3Error(
                    f"Basalt server exited during startup (code {code})."
                    + (f"\n{tail}" if tail else "")
                )
            if self.healthy(timeout=1.0):
                report(f"Basalt ready on {self.config.base_url}.")
                return
            time.sleep(0.4)
        tail = self.log_tail(25)
        self.stop()
        raise H3Error(
            f"Basalt server did not become ready within {BASALT_STARTUP_TIMEOUT_S}s."
            + (f"\n{tail}" if tail else "")
        )

    def ensure_ready(
        self,
        *,
        free_gpu: Callable[[], object] | None = None,
        report: Callable[[str], None] = lambda _m: None,
    ) -> str:
        """Start or wake Basalt on demand and return its OpenAI-compatible base URL."""
        with self._lock:
            if self.config.is_remote:
                status = self.server_status(timeout=2.0)
                if status and status.get("external_sleep"):
                    report(f"Waking remote Basalt server ({self.config.base_url})…")
                    resp = self._post_control("/wake", timeout=120.0)
                    if resp is None or not resp.ok:
                        detail = resp.text[:300] if resp is not None else "unreachable"
                        raise H3Error(f"Could not wake remote Basalt server: {detail}")
                    self.externally_sleeping = False
                elif not self.healthy(timeout=2.0):
                    raise H3Error(
                        f"Remote Basalt server at {self.config.base_url} is unreachable. "
                        "Check System -> LLM settings."
                    )
                return self.config.base_url

            if self.running():
                if self.externally_sleeping:
                    self._free_gpu_for_basalt(free_gpu)
                    report("Waking Basalt from host RAM…")
                    resp = self._post_control("/wake", timeout=120.0)
                    if resp is not None and resp.ok:
                        self.externally_sleeping = False
                        return self.config.base_url
                    # Wake failed (e.g. crashed child); restart cleanly.
                    self.stop()
                elif self.healthy(timeout=1.5):
                    return self.config.base_url
                else:
                    self.stop()

            self._start_locked(free_gpu=free_gpu, report=report)
            return self.config.base_url

    def is_busy(self) -> bool:
        with self._active_lock:
            return self._active_requests > 0

    def stop_idle(self) -> None:
        with self._lock:
            if self.is_busy():
                raise H3Error("Basalt is serving a request. Retry after it completes.")
            self.stop()

    def sleep(self, *, report: Callable[[str], None] = lambda _m: None) -> bool:
        """Release Basalt VRAM via native `POST /sleep` on Linux (keeping RAM state), else stop cleanly."""
        with self._lock:
            if self.is_busy():
                raise H3Error("Basalt is serving a request. Retry after it completes.")
            if self.config.is_remote:
                if self.config.sleep_mode != "auto":
                    return False
                resp = self._post_control("/sleep", timeout=30.0)
                if resp is not None and resp.ok:
                    self.externally_sleeping = True
                    report(f"Put remote Basalt server ({self.config.base_url}) to sleep.")
                    return True
                return False

            if not self.running():
                self.externally_sleeping = False
                return False
            if self.externally_sleeping:
                return True

            if self.config.sleep_mode == "auto" and os.name == "posix":
                resp = self._post_control("/sleep", timeout=60.0)
                if resp is not None and resp.ok:
                    self.externally_sleeping = True
                    report("Basalt put to sleep (VRAM released, RAM cache preserved).")
                    return True
                # 501 unsupported / 503 insufficient RAM or unloaded -> fall through to clean stop.
            self.stop()
            report("Stopped Basalt server and freed VRAM.")
            return True

    def wake(
        self,
        *,
        free_gpu: Callable[[], object] | None = None,
        report: Callable[[str], None] = lambda _m: None,
    ) -> bool:
        """Explicitly start/wake Basalt and warm the active model."""
        base_url = self.ensure_ready(free_gpu=free_gpu, report=report)
        try:
            self._session.post(
                f"{base_url}/v1/load",
                headers={"Content-Type": "application/json"},
                json={"model": self.config.alias},
                timeout=BASALT_STARTUP_TIMEOUT_S,
            )
        except requests.RequestException:
            pass
        return True

    def stop(self) -> None:
        """Stop a managed Basalt server and release both VRAM and host RAM."""
        with self._lock:
            proc = self.process
            self.process = None
            self.externally_sleeping = False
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
                if not self.config.is_remote:
                    _wait_local_port_closed(self.config.port, timeout_s=5.0)
            if self._log is not None:
                try:
                    self._log.close()
                except OSError:
                    pass
                self._log = None

    def _media_part(self, path: Path) -> dict[str, Any]:
        mime = media_type(path)
        if mime.startswith("image/"):
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            return {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{encoded}", "detail": "high"},
            }
        if mime.startswith("video/"):
            resolved = path.resolve()
            if self.config.is_loopback:
                url = str(resolved)
            else:
                encoded = base64.b64encode(resolved.read_bytes()).decode("ascii")
                url = f"data:{mime};base64,{encoded}"
            return {"type": "video_url", "video_url": {"url": url}}
        raise H3Error(
            f"Local Basalt (Qwen4-35B-A3B) supports text, images, and video, not {mime} ({path.name}). "
            "Switch to Gemini in System -> LLM for audio inputs."
        )

    def complete(
        self,
        *,
        system_prompt: str,
        user_text: str,
        media: Sequence[tuple[str, Path]] = (),
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_output: bool = False,
        timeout: float = BASALT_REQUEST_TIMEOUT_S,
        free_gpu: Callable[[], object] | None = None,
        report: Callable[[str], None] = lambda _m: None,
    ) -> str:
        """Send an OpenAI-compatible chat completion to Basalt, auto-waking on demand."""
        content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for label, path in media:
            mime = media_type(path)
            noun = "video" if mime.startswith("video/") else "image"
            content.append({"type": "text", "text": f"The next attached {noun} is {label}."})
            content.append(self._media_part(path))

        messages: list[dict[str, Any]] = []
        if str(system_prompt or "").strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content if len(content) > 1 else user_text})

        body: dict[str, Any] = {
            "model": self.config.alias,
            "messages": messages,
            "stream": False,
        }
        if temperature is not None:
            body["temperature"] = float(temperature)
        if max_tokens is not None:
            body["max_tokens"] = int(max_tokens)
        if json_output:
            body["response_format"] = {"type": "json_object"}
        if self.config.reasoning == "off":
            body["enable_thinking"] = False
            body["reasoning_effort"] = "off"
        else:
            body["reasoning_effort"] = self.config.reasoning

        with self._lock:
            base_url = self.ensure_ready(free_gpu=free_gpu, report=report)
            with self._active_lock:
                self._active_requests += 1
        try:
            url = f"{base_url}/v1/chat/completions"
            resp = self._session.post(url, json=body, timeout=timeout)
            if resp.status_code == 400 and ("response_format" in body or "reasoning_effort" in body):
                fallback = {k: v for k, v in body.items() if k not in ("response_format", "enable_thinking", "reasoning_effort")}
                resp = self._session.post(url, json=fallback, timeout=timeout)
            if resp.status_code == 503 and not self.config.is_remote:
                # Server might have been externally put to sleep between check and request; wake once and retry.
                self.externally_sleeping = True
                base_url = self.ensure_ready(free_gpu=free_gpu, report=report)
                resp = self._session.post(f"{base_url}/v1/chat/completions", json=body, timeout=timeout)
            if not resp.ok:
                detail = resp.text.strip()[:600]
                raise H3Error(f"Basalt request failed (HTTP {resp.status_code}): {detail}")
            try:
                payload = resp.json()
            except ValueError as exc:
                raise H3Error("Basalt returned invalid JSON.") from exc
            choices = payload.get("choices") or []
            if not choices:
                raise H3Error("Basalt returned no completion choices.")
            message = choices[0].get("message") or {}
            text = str(message.get("content") or "")
            if self.config.reasoning == "off":
                text = THINK_TAG_RE.sub("", text)
            return text.strip()
        except requests.RequestException as exc:
            raise H3Error(f"Basalt request failed: {exc}") from exc
        finally:
            with self._active_lock:
                self._active_requests = max(0, self._active_requests - 1)


_BASALT_SERVER: ManagedBasaltServer | None = None
_BASALT_LOCK = threading.Lock()


def shared_basalt_server(
    runtime: RuntimeConfig,
    settings: LLMGlobalSettings | None = None,
) -> ManagedBasaltServer:
    """Return the process-wide managed Basalt server matching ``settings``."""
    global _BASALT_SERVER
    cfg = BasaltServerConfig.from_settings(settings)
    JOBS.add_gpu_claim_hook(_release_for_job)
    with _BASALT_LOCK:
        if _BASALT_SERVER is None or _BASALT_SERVER.config.runtime_key() != cfg.runtime_key():
            if _BASALT_SERVER is not None:
                _BASALT_SERVER.stop_idle()
            _BASALT_SERVER = ManagedBasaltServer(runtime, cfg)
        else:
            _BASALT_SERVER.config = cfg
        return _BASALT_SERVER


def _release_for_job(family: str) -> None:
    if family == "unload":
        stop_basalt_server()
    elif family != "llm_basalt":
        sleep_basalt_server()


def sleep_basalt_server(*, local_only: bool = True, report: Callable[[str], None] = lambda _m: None) -> bool:
    """Put the managed Basalt server to sleep (releasing VRAM) when another GPU job needs VRAM."""
    with _BASALT_LOCK:
        srv = _BASALT_SERVER
    if srv is None or (local_only and srv.config.is_remote):
        return False
    return srv.sleep(report=report)


def wake_basalt_server(
    runtime: RuntimeConfig,
    settings: LLMGlobalSettings | None = None,
    *,
    free_gpu: Callable[[], object] | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> bool:
    """Explicitly wake or start the managed Basalt server."""
    srv = shared_basalt_server(runtime, settings)
    return srv.wake(free_gpu=free_gpu, report=report)


def stop_basalt_server() -> None:
    """Stop the managed Basalt server and discard sleeping RAM state."""
    with _BASALT_LOCK:
        srv = _BASALT_SERVER
    if srv is not None and not srv.config.is_remote:
        srv.stop_idle()


def basalt_runtime_status(
    runtime: RuntimeConfig | None = None,
    settings: LLMGlobalSettings | None = None,
) -> dict[str, Any]:
    """Summarize Basalt binary readiness, model presence, and live sleep/wake state for System UI."""
    cfg = BasaltServerConfig.from_settings(settings)
    with _BASALT_LOCK:
        srv = _BASALT_SERVER

    state = "stopped"
    if cfg.is_remote:
        remote_ok = False
        remote_sleep = False
        try:
            resp = requests.get(f"{cfg.base_url}/v1/status", timeout=0.6)
            if resp.ok:
                remote_ok = True
                remote_sleep = bool((resp.json() or {}).get("external_sleep"))
        except (requests.RequestException, ValueError):
            pass
        if remote_sleep:
            state = "asleep"
        elif remote_ok:
            state = "remote"
        else:
            state = "unreachable"
    elif srv is not None and srv.running():
        if srv.externally_sleeping:
            state = "asleep"
        elif srv.healthy(timeout=0.5):
            st = srv.server_status(timeout=0.5) or {}
            if st.get("external_sleep") or st.get("sleeping"):
                state = "asleep"
            else:
                state = "awake"
        else:
            state = "starting"

    script_dir = runtime.script_dir if runtime is not None else Path(__file__).resolve().parents[2]
    bdir = default_basalt_dir(script_dir)
    binary_ready = basalt_install_is_ready(bdir, binary_override=cfg.binary_override)
    model_present = basalt_model_ready(cfg.model_key, runtime) if runtime is not None else False
    return {
        "state": state,
        "ownership": "remote" if cfg.is_remote else "managed" if srv and srv.running() else "none",
        "activity": None if cfg.is_remote else bool(srv and srv.is_busy()),
        "base_url": cfg.base_url,
        "is_remote": cfg.is_remote,
        "model_key": cfg.model_key,
        "model_alias": cfg.alias,
        "model_label": BASALT_LLM_MODELS.get(cfg.model_key, cfg.model_key),
        "model_present": model_present,
        "binary_ready": binary_ready,
        "version": BASALT_VERSION,
        "sleep_mode": cfg.sleep_mode,
        "idle_sleep_seconds": cfg.idle_sleep_seconds,
        "max_context": cfg.max_context,
        "cpu_only": is_cpu_only(),
        "log_tail": srv.log_tail(12) if srv is not None else "",
    }


gpu_runtime.register_vram_releaser(lambda: sleep_basalt_server(), name="basalt")
atexit.register(stop_basalt_server)
