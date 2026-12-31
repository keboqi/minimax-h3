"""Managed Drama 3 checkpoint metadata, HTTP speech client base, and GPU release hooks for unified `h3-serve`."""

from __future__ import annotations

import atexit
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import threading
import time
from typing import Callable
import uuid

import requests
from requests.adapters import HTTPAdapter

from h3_app import gpu_runtime
from h3_app.errors import H3Error
from h3_app.workers.env import SCRUBBED_ENV, compiler_env, cuda_toolkit_env
from h3_gpu import default_drama3_checkpoint, gpu_profile, is_a100
from h3_requirements import (
    DRAMA3_HF_REPO,
    DRAMA3_HF_REVISION,
    DRAMA3_NVFP4_HF_REPO,
    DRAMA3_NVFP4_HF_REVISION,
)

from . import checkpoint

ANSI = re.compile(r"\x1b\[[0-9;]*m")
BREAKDOWN_LINE = re.compile(
    r"(?:elapsed=|captured in )\d+(?:\.\d+)? ?s\b|KV cache allocated|"
    r"Mamba Cache is allocated|max_running_requests (?:is capped|\d+ ->)"
)
STARTUP_POLL_SECONDS = 1.0


@dataclass(frozen=True)
class Drama3Checkpoint:
    repo: str
    revision: str
    download_gb: float
    weights_gib: float


CHECKPOINTS = {
    "nvfp4": Drama3Checkpoint(DRAMA3_NVFP4_HF_REPO, DRAMA3_NVFP4_HF_REVISION, 24.0, 23.8),
    "fp8": Drama3Checkpoint(DRAMA3_HF_REPO, DRAMA3_HF_REVISION, 41.5, 37.0),
}
ENGINE_HEADROOM_GIB = 12.0
CODEC_HEADROOM_GIB = 7.65
CUDA_CACHE_MAXSIZE_BYTES = "2147483648"
FALLBACK_GPU_GIB = 95.6
IMAGE_FAMILIES = frozenset({
    "qwen_image21",
    "flux3",
    "moss_image",
    "fibo2",
    "ming_image",
    "nemotron_image",
    "ideogram46",
})
PROCESS_OVERHEAD_GIB = 2.0
SNAPSHOT_CAPTURE = threading.Event()
NO_AUDIO_FRAMES = "generated no audio frames"


class SpeechRequestError(H3Error):
    """A speech request the server answered with an HTTP error."""

    def __init__(self, message: str, status: int, *, no_audio: bool | None = None):
        super().__init__(message)
        self.status = status
        self.no_audio = NO_AUDIO_FRAMES in message if no_audio is None else no_audio

    @property
    def rejected_line(self) -> bool:
        return self.status < 500 or self.no_audio


@dataclass(frozen=True)
class ServerSettings:
    venv: Path
    data_dir: Path
    model_root: Path
    port: int = 8090
    checkpoint: str = field(default_factory=default_drama3_checkpoint)
    max_seqs: int = 32
    start_timeout: float = 1800.0
    request_timeout: float = 900.0
    sleep_mode: str = "auto"
    image_room_gib: float = 48.0

    def __post_init__(self):
        if self.sleep_mode not in {"auto", "off"}:
            raise ValueError("H3_DRAMA3_SLEEP must be auto or off")
        if self.checkpoint not in CHECKPOINTS:
            raise ValueError(f"Drama 3 checkpoint must be one of {', '.join(CHECKPOINTS)}")

    @property
    def pin(self) -> Drama3Checkpoint:
        return CHECKPOINTS[self.checkpoint]

    def footprint_mib(self, _total_mib: float = 0.0) -> float:
        return (self.pin.weights_gib + 4.0) * 1024.0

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


class StartupTimeline:
    """Server log lines stamped with seconds since launch, summarized once it is ready."""

    def __init__(self, path: Path | None, offset: int = 0):
        self.path = path
        self.offset = offset
        self.first_output: float | None = None
        self.timed: list[tuple[float, str]] = []
        self._partial = ""

    def read(self, elapsed: float) -> None:
        try:
            with self.path.open("rb") as stream:
                stream.seek(self.offset)
                data = stream.read()
        except (OSError, AttributeError):
            return
        self.offset += len(data)
        *lines, self._partial = re.split(r"[\r\n]", self._partial + data.decode("utf-8", errors="replace"))
        for line in lines:
            line = ANSI.sub("", line).strip()
            if not line:
                continue
            if self.first_output is None:
                self.first_output = elapsed
            if BREAKDOWN_LINE.search(line):
                self.timed.append((elapsed, line[:200]))

    def summary(self, total: float) -> list[str]:
        lines = [f"Startup breakdown: ready after {total:.0f}s (times since launch, within {STARTUP_POLL_SECONDS:.0f}s)"]
        if self.first_output is not None:
            lines.append(f"  {self.first_output:4.0f}s  first server output (process spawn and imports before it)")
        lines += [f"  {at:4.0f}s  {line}" for at, line in self.timed]
        return lines


def ensure_model(settings, *, token=None, log=print, ram: bool = False) -> Path:
    """Download the pinned Drama 3 checkpoint once."""
    from h3_app.workers.env import setup_lock
    from h3_models import cleanup_local_dir_hf_cache, hub_snapshot_bytes, ram_directory

    target = settings.model_dir
    marker = target / ".h3-complete"
    if marker.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with setup_lock(target.parent / f".{target.name}.lock"):
        if marker.is_file():
            return target
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        from huggingface_hub import snapshot_download

        pin = settings.pin
        size = hub_snapshot_bytes(pin.repo, pin.revision, token) or int(pin.download_gb * 1e9)
        with ram_directory(target, size, log=log, new=ram):
            log(f"[drama3-serving] Downloading {pin.repo}@{pin.revision[:12]} "
                f"(~{pin.download_gb:.0f} GB, first use only).")
            try:
                snapshot_download(pin.repo, revision=pin.revision, local_dir=target, token=token)
            finally:
                cleanup_local_dir_hf_cache(target, prune_sibling_prefix=f"{pin.repo.replace('/', '--')}--")
            marker.write_text(pin.revision, encoding="utf-8")
            persist_caches()
    return target


def persist_caches() -> None:
    """Commit the Modal volume in the background so compile caches outlive the container."""
    gpu_runtime.persist_caches()


def gpu_memory():
    """(free MiB, total MiB, holder summary) for GPU 0 from nvidia-smi, or None."""
    return gpu_runtime.gpu_memory()


def reclaim_audio_tools():
    """Stop resident auxiliary GPU workers; fresh GPU memory if any was running."""
    from h3_app import audio_tools, kandinsky3d, unlimited_svg
    from h3_app.dubbing import cohere_transcribe, diarization

    stopped = audio_tools.stop()
    stopped = cohere_transcribe.stop() or stopped
    stopped = diarization.stop() or stopped
    stopped = unlimited_svg.stop() or stopped
    stopped = kandinsky3d.stop() or stopped
    return gpu_memory() if stopped else None


def install_env(venv: Path) -> dict[str, str]:
    venv_path = Path(venv)
    env = {key: value for key, value in os.environ.items() if key not in SCRUBBED_ENV}
    env.update(
        PYTHONNOUSERSITE="1",
        PYTHONUNBUFFERED="1",
        PATH=str(venv_path / "bin") + os.pathsep + os.environ.get("PATH", ""),
    )
    env.update(compiler_env(env))
    env.update(cuda_toolkit_env(env, venv=venv_path))
    return env


class SglangOmniServer:
    """Base managed HTTP server wrapper (subclassed by `Drama3NativeServer`, `MossNativeServer`, and `NemotronServer`)."""

    label = "h3-serve"
    health_path = "/health"
    log_prefix = "drama3-serving"
    log_name = "h3-serve"
    cuda_workers = 1
    memory_settings = "H3_DRAMA3_NATIVE_MEMORY_GIB"
    cuda_checkpoint = False
    startup_poll_seconds = STARTUP_POLL_SECONDS

    def __init__(self, settings):
        self.settings = settings
        self.process: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self._log = None
        self._lock = threading.RLock()
        self._timeline: StartupTimeline | None = None
        self._sleep_disabled = False
        self._active_requests = 0
        self._uncertain_request = False
        self._session: requests.Session | None = None

    @property
    def sleeping(self) -> bool:
        return False

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.settings.port}"

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def healthy(self, timeout: float = 2.0) -> bool:
        try:
            return requests.get(f"{self.base_url}{self.health_path}", timeout=timeout).ok
        except requests.RequestException:
            return False

    def server_env(self) -> dict[str, str]:
        profile = gpu_profile()
        cache = self.settings.runtime_dir / "cache"
        if profile != "default":
            cache = cache / profile
        env = install_env(self.settings.venv)
        env.update(
            HF_HUB_OFFLINE="1",
            TORCHINDUCTOR_CACHE_DIR=str(cache / "torchinductor"),
            TRITON_CACHE_DIR=str(cache / "triton"),
            CUDA_CACHE_PATH=str(cache / "cuda"),
            CUDA_CACHE_MAXSIZE=os.getenv("CUDA_CACHE_MAXSIZE", CUDA_CACHE_MAXSIZE_BYTES),
            XDG_CACHE_HOME=str(cache / "xdg"),
        )
        return env

    def log_line(self, text: str, *, to_file: bool = True) -> None:
        print(f"[{self.log_prefix}] {text}", flush=True)
        if to_file and self._log is not None:
            self._log.write((text + "\n").encode("utf-8", errors="replace"))

    def check_free_vram(self, progress: Callable[[str], None], *, evict: bool = True) -> None:
        memory = gpu_memory()
        if memory is None:
            return
        free, total, holders = memory
        needed = self.settings.footprint_mib(total)
        if free < needed and evict:
            memory = reclaim_audio_tools() or memory
            free, total, holders = memory
        message = f"GPU memory before {self.label}: {free / 1024:.1f} of {total / 1024:.1f} GiB free"
        progress(message)
        self.log_line(f"{message}; holders: {holders}")
        if free < needed:
            raise H3Error(
                f"{message}, but {self.label} needs about {needed / 1024:.1f} GiB "
                f"({self.memory_settings}). Still holding VRAM: {holders or 'unknown'}. "
                "Unload models from System and retry."
            )

    def _start(self) -> None:
        settings = self.settings
        settings.media_dir.mkdir(parents=True, exist_ok=True)
        logs = settings.runtime_dir / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        self.log_path = logs / f"{self.log_name}-{time.strftime('%Y%m%d-%H%M%S')}.log"
        self._log = self.log_path.open("ab", buffering=0)
        command = self.command()
        env = self.server_env()
        self._uncertain_request = False
        self.log_line(f"Starting {self.label}: {' '.join(command)}")
        self._timeline = StartupTimeline(self.log_path, self._log.tell())
        self.process = subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        atexit.register(self.stop)

    def last_log_line(self) -> str:
        try:
            with self.log_path.open("rb") as stream:
                stream.seek(max(0, stream.seek(0, os.SEEK_END) - 8192))
                tail = stream.read().decode("utf-8", errors="replace")
        except (OSError, AttributeError):
            return ""
        lines = [ANSI.sub("", line).strip() for line in re.split(r"[\r\n]+", tail)]
        lines = [line for line in lines if line]
        return lines[-1][-180:] if lines else ""

    def _wait_healthy(self, progress: Callable[[str], None]) -> None:
        started, reported = time.monotonic(), 0.0
        timeline = self._timeline or StartupTimeline(self.log_path)
        while time.monotonic() - started < self.settings.start_timeout:
            timeline.read(time.monotonic() - started)
            if self.healthy():
                total = time.monotonic() - started
                timeline.read(total)
                self.log_line(f"{self.label} ready after {total:.0f}s")
                for line in timeline.summary(total):
                    self.log_line(line)
                persist_caches()
                return
            if self.process is not None and self.process.poll() is not None:
                raise H3Error(
                    f"{self.label} exited during startup (code {self.process.returncode}). "
                    f"Last log lines:\n{self.log_tail()}"
                )
            elapsed = time.monotonic() - started
            message = f"Starting {self.label} ({elapsed:.0f}s): {self.last_log_line()}"
            progress(message)
            if elapsed - reported >= 30:
                self.log_line(message, to_file=False)
                reported = elapsed
            time.sleep(self.startup_poll_seconds)
        raise H3Error(
            f"{self.label} did not become ready in {self.settings.start_timeout:.0f}s. "
            f"Last log lines:\n{self.log_tail()}"
        )

    def ensure_ready(
        self,
        free_gpu: Callable[[], None],
        progress: Callable[[str], None] = lambda _m: None,
        *,
        evict: bool = True,
    ) -> None:
        with self._lock:
            if isinstance(self.settings, ServerSettings) and is_a100() and self.settings.checkpoint == "fp8":
                raise H3Error(
                    "Drama 3's FP8 checkpoint requires an SM89+ GPU and cannot run on A100. "
                    "Switch to NVFP4 (dangvansam/drama-3-nvfp4) in System -> Drama 3."
                )
            if self.running() and not self.sleeping and self.healthy():
                return
            freed = []

            def free_once():
                if not freed:
                    freed.append(True)
                    free_gpu()

            if self.process is not None:
                self.stop()
            memory = gpu_memory()
            self._free_comfy_if_short(free_once, self.settings.footprint_mib(memory[1]) if memory else None)
            self.check_free_vram(progress, evict=evict)
            try:
                self._launch(progress)
            except (H3Error, OSError):
                self._sleep_disabled = True
                raise

    @staticmethod
    def _free_comfy_if_short(free_gpu: Callable[[], None], needed_mib: float | None) -> None:
        memory = gpu_memory()
        if needed_mib is None or memory is None or memory[0] < needed_mib:
            free_gpu()

    def leaves_image_room(self) -> bool:
        with self._lock:
            if not self.running() or self.sleeping:
                return False
            memory = gpu_memory()
            total = memory[1] if memory else FALLBACK_GPU_GIB * 1024
            room = (total - self.settings.footprint_mib(total)) / 1024 - PROCESS_OVERHEAD_GIB
            fits = room >= self.settings.image_room_gib
            self.log_line(
                f"Image job: {room:.1f} GiB of the GPU is outside {self.label}; "
                + ("staying awake" if fits else f"sleeping (needs {self.settings.image_room_gib:g} GiB)")
            )
            return fits

    def _launch(self, progress: Callable[[str], None]) -> None:
        try:
            self._start()
            self._wait_healthy(progress)
        except (H3Error, OSError):
            self.stop()
            raise

    def release(self) -> None:
        with self._lock:
            if self._active_requests:
                raise H3Error(f"{self.label} is still active; GPU release was refused.")
            self.stop()

    def stop(self) -> None:
        with self._lock:
            process = self.process
            if process is not None:
                self.log_line(f"Stopping {self.label}")
                try:
                    if os.name == "posix":
                        os.killpg(process.pid, signal.SIGTERM)
                    else:
                        process.terminate()
                    process.wait(timeout=30)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    deadline = time.monotonic() + 10
                    while checkpoint.group_processes(process.pid):
                        if time.monotonic() >= deadline:
                            raise H3Error(f"{self.label} workers did not exit; GPU handoff was refused.")
                        time.sleep(0.1)
                else:
                    try:
                        process.kill()
                    except OSError:
                        pass
                process.wait(timeout=30)
            self.process = None
            self._uncertain_request = False
            if self._session is not None:
                self._session.close()
                self._session = None
            if self._log is not None:
                self._log.close()
                self._log = None

    def log_tail(self, lines: int = 25) -> str:
        try:
            text = ANSI.sub("", self.log_path.read_text(encoding="utf-8", errors="replace"))
            return "\n".join(text.splitlines()[-lines:])
        except (OSError, AttributeError):
            return "(no log)"

    def http(self) -> requests.Session:
        with self._lock:
            if self._session is None:
                session = requests.Session()
                size = max(1, int(getattr(self.settings, "max_seqs", 32)))
                session.mount("http://", HTTPAdapter(pool_connections=1, pool_maxsize=size))
                self._session = session
            return self._session

    def _speech_trace(self, text: str) -> None:
        try:
            with self._lock:
                self.log_line(text)
        except (OSError, ValueError):
            pass

    def speech(self, payload: dict) -> bytes:
        with self._lock:
            if self.sleeping:
                raise H3Error(f"{self.label} is asleep; wake it before generating speech.")
            self._active_requests += 1
        try:
            request_id = uuid.uuid4().hex[:12]
            self._speech_trace(
                f"Speech request {request_id}: "
                + json.dumps(
                    {"input": payload.get("input"), "references": payload.get("references", [])},
                    ensure_ascii=False,
                )
            )
            response = self.http().post(
                f"{self.base_url}/v1/audio/speech",
                json=payload,
                timeout=self.settings.request_timeout,
            )
            if not response.ok:
                raise SpeechRequestError(
                    f"{self.label} speech request failed (HTTP {response.status_code}): {response.text[:500]}",
                    response.status_code,
                    no_audio=NO_AUDIO_FRAMES in response.text,
                )
            self._speech_trace(
                f"Speech response {request_id}: {len(response.content)} bytes, "
                f"sha256={hashlib.sha256(response.content).hexdigest()}"
            )
            return response.content
        except requests.RequestException:
            with self._lock:
                self._uncertain_request = True
            raise
        finally:
            with self._lock:
                self._active_requests -= 1

    def command(self) -> list[str]:
        raise NotImplementedError("Subclasses launching external commands must implement command().")

    def payload(self, *, text, reference, transcript, max_new_tokens, sampling) -> dict:
        sampling = dict(sampling)
        if sampling.get("top_k") == 0:
            sampling["top_k"] = 1 << 30
        references = (
            []
            if reference is None
            else [{"audio_path": str(Path(reference).resolve()), "text": transcript}]
        )
        from h3_app.drama3.phonemes import normalize_trailing_colon, to_phoneme_tags

        return {
            "input": to_phoneme_tags(normalize_trailing_colon(text)),
            "response_format": "wav",
            "max_new_tokens": max_new_tokens,
            **sampling,
            "references": references,
        }


def release_for_job(family: str) -> None:
    """Other engines reclaim the GPU from Drama 3 (`h3-serve`)."""
    if family == "unload":
        stop_all()
    elif family in IMAGE_FAMILIES and image_room_beside_server():
        return
    elif family in {"drama3", "drama3_voice", "drama3_preload", "dubbing_lines", "dubbing"}:
        return
    elif family not in {"drama3_sound", "dubbing_analyze", "dubbing_words"}:
        release_all()


def image_room_beside_server() -> bool:
    from . import native_server

    return native_server.image_room_beside_native()


def server_ready() -> bool:
    """Whether the managed Drama 3 (`h3-serve`) runner is running, awake, and healthy."""
    from . import native_server

    return native_server.native_server_ready()


def release_all() -> None:
    """Sleep any active Drama 3 (`h3-serve`) runner to pinned host RAM."""
    from . import native_server

    native_server.release_native()


def stop_all() -> None:
    """Explicit unload/shutdown also discards sleeping Drama 3 state."""
    from . import native_server

    native_server.stop_native()


gpu_runtime.register_vram_releaser(lambda: release_all(), name="drama3")
