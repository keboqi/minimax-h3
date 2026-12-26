"""Managed SGLang-Omni Drama 3 server, kept loaded between TTS jobs.

Other engines checkpoint idle CUDA workers to RAM when supported, otherwise
stop the server. The next TTS job restores the workers or restarts the server.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import signal
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import requests
from requests.adapters import HTTPAdapter

from h3_requirements import (
    DRAMA3_HF_REPO,
    DRAMA3_HF_REVISION,
    DRAMA3_INT4_HF_REPO,
    DRAMA3_INT4_HF_REVISION,
    DRAMA3_NVFP4_HF_REPO,
    DRAMA3_NVFP4_HF_REVISION,
)

from h3_app.errors import H3Error
from h3_gpu import default_drama3_checkpoint, gpu_profile, is_a100

from . import checkpoint, environment

PREFILL_CUDA_GRAPH_MODES = ("breakable", "disabled")

ANSI = re.compile(r"\x1b\[[0-9;]*m")
# SGLang's own phase timings ("Load weight end. elapsed=12.34 s", "Capture decode
# CUDA graph end. elapsed=..."), Drama 3's first-frame graphs ("captured in 4.20 s"),
# and the KV and linear-attention state pools the engine memory left room for.
BREAKDOWN_LINE = re.compile(r"(?:elapsed=|captured in )\d+(?:\.\d+)? ?s\b|KV cache allocated|"
                            r"Mamba Cache is allocated|max_running_requests (?:is capped|\d+ ->)")
STARTUP_POLL_SECONDS = 1.0


@dataclass(frozen=True)
class Drama3Checkpoint:
    repo: str
    revision: str
    download_gb: float
    weights_gib: float  # engine weights on the GPU, as SGLang reports them


CHECKPOINTS = {
    "nvfp4": Drama3Checkpoint(DRAMA3_NVFP4_HF_REPO, DRAMA3_NVFP4_HF_REVISION, 24.0, 23.8),
    "fp8": Drama3Checkpoint(DRAMA3_HF_REPO, DRAMA3_HF_REVISION, 41.5, 37.0),
    "int4": Drama3Checkpoint(DRAMA3_INT4_HF_REPO, DRAMA3_INT4_HF_REVISION, 24.0, 20.8),
}
# Engine memory beyond the weights: the KV cache (20 KiB per token across Drama 3's
# 10 full-attention layers, so 32 requests of 8k tokens take 5 GiB), linear-attention
# state (about 64 MiB per request), CUDA graphs and decode buffers. Each start logs
# the pools it allowed, and any cap on running requests, in its startup breakdown.
ENGINE_HEADROOM_GIB = 12.0
# Fixed GiB budget for the vocoder stage: matches 0.08 of RTX PRO 6000 (7.65 GiB)
# without over-reserving 14–23 GiB on 180–288 GiB B200/B300 GPUs.
CODEC_HEADROOM_GIB = 7.65
CUDA_CACHE_MAXSIZE_BYTES = "2147483648"
# Without nvidia-smi, assume the RTX PRO 6000's 95.6 GiB.
FALLBACK_GPU_GIB = 95.6
# Image jobs leave a loaded server awake when the rest of the GPU still gives them
# image_room_gib (H3_DRAMA3_IMAGE_ROOM_GIB). On the RTX PRO 6000 int4 leaves about
# 53 GiB and stays loaded; FP8 leaves about 37 GiB and sleeps as before.
IMAGE_FAMILIES = frozenset({"qwen_image21", "flux3", "moss_image", "fibo2", "ming_image", "nemotron_image", "ideogram46"})
# CUDA contexts of the Omni stage processes, beyond their memory fractions.
PROCESS_OVERHEAD_GIB = 2.0
# Drivers that cannot checkpoint CUDA IPC need Omni's stages to exchange
# tensors through host SHM; this platform, a module for the Omni venv, does so.
SHM_PLATFORM_DIR = Path(__file__).with_name("omni_platform")
SHM_PLATFORM_SPEC = "h3_omni_shm:ShmCudaPlatform"
# Set while a Modal memory snapshot of the loaded server is pending. Modal captures
# the CUDA state itself, so a launch then skips the driver checkpoint job and routes
# stage tensors through host SHM instead of CUDA IPC; servers started after the
# restore get sleep again. The captured one stops instead.
SNAPSHOT_CAPTURE = threading.Event()


# The SGLang-Omni error when Drama 3 returns no audio for a request.
NO_AUDIO_FRAMES = "generated no audio frames"


class SpeechRequestError(H3Error):
    """A speech request the server answered with an HTTP error.

    ``no_audio``: Drama 3 voiced nothing for the line; read from the whole response body
    when given, else from the message.
    """

    def __init__(self, message: str, status: int, *, no_audio: bool | None = None):
        super().__init__(message)
        self.status = status
        self.no_audio = NO_AUDIO_FRAMES in message if no_audio is None else no_audio

    @property
    def rejected_line(self) -> bool:
        """The request itself was the problem, so another try or another line can still work.

        Drama 3 answers HTTP 500 when it voices nothing for a line (often a reference clip too
        short to clone); that is about this line, not a failing server.
        """
        return self.status < 500 or self.no_audio


@dataclass(frozen=True)
class ServerSettings:
    venv: Path
    data_dir: Path
    model_root: Path
    port: int = 8096
    checkpoint: str = field(default_factory=default_drama3_checkpoint)
    # The engine's share of total GPU memory; None sizes it to the checkpoint's
    # weights plus ENGINE_HEADROOM_GIB. Sleep and Modal snapshots copy all of it.
    engine_memory: float | None = None
    # Vocoder's share of total GPU memory; None sizes it to CODEC_HEADROOM_GIB (capped at 0.08).
    codec_memory: float | None = None
    max_seqs: int = 32
    start_timeout: float = 1800.0
    request_timeout: float = 900.0
    sleep_mode: str = "auto"
    image_room_gib: float = 48.0
    # Eager prefill avoids the SM80 prefill CUDA graph capture stall/timeout on A100.
    prefill_cuda_graph: str = "breakable"

    def __post_init__(self):
        if self.sleep_mode not in {"auto", "off"}:
            raise ValueError("H3_DRAMA3_SGLANG_SLEEP must be auto or off")
        if self.checkpoint not in CHECKPOINTS:
            raise ValueError(f"H3_DRAMA3_SGLANG_CHECKPOINT must be one of {', '.join(CHECKPOINTS)}")
        if self.prefill_cuda_graph not in PREFILL_CUDA_GRAPH_MODES:
            raise ValueError(f"H3_DRAMA3_SGLANG_PREFILL_GRAPH must be one of {', '.join(PREFILL_CUDA_GRAPH_MODES)}")

    @classmethod
    def from_environment(cls, runtime) -> "ServerSettings":
        from .config import has_persisted_sglang_checkpoint

        env = os.environ
        engine_memory = env.get("H3_DRAMA3_SGLANG_ENGINE_MEMORY")
        codec_memory = env.get("H3_DRAMA3_SGLANG_CODEC_MEMORY")
        persisted_checkpoint = has_persisted_sglang_checkpoint()
        checkpoint_name = (
            persisted_checkpoint
            or env.get("H3_DRAMA3_SGLANG_CHECKPOINT", default_drama3_checkpoint())
        ).lower()
        prefill_graph = env.get("H3_DRAMA3_SGLANG_PREFILL_GRAPH", "").strip().lower()
        if not prefill_graph:
            prefill_graph = "disabled" if is_a100() else "breakable"
        return cls(
            venv=environment.default_venv(runtime.script_dir),
            data_dir=Path(env.get("H3_DRAMA3_SGLANG_DATA") or runtime.comfy_dir.parent / "drama3-serving"),
            model_root=Path(env.get("H3_DRAMA3_SGLANG_MODELS") or runtime.comfy_dir / "models" / "drama3_serving"),
            port=int(env.get("H3_DRAMA3_SGLANG_PORT", "8096")),
            checkpoint=checkpoint_name,
            engine_memory=float(engine_memory) if engine_memory else None,
            codec_memory=float(codec_memory) if codec_memory else None,
            max_seqs=int(env.get("H3_DRAMA3_SGLANG_MAX_SEQS", "32")),
            sleep_mode=env.get("H3_DRAMA3_SGLANG_SLEEP", "auto").lower(),
            image_room_gib=float(env.get("H3_DRAMA3_IMAGE_ROOM_GIB", "48")),
            prefill_cuda_graph=prefill_graph,
        )

    @property
    def pin(self) -> Drama3Checkpoint:
        return CHECKPOINTS[self.checkpoint]

    def engine_fraction(self, total_mib: float | None) -> float:
        """The engine's share of a GPU with ``total_mib`` (None when unknown).

        A share of the whole GPU, whatever else holds memory at launch: SGLang-Omni's
        colocated stages budget ``total × gpu_memory_fraction`` minus their own use (the
        vocoder likewise), unlike plain SGLang's ``mem_fraction_static`` (see the MOSS server).
        """
        if self.engine_memory is not None:
            return self.engine_memory
        total_gib = total_mib / 1024 if total_mib else FALLBACK_GPU_GIB
        return round(min(0.9, (self.pin.weights_gib + ENGINE_HEADROOM_GIB) / total_gib), 3)

    def codec_fraction(self, total_mib: float | None) -> float:
        """The vocoder's share of a GPU with ``total_mib`` (None when unknown)."""
        if self.codec_memory is not None:
            return self.codec_memory
        total_gib = total_mib / 1024 if total_mib else FALLBACK_GPU_GIB
        return round(min(0.08, max(0.02, CODEC_HEADROOM_GIB / total_gib)), 3)

    def footprint_mib(self, total_mib: float) -> float:
        """GPU memory the engine and codec reserve on a GPU with ``total_mib``."""
        return (self.engine_fraction(total_mib) + self.codec_fraction(total_mib)) * total_mib

    @property
    def model_dir(self) -> Path:
        pin = self.pin
        target = self.model_root / f"{pin.repo.replace('/', '--')}--{pin.revision[:12]}"
        if not target.exists():
            # Reuse the pinned checkpoint in an earlier sibling serving directory.
            # Removing a backend must not force another download.
            candidates = sorted(self.model_root.parent.glob(f"*/{target.name}"))
            for candidate in candidates:
                marker = candidate / ".h3-complete"
                if marker.is_file() and marker.read_text(encoding="utf-8").strip() == pin.revision:
                    return candidate
        return target

    @property
    def media_dir(self) -> Path:
        """Reference clips the server may read from local paths."""
        return self.data_dir / "media"

    @property
    def runtime_dir(self) -> Path:
        """Persistent SGLang logs and kernel caches."""
        if not (self.data_dir / "cache").is_dir():
            # Keep the existing SGLang kernel cache after renaming serving storage.
            candidates = sorted(path for path in self.data_dir.parent.glob("*/sglang")
                                if (path / "cache").is_dir())
            if len(candidates) == 1:
                return candidates[0]
        return self.data_dir


class StartupTimeline:
    """Server log lines stamped with seconds since launch, summarized once it is ready.

    The stage processes start concurrently, so their timings overlap rather than add up.
    """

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


def ensure_model(settings: ServerSettings, *, token=None, log=print, ram: bool = False) -> Path:
    """Download the pinned official checkpoint once.

    With ``ram`` (h3_prepare's preload) and H3_RAM_MODELS_DIR set, it downloads into RAM
    behind a symlink while there is room, off the disk; an unfinished RAM download resumes
    there either way while the rest fits. See h3_models.ram_directory.
    """
    from h3_models import hub_snapshot_bytes, ram_directory
    from h3_app.workers.env import setup_lock

    target = settings.model_dir
    marker = target / ".h3-complete"
    if marker.is_file():
        return target
    # run_h3.sh's background model preparation may be fetching the same checkpoint.
    target.parent.mkdir(parents=True, exist_ok=True)
    with setup_lock(target.parent / f".{target.name}.lock"):
        if marker.is_file():
            return target
        # hf_xet reads this when its first transfer starts; set it before then.
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        from huggingface_hub import snapshot_download

        pin = settings.pin
        size = hub_snapshot_bytes(pin.repo, pin.revision, token) or int(pin.download_gb * 1e9)
        with ram_directory(target, size, log=log, new=ram):
            log(f"[drama3-serving] Downloading {pin.repo}@{pin.revision[:12]} "
                f"(~{pin.download_gb:.0f} GB, first use only).")
            from h3_models import cleanup_local_dir_hf_cache

            try:
                snapshot_download(pin.repo, revision=pin.revision, local_dir=target, token=token)
            finally:
                cleanup_local_dir_hf_cache(target, prune_sibling_prefix=f"{pin.repo.replace('/', '--')}--")
            marker.write_text(pin.revision, encoding="utf-8")
            persist_caches()
    return target


from h3_app import gpu_runtime


def persist_caches() -> None:
    """Commit the Modal volume in the background so compile caches outlive the container."""
    gpu_runtime.persist_caches()


def gpu_memory():
    """(free MiB, total MiB, holder summary) for GPU 0 from nvidia-smi, or None."""
    return gpu_runtime.gpu_memory()


def reclaim_audio_tools():
    """Stop resident auxiliary GPU workers; fresh GPU memory if any was running."""
    from h3_app import audio_tools, unlimited_svg
    from h3_app.dubbing import cohere_transcribe, diarization

    stopped = audio_tools.stop()
    stopped = cohere_transcribe.stop() or stopped
    stopped = diarization.stop() or stopped
    stopped = unlimited_svg.stop() or stopped
    return gpu_memory() if stopped else None


class SglangOmniServer:
    label = "SGLang-Omni"
    health_path = "/health"
    log_prefix = "drama3-serving"
    log_name = "sglang-omni"
    # Processes holding a CUDA context while serving: Drama 3's preprocessing, engine and vocoder.
    cuda_workers = 3
    memory_settings = "H3_DRAMA3_SGLANG_ENGINE_MEMORY + CODEC_MEMORY"
    # Sleep checkpoints the CUDA workers to RAM; a server that sleeps itself turns this off.
    cuda_checkpoint = True
    startup_poll_seconds = STARTUP_POLL_SECONDS

    def __init__(self, settings: ServerSettings):
        self.settings = settings
        self.process: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self._log = None
        self._lock = threading.RLock()
        self._checkpoint_helper: Path | None = None
        self._timeline: StartupTimeline | None = None
        self._checkpoint_baseline = 0
        self._checkpoint: checkpoint.CudaCheckpoint | None = None
        self._sleep_disabled = False
        self._active_requests = 0
        self._uncertain_request = False
        self._session: requests.Session | None = None

    @property
    def sleeping(self) -> bool:
        return self._checkpoint is not None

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
        # Every compile and JIT cache lives with the persistent data, so a later
        # start reuses torch.compile output, Triton/Inductor kernels and
        # FlashInfer's JIT modules instead of rebuilding them (minutes each).
        # Datacenter profiles isolate their caches by profile on shared disks.
        profile = gpu_profile()
        cache = self.settings.runtime_dir / "cache"
        if profile != "default":
            cache = cache / profile
        env = environment.install_env(self.settings.venv)
        startup_timeout = os.getenv("SGLANG_OMNI_STARTUP_TIMEOUT", "").strip()
        if not startup_timeout:
            startup_timeout = str(int(max(600, self.settings.start_timeout)))
        env.update(
            HF_HUB_OFFLINE="1",  # the checkpoint is local; never re-resolve it at startup
            SGLANG_OMNI_STARTUP_TIMEOUT=startup_timeout,
            TORCHINDUCTOR_CACHE_DIR=str(cache / "torchinductor"),
            TRITON_CACHE_DIR=str(cache / "triton"),
            CUDA_CACHE_PATH=str(cache / "cuda"),
            CUDA_CACHE_MAXSIZE=os.getenv("CUDA_CACHE_MAXSIZE", CUDA_CACHE_MAXSIZE_BYTES),
            FLASHINFER_WORKSPACE_BASE=str(cache / "flashinfer"),
            XDG_CACHE_HOME=str(cache / "xdg"),
        )
        return env

    def log_line(self, text: str, *, to_file: bool = True) -> None:
        print(f"[{self.log_prefix}] {text}", flush=True)
        if to_file and self._log is not None:
            self._log.write((text + "\n").encode("utf-8", errors="replace"))

    def check_free_vram(self, progress: Callable[[str], None], *, evict: bool = True) -> None:
        """Fail fast, naming the holders, when the GPU lacks room for the configured share.

        ``evict`` first stops the VoiceDesign/Stable Audio worker to make room.
        """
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
        self._checkpoint_helper = None
        self._checkpoint_baseline = 0
        if SNAPSHOT_CAPTURE.is_set():
            # Modal's snapshot checkpoints each CUDA process, and outside a driver job
            # it cannot capture memory the stages share over CUDA IPC.
            env.update(PYTHONPATH=str(SHM_PLATFORM_DIR), SGLANG_OMNI_PLATFORM_SPEC=SHM_PLATFORM_SPEC)
            self.log_line("Snapshot capture: Omni stages exchange tensors through host SHM")
        elif self.cuda_checkpoint and settings.sleep_mode == "auto" and not self._sleep_disabled:
            try:
                helper, ipc = checkpoint.prepare_helper(settings.runtime_dir / "cache")
                self._checkpoint_baseline = checkpoint.device_memory()[0]
                self._checkpoint_helper = helper
                if ipc:
                    # A fresh driver job per launch is required for inter-worker IPC.
                    command = [str(helper), "--launch-job", *command]
                else:
                    # Stage workers inherit both; install_env already dropped any PYTHONPATH.
                    env.update(PYTHONPATH=str(SHM_PLATFORM_DIR), SGLANG_OMNI_PLATFORM_SPEC=SHM_PLATFORM_SPEC)
                    self.log_line("Driver cannot checkpoint CUDA IPC; Omni stages exchange tensors through host SHM")
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, requests.RequestException) as exc:
                self._sleep_disabled = True
                self.log_line(f"Sleep unavailable; using stop/restart: {exc}")
        self._uncertain_request = False
        self.log_line(f"Starting {self.label}: {' '.join(command)}")
        self._timeline = StartupTimeline(self.log_path, self._log.tell())
        self.process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                        stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True)
        atexit.register(self.stop)

    def last_log_line(self) -> str:
        """The latest meaningful server log line, for startup progress."""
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
                raise H3Error(f"{self.label} exited during startup (code {self.process.returncode}). "
                              f"Last log lines:\n{self.log_tail()}")
            elapsed = time.monotonic() - started
            message = f"Starting {self.label} ({elapsed:.0f}s): {self.last_log_line()}"
            progress(message)
            if elapsed - reported >= 30:  # Modal logs show startup without the UI
                self.log_line(message, to_file=False)  # never echo back into the tailed log
                reported = elapsed
            time.sleep(self.startup_poll_seconds)
        raise H3Error(f"{self.label} did not become ready in {self.settings.start_timeout:.0f}s. "
                      f"Last log lines:\n{self.log_tail()}")

    def ensure_ready(self, free_gpu: Callable[[], None], progress: Callable[[str], None] = lambda _m: None,
                     *, evict: bool = True) -> None:
        """Reuse, restore, or start the server, freeing ComfyUI's VRAM only when it lacks room.

        Without ``evict`` the VoiceDesign/Stable Audio worker stays loaded; a GPU
        without room for the server then raises instead.
        """
        with self._lock:
            if isinstance(self.settings, ServerSettings) and is_a100() and self.settings.checkpoint == "fp8":
                raise H3Error(
                    "SGLang-Omni's FP8 Drama 3 checkpoint requires an SM89+ GPU and cannot run on A100. "
                    "Switch to SGLang-Omni INT4 or ComfyUI Drama 3 in System -> Drama 3."
                )
            if self.running() and not self.sleeping and self.healthy():
                return  # an awake server's memory is already reserved; ComfyUI keeps its models
            freed = []

            def free_once():  # a failed wake falls through to a start; unload ComfyUI once
                if not freed:
                    freed.append(True)
                    free_gpu()

            if self.sleeping and self.running():
                self._free_comfy_if_short(free_once, self._checkpoint.required_vram / 2**20)
                # Leave it asleep on insufficient VRAM so the user can unload
                # other models and retry without losing the checkpoint.
                memory = gpu_memory()
                if memory is not None and memory[0] * 2**20 < self._checkpoint.required_vram and evict:
                    memory = reclaim_audio_tools() or memory
                if memory is not None and memory[0] * 2**20 < self._checkpoint.required_vram:
                    raise H3Error("Not enough free GPU memory to wake SGLang; unload other models and retry.")
                started = time.monotonic()
                progress(f"Waking {self.label} from host RAM")
                try:
                    self._checkpoint.wake()
                    if not self.healthy(timeout=10):
                        raise RuntimeError("Server is unhealthy after CUDA restore")
                    self._checkpoint = None
                    self.log_line(f"{self.label} awake after {time.monotonic() - started:.1f}s")
                    return
                except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                    self.log_line(f"Wake failed; restarting: {exc}")
                    self._sleep_disabled = True
                    self.stop()
            if self.running() and self.healthy():
                return
            # Also clean up surviving workers when the parent has exited.
            if self.process is not None:
                self.stop()
            memory = gpu_memory()
            self._free_comfy_if_short(free_once, self.settings.footprint_mib(memory[1]) if memory else None)
            self.check_free_vram(progress, evict=evict)
            try:
                self._launch(progress)
            except (H3Error, OSError):
                # Only a sleep-enabled launch (job wrapper or SHM platform)
                # earns an ordinary retry.
                if self._sleep_disabled or self.settings.sleep_mode != "auto":
                    raise
                self._sleep_disabled = True
                if not self.cuda_checkpoint:
                    # A server that sleeps itself can take most of an hour to fail its start
                    # (Nemotron's kernel compile): report it now; the next start goes without sleep.
                    raise
                self.log_line("Checkpoint-enabled launch failed; retrying ordinary startup once")
                self.check_free_vram(progress, evict=evict)
                self._launch(progress)

    @staticmethod
    def _free_comfy_if_short(free_gpu: Callable[[], None], needed_mib: float | None) -> None:
        """Unload ComfyUI's models unless the GPU already has ``needed_mib`` free (None: unknown)."""
        memory = gpu_memory()
        if needed_mib is None or memory is None or memory[0] < needed_mib:
            free_gpu()

    def leaves_image_room(self) -> bool:
        """Whether an awake server leaves an image job ``image_room_gib`` of the GPU."""
        with self._lock:
            if not self.running() or self.sleeping:
                return False
            memory = gpu_memory()
            total = memory[1] if memory else FALLBACK_GPU_GIB * 1024
            room = (total - self.settings.footprint_mib(total)) / 1024 - PROCESS_OVERHEAD_GIB
            fits = room >= self.settings.image_room_gib
            self.log_line(f"Image job: {room:.1f} GiB of the GPU is outside {self.label}; "
                          + ("staying awake" if fits else f"sleeping (needs {self.settings.image_room_gib:g} GiB)"))
            return fits

    def _launch(self, progress: Callable[[str], None]) -> None:
        try:
            self._start()
            self._wait_healthy(progress)
        except (H3Error, OSError):
            self.stop()
            raise

    def release(self) -> None:
        """Sleep an idle pipeline; a failed transition destroys the whole group."""
        with self._lock:
            if self._active_requests:
                raise H3Error("SGLang is still generating speech; GPU release was refused.")
            if self.sleeping and self.running():
                return
            if (self.running() and self._checkpoint_helper is not None
                    and not self._uncertain_request and not self._sleep_disabled):
                started = time.monotonic()
                self.log_line(f"Putting {self.label} to sleep; preserving CUDA state in host RAM")
                self._checkpoint = checkpoint.CudaCheckpoint(
                    self._checkpoint_helper, self.process.pid,
                    baseline_used=self._checkpoint_baseline, log=self.log_line, min_workers=self.cuda_workers,
                )
                try:
                    self._checkpoint.sleep()
                    self.log_line(f"{self.label} asleep after {time.monotonic() - started:.1f}s; GPU state kept in host RAM")
                    return
                except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                    self.log_line(f"Sleep unavailable; stopping instead: {exc}")
                    # Precondition misses (RAM headroom, topology) can pass on a
                    # later launch; a driver transition failure is not retried.
                    self._sleep_disabled = self._checkpoint.transition_started
            self.stop()

    def stop(self) -> None:
        with self._lock:
            process = self.process
            if process is not None:
                self.log_line(f"Stopping {self.label}")
                # A checkpoint failure can leave CUDA APIs locked. SIGTERM may
                # deadlock cleanup; destroy the group instead of trying to reuse it.
                force = self._checkpoint is not None and self._checkpoint.transition_started
                try:
                    os.killpg(process.pid, signal.SIGKILL if force else signal.SIGTERM)
                    process.wait(timeout=30)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass
                # The parent may exit before its workers, including after a crash.
                # Do not hand the GPU over until remaining group members are killed.
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    deadline = time.monotonic() + 10
                    while checkpoint.group_processes(process.pid):
                        if time.monotonic() >= deadline:
                            raise H3Error("SGLang workers did not exit; GPU handoff was refused.")
                        time.sleep(0.1)
                process.wait(timeout=30)
            self.process = None
            self._checkpoint = None
            self._checkpoint_helper = None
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
        """One pooled session, so parallel chunk requests reuse their connections."""
        with self._lock:
            if self._session is None:
                session = requests.Session()
                size = max(1, int(getattr(self.settings, "max_seqs", 32)))
                session.mount("http://", HTTPAdapter(pool_connections=1, pool_maxsize=size))
                self._session = session
            return self._session

    def _speech_trace(self, text: str) -> None:
        """Optional diagnostics must never prevent or discard a speech response."""
        try:
            with self._lock:
                self.log_line(text)
        except (OSError, ValueError):
            pass

    def speech(self, payload: dict) -> bytes:
        with self._lock:
            if self.sleeping:
                raise H3Error("SGLang is asleep; wake it before generating speech.")
            self._active_requests += 1
        try:
            request_id = uuid.uuid4().hex[:12]
            self._speech_trace(f"Speech request {request_id}: " + json.dumps({
                "input": payload.get("input"), "references": payload.get("references", [])}, ensure_ascii=False))
            response = self.http().post(f"{self.base_url}/v1/audio/speech", json=payload,
                                        timeout=self.settings.request_timeout)
            if not response.ok:
                raise SpeechRequestError(f"{self.label} speech request failed (HTTP {response.status_code}): "
                                         f"{response.text[:500]}", response.status_code,
                                         no_audio=NO_AUDIO_FRAMES in response.text)
            self._speech_trace(f"Speech response {request_id}: {len(response.content)} bytes, "
                               f"sha256={hashlib.sha256(response.content).hexdigest()}")
            return response.content
        except requests.RequestException:
            # A client timeout does not prove GPU work has stopped remotely.
            with self._lock:
                self._uncertain_request = True
            raise
        finally:
            with self._lock:
                self._active_requests -= 1

    def command(self) -> list[str]:
        settings = self.settings
        memory = gpu_memory()
        cmd = [
            str(environment.executable(settings.venv, "sgl-omni")), "serve",
            "--model-path", str(settings.model_dir), "--host", "127.0.0.1", "--port", str(settings.port),
            "--tts_engine.gpu_memory_fraction", str(settings.engine_fraction(memory and memory[1])),
            "--vocoder.gpu_memory_fraction", str(settings.codec_fraction(memory and memory[1])),
            "--tts_engine.factory.max_running_requests", str(settings.max_seqs),
            # Upstream's defaults: prefill batches up to 2048 tokens and first frames
            # of up to 16 requests replay as CUDA graphs. A100 defaults prefill to
            # "disabled" (eager prefill) to prevent SM80 capture stalls; decode CUDA
            # graphs stay on. Sleep keeps them across engine switches.
            "--tts_engine.engine.cuda_graph_backend_prefill", settings.prefill_cuda_graph,
            "--tts_engine.factory.first_frame_cuda_graph_max_requests", "16",
            # This route requests complete WAVs, not streaming codec windows.
            "--vocoder.factory.window_cuda_graphs", "false",
            # Upstream now defaults to incremental stream decoding, whose ~6.4 GiB of
            # stream state would not fit our codec share and only serves streams.
            "--vocoder.factory.stream_decode", "overlap",
            # SGLang-Omni defaults to fishaudio/s2-pro's codec.pth from the Hub; the
            # checkpoint ships the byte-identical file (sha256 74fc41c5...), so use it
            # and keep startup offline.
            "--vocoder.factory.codec_path", str(settings.model_dir / "codec.pth"),
        ]
        if settings.checkpoint == "nvfp4":
            cmd.extend(["--tts_engine.engine.moe_runner_backend", "marlin"])
        return cmd

    def payload(self, *, text, reference, transcript, max_new_tokens, sampling) -> dict:
        # FishOmni rejects per-request seeds on SGLang-Omni's speech endpoint.
        sampling = dict(sampling)
        # The Drama 3 request builder requires a positive top_k. SGLang uses
        # 1 << 30 (TOP_K_ALL) to represent the whole vocabulary internally.
        # It uncaps only the main token; codebook heads stay capped at 30.
        if sampling.get("top_k") == 0:
            sampling["top_k"] = 1 << 30
        # No reference lets Drama 3 invent the voice from the text's cues (voice design).
        references = [] if reference is None else [{"audio_path": str(Path(reference).resolve()), "text": transcript}]
        from h3_app.drama3.phonemes import normalize_trailing_colon, to_phoneme_tags

        # Pronunciation notes (银行{yin2 hang2}) reach Drama 3 as its phoneme tags.
        return {"input": to_phoneme_tags(normalize_trailing_colon(text)), "response_format": "wav", "max_new_tokens": max_new_tokens,
                **sampling, "references": references}


_SERVER: SglangOmniServer | None = None
_SERVER_LOCK = threading.Lock()


def shared_server(settings: ServerSettings) -> SglangOmniServer:
    """Reuse the app's SGLang server while its configuration stays unchanged."""
    global _SERVER
    from h3_app.jobs import JOBS

    JOBS.add_gpu_claim_hook(release_for_job)
    with _SERVER_LOCK:
        if _SERVER is None or _SERVER.settings != settings:
            if _SERVER is not None:
                _SERVER.stop()
            _SERVER = SglangOmniServer(settings)
        return _SERVER


def release_for_job(family: str) -> None:
    """Other engines reclaim the GPU; ComfyUI TTS releases the server itself.

    Voice and sound design, Auto's preload and Dub & Translate share the GPU with a
    loaded server while Native drama3-serve or SGLang-Omni is the active Drama 3
    backend; dubbing's transcription tools release it only when VRAM is short.
    Image engines share it while the rest of the GPU leaves them enough room.
    """
    from .config import BACKEND_COMFYUI, BACKEND_DRAMA3_SERVE, BACKEND_SGLANG, load_drama3_settings
    from . import native_server

    if family == "unload":
        stop_all()
    elif family in IMAGE_FAMILIES and image_room_beside_server():
        return
    elif family in {"drama3", "drama3_voice", "drama3_preload", "dubbing_lines", "dubbing"}:
        active_backend = load_drama3_settings().backend
        if active_backend == BACKEND_COMFYUI:
            release_all()
        elif active_backend == BACKEND_DRAMA3_SERVE:
            with _SERVER_LOCK:
                if _SERVER is not None:
                    _SERVER.release()
        elif active_backend == BACKEND_SGLANG:
            native_server.release_native()
    elif family not in {"drama3_sound", "dubbing_analyze", "dubbing_words"}:
        release_all()


def image_room_beside_server() -> bool:
    from . import native_server

    with _SERVER_LOCK:
        if _SERVER is not None and _SERVER.leaves_image_room():
            return True
    return native_server.image_room_beside_native()


def server_ready() -> bool:
    """Whether the managed Native drama3-serve or SGLang server is running, awake and healthy."""
    from . import native_server

    with _SERVER_LOCK:
        if _SERVER is not None and _SERVER.running() and not _SERVER.sleeping and _SERVER.healthy():
            return True
    return native_server.native_server_ready()


def release_all() -> None:
    """Release the GPU held by any managed Drama 3 server (Native drama3-serve or SGLang)."""
    from . import native_server

    with _SERVER_LOCK:
        if _SERVER is not None:
            _SERVER.release()
    native_server.release_native()


def stop_all() -> None:
    """Explicit unload/shutdown also discards sleeping CPU state."""
    from . import native_server

    with _SERVER_LOCK:
        if _SERVER is not None:
            _SERVER.stop()
    native_server.stop_native()


gpu_runtime.register_vram_releaser(lambda: release_all())
