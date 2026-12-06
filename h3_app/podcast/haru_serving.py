"""Managed SGLang-Omni / vLLM-Omni / GGUF Haru-122B-A10B-Preview dual-stem full-duplex serving."""

from __future__ import annotations

import atexit
import base64
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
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

from h3_app import audio_tools, gpu_runtime
from h3_app.audio import pcm
from h3_app.config import RuntimeConfig
from h3_app.drama3.serving import environment as omni_env
from h3_app.errors import H3Error
from h3_app.jobs import JOBS, check_cancelled
from h3_app.workers import env as worker_env
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only
from h3_requirements import DRAMA3_SGLANG_OMNI_REPO, DRAMA3_SGLANG_OVERRIDES, DRAMA3_SGLANG_PIP_FLAGS, DRAMA3_SGLANG_PYTHON, DRAMA3_SGLANG_TORCH_BACKEND

from .schema import (
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_SERVING_BACKEND,
    FADE_MS,
    FRAME_SAMPLES,
    GUIDANCE_RANGE,
    MUTUAL_PAD_FRAMES,
    SAMPLE_RATE_NATIVE,
    SERVING_BACKENDS,
    resolve_project_file,
)
from .speakers import build_scene_reference_chain, compile_render_card, resolve_preset_audio

HARU_DEFAULT_PORT = 8098
HARU_DEFAULT_MODEL = "higurashi-ai/Haru-4B"
HARU_4B_MIB = int(10.0 * 1024)
HARU_NVFP4_MIB = int(76.5 * 1024)
HARU_GGUF_MIB = int(18.0 * 1024)
HARU_SGLANG_READY_MARKER = "h3-haru-sglang-ready.txt"
HARU_SGLANG_REF = os.getenv("H3_PODCAST_SGLANG_OMNI_REF", "main")
MIN_SCENE_FRAMES = 30  # ~4.0 s minimum before mutual PAD can end a scene
MAX_SCENE_FRAMES = 128  # ~17.1 s hard cap per modular scene
PAD_RMS_THRESHOLD = 0.0045
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_STARTUP_POLL_SECONDS = 1.0


def _haru_sglang_install_commands(venv: Path, uv: str | list[str] = "uv") -> list[list[str]]:
    python = str(venv / "bin" / "python")
    overrides = str(venv / "h3-overrides.txt")
    uv_cmd = [uv] if isinstance(uv, str) else list(uv)
    ref = os.getenv("H3_PODCAST_SGLANG_OMNI_REF", HARU_SGLANG_REF).strip() or "main"
    return [
        [*uv_cmd, "venv", "--python", DRAMA3_SGLANG_PYTHON, "--seed", str(venv)],
        [python, "-c", f"open({overrides!r}, 'w').write({DRAMA3_SGLANG_OVERRIDES!r})"],
        [
            *uv_cmd,
            "pip",
            "install",
            "--python",
            python,
            *DRAMA3_SGLANG_PIP_FLAGS,
            f"--torch-backend={DRAMA3_SGLANG_TORCH_BACKEND}",
            "--overrides",
            overrides,
            f"sglang-omni[haru] @ git+{DRAMA3_SGLANG_OMNI_REPO}@{ref}",
        ],
        [python, "-c", "import haru, sglang_omni, torch; assert torch.version.cuda, 'CUDA Torch required'"],
    ]


def _prepare_haru_sglang_venv(runtime: RuntimeConfig, log_path: Path, *, report: Callable[[str], None]) -> Path:
    configured = os.getenv("H3_PODCAST_HARU_VENV", "").strip()
    venv = Path(configured) if configured else (runtime.script_dir / "h3" / "haru-sglang-venv")
    ref = os.getenv("H3_PODCAST_SGLANG_OMNI_REF", HARU_SGLANG_REF).strip() or "main"
    worker_env.prepare_venv(
        venv,
        log_path,
        name="Haru SGLang-Omni",
        label="SGLang-Omni (Haru)",
        fingerprint=f"haru-sglang-omni[haru]|{DRAMA3_SGLANG_PYTHON}|{DRAMA3_SGLANG_OMNI_REPO}|{ref}|{DRAMA3_SGLANG_TORCH_BACKEND}",
        ready_marker=HARU_SGLANG_READY_MARKER,
        install_commands=_haru_sglang_install_commands,
        timeout=2400,
        env=omni_env.install_env(venv),
        report=report,
    )
    return venv


def _write_haru_session_config(config_path: Path, model_path: str) -> Path:
    """Write a `HaruPipelineConfig` YAML with `max_sessions: 2` so Host A and Host B run concurrently."""
    tp_size = max(1, int(os.getenv("H3_PODCAST_HARU_TP_SIZE", "1") or "1"))
    gpu_val = "0" if tp_size == 1 else f"[{', '.join(str(i) for i in range(tp_size))}]"
    mem_frac = os.getenv("H3_PODCAST_HARU_MEM_FRACTION", "").strip()
    lines = [
        "config_cls: HaruPipelineConfig",
        f"model_path: {json.dumps(model_path)}",
        "max_sessions: 2",
        "stages:",
        "  haru:",
        f"    gpu: {gpu_val}",
        f"    tp_size: {tp_size}",
    ]
    if mem_frac:
        lines.extend([
            "    engine:",
            f"      mem_fraction_static: {float(mem_frac):.2f}",
        ])
    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return config_path

COEXISTING_FAMILIES = frozenset({"podcast_render", "podcast_haru"})


@dataclass(frozen=True)
class HaruServerConfig:
    backend: str = DEFAULT_SERVING_BACKEND  # "sglang_omni" | "haru_vllm" | "haru_llama"
    endpoint_url: str = ""
    port: int = HARU_DEFAULT_PORT
    model_path: str = HARU_DEFAULT_MODEL
    sleep_mode: str = "auto"

    @classmethod
    def from_project(cls, project: dict[str, Any]) -> "HaruServerConfig":
        serving = project.get("serving") if isinstance(project.get("serving"), dict) else {}
        backend = str(serving.get("backend") or os.getenv("H3_PODCAST_HARU_BACKEND", DEFAULT_SERVING_BACKEND)).strip()
        if backend not in SERVING_BACKENDS:
            backend = DEFAULT_SERVING_BACKEND
        return cls(
            backend=backend,
            endpoint_url=str(serving.get("endpoint_url") or os.getenv("H3_PODCAST_HARU_URL", "")).strip(),
            port=int(serving.get("port") or os.getenv("H3_PODCAST_HARU_PORT", str(HARU_DEFAULT_PORT))),
            model_path=str(
                serving.get("model_path")
                or os.getenv("H3_PODCAST_HARU_MODEL", HARU_DEFAULT_MODEL)
            ).strip(),
            sleep_mode="off" if str(serving.get("sleep_mode") or "auto").lower() == "off" else "auto",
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
        if self.backend == "sglang_omni":
            return (f"{root}/v1/realtime", f"{root}/ws/full_duplex", f"{root}/v1/audio/full_duplex")
        return (f"{root}/ws/full_duplex", f"{root}/v1/realtime", f"{root}/v1/audio/full_duplex")


class ManagedHaruServer:
    """Manages local `sgl-omni serve` for Haru-122B or bridges to an external SGLang-Omni / vLLM-Omni / GGUF server."""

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
        for path in ("/v1/realtime/capabilities", "/health", "/v1/models"):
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

    def log_tail(self, lines: int = 20) -> str:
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
        if is_cpu_only() and not self.config.endpoint_url:
            raise H3Error(CPU_ONLY_MESSAGE)

        # External endpoint (or already-running server on configured port): verify reachability.
        if self.healthy():
            if self.sleeping:
                self.wake(report=report)
            return

        if self.config.endpoint_url or self.config.backend != "sglang_omni":
            raise H3Error(
                f"Haru {self.config.backend} server is not reachable at {self.config.base_url}. "
                "Start the server (or switch to managed SGLang-Omni on Linux) and retry."
            )

        # Managed local SGLang-Omni launch (dedicated Haru SGLang-Omni venv on Linux/Colab).
        with self._lock:
            if self.healthy():
                return
            if os.name != "posix":
                raise H3Error(
                    f"Managed local SGLang-Omni requires Linux; configure a remote SGLang-Omni / vLLM-Omni URL "
                    f"(currently {self.config.base_url}) to render from this host."
                )

            if evict_others:
                report("Freeing VRAM from ComfyUI, Voice Design, and Drama 3 before loading Haru-122B")
                free_gpu()
                audio_tools.stop()
                from h3_app.drama3.serving import server as drama_server

                drama_server.release_all()

            logs_dir = (self.runtime.output_dir / "podcast_serving").resolve()
            logs_dir.mkdir(parents=True, exist_ok=True)
            setup_log = logs_dir / f"haru-setup-{time.strftime('%Y%m%d-%H%M%S')}.log"
            report("Preparing SGLang-Omni environment for Haru-122B-A10B-Preview")
            venv = _prepare_haru_sglang_venv(self.runtime, setup_log, report=report)
            sgl_bin = omni_env.executable(venv, "sgl-omni")
            if not sgl_bin.is_file():
                raise H3Error(f"SGLang-Omni CLI not found at {sgl_bin}.")

            self.log_path = logs_dir / f"haru-sglang-omni-{time.strftime('%Y%m%d-%H%M%S')}.log"
            self._log = self.log_path.open("ab", buffering=0)
            cfg_yaml = _write_haru_session_config(logs_dir / "haru-session.yaml", self.config.model_path)

            cmd = [
                str(sgl_bin),
                "serve",
                "--config",
                str(cfg_yaml),
                "--model-path",
                self.config.model_path,
                "--enable-realtime",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.config.port),
            ]

            env = omni_env.install_env(venv)
            env["HF_XET_HIGH_PERFORMANCE"] = "1"
            if Path(self.config.model_path).is_dir():
                env["HF_HUB_OFFLINE"] = "1"
            else:
                env["HF_HUB_OFFLINE"] = "0"
                env["TRANSFORMERS_OFFLINE"] = "0"
            if hf_token:
                env["HF_TOKEN"] = hf_token

            model_label = self.config.model_path.rsplit("/", 1)[-1] or "Haru"
            print(f"[podcast:haru] Launching: {' '.join(cmd)}", flush=True)
            print(f"[podcast:haru] Server log: {self.log_path}", flush=True)
            report(f"Starting SGLang-Omni {model_label} on port {self.config.port} (max_sessions=2)…")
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
            deadline = started + 900.0
            while time.monotonic() < deadline:
                check_cancelled()
                if self.process.poll() is not None:
                    tail = self.log_tail(30)
                    hint = ""
                    if (
                        "nvfp4" in self.config.model_path.lower()
                        or "weight_scale" in tail
                        or "Unexpected Haru checkpoint weights" in tail
                        or ("effective_quantization=None" in tail and "OutOfMemoryError" in tail)
                    ):
                        hint = (
                            "\nHint: Upstream SGLang-Omni currently loads BF16 Haru checkpoints "
                            "(`higurashi-ai/Haru-4B` on 1 GPU, or `higurashi-ai/Haru-122B-A10B-Preview` on 4x80 GB). "
                            "Switch the model to `higurashi-ai/Haru-4B` in Step 3 / Haru Server for single-GPU SGLang-Omni, "
                            "or use `haru_vllm` for `Haru-122B-A10B-Preview-NVFP4`."
                        )
                    raise H3Error(
                        f"SGLang-Omni {model_label} server exited early (code {self.process.returncode}).{hint}\n"
                        f"Log ({self.log_path}):\n{tail}"
                    )
                if self.healthy(timeout=1.5):
                    self.sleeping = False
                    elapsed = time.monotonic() - started
                    print(f"[podcast:haru] {model_label} ready after {elapsed:.0f}s at {self.config.base_url}/v1/realtime", flush=True)
                    report(f"SGLang-Omni {model_label} ready after {elapsed:.0f}s")
                    return
                elapsed = time.monotonic() - started
                latest = self.last_log_line()
                msg = f"Starting SGLang-Omni {model_label} ({elapsed:.0f}s): {latest}" if latest else f"Starting SGLang-Omni {model_label} ({elapsed:.0f}s)…"
                report(msg)
                if elapsed - last_console_report >= 15.0:
                    print(f"[podcast:haru] {msg}", flush=True)
                    last_console_report = elapsed
                time.sleep(_STARTUP_POLL_SECONDS)
            self.stop()
            raise H3Error(f"Timed out waiting for SGLang-Omni {model_label} server.\n{self.log_tail(30)}")

    def sleep(self, *, report: Callable[[str], None] = lambda _m: None) -> bool:
        """Ask SGLang-Omni / vLLM-Omni to sleep weights to host RAM; falls back to stop() if local."""
        with self._lock:
            for endpoint in ("/sleep", "/v1/sleep", "/release_memory_occupation"):
                try:
                    resp = requests.post(f"{self.config.base_url}{endpoint}", json={"level": 1}, timeout=15.0)
                    if resp.ok:
                        self.sleeping = True
                        report("Haru-122B weights offloaded to host RAM (sleep mode)")
                        return True
                except requests.RequestException:
                    continue
            if self.running():
                self.stop()
                report("Stopped managed SGLang-Omni Haru server and freed VRAM")
                return True
            return False

    def wake(self, *, report: Callable[[str], None] = lambda _m: None) -> bool:
        with self._lock:
            for endpoint in ("/wake_up", "/v1/wake_up", "/resume_memory_occupation"):
                try:
                    resp = requests.post(f"{self.config.base_url}{endpoint}", json={}, timeout=30.0)
                    if resp.ok:
                        self.sleeping = False
                        report("Woke Haru-122B server from host RAM")
                        return True
                except requests.RequestException:
                    continue
            return False

    def stop(self) -> None:
        with self._lock:
            proc = self.process
            self.process = None
            self.sleeping = False
            if proc is not None and proc.poll() is None:
                try:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGTERM)
                    else:
                        proc.terminate()
                    proc.wait(timeout=15)
                except Exception:
                    try:
                        proc.kill()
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


def evict_haru_server(
    *,
    config: HaruServerConfig | None = None,
    report: Callable[[str], None] = lambda _m: None,
) -> bool:
    """Sleep or stop Haru to reclaim ~76.5 GiB VRAM for Step 4 Stem ASR + SFX or other GPU tasks."""
    with _HARU_LOCK:
        if _HARU_SERVER is not None:
            if _HARU_SERVER.sleep(report=report):
                return True
    if config is not None and config.endpoint_url:
        for endpoint in ("/sleep", "/v1/sleep", "/release_memory_occupation"):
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


def vram_lifecycle_status(project: dict[str, Any] | None = None) -> dict[str, Any]:
    """Summarize single-GPU VRAM availability and Haru / Audio Tools residency for the topbar VRAM pill."""
    mem = gpu_runtime.gpu_memory()
    cfg = HaruServerConfig.from_project(project or {})
    with _HARU_LOCK:
        srv = _HARU_SERVER
        managed_running = srv is not None and srv.running()
        sleeping = srv is not None and srv.sleeping
    endpoint_healthy = False
    if srv is not None and not sleeping:
        endpoint_healthy = srv.healthy(timeout=0.5)
    elif cfg.endpoint_url:
        try:
            endpoint_healthy = requests.get(f"{cfg.base_url}/health", timeout=0.4).ok
        except requests.RequestException:
            endpoint_healthy = False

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
        rms_a = float(np.sqrt(np.mean(a[sl] ** 2)))
        rms_b = float(np.sqrt(np.mean(b[sl] ** 2)))
        if rms_a < PAD_RMS_THRESHOLD and rms_b < PAD_RMS_THRESHOLD:
            trailing_pad += 1
        else:
            break

    missing_pad = max(0, pad_frames - trailing_pad)
    if missing_pad > 0:
        extra = np.zeros(missing_pad * FRAME_SAMPLES, dtype=np.float32)
        a = np.concatenate([a, extra])
        b = np.concatenate([b, extra])

    # Apply a 30 ms cosine fade-out before the final room-tone boundary (and gentle 10 ms fade-in).
    fade_samples = min(len(a) // 4, max(1, int(round(fade_ms * sample_rate / 1000.0))))
    ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_samples, dtype=np.float32)))
    a = a.copy()
    b = b.copy()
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


def _float_to_pcm16_b64(frame: np.ndarray) -> str:
    clipped = np.clip(np.asarray(frame, dtype=np.float32).reshape(-1), -1.0, 1.0)
    raw = (clipped * 32767.0).astype("<i2").tobytes()
    return base64.b64encode(raw).decode("ascii")


def _open_duplex_ws(config: HaruServerConfig, timeout: float = 30.0) -> websocket.WebSocket:
    last_error: Exception | None = None
    for url in config.realtime_ws_urls:
        try:
            ws = websocket.create_connection(url, timeout=timeout)
            return ws
        except Exception as exc:
            last_error = exc
    raise H3Error(f"Could not connect to Haru full-duplex WebSocket ({config.base_url}): {last_error}")


def _ws_read_until(
    ws: websocket.WebSocket,
    target_types: set[str],
    *,
    label: str,
) -> dict[str, Any]:
    """Read JSON events from a Haru `/v1/realtime` socket until one of `target_types` arrives."""
    for _ in range(128):
        check_cancelled()
        raw = ws.recv()
        if not raw:
            raise H3Error(f"Haru WebSocket closed unexpectedly ({label}).")
        event = json.loads(raw)
        etype = str(event.get("type") or "")
        if etype == "error":
            err = event.get("error")
            msg = err.get("message") if isinstance(err, dict) else str(err or event)
            raise H3Error(f"Haru realtime error ({label}): {msg}")
        if etype == "session.closed" and "session.closed" not in target_types:
            raise H3Error(f"Haru session closed early ({label}): {event}")
        if etype in target_types:
            return event
    raise H3Error(f"Timed out waiting for {sorted(target_types)} from Haru ({label}).")


def _session_update_payload(
    card: dict[str, Any],
    ref_b64: str,
    *,
    guidance_scale: float,
    speak_first: bool,
) -> dict[str, Any]:
    instructions = str(card.get("instructions") or f"{card.get('persona', '')}\n{card.get('situation', '')}").strip()
    return {
        "type": "session.update",
        "event_id": "configure",
        "session": {
            "type": "realtime",
            "instructions": instructions,
            "output_modalities": ["audio", "text"],
            "sglang": {
                "reference_audio": {
                    "media_type": "audio/wav",
                    "data": ref_b64,
                },
                "sampling": {
                    "temperature": 0.7,
                    "guidance_scale": float(guidance_scale),
                    "speak_first": bool(speak_first),
                    "dry": True,
                },
            },
        },
    }


def _run_crosswired_websocket_scene(
    config: HaruServerConfig,
    *,
    ref_a_b64: str,
    ref_b_b64: str,
    card_a: dict[str, Any],
    card_b: dict[str, Any],
    guidance_scale: float,
    max_frames: int = MAX_SCENE_FRAMES,
    report: Callable[[str], None] = lambda _m: None,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-wire two concurrent Haru `/v1/realtime` sessions at 7.5 Hz (3,200 samples/tick)."""
    ws_a = _open_duplex_ws(config, timeout=60.0)
    try:
        ws_b = _open_duplex_ws(config, timeout=60.0)
    except Exception:
        ws_a.close()
        raise

    audio_event_types = {"response.output_audio.delta", "response.audio.delta", "output_audio_frame"}
    try:
        _ws_read_until(ws_a, {"session.created"}, label="host_a")
        _ws_read_until(ws_b, {"session.created"}, label="host_b")

        speak_first_a = bool(card_a.get("is_first_speaker", True))
        speak_first_b = bool(card_b.get("is_first_speaker", not speak_first_a))
        if speak_first_a and speak_first_b:
            speak_first_b = False

        ws_a.send(json.dumps(_session_update_payload(card_a, ref_a_b64, guidance_scale=guidance_scale, speak_first=speak_first_a)))
        ws_b.send(json.dumps(_session_update_payload(card_b, ref_b_b64, guidance_scale=guidance_scale, speak_first=speak_first_b)))

        _ws_read_until(ws_a, {"session.updated"}, label="host_a")
        _ws_read_until(ws_b, {"session.updated"}, label="host_b")

        frames_a: list[np.ndarray] = []
        frames_b: list[np.ndarray] = []
        last_a = np.zeros(FRAME_SAMPLES, dtype=np.float32)
        last_b = np.zeros(FRAME_SAMPLES, dtype=np.float32)

        # With speak_first=True, SGLang-Omni Haru emits frame 0 immediately after session.updated.
        if speak_first_a:
            ev0 = _ws_read_until(ws_a, audio_event_types, label="host_a frame 0")
            last_a = _pcm16_b64_to_float(str(ev0.get("delta") or ev0.get("audio") or ""))
            frames_a.append(last_a)
            frames_b.append(np.zeros(FRAME_SAMPLES, dtype=np.float32))
        elif speak_first_b:
            ev0 = _ws_read_until(ws_b, audio_event_types, label="host_b frame 0")
            last_b = _pcm16_b64_to_float(str(ev0.get("delta") or ev0.get("audio") or ""))
            frames_a.append(np.zeros(FRAME_SAMPLES, dtype=np.float32))
            frames_b.append(last_b)

        mutual_pad_run = 0
        heard_speech = False

        for tick in range(max_frames):
            check_cancelled()
            # Cross-wire: feed Host B's previous 133 ms frame into session A, and Host A's into session B.
            ws_a.send(json.dumps({
                "type": "input_audio_buffer.append",
                "event_id": f"a_{tick}",
                "sglang": {"seq": tick},
                "audio": _float_to_pcm16_b64(last_b),
            }))
            ws_b.send(json.dumps({
                "type": "input_audio_buffer.append",
                "event_id": f"b_{tick}",
                "sglang": {"seq": tick},
                "audio": _float_to_pcm16_b64(last_a),
            }))

            msg_a = _ws_read_until(ws_a, audio_event_types, label=f"host_a tick {tick}")
            msg_b = _ws_read_until(ws_b, audio_event_types, label=f"host_b tick {tick}")

            out_a = _pcm16_b64_to_float(str(msg_a.get("delta") or msg_a.get("audio") or ""))
            out_b = _pcm16_b64_to_float(str(msg_b.get("delta") or msg_b.get("audio") or ""))
            frames_a.append(out_a)
            frames_b.append(out_b)
            last_a, last_b = out_a, out_b

            pad_a = bool(msg_a.get("is_pad")) or float(np.sqrt(np.mean(out_a ** 2))) < PAD_RMS_THRESHOLD
            pad_b = bool(msg_b.get("is_pad")) or float(np.sqrt(np.mean(out_b ** 2))) < PAD_RMS_THRESHOLD
            if not (pad_a and pad_b):
                heard_speech = True
                mutual_pad_run = 0
            elif heard_speech:
                mutual_pad_run += 1

            if tick % 15 == 0:
                report(f"Streaming 7.5 Hz dual stems · tick {tick}/{max_frames}")

            if msg_a.get("done") and msg_b.get("done"):
                break
            if heard_speech and tick >= MIN_SCENE_FRAMES and mutual_pad_run >= MUTUAL_PAD_FRAMES:
                break

        for sock in (ws_a, ws_b):
            try:
                sock.send(json.dumps({"type": "sglang.input_audio.end", "event_id": "end"}))
                sock.send(json.dumps({"type": "session.close", "event_id": "close"}))
            except Exception:
                pass

        return np.concatenate(frames_a), np.concatenate(frames_b)
    finally:
        for sock in (ws_a, ws_b):
            try:
                sock.close()
            except Exception:
                pass


def _try_http_dual_scene(
    config: HaruServerConfig,
    *,
    ref_a_b64: str,
    ref_b_b64: str,
    card_a: dict[str, Any],
    card_b: dict[str, Any],
    guidance_scale: float,
    max_frames: int = MAX_SCENE_FRAMES,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Optional single-request HTTP dual-session bridge when the serving layer exposes `/v1/podcast/render_scene`."""
    payload = {
        "model": config.model_path,
        "sample_rate": SAMPLE_RATE_NATIVE,
        "frame_samples": FRAME_SAMPLES,
        "guidance_scale": float(guidance_scale),
        "max_frames": int(max_frames),
        "mutual_pad_frames": MUTUAL_PAD_FRAMES,
        "host_a": {"render_card": card_a, "reference_audio_wav_b64": ref_a_b64},
        "host_b": {"render_card": card_b, "reference_audio_wav_b64": ref_b_b64},
    }
    try:
        resp = requests.post(f"{config.base_url}/v1/podcast/render_scene", json=payload, timeout=300.0)
        if resp.status_code == 404:
            return None
        if not resp.ok:
            raise H3Error(f"Haru HTTP render failed (HTTP {resp.status_code}): {resp.text[:400]}")
        body = resp.json()
        raw_a = base64.b64decode(body["host_a_wav_b64"])
        raw_b = base64.b64decode(body["host_b_wav_b64"])
        arr_a, sr_a = pcm.decode_wav(raw_a, keep_channels=False)
        arr_b, sr_b = pcm.decode_wav(raw_b, keep_channels=False)
        if sr_a != SAMPLE_RATE_NATIVE:
            arr_a = pcm.resample_audio(arr_a, sr_a, SAMPLE_RATE_NATIVE)
        if sr_b != SAMPLE_RATE_NATIVE:
            arr_b = pcm.resample_audio(arr_b, sr_b, SAMPLE_RATE_NATIVE)
        return np.asarray(arr_a, dtype=np.float32), np.asarray(arr_b, dtype=np.float32)
    except requests.RequestException:
        return None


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
    report: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    """Render (or ripple-safely regenerate) one modular 10–15 s scene into isolated Host A & Host B WAV stems."""
    scenes = project.get("scenes") or []
    if scene_index < 0 or scene_index >= len(scenes):
        raise H3Error("Scene index out of range.")
    scene = scenes[scene_index]
    sid = scene["scene_id"]

    cfg = HaruServerConfig.from_project(project)
    server = shared_haru_server(runtime, cfg)
    server.ensure_ready(free_gpu, hf_token=hf_token, report=report)

    host_a_cfg = project["speakers"]["host_a"]
    host_b_cfg = project["speakers"]["host_b"]
    preset_a_path = resolve_preset_audio(host_a_cfg.get("preset_id") or "", runtime)
    preset_b_path = resolve_preset_audio(host_b_cfg.get("preset_id") or "", runtime)

    prev_a = (
        resolve_project_file(project_dir, scenes[scene_index - 1]["stems"]["host_a_wav"])
        if scene_index > 0
        else None
    )
    prev_b = (
        resolve_project_file(project_dir, scenes[scene_index - 1]["stems"]["host_b_wav"])
        if scene_index > 0
        else None
    )

    eff_guidance = float(guidance_scale if guidance_scale is not None else scene.get("guidance_scale", DEFAULT_GUIDANCE_SCALE))
    eff_guidance = max(GUIDANCE_RANGE[0], min(GUIDANCE_RANGE[1], eff_guidance))
    eff_tweak = str(director_tweak if director_tweak is not None else scene.get("director_tweak", "")).strip()

    first_speaker = scene.get("first_speaker") or "host_a"
    cues = scene.get("haru_cues") or {}
    card_a = compile_render_card(
        host_a_cfg,
        partner_name=host_b_cfg.get("name") or "Maya",
        situation=str(cues.get("situation_a") or ""),
        is_first_speaker=(first_speaker == "host_a"),
        director_tweak=eff_tweak,
    )
    card_b = compile_render_card(
        host_b_cfg,
        partner_name=host_a_cfg.get("name") or "Alex",
        situation=str(cues.get("situation_b") or ""),
        is_first_speaker=(first_speaker == "host_b"),
        director_tweak=eff_tweak,
    )

    with tempfile.TemporaryDirectory(prefix=f"podcast-chain-{sid}-") as tmp:
        ref_a_chain = build_scene_reference_chain(preset_a_path, prev_a, Path(tmp) / "ref_a.wav")
        ref_b_chain = build_scene_reference_chain(preset_b_path, prev_b, Path(tmp) / "ref_b.wav")
        ref_a_b64 = base64.b64encode(ref_a_chain.read_bytes()).decode("ascii")
        ref_b_b64 = base64.b64encode(ref_b_chain.read_bytes()).decode("ascii")

        report(f"Rendering {sid} via {cfg.backend} ({cfg.base_url}) · cfg {eff_guidance:.1f}")
        http_pair = _try_http_dual_scene(
            cfg,
            ref_a_b64=ref_a_b64,
            ref_b_b64=ref_b_b64,
            card_a=card_a,
            card_b=card_b,
            guidance_scale=eff_guidance,
        )
        if http_pair is not None:
            raw_a, raw_b = http_pair
        else:
            raw_a, raw_b = _run_crosswired_websocket_scene(
                cfg,
                ref_a_b64=ref_a_b64,
                ref_b_b64=ref_b_b64,
                card_a=card_a,
                card_b=card_b,
                guidance_scale=eff_guidance,
                report=report,
            )

    stem_a, stem_b = apply_boundary_pad_and_fade(raw_a, raw_b)
    out_a = resolve_project_file(project_dir, scene["stems"]["host_a_wav"])
    out_b = resolve_project_file(project_dir, scene["stems"]["host_b_wav"])
    pcm.write_wav(stem_a, SAMPLE_RATE_NATIVE, out_a)
    pcm.write_wav(stem_b, SAMPLE_RATE_NATIVE, out_b)

    scene["duration_samples"] = int(len(stem_a))
    scene["guidance_scale"] = round(eff_guidance, 2)
    scene["director_tweak"] = eff_tweak

    # If Track 3 SFX cues already exist on disk for this scene, keep sfx.wav length sample-locked.
    if any(resolve_project_file(project_dir, c["file"]).is_file() for c in scene.get("sfx_cues") or []):
        from . import post

        post.composite_scene_sfx(project, project_dir, scene_index)
    return {
        "scene_id": sid,
        "duration_samples": int(len(stem_a)),
        "frames": int(len(stem_a) // FRAME_SAMPLES),
        "duration_s": round(len(stem_a) / float(SAMPLE_RATE_NATIVE), 3),
        "host_a_wav": str(out_a),
        "host_b_wav": str(out_b),
    }
