"""Managed SGLang-Omni Fish Audio S2-Pro (`fishaudio/s2-pro`) TTS server & client.

S2-Pro is a lightweight 4.5B Dual-AR TTS model (~9.1 GB weights) served through the
shared SGLang-Omni environment (`sgl-omni serve`). It natively supports Fish Audio's
inline `[tag]` prosody cues and `<|phoneme_start|>...<|phoneme_end|>` pronunciation
tags, making it a fast, low-VRAM alternative to Drama 3 in Soundstage, Audio Studio,
and Dubbing, as well as the default streaming speech engine for Fish Audio
Realtime1-Mini in Podcast Studio.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import threading
import time
from typing import Any, Callable

import requests
from requests.adapters import HTTPAdapter

from h3_app import gpu_runtime
from h3_app.drama3.phonemes import normalize_trailing_colon, to_phoneme_tags
from h3_app.drama3.serving import environment as sglang_env
from h3_app.drama3.serving.server import (
    ANSI,
    CUDA_CACHE_MAXSIZE_BYTES,
    FALLBACK_GPU_GIB,
    NO_AUDIO_FRAMES,
    SpeechRequestError,
    reclaim_audio_tools,
)
from h3_app.errors import H3Error
from h3_app.jobs import JOBS, check_cancelled
from h3_gpu import CPU_ONLY_MESSAGE, gpu_profile, is_cpu_only
from h3_requirements import S2_PRO_HF_REPO, S2_PRO_HF_REVISION

S2PRO_DEFAULT_PORT = 8095
S2PRO_DOWNLOAD_GB = 9.5
S2PRO_WEIGHTS_GIB = 9.2
S2PRO_MAX_NEW_TOKENS = 2048
S2PRO_MAX_TOP_K = 30
S2PRO_DEFAULT_TEMPERATURE = 0.8
S2PRO_DEFAULT_TOP_P = 0.8
S2PRO_DEFAULT_TOP_K = 30
S2PRO_DEFAULT_REPETITION_PENALTY = 1.1
# Injected via PYTHONPATH into the isolated sglang-omni venv so S2-Pro runs on
# Ampere (A100 SM80, SM86/87) and B300 (SM103) without modifying the venv.
S2PRO_COMPAT_DIR = Path(__file__).with_name("s2pro_compat")

# Drama 3's 7 scoped XML delivery tags mapped to equivalent Fish Audio S2-Pro inline [tags].
_DRAMA3_SCOPED_TAG_MAP: dict[str, str] = {
    "whisper": "whisper",
    "soft": "soft voice",
    "emphasis": "emphasis",
    "stress": "emphasis",
    "forceful": "forceful",
    "fast": "fast",
    "slow": "slow",
}
_SCOPED_OPEN_RE = re.compile(
    r"<(whisper|soft|emphasis|stress|forceful|fast|slow)\s*>",
    re.IGNORECASE,
)
_SCOPED_CLOSE_RE = re.compile(
    r"</(whisper|soft|emphasis|stress|forceful|fast|slow)\s*>",
    re.IGNORECASE,
)

# Families that may share a warm S2-Pro server without forcing eviction.
COEXISTING_FAMILIES = frozenset({
    "s2_pro",
    "drama3",
    "drama3_voice",
    "drama3_sound",
    "drama3_prepare",
    "drama3_preload",
    "dubbing",
    "dubbing_lines",
    "dubbing_analyze",
    "dubbing_words",
    "audio_tts",
    "podcast_render",
    "podcast_haru",
})


def clamp_s2pro_top_k(raw: Any) -> int:
    """Normalize `top_k` to S2-Pro's strict contract: `-1` (uncapped) or `1..30`."""
    if raw is None or raw == "":
        return S2PRO_DEFAULT_TOP_K
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return S2PRO_DEFAULT_TOP_K
    if val <= 0:
        return -1
    return min(S2PRO_MAX_TOP_K, val)


def format_s2pro_text(text: str) -> str:
    """Adapt Drama 3 script text for S2-Pro while keeping all `[tag]` cues & `{phonemes}`.

    - Inline `[tag]` cues (15,000+ supported by S2-Pro) pass through untouched.
    - Drama 3's 7 scoped XML tags (`<whisper>...</whisper>`, etc.) convert into inline
      S2-Pro `[tag]` cues so no raw XML markup is ever read aloud.
    - `{pinyin}` / `{Arpabet}` pronunciation notes convert to S2-Pro's
      `<|phoneme_start|>...<|phoneme_end|>` tokens.
    """
    raw = str(text or "")
    if not raw.strip():
        return ""
    converted = _SCOPED_OPEN_RE.sub(
        lambda m: f"[{_DRAMA3_SCOPED_TAG_MAP[m.group(1).lower()]}] ",
        raw,
    )
    converted = _SCOPED_CLOSE_RE.sub("", converted)
    converted = re.sub(r"[ \t]{2,}", " ", converted).strip()
    return to_phoneme_tags(normalize_trailing_colon(converted))


@dataclass(frozen=True)
class S2ProSettings:
    """Configuration for the managed SGLang-Omni Fish Audio S2-Pro server."""

    venv: Path
    data_dir: Path
    model_root: Path
    port: int = S2PRO_DEFAULT_PORT
    endpoint_url: str = ""
    mem_fraction_static: float | None = None
    cpu_preprocessing: bool | None = None
    attention_backend: str = ""
    colocated: bool = False
    cuda_device: int | None = None
    start_timeout: float = 900.0
    request_timeout: float = 600.0

    @classmethod
    def from_environment(
        cls,
        runtime,
        *,
        port: int | None = None,
        endpoint_url: str | None = None,
        mem_fraction_static: float | None = None,
        cpu_preprocessing: bool | None = None,
        colocated: bool = False,
        cuda_device: int | None = None,
    ) -> "S2ProSettings":
        env = os.environ
        raw_mem = env.get("H3_S2PRO_MEM_FRACTION", "").strip()
        resolved_mem = mem_fraction_static
        if resolved_mem is None and raw_mem:
            try:
                resolved_mem = float(raw_mem)
            except ValueError:
                resolved_mem = None
        raw_cpu_pre = env.get("H3_S2PRO_CPU_PREPROCESSING", "").strip().lower()
        resolved_cpu_pre = cpu_preprocessing
        if resolved_cpu_pre is None and raw_cpu_pre in {"1", "true", "yes", "on", "0", "false", "no", "off"}:
            resolved_cpu_pre = raw_cpu_pre in {"1", "true", "yes", "on"}
        resolved_port = (
            int(port)
            if port is not None
            else int(env.get("H3_S2PRO_SGLANG_PORT", str(S2PRO_DEFAULT_PORT)) or S2PRO_DEFAULT_PORT)
        )
        resolved_url = (
            str(endpoint_url).strip().rstrip("/")
            if endpoint_url is not None
            else env.get("H3_S2PRO_URL", "").strip().rstrip("/")
        )
        return cls(
            venv=sglang_env.default_venv(runtime.script_dir),
            data_dir=Path(env.get("H3_S2PRO_SGLANG_DATA") or runtime.comfy_dir.parent / "s2pro-serving"),
            model_root=Path(env.get("H3_S2PRO_SGLANG_MODELS") or runtime.comfy_dir / "models" / "s2pro_serving"),
            port=resolved_port,
            endpoint_url=resolved_url,
            mem_fraction_static=resolved_mem,
            cpu_preprocessing=resolved_cpu_pre,
            attention_backend=env.get("H3_S2PRO_ATTENTION_BACKEND", "").strip(),
            colocated=bool(colocated),
            cuda_device=cuda_device,
        )

    @property
    def model_dir(self) -> Path:
        return self.model_root / f"{S2_PRO_HF_REPO.replace('/', '--')}--{S2_PRO_HF_REVISION[:12]}"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def base_url(self) -> str:
        if self.endpoint_url:
            return self.endpoint_url.rstrip("/")
        return f"http://127.0.0.1:{int(self.port)}"

    def mem_fraction(self, total_mib: float | None, *, free_mib: float | None = None) -> float:
        """Compute SGLang `--tts_engine.engine.mem_fraction_static` from free VRAM.

        SGLang budgets its static pool (weights + KV cache) as a fraction of
        ``pre_model_load_memory`` (free GPU memory at stage start), not total GPU
        VRAM. When co-located beside Fish Realtime1-Mini Thinker on a 96 GiB GPU
        (~28 GiB free), sizing against total VRAM under-allocates below S2-Pro's
        ~9.2 GiB weights.
        """
        if self.mem_fraction_static is not None:
            return round(max(0.10, min(0.90, float(self.mem_fraction_static))), 3)
        total_gib = (total_mib / 1024.0) if total_mib else FALLBACK_GPU_GIB
        if free_mib is not None and free_mib > 0:
            avail_gib = free_mib / 1024.0
        elif self.colocated:
            avail_gib = max(18.0, total_gib - 70.0)
        else:
            avail_gib = total_gib

        if self.colocated:
            # S2-Pro weights (~9.2 GiB) + KV cache (~5–10 GiB), leaving room in
            # `(1 - frac) * avail_gib` for the DAC vocoder (~3 GiB) & decode graphs (~2 GiB).
            target_gib = max(14.5, min(20.0, avail_gib * 0.55))
            return round(max(0.22, min(0.78, target_gib / avail_gib)), 3)
        # Standalone S2-Pro: ~9.2 GiB weights + ~12 GiB KV/graph headroom (~22 GiB total).
        return round(max(0.18, min(0.80, 22.0 / avail_gib)), 3)

    def use_cpu_preprocessing(self, total_mib: float | None) -> bool:
        """Offload reference DAC encoding to CPU on tight VRAM or co-located deployments (saves 6 GiB)."""
        if self.cpu_preprocessing is not None:
            return bool(self.cpu_preprocessing)
        if self.colocated:
            return True
        if total_mib is None:
            return False
        return (total_mib / 1024.0) < 44.0

    def footprint_mib(self, total_mib: float) -> float:
        total_gib = total_mib / 1024.0
        avail_mib = max(18.0, total_gib - 70.0) * 1024.0 if self.colocated else total_mib
        base = self.mem_fraction(total_mib) * avail_mib
        pre_mib = 0.0 if self.use_cpu_preprocessing(total_mib) else (6.0 * 1024.0)
        return base + pre_mib + 1024.0


def _device_gpu_memory(cuda_device: int | None) -> tuple[float, float] | None:
    """Return ``(free_mib, total_mib)`` for the target GPU (defaults to GPU 0)."""
    if cuda_device is not None and int(cuda_device) > 0:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    str(int(cuda_device)),
                    "--query-gpu=memory.free,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                stdin=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            )
            parts = [p.strip() for p in out.strip().splitlines()[0].split(",")]
            if len(parts) >= 2:
                return float(parts[0]), float(parts[1])
        except Exception:
            return None
    mem = gpu_runtime.gpu_memory()
    return (float(mem[0]), float(mem[1])) if mem is not None else None


def ensure_s2pro_model(
    settings: S2ProSettings,
    *,
    token: str | None = None,
    log: Callable[[str], None] = print,
    ram: bool = False,
) -> Path:
    """Download the pinned `fishaudio/s2-pro` checkpoint once."""
    from h3_app.workers.env import setup_lock
    from h3_models import hub_snapshot_bytes, ram_directory

    target = settings.model_dir
    marker = target / ".h3-complete"
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == S2_PRO_HF_REVISION:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with setup_lock(target.parent / f".{target.name}.lock"):
        if marker.is_file() and marker.read_text(encoding="utf-8").strip() == S2_PRO_HF_REVISION:
            return target
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        from huggingface_hub import snapshot_download

        size = hub_snapshot_bytes(S2_PRO_HF_REPO, S2_PRO_HF_REVISION, token) or int(S2PRO_DOWNLOAD_GB * 1e9)
        with ram_directory(target, size, log=log, new=ram):
            log(
                f"[s2pro-serving] Downloading {S2_PRO_HF_REPO}@{S2_PRO_HF_REVISION[:12]} "
                f"(~{S2PRO_DOWNLOAD_GB:.1f} GB, first use only)."
            )
            from h3_models import cleanup_local_dir_hf_cache

            try:
                snapshot_download(
                    S2_PRO_HF_REPO,
                    revision=S2_PRO_HF_REVISION,
                    local_dir=target,
                    token=token or None,
                )
            finally:
                cleanup_local_dir_hf_cache(target, prune_sibling_prefix=f"{S2_PRO_HF_REPO.replace('/', '--')}--")
            marker.write_text(S2_PRO_HF_REVISION, encoding="utf-8")
    return target


class S2ProServer:
    """Managed local SGLang-Omni Fish Audio S2-Pro server (or remote OpenAI-compatible client)."""

    label = "SGLang-Omni S2-Pro"
    take_engine_id = "sglang:s2_pro"
    max_workers = 16

    def __init__(self, settings: S2ProSettings):
        self.settings = settings
        self.process: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self._log = None
        self._lock = threading.RLock()
        self._active_lock = threading.Lock()
        self._active_requests = 0
        self._session: requests.Session | None = None

    @property
    def base_url(self) -> str:
        return self.settings.base_url

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def healthy(self, timeout: float = 2.0) -> bool:
        for path in ("/health", "/v1/models"):
            try:
                if requests.get(f"{self.base_url}{path}", timeout=timeout).ok:
                    return True
            except requests.RequestException:
                continue
        return False

    def stage_reference(self, path: str | Path) -> Path:
        source = Path(path)
        if not source.is_file():
            raise H3Error(f"Reference audio clip not found: {source}")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()[:24]
        target = self.settings.media_dir / "references" / f"{digest}{source.suffix.lower() or '.wav'}"
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        return target

    def server_env(self) -> dict[str, str]:
        profile = gpu_profile()
        cache = self.settings.data_dir / "cache"
        if profile != "default":
            cache = cache / profile
        for sub in ("torchinductor", "triton", "cuda", "flashinfer", "xdg"):
            (cache / sub).mkdir(parents=True, exist_ok=True)
        env = sglang_env.install_env(self.settings.venv)
        startup_timeout = os.getenv("SGLANG_OMNI_STARTUP_TIMEOUT", "").strip()
        if not startup_timeout:
            startup_timeout = str(int(max(600, self.settings.start_timeout)))
        env.update(
            HF_HUB_OFFLINE="1",
            H3_S2PRO_SM_COMPAT="1",
            SGLANG_OMNI_STARTUP_TIMEOUT=startup_timeout,
            TORCHINDUCTOR_CACHE_DIR=str(cache / "torchinductor"),
            TRITON_CACHE_DIR=str(cache / "triton"),
            CUDA_CACHE_PATH=str(cache / "cuda"),
            CUDA_CACHE_MAXSIZE=os.getenv("CUDA_CACHE_MAXSIZE", CUDA_CACHE_MAXSIZE_BYTES),
            FLASHINFER_WORKSPACE_BASE=str(cache / "flashinfer"),
            XDG_CACHE_HOME=str(cache / "xdg"),
        )
        compat_dir = str(S2PRO_COMPAT_DIR)
        existing_pp = env.get("PYTHONPATH", "").strip()
        env["PYTHONPATH"] = f"{compat_dir}{os.pathsep}{existing_pp}" if existing_pp else compat_dir
        if self.settings.cuda_device is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(int(self.settings.cuda_device))
        return env

    def command(self, *, total_mib: float | None = None, free_mib: float | None = None) -> list[str]:
        settings = self.settings
        mem_frac = settings.mem_fraction(total_mib, free_mib=free_mib)
        cmd = [
            str(sglang_env.executable(settings.venv, "sgl-omni")),
            "serve",
            "--model-path",
            str(settings.model_dir),
            "--model-name",
            S2_PRO_HF_REPO,
            "--host",
            "127.0.0.1",
            "--port",
            str(int(settings.port)),
            "--allowed-local-media-path",
            str(settings.media_dir),
            "--tts_engine.engine.mem_fraction_static",
            str(mem_frac),
        ]
        if settings.attention_backend:
            cmd.extend(["--tts_engine.engine.attention_backend", settings.attention_backend])
        if settings.colocated or (total_mib is not None and (total_mib / 1024.0) < 48.0):
            # Keep decode graph capture fast and lean on 40 GB GPUs (e.g. A100 40G)
            # or co-located Podcast runs; SGLang-Omni requires cuda_graph_max_bs >= max_running_requests.
            capped_bs = str(min(self.max_workers, 8))
            cmd.extend([
                "--tts_engine.engine.max_running_requests",
                capped_bs,
                "--tts_engine.engine.cuda_graph_max_bs",
                capped_bs,
            ])
        if settings.use_cpu_preprocessing(total_mib):
            cmd.extend([
                "--preprocessing.gpu",
                "null",
                "--preprocessing.total_reserve_bytes",
                "null",
            ])
        return cmd

    def log_tail(self, lines: int = 25) -> str:
        try:
            text = ANSI.sub("", self.log_path.read_text(encoding="utf-8", errors="replace")) if self.log_path else ""
            cleaned = [line for line in re.split(r"[\r\n]+", text) if line.strip()]
            return "\n".join(cleaned[-lines:]) or "(empty log)"
        except OSError:
            return "(no log)"

    def last_log_line(self) -> str:
        tail = self.log_tail(1)
        return "" if tail in {"(empty log)", "(no log)"} else tail[-180:]

    def ensure_ready(
        self,
        free_gpu: Callable[[], None],
        progress: Callable[[str], None] = lambda _m: None,
        *,
        hf_token: str | None = None,
        evict: bool = True,
    ) -> None:
        """Reuse or start the managed S2-Pro SGLang-Omni server."""
        if is_cpu_only() and not self.settings.endpoint_url:
            raise H3Error(CPU_ONLY_MESSAGE)

        if self.settings.endpoint_url:
            if self.healthy():
                return
            raise H3Error(f"{self.label} endpoint is not reachable at {self.base_url}.")

        with self._lock:
            if self.running() and self.healthy():
                return
            if self.process is not None:
                self.stop()

            if evict and not self.settings.colocated:
                progress("Freeing VRAM from Drama 3, ZONOS3-Small, and ComfyUI before loading S2-Pro")
                from h3_app.audio.serving import zonos3_client
                from h3_app.drama3.serving import server as drama_server

                drama_server.release_all()
                zonos3_client.release_zonos3_for_job("s2_pro_switch")
                memory = gpu_runtime.gpu_memory()
                needed_mib = self.settings.footprint_mib(memory[1]) if memory else None
                if needed_mib is None or memory is None or memory[0] < needed_mib:
                    free_gpu()
                    memory = gpu_runtime.gpu_memory()
                if memory is not None and needed_mib is not None and memory[0] < needed_mib:
                    reclaim_audio_tools()

            progress(f"Preparing {self.label} environment")
            sglang_env.prepare(self.settings.venv)
            progress("Checking Fish Audio S2-Pro checkpoint")
            ensure_s2pro_model(self.settings, token=hf_token, log=progress)

            self.settings.media_dir.mkdir(parents=True, exist_ok=True)
            logs_dir = self.settings.data_dir / "logs"
            logs_dir.mkdir(parents=True, exist_ok=True)
            self.log_path = logs_dir / f"s2pro-{time.strftime('%Y%m%d-%H%M%S')}.log"
            self._log = self.log_path.open("ab", buffering=0)

            memory = _device_gpu_memory(self.settings.cuda_device)
            free_mib = memory[0] if memory else None
            total_mib = memory[1] if memory else None
            cmd = self.command(total_mib=total_mib, free_mib=free_mib)
            env = self.server_env()
            print(f"[s2pro-serving] Starting {self.label}: {' '.join(cmd)}", flush=True)
            progress(f"Starting {self.label} on :{self.settings.port}…")
            self.process = subprocess.Popen(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=self._log,
                stderr=subprocess.STDOUT,
                start_new_session=(os.name == "posix"),
            )
            atexit.register(self.stop)

            started = time.monotonic()
            deadline = started + max(60.0, float(self.settings.start_timeout))
            try:
                while time.monotonic() < deadline:
                    check_cancelled()
                    if self.healthy(timeout=1.5):
                        elapsed = time.monotonic() - started
                        print(f"[s2pro-serving] {self.label} ready after {elapsed:.0f}s", flush=True)
                        progress(f"{self.label} ready after {elapsed:.0f}s")
                        gpu_runtime.persist_caches()
                        return
                    if self.process.poll() is not None:
                        raise H3Error(
                            f"{self.label} exited during startup (code {self.process.returncode}).\n"
                            f"Last log lines:\n{self.log_tail(30)}"
                        )
                    elapsed = time.monotonic() - started
                    latest = self.last_log_line()
                    progress(
                        f"Starting {self.label} ({elapsed:.0f}s): {latest}"
                        if latest
                        else f"Starting {self.label} ({elapsed:.0f}s)…"
                    )
                    time.sleep(1.0)
            except BaseException:
                self.stop()
                raise
            self.stop()
            raise H3Error(
                f"{self.label} did not become ready in {self.settings.start_timeout:.0f}s.\n"
                f"Last log lines:\n{self.log_tail(30)}"
            )

    def http(self) -> requests.Session:
        with self._lock:
            if self._session is None:
                session = requests.Session()
                adapter = HTTPAdapter(pool_connections=16, pool_maxsize=32)
                session.mount("http://", adapter)
                session.mount("https://", adapter)
                self._session = session
            return self._session

    def payload(
        self,
        *,
        text: str,
        reference: Path | str | None,
        transcript: str | None,
        max_new_tokens: int,
        sampling: dict[str, Any],
    ) -> dict[str, Any]:
        params = dict(sampling or {})
        temp = float(params.get("temperature", S2PRO_DEFAULT_TEMPERATURE))
        top_p = float(params.get("top_p", S2PRO_DEFAULT_TOP_P))
        top_k = clamp_s2pro_top_k(params.get("top_k", S2PRO_DEFAULT_TOP_K))
        rep_pen = float(params.get("repetition_penalty", S2PRO_DEFAULT_REPETITION_PENALTY))
        capped_tokens = max(64, min(S2PRO_MAX_NEW_TOKENS, int(max_new_tokens or 1024)))
        body: dict[str, Any] = {
            "model": S2_PRO_HF_REPO,
            "voice": "default",
            "input": format_s2pro_text(text),
            "response_format": "wav",
            "max_new_tokens": capped_tokens,
            "temperature": temp,
            "top_p": top_p,
            "top_k": top_k,
            "repetition_penalty": rep_pen,
        }
        if "seed" in params and params["seed"] is not None:
            try:
                seed_val = int(params["seed"])
                if seed_val >= 0:
                    body["seed"] = seed_val
            except (TypeError, ValueError):
                pass
        if reference is not None:
            ref_path = str(Path(reference).resolve())
            body["references"] = [{"audio_path": ref_path, "text": str(transcript or "").strip()}]
        return body

    def speech(self, payload: dict[str, Any]) -> bytes:
        with self._active_lock:
            self._active_requests += 1
        try:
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
            return response.content
        finally:
            with self._active_lock:
                self._active_requests -= 1

    def release(self) -> None:
        with self._active_lock:
            if self._active_requests > 0:
                return
        self.stop()

    def stop(self) -> None:
        with self._lock:
            proc = self.process
            self.process = None
            if proc is not None:
                print(f"[s2pro-serving] Stopping {self.label}", flush=True)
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
            if self._session is not None:
                try:
                    self._session.close()
                except Exception:
                    pass
                self._session = None
            if self._log is not None:
                try:
                    self._log.close()
                except OSError:
                    pass
                self._log = None


_S2PRO_SERVER: S2ProServer | None = None
_S2PRO_LOCK = threading.Lock()


def shared_s2pro_server(runtime, settings: S2ProSettings | None = None) -> S2ProServer:
    """Reuse the app's S2-Pro SGLang-Omni server while its settings stay unchanged."""
    global _S2PRO_SERVER
    cfg = settings or S2ProSettings.from_environment(runtime)
    JOBS.add_gpu_claim_hook(release_s2pro_for_job)
    with _S2PRO_LOCK:
        if _S2PRO_SERVER is None or _S2PRO_SERVER.settings != cfg:
            if _S2PRO_SERVER is not None:
                _S2PRO_SERVER.stop()
            _S2PRO_SERVER = S2ProServer(cfg)
        return _S2PRO_SERVER


def release_s2pro_for_job(family: str) -> None:
    if family == "unload":
        stop_s2pro_server()
    elif family not in COEXISTING_FAMILIES:
        with _S2PRO_LOCK:
            if _S2PRO_SERVER is not None:
                _S2PRO_SERVER.release()


def stop_s2pro_server() -> None:
    with _S2PRO_LOCK:
        if _S2PRO_SERVER is not None:
            _S2PRO_SERVER.stop()


gpu_runtime.register_vram_releaser(lambda: stop_s2pro_server())
atexit.register(stop_s2pro_server)
