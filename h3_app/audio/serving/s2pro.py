"""Managed unified `h3-serve` Fish Audio S2-Pro (`fishaudio/s2-pro`) TTS server & client.

S2-Pro is a lightweight 4.5B Dual-AR TTS model (~9.1 GB weights) served natively through
`h3-serve` (`h3_app.serve.models.s2pro.S2ProModelRunner`) in the Studio host CUDA Python
environment (zero `sglang-omni` venv required). It supports Fish Audio's inline `[tag]`
prosody cues and `<|phoneme_start|>...<|phoneme_end|>` pronunciation tags across Soundstage,
Audio Studio, Dubbing, and Fish Audio Realtime1-Mini Podcast Studio.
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
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable

import requests
from requests.adapters import HTTPAdapter

from h3_app import gpu_runtime
from h3_app.drama3.phonemes import normalize_trailing_colon, to_phoneme_tags
from h3_app.drama3.serving.server import (
    ANSI,
    CUDA_CACHE_MAXSIZE_BYTES,
    NO_AUDIO_FRAMES,
    SpeechRequestError,
)
from h3_app.errors import H3Error
from h3_app.jobs import JOBS, check_cancelled
from h3_app.serve import DEFAULT_H3_SERVE_PORT
from h3_app.serve.client import H3ServeSettings, resolve_h3_serve_python, shared_h3_serve
from h3_app.workers import env as worker_env
from h3_gpu import CPU_ONLY_MESSAGE, gpu_profile, is_cpu_only
from h3_requirements import S2_PRO_HF_REPO, S2_PRO_HF_REVISION

S2PRO_DEFAULT_PORT = DEFAULT_H3_SERVE_PORT
S2PRO_DOWNLOAD_GB = 9.5
S2PRO_WEIGHTS_GIB = 9.2
S2PRO_HEADROOM_GIB = 2.3
S2PRO_MAX_NEW_TOKENS = 2048
S2PRO_MAX_TOP_K = 30
S2PRO_DEFAULT_TEMPERATURE = 0.8
S2PRO_DEFAULT_TOP_P = 0.8
S2PRO_DEFAULT_TOP_K = 30
S2PRO_DEFAULT_REPETITION_PENALTY = 1.1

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
    "fish_realtime",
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
    """Adapt Drama 3 script text for S2-Pro while keeping all `[tag]` cues & `{phonemes}`."""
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
    """Configuration for the managed `h3-serve` Fish Audio S2-Pro runner."""

    script_dir: Path
    data_dir: Path
    model_root: Path
    port: int = S2PRO_DEFAULT_PORT
    endpoint_url: str = ""
    max_streams: int = 16
    max_seq_len: int = 8192
    prefix_cache_entries: int = 16
    colocated: bool = False
    cuda_device: int | None = None
    cuda_graphs: bool = True
    start_timeout: float = 600.0
    request_timeout: float = 600.0

    @classmethod
    def from_environment(
        cls,
        runtime,
        *,
        port: int | None = None,
        endpoint_url: str | None = None,
        colocated: bool = False,
        cuda_device: int | None = None,
    ) -> "S2ProSettings":
        env = os.environ
        resolved_port = (
            int(port)
            if port is not None
            else int(env.get("H3_S2PRO_PORT") or env.get("H3_SERVE_PORT") or S2PRO_DEFAULT_PORT)
        )
        resolved_url = (
            str(endpoint_url).strip().rstrip("/")
            if endpoint_url is not None
            else env.get("H3_S2PRO_URL", "").strip().rstrip("/")
        )
        raw_graphs = env.get("H3_S2PRO_CUDA_GRAPHS", "1").strip().lower()
        default_streams = "8" if colocated else "16"
        return cls(
            script_dir=Path(runtime.script_dir),
            data_dir=Path(env.get("H3_S2PRO_DATA") or env.get("H3_S2PRO_SGLANG_DATA") or runtime.comfy_dir.parent / "s2pro-serving"),
            model_root=Path(env.get("H3_S2PRO_MODELS") or env.get("H3_S2PRO_SGLANG_MODELS") or runtime.comfy_dir / "models" / "s2pro_serving"),
            port=resolved_port,
            endpoint_url=resolved_url,
            max_streams=max(1, min(32, int(env.get("H3_S2PRO_MAX_STREAMS", default_streams) or default_streams))),
            max_seq_len=max(1024, min(32768, int(env.get("H3_S2PRO_MAX_SEQ_LEN", "8192") or "8192"))),
            prefix_cache_entries=max(0, min(32, int(env.get("H3_S2PRO_PREFIX_CACHE", "16") or "16"))),
            colocated=bool(colocated),
            cuda_device=cuda_device,
            cuda_graphs=raw_graphs not in {"0", "false", "no", "off"},
        )

    @property
    def model_dir(self) -> Path:
        return self.model_root / f"{S2_PRO_HF_REPO.replace('/', '--')}--{S2_PRO_HF_REVISION[:12]}"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def base_url(self) -> str:
        if self.endpoint_url:
            return self.endpoint_url.rstrip("/")
        return f"http://127.0.0.1:{int(self.port)}"

    def footprint_mib(self, total_mib: float | None = None) -> float:
        del total_mib
        return (S2PRO_WEIGHTS_GIB + S2PRO_HEADROOM_GIB) * 1024.0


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
        gpu_runtime.persist_caches()
    return target


class S2ProServer:
    """Managed unified `h3-serve` Fish Audio S2-Pro client (or standalone `h3-serve` process on GPU `cuda_device`)."""

    label = "h3-serve S2-Pro"
    take_engine_id = "h3_serve:s2_pro"
    max_workers = 16

    def __init__(self, settings: S2ProSettings):
        self.settings = settings
        self.max_workers = int(settings.max_streams)
        self.process: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self._log = None
        self._python_bin: Path | None = None
        self._lock = threading.RLock()
        self._active_lock = threading.Lock()
        self._active_requests = 0
        self._session: requests.Session | None = None

    @property
    def _unified_manager(self):
        if self.settings.endpoint_url:
            return None
        if self.settings.cuda_device is not None and int(self.settings.cuda_device) > 0:
            return None
        if os.getenv("H3_SERVE_UNIFIED", "1").strip().lower() in {"0", "false", "no", "off"}:
            return None
        if os.getenv("H3_S2PRO_PORT", "").strip() and int(self.settings.port) != DEFAULT_H3_SERVE_PORT:
            return None
        rt = SimpleNamespace(script_dir=self.settings.script_dir, comfy_dir=self.settings.data_dir.parent / "ComfyUI")
        return shared_h3_serve(rt, H3ServeSettings.from_environment(rt))

    @property
    def base_url(self) -> str:
        if self.settings.endpoint_url:
            return self.settings.endpoint_url.rstrip("/")
        mgr = self._unified_manager
        if mgr is not None:
            return mgr.base_url
        return self.settings.base_url

    def running(self) -> bool:
        mgr = self._unified_manager
        if mgr is not None:
            return mgr.running() or mgr.healthy(timeout=0.5)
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
        shared_cache = self.settings.cache_dir
        compile_cache = (shared_cache / profile) if profile != "default" else shared_cache
        (shared_cache / "ref_codes").mkdir(parents=True, exist_ok=True)
        for sub in ("torchinductor", "triton", "cuda", "xdg"):
            (compile_cache / sub).mkdir(parents=True, exist_ok=True)
        env = worker_env.worker_env()
        env.update(worker_env.compiler_env(env))
        env.update(
            PYTHONNOUSERSITE="1",
            PYTHONUNBUFFERED="1",
            HF_HUB_OFFLINE="1",
            H3_SERVE_CACHE=str(shared_cache),
            H3_SERVE_COMPILE_CACHE=str(compile_cache),
            TORCHINDUCTOR_CACHE_DIR=str(compile_cache / "torchinductor"),
            TRITON_CACHE_DIR=str(compile_cache / "triton"),
            CUDA_CACHE_PATH=str(compile_cache / "cuda"),
            CUDA_CACHE_MAXSIZE=os.getenv("CUDA_CACHE_MAXSIZE", CUDA_CACHE_MAXSIZE_BYTES),
            XDG_CACHE_HOME=str(compile_cache / "xdg"),
        )
        repo_str = str(self.settings.script_dir)
        existing_pp = env.get("PYTHONPATH", "").strip()
        env["PYTHONPATH"] = f"{repo_str}{os.pathsep}{existing_pp}" if existing_pp else repo_str
        if self.settings.cuda_device is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(int(self.settings.cuda_device))
        return env

    def command(self) -> list[str]:
        py = self._python_bin or Path(sys.executable)
        settings = self.settings
        cmd = [
            str(py),
            "-m",
            "h3_app.serve",
            "--model-kind",
            "s2pro",
            "--model-path",
            str(settings.model_dir),
            "--model-id",
            S2_PRO_HF_REPO,
            "--host",
            "127.0.0.1",
            "--port",
            str(int(settings.port)),
            "--max-streams",
            str(int(settings.max_streams)),
            "--max-seq-len",
            str(int(settings.max_seq_len)),
            "--prefix-cache-entries",
            str(int(settings.prefix_cache_entries)),
            "--cache-dir",
            str(settings.cache_dir),
            "--allowed-media-dir",
            str(settings.media_dir),
        ]
        if not settings.cuda_graphs:
            cmd.append("--no-cuda-graphs")
        return cmd

    def log_tail(self, lines: int = 25) -> str:
        try:
            text = ANSI.sub("", self.log_path.read_text(encoding="utf-8", errors="replace")) if self.log_path else ""
            cleaned = [line for line in re.split(r"[\r\n]+", text) if line.strip()]
            return "\n".join(cleaned[-lines:]) or "(empty log)"
        except OSError:
            return "(no log)"

    def ensure_ready(
        self,
        free_gpu: Callable[[], None],
        progress: Callable[[str], None] = lambda _m: None,
        *,
        hf_token: str | None = None,
        evict: bool = True,
    ) -> None:
        """Ensure S2-Pro is loaded and awake inside `h3-serve`."""
        if is_cpu_only() and not self.settings.endpoint_url:
            raise H3Error(CPU_ONLY_MESSAGE)

        if self.settings.endpoint_url:
            if self.healthy():
                return
            raise H3Error(f"{self.label} endpoint is not reachable at {self.base_url}.")

        progress("Checking Fish Audio S2-Pro checkpoint")
        ensure_s2pro_model(self.settings, token=hf_token, log=progress)
        self.settings.media_dir.mkdir(parents=True, exist_ok=True)

        mgr = self._unified_manager
        if mgr is not None:
            mgr.ensure_model_ready(
                model_id=S2_PRO_HF_REPO,
                kind="s2pro",
                model_path=self.settings.model_dir,
                estimated_footprint_mib=self.settings.footprint_mib(),
                free_gpu=free_gpu if (evict and not self.settings.colocated) else None,
                progress=progress,
                options={
                    "max_streams": int(self.settings.max_streams),
                    "max_seq_len": int(self.settings.max_seq_len),
                    "prefix_cache_entries": int(self.settings.prefix_cache_entries),
                    "cuda_graphs": bool(self.settings.cuda_graphs),
                    "cache_dir": str(self.settings.cache_dir),
                },
                allowed_media_dir=self.settings.media_dir,
                require_triton=False,
            )
            return

        with self._lock:
            if self.process is not None and self.process.poll() is None and self.healthy():
                return
            if self.process is not None:
                self.stop()
            self._python_bin = resolve_h3_serve_python(
                self.settings.script_dir,
                self.settings.data_dir,
                require_triton=False,
                report=progress,
            )
            logs_dir = self.settings.data_dir / "logs"
            logs_dir.mkdir(parents=True, exist_ok=True)
            self.log_path = logs_dir / f"s2pro-{time.strftime('%Y%m%d-%H%M%S')}.log"
            self._log = self.log_path.open("ab", buffering=0)
            cmd = self.command()
            env = self.server_env()
            progress(f"Starting {self.label} on :{self.settings.port}…")
            self.process = subprocess.Popen(
                cmd,
                cwd=str(self.settings.script_dir),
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
                        gpu_runtime.persist_caches()
                        return
                    if self.process.poll() is not None:
                        raise H3Error(
                            f"{self.label} exited during startup (code {self.process.returncode}).\n"
                            f"Last log lines:\n{self.log_tail(30)}"
                        )
                    time.sleep(0.2)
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
        mgr = self._unified_manager
        if mgr is not None and self.process is None:
            mgr.sleep_model(S2_PRO_HF_REPO)
            return
        self.stop()

    def stop(self) -> None:
        with self._lock:
            proc = self.process
            self.process = None
            if proc is not None:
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
    """Reuse the app's S2-Pro `h3-serve` client while its settings stay unchanged."""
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


gpu_runtime.register_vram_releaser(lambda: release_s2pro_for_job("external_vram_reclaim"), name="s2pro")
atexit.register(stop_s2pro_server)
