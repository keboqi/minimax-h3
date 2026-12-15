"""OpenAI-compatible `/v1/audio/speech` Omni server & client for Breeze-TTS-2 (`vLLM-Omni` & `SGLang-Omni`)."""

from __future__ import annotations

import atexit
import base64
import hashlib
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time
from typing import Any, Callable

import requests
from requests.adapters import HTTPAdapter

from h3_app.drama3.serving.server import CUDA_CACHE_MAXSIZE_BYTES, SpeechRequestError
from h3_app.errors import H3Error
from h3_app.gpu_runtime import persist_caches
from h3_app.jobs import check_cancelled
from h3_app.workers import env as worker_env
from h3_app.workers import vllm_omni as omni_worker
from h3_gpu import CPU_ONLY_MESSAGE, gpu_profile, is_cpu_only
from h3_requirements import (
    BREEZE_TTS2_HF_REPO,
    BREEZE_TTS2_HF_REVISION,
    VLLM_OMNI_READY_MARKER,
    vllm_omni_fingerprint,
    vllm_omni_install_commands,
)

from .config import BACKEND_SGLANG_OMNI, BreezeServingSettings, load_breeze_settings

COEXISTING_FAMILIES = frozenset({
    "breeze_tts2", "drama3", "drama3_voice", "drama3_sound", "drama3_prepare",
    "drama3_preload", "dubbing_lines", "dubbing", "audio_tts",
})

# vLLM-Omni >= 0.34 rejects flat --enable-sleep-mode on multi-stage pipelines
# like Breeze-TTS-2 (stages 0 and 1 both own enable_sleep_mode); scope it per stage.
BREEZE_SLEEP_STAGE_OVERRIDES = omni_worker.sleep_stage_overrides((0, 1))


class OmniBreezeServer:
    """Managed local `vLLM-Omni` server or remote OpenAI-compatible `vLLM-Omni`/`SGLang-Omni` client."""

    max_workers = 16

    def __init__(self, runtime, settings: BreezeServingSettings | None = None):
        self.runtime = runtime
        self.settings = settings or load_breeze_settings()
        self.label = self.settings.backend_label
        self.process: subprocess.Popen | None = None
        self.sleeping = False
        self._lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._active_lock = threading.Lock()
        self._active_requests = 0
        self._ref_b64_cache: dict[str, str] = {}
        self._session = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=32)
        self._session.mount("http://", adapter)
        self._session.mount("https://", adapter)

    @property
    def take_engine_id(self) -> str:
        return f"{self.settings.backend}:breeze_tts2"

    @property
    def data_dir(self) -> Path:
        base = Path(os.getenv("H3_BREEZE_OMNI_DATA") or self.runtime.comfy_dir.parent / "breeze-serving")
        base.mkdir(parents=True, exist_ok=True)
        return base

    @property
    def media_dir(self) -> Path:
        folder = self.data_dir / "media"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @property
    def model_dir(self) -> Path:
        root = Path(os.getenv("H3_BREEZE_OMNI_MODELS") or self.runtime.comfy_dir / "models" / "breeze_serving")
        return root / f"{BREEZE_TTS2_HF_REPO.replace('/', '--')}--{BREEZE_TTS2_HF_REVISION[:12]}"

    @property
    def venv_dir(self) -> Path:
        return omni_worker.shared_vllm_omni_venv(
            self.runtime.script_dir,
            primary_env="H3_BREEZE_OMNI_VENV",
            fallback_env="H3_PODCAST_HARU_VENV",
        )

    @property
    def base_url(self) -> str:
        return self.settings.resolved_omni_url

    def stage_reference(self, path: str | Path) -> Path:
        src = Path(path)
        if not src.is_file():
            raise H3Error(f"Reference audio clip not found: {src}")
        digest = hashlib.sha256(src.read_bytes()).hexdigest()[:20]
        dest = self.media_dir / f"{digest}{src.suffix.lower() or '.wav'}"
        if not dest.is_file():
            shutil.copyfile(src, dest)
        return dest

    def _encode_ref_data_uri(self, reference: Path | str | None) -> str | None:
        if reference is None:
            return None
        path = Path(reference)
        if not path.is_file():
            raise H3Error(f"Reference audio clip not found: {path}")
        cache_key = f"{path.resolve()}:{path.stat().st_mtime_ns}:{path.stat().st_size}"
        with self._cache_lock:
            cached = self._ref_b64_cache.get(cache_key)
        if cached is not None:
            return cached
        raw = path.read_bytes()
        mime = "audio/mpeg" if path.suffix.lower() == ".mp3" else "audio/wav"
        uri = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
        with self._cache_lock:
            if len(self._ref_b64_cache) > 64:
                self._ref_b64_cache.clear()
            self._ref_b64_cache[cache_key] = uri
        return uri

    def healthy(self) -> bool:
        try:
            resp = requests.get(f"{self.base_url}/health", timeout=3.0)
            if resp.status_code == 200:
                return True
            resp2 = requests.get(f"{self.base_url}/v1/models", timeout=3.0)
            return resp2.status_code == 200
        except requests.RequestException:
            return False

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def _ensure_local_weights(
        self,
        python: Path,
        log_path: Path,
        hf_token: str | None,
        progress: Callable[[str], None] | None = None,
    ) -> Path:
        target = self.model_dir
        marker = target / ".h3-complete"
        if marker.is_file() and marker.read_text(encoding="utf-8").strip() == BREEZE_TTS2_HF_REVISION:
            return target
        target.mkdir(parents=True, exist_ok=True)
        dl_code = (
            "from huggingface_hub import snapshot_download; import os, pathlib; "
            f"p = snapshot_download({BREEZE_TTS2_HF_REPO!r}, revision={BREEZE_TTS2_HF_REVISION!r}, "
            f"local_dir={str(target)!r}); "
            f"pathlib.Path({str(marker)!r}).write_text({BREEZE_TTS2_HF_REVISION!r}, encoding='utf-8')"
        )
        env = {"HF_XET_HIGH_PERFORMANCE": "1", "HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}
        if hf_token:
            env["HF_TOKEN"] = hf_token
        worker_env.run_process(
            [str(python), "-c", dl_code],
            log_path,
            timeout=3600,
            env=env,
            label="Breeze-TTS-2 download",
            report=progress,
        )
        return target

    def ensure_ready(
        self,
        free_gpu: Callable[[], None],
        progress: Callable[[str], None] = lambda _msg: None,
        *,
        hf_token: str | None = None,
        evict: bool = True,
        warmup: bool = False,
    ) -> None:
        del warmup
        if is_cpu_only():
            raise H3Error(CPU_ONLY_MESSAGE)

        # External endpoint (or custom SGLang-Omni URL): verify reachability directly
        if self.settings.omni_url.strip() or self.settings.backend == BACKEND_SGLANG_OMNI:
            if self.healthy():
                if self.sleeping:
                    if not self.wake():
                        raise H3Error(f"Could not wake {self.label} at {self.base_url}.")
                return
            if self.settings.backend == BACKEND_SGLANG_OMNI and not self.settings.omni_url.strip():
                raise H3Error(
                    "SGLang-Omni Breeze-TTS-2 requires an active SGLang-Omni endpoint URL in System -> Speech Serving, "
                    "or switch Breeze-TTS-2 backend to vLLM-Omni or ComfyUI."
                )
            raise H3Error(f"{self.label} endpoint is not reachable at {self.base_url}.")

        with self._lock:
            if self.running():
                if self.sleeping:
                    print("[breeze-serving] Waking vLLM-Omni Breeze-TTS-2 from host RAM", flush=True)
                    progress("Waking vLLM-Omni Breeze-TTS-2 from host RAM")
                    self.wake()
                if not self.sleeping and self.healthy():
                    return
                print("[breeze-serving] Stopping unresponsive vLLM-Omni Breeze-TTS-2 before restart", flush=True)
                self.stop()

            if evict:
                free_gpu()
                from h3_app.audio.serving import s2pro as s2pro_serving
                from h3_app.drama3.serving import server as drama_server

                drama_server.release_all()
                s2pro_serving.release_s2pro_for_job("breeze_switch")

            log_path = self.data_dir / f"vllm_omni_{time.strftime('%Y%m%d-%H%M%S')}.log"
            progress("Preparing vLLM-Omni Breeze-TTS-2 environment")
            python = worker_env.prepare_venv(
                self.venv_dir,
                log_path,
                name="vllm_omni",
                label="vLLM-Omni (Breeze + Haru)",
                fingerprint=vllm_omni_fingerprint(),
                ready_marker=VLLM_OMNI_READY_MARKER,
                install_commands=vllm_omni_install_commands,
                timeout=2400,
                env={"VLLM_OMNI_TARGET_DEVICE": "cuda"},
                report=progress,
            )
            progress("Checking BreezeBlue/Breeze-TTS-2 weights")
            weights_dir = self._ensure_local_weights(python, log_path, hf_token, progress=progress)

            vllm_omni_bin = python.parent / ("vllm-omni.exe" if os.name == "nt" else "vllm-omni")
            cmd = (
                [str(vllm_omni_bin), "serve"]
                if vllm_omni_bin.is_file()
                else [str(python), "-m", "vllm_omni.entrypoints.cli.main", "serve"]
            )
            cmd.extend(
                [
                    str(weights_dir),
                    "--served-model-name",
                    BREEZE_TTS2_HF_REPO,
                    "--omni",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self.settings.omni_port),
                ]
            )
            if self.settings.sleep_mode == "auto":
                cmd.extend(["--stage-overrides", BREEZE_SLEEP_STAGE_OVERRIDES])

            env = worker_env.worker_env()
            venv_bin = str(self.venv_dir / ("Scripts" if os.name == "nt" else "bin"))
            env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
            env.update(worker_env.compiler_env(env))
            env.update(worker_env.cuda_toolkit_env(env, venv=self.venv_dir))
            profile = gpu_profile()
            cache_dir = self.data_dir / "cache"
            if profile != "default":
                cache_dir = cache_dir / profile
            for sub in ("triton", "torchinductor", "cuda", "flashinfer", "vllm", "xdg"):
                (cache_dir / sub).mkdir(parents=True, exist_ok=True)
            env.update(
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                TRITON_CACHE_DIR=str(cache_dir / "triton"),
                TORCHINDUCTOR_CACHE_DIR=str(cache_dir / "torchinductor"),
                CUDA_CACHE_PATH=str(cache_dir / "cuda"),
                CUDA_CACHE_MAXSIZE=os.getenv("CUDA_CACHE_MAXSIZE", CUDA_CACHE_MAXSIZE_BYTES),
                FLASHINFER_WORKSPACE_BASE=str(cache_dir / "flashinfer"),
                VLLM_CACHE_ROOT=str(cache_dir / "vllm"),
                XDG_CACHE_HOME=str(cache_dir / "xdg"),
            )
            if self.settings.sleep_mode == "auto":
                env["VLLM_SERVER_DEV_MODE"] = "1"

            print(f"[breeze-serving] Starting vLLM-Omni Breeze-TTS-2 on :{self.settings.omni_port} (log: {log_path})", flush=True)
            progress(f"Starting vLLM-Omni Breeze-TTS-2 on :{self.settings.omni_port}")
            with log_path.open("a", encoding="utf-8") as log_handle:
                self.process = subprocess.Popen(
                    cmd,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    env=env,
                    **worker_env.popen_flags(),
                )
            self.sleeping = False

            deadline = time.monotonic() + 900.0
            try:
                while time.monotonic() < deadline:
                    check_cancelled()
                    if self.process.poll() is not None:
                        tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
                        raise H3Error(f"vLLM-Omni Breeze-TTS-2 exited during startup:\n{tail}")
                    if self.healthy():
                        print(f"[breeze-serving] vLLM-Omni Breeze-TTS-2 ready on :{self.settings.omni_port}", flush=True)
                        persist_caches()
                        return
                    time.sleep(1.0)
            except BaseException:
                self.stop()
                raise
            self.stop()
            raise H3Error("Timed out waiting for vLLM-Omni Breeze-TTS-2 to become ready.")

    def wake(self) -> bool:
        if not omni_worker.wake_vllm_omni(self.base_url, stage_ids=(0, 1), timeout=30.0, post=requests.post):
            return False
        self.sleeping = False
        return True

    def release(self) -> None:
        with self._active_lock:
            if self._active_requests > 0:
                return
        if not self.running() or self.sleeping:
            return
        if self.settings.sleep_mode == "auto":
            if omni_worker.sleep_vllm_omni(
                self.base_url,
                stage_ids=(0, 1),
                level=1,
                timeout=30.0,
                post=self._session.post,
            ):
                self.sleeping = True
                return
        self.stop()

    def stop(self) -> None:
        proc = self.process
        self.process = None
        self.sleeping = False
        if proc is not None and proc.poll() is None:
            if os.name != "nt":
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except OSError:
                    proc.terminate()
            else:
                proc.terminate()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                if os.name != "nt":
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except OSError:
                        proc.kill()
                else:
                    proc.kill()
                proc.wait(timeout=5.0)

    def payload(
        self,
        *,
        text: str,
        reference: Path | str | None,
        transcript: str | None,
        max_new_tokens: int,
        sampling: dict[str, Any],
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": BREEZE_TTS2_HF_REPO,
            "input": str(text),
            "response_format": "wav",
            "max_new_tokens": int(max_new_tokens),
        }
        instructions = str(sampling.get("instructions") or "").strip()
        if instructions:
            body["instructions"] = instructions
        ref_uri = self._encode_ref_data_uri(reference)
        if ref_uri:
            body["ref_audio"] = ref_uri
            body["ref_text"] = str(transcript or "").strip()
        elif sampling.get("voice"):
            body["voice"] = str(sampling["voice"])
        seed = sampling.get("seed")
        if seed is not None and int(seed) >= 0:
            body["seed"] = int(seed)
        extra_params: dict[str, Any] = {}
        for key in ("temperature", "top_p", "top_k", "guidance_scale"):
            if key in sampling and sampling[key] is not None:
                extra_params[key] = sampling[key]
        if extra_params:
            body["extra_params"] = extra_params
        return body

    def speech(self, payload: dict[str, Any]) -> bytes:
        with self._active_lock:
            self._active_requests += 1
        try:
            try:
                resp = self._session.post(
                    f"{self.base_url}/v1/audio/speech",
                    json=payload,
                    timeout=getattr(self.runtime, "request_timeout", 120.0) * 4,
                )
            except requests.RequestException as exc:
                raise SpeechRequestError(f"{self.label} request failed: {exc}", 503) from exc
            if resp.status_code >= 400:
                detail = resp.text[:500]
                raise SpeechRequestError(
                    f"{self.label} speech request failed (HTTP {resp.status_code}): {detail}",
                    resp.status_code,
                    no_audio="no audio" in detail.lower(),
                )
            return resp.content
        finally:
            with self._active_lock:
                self._active_requests = max(0, self._active_requests - 1)


_BREEZE_SERVER: OmniBreezeServer | None = None
_BREEZE_LOCK = threading.Lock()


def release_breeze_for_job(family: str) -> None:
    if family == "unload":
        stop_breeze_server()
    elif family not in COEXISTING_FAMILIES:
        with _BREEZE_LOCK:
            if _BREEZE_SERVER is not None:
                _BREEZE_SERVER.release()


def shared_breeze_omni_server(runtime, settings: BreezeServingSettings | None = None) -> OmniBreezeServer:
    global _BREEZE_SERVER
    from h3_app.jobs import JOBS

    resolved = settings or load_breeze_settings()
    JOBS.add_gpu_claim_hook(release_breeze_for_job)
    with _BREEZE_LOCK:
        if _BREEZE_SERVER is None or _BREEZE_SERVER.settings != resolved:
            if _BREEZE_SERVER is not None:
                _BREEZE_SERVER.stop()
            _BREEZE_SERVER = OmniBreezeServer(runtime, resolved)
        return _BREEZE_SERVER


def stop_breeze_server() -> None:
    global _BREEZE_SERVER
    with _BREEZE_LOCK:
        if _BREEZE_SERVER is not None:
            _BREEZE_SERVER.stop()
            _BREEZE_SERVER = None


atexit.register(stop_breeze_server)
