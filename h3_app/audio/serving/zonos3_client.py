"""OpenAI-compatible client & managed local server for Zyphra ZONOS3-Small.

Supports three deployment modes:
1. Managed local `zonos3-serve` (CuTe DSL `sm_90a`, Linux H100/H200, `nvfp4` / `q8` / `bf16`)
   with persistent CuTe kernel cache (`QUACK_CACHE_DIR`) and voice registration cache.
2. SGLang-Omni (`sgl-omni serve --model-path Zyphra/ZONOS3-Small`) via OpenAI-compatible HTTP.
3. Any remote `zonos3-serve` endpoint or Zyphra Inference Cloud API (`Authorization: Bearer`).

Exposes all ZONOS3-Small capabilities from one server:
- TTS, Voice Design, and Voice Cloning (`POST /v1/audio/speech`, `POST /v1/audio/voices`)
- Transcription with speaker separation & optional descriptive audio tags (`POST /v1/audio/transcriptions`)
- Direct speech-to-text translation across 195 languages (`POST /v1/audio/translations`)
- Freeform Audio QA / Analysis and single-call structured JSON transcribe+translate (`POST /v1/chat/completions`)
"""

from __future__ import annotations

import atexit
import base64
import hashlib
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable

import requests
from requests.adapters import HTTPAdapter

from h3_app.drama3.serving.server import SpeechRequestError
from h3_app.errors import H3Error
from h3_app.gpu_runtime import persist_caches
from h3_app.jobs import check_cancelled
from h3_app.workers import env as worker_env
from h3_app.workers import vllm_omni as omni_worker
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only
from h3_requirements import (
    VLLM_OMNI_READY_MARKER,
    ZONOS3_HF_REPO,
    ZONOS3_READY_MARKER,
    vllm_omni_fingerprint,
    vllm_omni_install_commands,
    vllm_omni_ref,
    zonos3_fingerprint,
    zonos3_install_commands,
)

from .config import (
    BACKEND_REMOTE,
    BACKEND_SGLANG_OMNI,
    BACKEND_VLLM_OMNI,
    BACKEND_ZONOS3_SERVE,
    Zonos3ServingSettings,
    detect_gpu_compute_cap,
    load_zonos3_settings,
)

COEXISTING_FAMILIES = frozenset({
    "zonos3_small", "drama3", "drama3_voice", "drama3_sound", "drama3_prepare",
    "drama3_preload", "dubbing_lines", "dubbing", "audio_tts",
})

ZONOS3_AUDIO_RATE = 44100


class Zonos3Server:
    """Managed local `zonos3-serve` or remote OpenAI-compatible ZONOS3-Small client."""

    def __init__(self, runtime, settings: Zonos3ServingSettings | None = None):
        self.runtime = runtime
        self.settings = settings or load_zonos3_settings()
        self.label = self.settings.backend_label
        self.max_workers = max(1, min(32, int(self.settings.max_streams or 16)))
        self.process: subprocess.Popen | None = None
        self._active_backend: str = self.settings.backend
        self._lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._active_lock = threading.Lock()
        self._active_requests = 0
        self._ref_b64_cache: dict[str, str] = {}
        self._registered_voices: dict[str, str] = {}
        self._session = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=32)
        self._session.mount("http://", adapter)
        self._session.mount("https://", adapter)

    @property
    def take_engine_id(self) -> str:
        if self.settings.backend == BACKEND_ZONOS3_SERVE:
            return f"zonos3_serve:{self.settings.precision}"
        return f"{self.settings.backend}:zonos3_small"

    @property
    def data_dir(self) -> Path:
        base = Path(os.getenv("H3_ZONOS3_DATA") or self.runtime.comfy_dir.parent / "zonos3-serving")
        base.mkdir(parents=True, exist_ok=True)
        return base

    @property
    def media_dir(self) -> Path:
        folder = self.data_dir / "media"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @property
    def voices_dir(self) -> Path:
        folder = self.data_dir / "voices"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @property
    def cache_dir(self) -> Path:
        folder = Path(os.getenv("H3_ZONOS3_CACHE") or self.data_dir / "cache")
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @property
    def cute_cache_dir(self) -> Path:
        folder = Path(os.getenv("QUACK_CACHE_DIR") or self.cache_dir / "cute")
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @property
    def venv_dir(self) -> Path:
        raw = os.getenv("H3_ZONOS3_VENV")
        if raw:
            return Path(raw).resolve()
        return (self.runtime.script_dir / ".venvs" / "zonos3-serve").resolve()

    @property
    def vllm_venv_dir(self) -> Path:
        return omni_worker.shared_vllm_omni_venv(
            self.runtime.script_dir,
            primary_env="H3_VLLM_OMNI_VENV",
            fallback_env="H3_ZONOS3_VLLM_VENV",
        ).resolve()

    @property
    def uses_vllm_omni(self) -> bool:
        return self._active_backend == BACKEND_VLLM_OMNI

    @property
    def effective_model_id(self) -> str:
        if self.uses_vllm_omni:
            return ZONOS3_HF_REPO
        return self.settings.model_id

    @property
    def base_url(self) -> str:
        return self.settings.resolved_url

    def _auth_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        return headers

    def stage_reference(self, path: str | Path) -> Path:
        src = Path(path)
        if not src.is_file():
            raise H3Error(f"Reference audio clip not found: {src}")
        digest = hashlib.sha256(src.read_bytes()).hexdigest()[:20]
        dest = self.media_dir / f"{digest}{src.suffix.lower() or '.wav'}"
        if not dest.is_file():
            shutil.copyfile(src, dest)
        return dest

    def _encode_audio_data_uri(self, path: Path | str) -> str:
        p = Path(path)
        if not p.is_file():
            raise H3Error(f"Audio file not found: {p}")
        cache_key = f"{p.resolve()}:{p.stat().st_mtime_ns}:{p.stat().st_size}"
        with self._cache_lock:
            cached = self._ref_b64_cache.get(cache_key)
        if cached is not None:
            return cached
        raw = p.read_bytes()
        ext = p.suffix.lower()
        mime = {
            ".mp3": "audio/mpeg",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
            ".opus": "audio/opus",
            ".m4a": "audio/mp4",
        }.get(ext, "audio/wav")
        uri = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
        with self._cache_lock:
            if len(self._ref_b64_cache) > 64:
                self._ref_b64_cache.clear()
            self._ref_b64_cache[cache_key] = uri
        return uri

    def _encode_audio_b64_and_format(self, path: Path | str) -> tuple[str, str]:
        p = Path(path)
        if not p.is_file():
            raise H3Error(f"Audio file not found: {p}")
        fmt = p.suffix.lower().lstrip(".") or "wav"
        if fmt not in {"wav", "mp3", "flac", "ogg", "opus", "m4a", "aac"}:
            fmt = "wav"
        return base64.b64encode(p.read_bytes()).decode("ascii"), fmt

    def healthy(self) -> bool:
        headers = self._auth_headers()
        try:
            resp = self._session.get(f"{self.base_url}/health", headers=headers, timeout=3.0)
            if resp.status_code == 200:
                return True
            resp2 = self._session.get(f"{self.base_url}/v1/models", headers=headers, timeout=3.0)
            return resp2.status_code == 200
        except requests.RequestException:
            return False

    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def _ensure_venv(self, progress: Callable[[str], None]) -> Path:
        return worker_env.prepare_venv(
            self.venv_dir,
            self.data_dir / "install.log",
            name="zonos3_serve",
            label="ZONOS3-Small (CuTe DSL)",
            fingerprint=zonos3_fingerprint(),
            ready_marker=ZONOS3_READY_MARKER,
            install_commands=zonos3_install_commands,
            timeout=2400,
            env=worker_env.compiler_env(),
            report=progress,
        )

    def _ensure_vllm_venv(self, progress: Callable[[str], None]) -> Path:
        ref = vllm_omni_ref()
        return worker_env.prepare_venv(
            self.vllm_venv_dir,
            self.data_dir / "vllm_install.log",
            name="vllm_omni",
            label="vLLM-Omni (ZONOS3-Small / Haru)",
            fingerprint=vllm_omni_fingerprint(ref),
            ready_marker=VLLM_OMNI_READY_MARKER,
            install_commands=lambda v, uv: vllm_omni_install_commands(v, uv, omni_ref=ref),
            timeout=2400,
            env={**worker_env.compiler_env(), "VLLM_OMNI_TARGET_DEVICE": "cuda"},
            report=progress,
        )

    def _resolve_vllm_deploy_config(self, python: Path) -> str | None:
        devices = [d.strip() for d in str(self.settings.devices or "0").split(",") if d.strip()]
        preferred = "zonos3_small.yaml" if len(devices) >= 2 else "zonos3_small_1gpu.yaml"
        probe = (
            "import pathlib, vllm_omni; "
            f"d = pathlib.Path(vllm_omni.__file__).resolve().parent / 'deploy'; "
            f"p = d / {preferred!r}; "
            "print(p if p.is_file() else (d / 'zonos3_small_1gpu.yaml' if (d / 'zonos3_small_1gpu.yaml').is_file() else ''))"
        )
        try:
            out = subprocess.check_output(
                [str(python), "-c", probe],
                env=worker_env.worker_env(),
                text=True,
                timeout=30,
                stderr=subprocess.DEVNULL,
            ).strip()
            return out or None
        except (OSError, subprocess.SubprocessError):
            return None

    def _effective_local_backend(self, progress: Callable[[str], None]) -> str:
        if self.settings.backend == BACKEND_VLLM_OMNI:
            return BACKEND_VLLM_OMNI
        cap = detect_gpu_compute_cap()
        if cap is not None and cap != (9, 0):
            progress(
                f"Detected sm_{cap[0]}{cap[1]} GPU (non-Hopper); "
                "using vLLM-Omni (1-GPU INT8) instead of Hopper-only zonos3-serve…"
            )
            return BACKEND_VLLM_OMNI
        return BACKEND_ZONOS3_SERVE

    def ensure_ready(
        self,
        free_gpu,
        progress: Callable[[str], None] = lambda _msg: None,
        *,
        hf_token: str | None = None,
        evict: bool = True,
        warmup: bool = False,
    ) -> None:
        del warmup
        with self._lock:
            if self.settings.is_remote:
                if not self.settings.url:
                    raise H3Error(
                        "Configure a ZONOS3-Small endpoint URL in System settings "
                        "(or switch backend to Native zonos3-serve / vLLM-Omni on a Linux GPU host)."
                    )
                progress(f"Checking ZONOS3-Small endpoint ({self.base_url})")
                if not self.healthy():
                    raise H3Error(f"ZONOS3-Small endpoint is not reachable at {self.base_url}.")
                return

            if is_cpu_only():
                raise H3Error(CPU_ONLY_MESSAGE)
            if not sys.platform.startswith("linux"):
                raise H3Error(
                    "Local ZONOS3-Small serving requires Linux x86-64 with an 80–96 GB GPU. "
                    "Set a Remote URL / Zyphra Cloud API endpoint in System settings to use ZONOS3-Small here."
                )

            target_backend = self._effective_local_backend(progress)
            self._active_backend = target_backend
            self.label = "vLLM-Omni" if target_backend == BACKEND_VLLM_OMNI else f"zonos3-serve ({self.settings.precision})"

            if self.running() and self.healthy():
                return

            if evict:
                progress("Freeing GPU memory for ZONOS3-Small…")
                from h3_app.drama3.serving.server import reclaim_audio_tools, stop_all
                from .s2pro import stop_s2pro_server

                stop_all()
                stop_s2pro_server()
                reclaim_audio_tools()
                if callable(free_gpu):
                    free_gpu()

            env = worker_env.worker_env()
            if hf_token:
                env["HF_TOKEN"] = hf_token
                env["HUGGING_FACE_HUB_TOKEN"] = hf_token
            env["ZONOS3_CACHE"] = str(self.cache_dir)
            env["QUACK_CACHE_DIR"] = str(self.cute_cache_dir)

            if target_backend == BACKEND_VLLM_OMNI:
                python = self._ensure_vllm_venv(progress)
                if self.settings.devices:
                    env["CUDA_VISIBLE_DEVICES"] = str(self.settings.devices)
                deploy_cfg = self._resolve_vllm_deploy_config(python)
                cmd = [
                    str(python),
                    "-m",
                    "vllm.entrypoints.cli.main",
                    "serve",
                    ZONOS3_HF_REPO,
                    "--omni",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self.settings.port),
                ]
                if deploy_cfg:
                    cmd.extend(["--deploy-config", deploy_cfg])
                log_path = self.data_dir / "zonos3_vllm_omni.log"
                progress(f"Starting ZONOS3-Small via vLLM-Omni (1-GPU INT8) on port {self.settings.port}…")
            else:
                python = self._ensure_venv(progress)
                cmd = [
                    str(python),
                    "-m",
                    "zonos3.serve",
                    "--artifact",
                    ZONOS3_HF_REPO,
                    "--precision",
                    self.settings.precision,
                    "--devices",
                    self.settings.devices or "0",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self.settings.port),
                    "--voices-dir",
                    str(self.voices_dir),
                    "--max-streams",
                    str(self.settings.max_streams),
                    "--kv-pages",
                    str(self.settings.kv_pages),
                    "--model-id",
                    self.settings.model_id,
                ]
                log_path = self.data_dir / "zonos3_serve.log"
                progress(f"Starting ZONOS3-Small ({self.settings.precision}) on port {self.settings.port}…")

            log_fp = log_path.open("ab")
            self.process = subprocess.Popen(
                cmd,
                env=env,
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            log_fp.close()

            deadline = time.monotonic() + 900.0
            while time.monotonic() < deadline:
                check_cancelled()
                if self.process.poll() is not None:
                    tail = ""
                    try:
                        tail = log_path.read_text(encoding="utf-8", errors="ignore")[-1200:]
                    except OSError:
                        pass
                    raise H3Error(
                        f"{self.label} exited with code {self.process.returncode}. "
                        f"Tail of {log_path}:\n{tail}"
                    )
                if self.healthy():
                    persist_caches()
                    progress(f"ZONOS3-Small ({self.label}) ready.")
                    return
                time.sleep(1.5)
            self.stop()
            raise H3Error(f"Timed out waiting for ZONOS3-Small ({self.label}) to become healthy at {self.base_url}.")

    def stop(self) -> None:
        with self._lock:
            proc = self.process
            self.process = None
            with self._cache_lock:
                self._registered_voices.clear()
            if proc is None or proc.poll() is not None:
                return
            try:
                if hasattr(os, "killpg"):
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
                proc.wait(timeout=35.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _begin_request(self) -> None:
        with self._active_lock:
            self._active_requests += 1

    def _end_request(self) -> None:
        with self._active_lock:
            self._active_requests = max(0, self._active_requests - 1)

    def register_voice(
        self,
        reference: Path | str,
        transcript: str = "",
    ) -> str | None:
        """Register a reference voice on `zonos3-serve` so repeated lines reuse cached encodings."""
        if self._active_backend in (BACKEND_SGLANG_OMNI, BACKEND_VLLM_OMNI):
            return None
        path = Path(reference)
        if not path.is_file():
            return None
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        tx_hash = hashlib.sha256(str(transcript or "").encode("utf-8")).hexdigest()[:8]
        voice_name = f"h3_{digest}_{tx_hash}"
        with self._cache_lock:
            if voice_name in self._registered_voices:
                return voice_name
        try:
            with path.open("rb") as fp:
                files = {"audio_sample": (path.name, fp, "audio/wav")}
                data = {"name": voice_name, "consent": "yes"}
                if transcript:
                    data["ref_text"] = transcript
                resp = self._session.post(
                    f"{self.base_url}/v1/audio/voices",
                    headers=self._auth_headers(),
                    files=files,
                    data=data,
                    timeout=60.0,
                )
            if resp.status_code in (200, 201, 409):
                with self._cache_lock:
                    self._registered_voices[voice_name] = str(path)
                return voice_name
        except requests.RequestException:
            pass
        return None

    def payload(
        self,
        *,
        text: str,
        reference: Path | str | None,
        transcript: str | None,
        max_new_tokens: int,
        sampling: dict[str, Any],
    ) -> dict[str, Any]:
        if self.uses_vllm_omni:
            body: dict[str, Any] = {
                "model": self.effective_model_id,
                "input": str(text),
                "response_format": "wav",
                "stream": False,
            }
            instructions = str(sampling.get("instructions") or "").strip()
            if instructions:
                body["instructions"] = instructions
            extra: dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "temperature": float(sampling.get("temperature", 0.75)),
                "top_p": float(sampling.get("top_p", 0.69)),
                "top_k": int(sampling.get("top_k", 80)),
                "repetition_penalty": float(sampling.get("repetition_penalty", 2.4)),
            }
            seed = sampling.get("seed")
            if seed is not None and int(seed) >= 0:
                extra["seed"] = int(seed)
            if sampling.get("pauses"):
                extra["pauses"] = True
            body["extra_params"] = extra
            if reference is not None:
                body["ref_audio"] = self._encode_audio_data_uri(reference)
                if transcript:
                    body["ref_text"] = str(transcript)
            return body

        body = {
            "model": self.effective_model_id,
            "input": str(text),
            "response_format": "wav",
            "stream": False,
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(sampling.get("temperature", 0.75)),
            "top_p": float(sampling.get("top_p", 0.69)),
            "top_k": int(sampling.get("top_k", 80)),
            "repetition_penalty": float(sampling.get("repetition_penalty", 2.4)),
        }
        seed = sampling.get("seed")
        if seed is not None and int(seed) >= 0:
            body["seed"] = int(seed)
        instructions = str(sampling.get("instructions") or "").strip()
        if instructions:
            body["instructions"] = instructions
        language = str(sampling.get("language") or "").strip()
        if language and language.lower() != "auto":
            body["language"] = language
        if sampling.get("pauses"):
            body["pauses"] = True
        for cfg_key in ("reference_cfg", "instruction_cfg", "tag_cfg"):
            val = sampling.get(cfg_key)
            if val is not None:
                fval = float(val)
                if fval > 1.0:
                    body[cfg_key] = max(1.0, min(5.0, fval))
        if reference is not None:
            voice_name = self.register_voice(reference, str(transcript or ""))
            if voice_name:
                body["voice"] = voice_name
            else:
                body["ref_audio"] = self._encode_audio_data_uri(reference)
                if transcript:
                    body["ref_text"] = str(transcript)
        else:
            body["voice"] = "default"
        return body

    def speech(self, payload: dict[str, Any]) -> bytes:
        self._begin_request()
        try:
            headers = {"Content-Type": "application/json", **self._auth_headers()}
            resp = self._session.post(
                f"{self.base_url}/v1/audio/speech",
                headers=headers,
                json=payload,
                timeout=max(120.0, float(getattr(self.runtime, "request_timeout", 300.0))),
            )
            if resp.status_code >= 400:
                detail = resp.text[:400].strip()
                raise SpeechRequestError(
                    f"ZONOS3-Small speech failed (HTTP {resp.status_code}): {detail}",
                    rejected_line=resp.status_code == 400,
                    no_audio=True,
                )
            if not resp.content or len(resp.content) <= 44:
                raise SpeechRequestError("ZONOS3-Small returned empty audio.", no_audio=True)
            return resp.content
        except requests.RequestException as exc:
            raise SpeechRequestError(f"ZONOS3-Small request error: {exc}", no_audio=True) from exc
        finally:
            self._end_request()

    def transcribe(
        self,
        audio_path: Path | str,
        *,
        speaker_labels: bool = False,
        pauses: bool = False,
        instructions: str = "",
        prompt: str = "",
        temperature: float = 0.0,
    ) -> str:
        """Transcribe audio via `/v1/audio/transcriptions` (`zonos3-serve`) or `/v1/chat/completions` (`vllm_omni`)."""
        path = Path(audio_path)
        if not path.is_file():
            raise H3Error(f"Audio file not found: {path}")
        if self.uses_vllm_omni:
            sys_parts: list[str] = []
            if instructions.strip():
                sys_parts.append(instructions.strip())
            elif speaker_labels:
                sys_parts.append("Transcribe every word with [speaker:1], [speaker:2] speaker labels.")
            return self.chat_audio(
                path,
                prompt.strip(),
                system=" ".join(sys_parts),
                max_tokens=4096,
                temperature=temperature,
                task="asr",
            )
        if speaker_labels and pauses:
            pauses = False  # ZONOS3-Small rejects both simultaneously
        data: dict[str, Any] = {
            "model": self.effective_model_id,
            "temperature": str(float(temperature)),
        }
        if speaker_labels:
            data["speaker_labels"] = "true"
        elif pauses:
            data["pauses"] = "true"
        if instructions.strip():
            data["instructions"] = instructions.strip()
        if prompt.strip():
            data["prompt"] = prompt.strip()

        self._begin_request()
        try:
            with path.open("rb") as fp:
                resp = self._session.post(
                    f"{self.base_url}/v1/audio/transcriptions",
                    headers=self._auth_headers(),
                    files={"file": (path.name, fp, "audio/wav")},
                    data=data,
                    timeout=max(300.0, float(getattr(self.runtime, "generation_timeout", 600.0))),
                )
            if resp.status_code >= 400:
                raise H3Error(f"ZONOS3-Small transcription failed (HTTP {resp.status_code}): {resp.text[:400]}")
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "json" in ctype:
                payload = resp.json()
                return str(payload.get("text") or "").strip()
            return resp.text.strip()
        except requests.RequestException as exc:
            raise H3Error(f"ZONOS3-Small transcription error: {exc}") from exc
        finally:
            self._end_request()

    def translate(
        self,
        audio_path: Path | str,
        *,
        language: str = "English",
        temperature: float = 0.0,
    ) -> str:
        """Translate speech into any of 195 languages via `/v1/audio/translations` or `/v1/chat/completions`."""
        path = Path(audio_path)
        if not path.is_file():
            raise H3Error(f"Audio file not found: {path}")
        target = str(language or "English").strip() or "English"
        if self.uses_vllm_omni:
            return self.chat_audio(
                path,
                f"Translate all speech in this audio clip into {target}. Return only the translated text.",
                max_tokens=4096,
                temperature=temperature,
                task="chat",
            )
        data: dict[str, Any] = {
            "model": self.effective_model_id,
            "language": target,
            "temperature": str(float(temperature)),
        }
        self._begin_request()
        try:
            with path.open("rb") as fp:
                resp = self._session.post(
                    f"{self.base_url}/v1/audio/translations",
                    headers=self._auth_headers(),
                    files={"file": (path.name, fp, "audio/wav")},
                    data=data,
                    timeout=max(300.0, float(getattr(self.runtime, "generation_timeout", 600.0))),
                )
            if resp.status_code >= 400:
                raise H3Error(f"ZONOS3-Small translation failed (HTTP {resp.status_code}): {resp.text[:400]}")
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "json" in ctype:
                payload = resp.json()
                return str(payload.get("text") or "").strip()
            return resp.text.strip()
        except requests.RequestException as exc:
            raise H3Error(f"ZONOS3-Small translation error: {exc}") from exc
        finally:
            self._end_request()

    def chat_audio(
        self,
        audio_path: Path | str,
        prompt: str,
        *,
        system: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.2,
        task: str = "chat",
    ) -> str:
        """Call `POST /v1/chat/completions` with audio input for freeform audio QA/analysis, ASR, or structured JSON."""
        messages: list[dict[str, Any]] = []
        if system.strip():
            messages.append({"role": "system", "content": system.strip()})
        if self.uses_vllm_omni:
            audio_part: dict[str, Any] = {
                "type": "audio_url",
                "audio_url": {"url": self._encode_audio_data_uri(audio_path)},
            }
        else:
            b64, fmt = self._encode_audio_b64_and_format(audio_path)
            audio_part = {"type": "input_audio", "input_audio": {"format": fmt, "data": b64}}
        user_content: list[dict[str, Any]] = [audio_part]
        if str(prompt or "").strip():
            user_content.append({"type": "text", "text": str(prompt).strip()})
        messages.append({"role": "user", "content": user_content})
        body: dict[str, Any] = {
            "model": self.effective_model_id,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "stream": False,
        }
        if task and task != "chat":
            if self.uses_vllm_omni:
                body["chat_template_kwargs"] = {"task": task}
            else:
                body["task"] = task

        self._begin_request()
        try:
            headers = {"Content-Type": "application/json", **self._auth_headers()}
            resp = self._session.post(
                f"{self.base_url}/v1/chat/completions",
                headers=headers,
                json=body,
                timeout=max(300.0, float(getattr(self.runtime, "generation_timeout", 600.0))),
            )
            if resp.status_code >= 400:
                raise H3Error(f"ZONOS3-Small audio chat failed (HTTP {resp.status_code}): {resp.text[:400]}")
            payload = resp.json()
            choices = payload.get("choices") or []
            if not choices:
                return ""
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if isinstance(content, list):
                return "".join(str(part.get("text") or "") for part in content if isinstance(part, dict)).strip()
            return str(content or "").strip()
        except requests.RequestException as exc:
            raise H3Error(f"ZONOS3-Small audio chat error: {exc}") from exc
        finally:
            self._end_request()


_SHARED_LOCK = threading.Lock()
_SHARED_SERVER: Zonos3Server | None = None


def shared_zonos3_server(runtime, settings: Zonos3ServingSettings | None = None) -> Zonos3Server:
    global _SHARED_SERVER
    cfg = settings or load_zonos3_settings()
    with _SHARED_LOCK:
        if _SHARED_SERVER is not None and _SHARED_SERVER.settings == cfg:
            return _SHARED_SERVER
        if _SHARED_SERVER is not None:
            _SHARED_SERVER.stop()
        _SHARED_SERVER = Zonos3Server(runtime, cfg)
        return _SHARED_SERVER


def stop_zonos3_server() -> None:
    global _SHARED_SERVER
    with _SHARED_LOCK:
        if _SHARED_SERVER is not None:
            _SHARED_SERVER.stop()
            _SHARED_SERVER = None


def release_zonos3_for_job(job_family: str | None = None) -> None:
    """Stop local `zonos3-serve` when another GPU job family needs VRAM (no-op for remote endpoints)."""
    if job_family and job_family in COEXISTING_FAMILIES:
        return
    with _SHARED_LOCK:
        srv = _SHARED_SERVER
    if srv is None or srv.settings.is_remote:
        return
    if srv.running():
        srv.stop()


atexit.register(stop_zonos3_server)


__all__ = [
    "COEXISTING_FAMILIES",
    "ZONOS3_AUDIO_RATE",
    "Zonos3Server",
    "release_zonos3_for_job",
    "shared_zonos3_server",
    "stop_zonos3_server",
]
