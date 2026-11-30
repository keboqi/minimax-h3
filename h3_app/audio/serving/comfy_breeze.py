"""Sequential Breeze-TTS-2 serving through ComfyUI (`ComfyUI-Breeze-TTS-2` nodes)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import secrets
import shutil
import threading
import uuid

import numpy as np
import requests

from h3_app.audio import pcm
from h3_app.comfy import ComfyClient
from h3_app.drama3.serving.server import NO_AUDIO_FRAMES, SpeechRequestError, reclaim_audio_tools, stop_all
from h3_app.errors import H3Error
from h3_app.execution import ExecutionRunner
from h3_app.jobs import CURRENT_JOB, JOBS
from h3_app.media import walk_saved_refs
from h3_app.model_service import ensure_models
from h3_app.workflows.breeze_tts2 import (
    BREEZE_COMFY_REQUIRED_NODES,
    breeze_comfy_model_keys,
    build_breeze_tts2_comfy_graph,
)
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only
from h3_models import BREEZE_TTS2_COMFY_MODELS, DEFAULT_BREEZE_TTS2_COMFY_MODEL
from h3_requirements import BREEZE_TTS2_COMFY_REF

from .omni_client import stop_breeze_server

COMFY_BREEZE_RATE = 24000
TEMP_AUDIO_PREFIX = ".processing/breeze_comfy"


class ComfyBreezeServer:
    """ComfyUI runner presenting the same `ensure_ready` / `payload` / `speech` interface as Omni."""

    label = "ComfyUI (Breeze-TTS-2)"
    max_workers = 1

    def __init__(self, runtime, *, model_key: str = DEFAULT_BREEZE_TTS2_COMFY_MODEL):
        if model_key not in BREEZE_TTS2_COMFY_MODELS:
            raise H3Error(f"Unsupported ComfyUI Breeze-TTS-2 model: {model_key!r}.")
        self.runtime = runtime
        self.model_key = model_key
        self._lock = threading.Lock()

    @property
    def take_engine_id(self) -> str:
        return f"comfyui:{self.model_key}"

    @property
    def refs_dir(self) -> Path:
        folder = Path(self.runtime.input_dir) / "breeze_comfy"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def stage_reference(self, path: str | Path) -> Path:
        src = Path(path)
        if not src.is_file():
            raise H3Error(f"Reference audio clip not found: {src}")
        digest = hashlib.sha256(src.read_bytes()).hexdigest()[:20]
        dest = self.refs_dir / f"{digest}{src.suffix.lower() or '.wav'}"
        if not dest.is_file():
            shutil.copyfile(src, dest)
        return dest

    def _comfy_input_name(self, reference: Path | str | None) -> str | None:
        if reference is None:
            return None
        path = Path(reference)
        input_root = Path(self.runtime.input_dir).resolve()
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if not resolved.is_relative_to(input_root):
            resolved = self.stage_reference(path).resolve()
        return resolved.relative_to(input_root).as_posix()

    def ensure_ready(
        self,
        free_gpu,
        progress=lambda _msg: None,
        *,
        hf_token=None,
        evict: bool = True,
        warmup: bool = False,
    ) -> None:
        del free_gpu, hf_token, warmup
        if is_cpu_only():
            raise H3Error(CPU_ONLY_MESSAGE)
        stop_all()
        stop_breeze_server()
        if evict:
            reclaim_audio_tools()
        progress("Checking ComfyUI Breeze-TTS-2 nodes")
        client = ComfyClient(self.runtime.comfy_url, timeout=self.runtime.request_timeout)
        try:
            available = set(client.object_info())
        except requests.RequestException as exc:
            raise H3Error(f"ComfyUI is not reachable at {self.runtime.comfy_url}: {exc}") from exc
        missing = sorted(set(BREEZE_COMFY_REQUIRED_NODES) - available)
        if missing:
            raise H3Error(
                "Install ComfyUI-Breeze-TTS-2 and restart ComfyUI "
                f"(revision {BREEZE_TTS2_COMFY_REF[:7]}). Missing nodes: {', '.join(missing)}"
            )
        progress(f"Checking Breeze-TTS-2 weights ({self.model_key})")
        ensure_models(
            breeze_comfy_model_keys(self.model_key),
            runtime=self.runtime,
            log_prefix="[breeze-comfy-on-demand]",
        )

    def payload(
        self,
        *,
        text: str,
        reference: Path | str | None,
        transcript: str | None,
        max_new_tokens: int,
        sampling: dict,
    ) -> dict:
        seed = sampling.get("seed")
        if seed is None or int(seed) < 0:
            seed = secrets.randbelow(2**31 - 2) + 1
        return {
            "text": str(text),
            "instruction": str(sampling.get("instructions") or ""),
            "reference_audio": self._comfy_input_name(reference),
            "reference_transcript": str(transcript or ""),
            "cfg_scale": sampling.get("guidance_scale"),
            "max_new_tokens": int(max_new_tokens),
            "temperature": float(sampling.get("temperature", 0.9)),
            "top_p": float(sampling.get("top_p", 1.0)),
            "top_k": int(sampling.get("top_k", 50)),
            "seed": int(seed),
        }

    def speech(self, payload: dict) -> bytes:
        with self._lock:
            prefix = f"{TEMP_AUDIO_PREFIX}/take_{uuid.uuid4().hex[:12]}"
            graph, save_node = build_breeze_tts2_comfy_graph(
                text=payload["text"],
                model_key=self.model_key,
                instruction=payload.get("instruction", ""),
                reference_audio=payload.get("reference_audio"),
                reference_transcript=payload.get("reference_transcript", ""),
                cfg_scale=payload.get("cfg_scale"),
                max_new_tokens=payload["max_new_tokens"],
                temperature=payload["temperature"],
                top_p=payload["top_p"],
                top_k=payload["top_k"],
                seed=payload["seed"],
                filename_prefix=prefix,
            )
            client = ComfyClient(self.runtime.comfy_url, timeout=self.runtime.request_timeout)
            runner = ExecutionRunner(self.runtime, client, JOBS)
            saved_path: Path | None = None
            active_prompt: str | None = None
            job = CURRENT_JOB.get()
            try:
                if job is not None:
                    job.check()
                prompt_id = runner.submit(graph, str(uuid.uuid4()), job=None)
                active_prompt = str(prompt_id)
                if job is not None:
                    job.prompt_id = active_prompt
                submission = getattr(prompt_id, "submission", None)
                if submission is None:
                    raise H3Error("ComfyUI submission did not provide progress tracking.")
                if job is not None:
                    submission.check_cancelled = job.check
                for _update in submission.progress():
                    pass
                history = submission.history()
                saved_path = self._resolve_saved_audio(history, save_node)
                if saved_path is None or not saved_path.is_file():
                    raise SpeechRequestError("ComfyUI Breeze-TTS-2 did not write an output file.", 500, no_audio=True)
                samples = pcm.load_audio_file(saved_path, COMFY_BREEZE_RATE, stereo=False)
                if samples.size == 0 or (samples.size <= 2048 and float(np.max(np.abs(samples))) == 0.0):
                    raise SpeechRequestError("ComfyUI Breeze-TTS-2 generated no audio frames.", 500, no_audio=True)
                return pcm.encode_wav(samples, COMFY_BREEZE_RATE)
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else 500
                body = exc.response.text[:500] if exc.response is not None else str(exc)
                raise SpeechRequestError(
                    f"{self.label} speech request failed (HTTP {status}): {body}",
                    status,
                    no_audio=NO_AUDIO_FRAMES in body,
                ) from exc
            finally:
                if job is not None and active_prompt is not None and job.prompt_id == active_prompt:
                    job.prompt_id = None
                if saved_path is not None:
                    saved_path.unlink(missing_ok=True)

    def _resolve_saved_audio(self, history: dict, save_node: str) -> Path | None:
        outputs = history.get("outputs", {}) or {}
        scoped = outputs.get(save_node)
        refs = list(walk_saved_refs(scoped)) or list(walk_saved_refs(outputs))
        if not refs:
            return None
        ref = refs[0]
        base = (
            (Path(self.runtime.comfy_dir) / "temp").resolve()
            if ref["type"] == "temp"
            else Path(self.runtime.output_dir).resolve()
        )
        candidate = (base / ref["subfolder"] / ref["filename"]).resolve()
        if not candidate.is_relative_to(base):
            raise H3Error("ComfyUI returned an audio path outside its output directory.")
        return candidate
