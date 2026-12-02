"""Sequential Breeze-TTS-2 serving through ComfyUI (`ComfyUI-Breeze-TTS-2` nodes)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import secrets
import shutil
import threading
import uuid

import requests

from h3_app.audio import comfy_speech
from h3_app.comfy import ComfyClient
from h3_app.drama3.serving.server import reclaim_audio_tools, stop_all
from h3_app.errors import H3Error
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
            "reference_audio": comfy_speech.input_name(reference, self.runtime.input_dir, self.stage_reference),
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
            return comfy_speech.render(
                self.runtime, graph, save_node, engine="ComfyUI Breeze-TTS-2",
                http_label=self.label, rate=COMFY_BREEZE_RATE,
            )
