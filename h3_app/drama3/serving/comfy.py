"""Sequential Drama 3 serving through ComfyUI (ComfyUI-Drama3 nodes)."""

from __future__ import annotations

from pathlib import Path
import secrets
import threading
import uuid

import requests

from h3_app.audio import comfy_speech
from h3_app.comfy import ComfyClient
from h3_app.errors import H3Error
from h3_app.model_service import ensure_models
from h3_app.workflows.drama3 import (
    DRAMA3_COMFY_REQUIRED_NODES,
    build_drama3_comfy_graph,
    drama3_comfy_model_keys,
)
from h3_gpu import CPU_ONLY_MESSAGE, is_cpu_only
from h3_models import DEFAULT_DRAMA3_COMFY_MODEL, DRAMA3_COMFY_CODEC_KEY, DRAMA3_COMFY_MODELS, MODEL_SPECS
from h3_requirements import DRAMA3_REF

from . import server

COMFY_SAMPLE_RATE = 44100
TEMP_AUDIO_PREFIX = ".processing/drama3_comfy"


class ComfyDrama3Server:
    """Adapter presenting ComfyUI Drama 3 with the synchronous chunk speech interface.

    ComfyUI executes one prompt at a time, so callers must keep ``max_workers = 1``.
    Model, codec, and encoded reference voices stay cached inside ComfyUI across
    sequential chunks until another workflow needs VRAM.
    """

    label = "ComfyUI"
    max_workers = 1

    def __init__(
        self,
        runtime,
        *,
        model_key: str = DEFAULT_DRAMA3_COMFY_MODEL,
        experts: str = "in VRAM",
    ):
        if model_key not in DRAMA3_COMFY_MODELS:
            raise H3Error(f"Unsupported ComfyUI Drama 3 model: {model_key!r}.")
        self.runtime = runtime
        self.model_key = model_key
        self.experts = experts
        self.model_file = MODEL_SPECS[model_key].local_name
        self.codec_file = MODEL_SPECS[DRAMA3_COMFY_CODEC_KEY].local_name
        self._lock = threading.Lock()

    @property
    def take_engine_id(self) -> str:
        return f"comfyui:{self.model_key}"

    @property
    def refs_dir(self) -> Path:
        return Path(self.runtime.input_dir) / "drama3_comfy"

    def stage_reference(self, path: str | Path) -> Path:
        """Stage a reference clip inside ComfyUI's input directory by content digest."""
        from . import generate

        return generate.stage_reference(str(path), self.refs_dir)

    def ensure_ready(
        self,
        free_gpu,
        progress=lambda _message: None,
        *,
        hf_token=None,
        evict: bool = True,
        warmup: bool = False,
    ) -> None:
        """Stop SGLang-Omni, verify ComfyUI nodes and weights, optionally warm VRAM."""
        del free_gpu, hf_token  # Never unload ComfyUI's own loaded models.
        if is_cpu_only():
            raise H3Error(CPU_ONLY_MESSAGE)
        server.stop_all()
        if evict:
            server.reclaim_audio_tools()
        progress("Checking ComfyUI Drama 3 nodes")
        client = ComfyClient(self.runtime.comfy_url, timeout=self.runtime.request_timeout)
        try:
            available = set(client.object_info())
        except requests.RequestException as exc:
            raise H3Error(f"ComfyUI is not reachable at {self.runtime.comfy_url}: {exc}") from exc
        missing = sorted(set(DRAMA3_COMFY_REQUIRED_NODES) - available)
        if missing:
            raise H3Error(
                "Update setup and restart ComfyUI (ComfyUI-Drama3 revision "
                f"{DRAMA3_REF[:7]} is required). Missing nodes: {', '.join(missing)}"
            )
        progress(f"Checking Drama 3 model ({self.model_file})")
        ensure_models(
            drama3_comfy_model_keys(self.model_key),
            runtime=self.runtime,
            log_prefix="[drama3-comfy-on-demand]",
        )
        if warmup:
            progress("Warming up Drama 3 in ComfyUI")
            warmup_payload = self.payload(
                text=".",
                reference=None,
                transcript=None,
                max_new_tokens=1,
                sampling={"temperature": 1.0, "top_p": 0.9, "top_k": 0},
            )
            self._run_speech(warmup_payload, allow_empty=True)

    def payload(
        self,
        *,
        text: str,
        reference: Path | str | None,
        transcript: str | None,
        max_new_tokens: int,
        sampling: dict,
    ) -> dict:
        """Build sequential synthesis arguments for ``speech()`` with a fresh seed."""
        seed = sampling.get("seed")
        if seed is None:
            seed = secrets.randbelow(1 << 53)
        return {
            "text": text,
            "reference_audio": comfy_speech.input_name(reference, self.runtime.input_dir, self.stage_reference),
            "reference_transcript": str(transcript or ""),
            "seed": int(seed),
            "temperature": float(sampling.get("temperature", 1.0)),
            "top_p": float(sampling.get("top_p", 0.9)),
            "top_k": int(sampling.get("top_k", 0)),
            "max_frames": int(max_new_tokens),
        }

    def speech(self, payload: dict) -> bytes:
        """Synthesize one chunk through ComfyUI and return PCM16 44.1 kHz WAV bytes."""
        return self._run_speech(payload, allow_empty=False)

    def _run_speech(self, payload: dict, *, allow_empty: bool) -> bytes:
        with self._lock:
            prefix = f"{TEMP_AUDIO_PREFIX}/take_{uuid.uuid4().hex[:12]}"
            graph, save_node = build_drama3_comfy_graph(
                text=payload["text"],
                model_file=self.model_file,
                codec_file=self.codec_file,
                seed=payload["seed"],
                temperature=payload["temperature"],
                top_p=payload["top_p"],
                top_k=payload["top_k"],
                max_frames=payload["max_frames"],
                reference_audio=payload.get("reference_audio"),
                reference_transcript=payload.get("reference_transcript", ""),
                experts=self.experts,
                filename_prefix=prefix,
            )
            return comfy_speech.render(
                self.runtime, graph, save_node, engine="ComfyUI Drama 3",
                http_label=self.label, rate=COMFY_SAMPLE_RATE, allow_empty=allow_empty,
            )
