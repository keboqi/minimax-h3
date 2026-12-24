"""Dub & Translate's isolated tools worker: separation, transcription and Hy-MT translation.

Prepared on first use like the VoiceDesign/Stable Audio environment. The worker
stays resident between requests of one dubbing session; every other GPU job,
and the Drama 3 speech step of a dub, stop it so its VRAM returns at once.
"""

from __future__ import annotations

import os
from pathlib import Path
import time

from h3_app import audio_tools
from h3_app.dubbing import tools_worker as layout
from h3_app.errors import H3Error
from h3_app.workers import env as worker_env
from h3_gpu import CPU_ONLY_MESSAGE, supports_local_gpu
from h3_app.workers.resident import ResidentWorker, WorkerSlot
from h3_requirements import (
    DUB_TOOLS_READY_MARKER as READY_MARKER,
    dub_tools_fingerprint as fingerprint,
    dub_tools_install_commands as install_commands,
)

LABEL = "Dub & Translate tools"
# Job families of Dub & Translate's steps; separate families let each Interrupt stop only its step.
FAMILY_ANALYZE, FAMILY_LINES, FAMILY_DUB = "dubbing_analyze", "dubbing_lines", "dubbing"
FAMILY_WORDS = "dubbing_words"
FAMILIES = frozenset({FAMILY_ANALYZE, FAMILY_LINES, FAMILY_DUB, FAMILY_WORDS})
WORKER = Path(__file__).with_name("tools_worker.py")
# Free VRAM (MiB) wanted before a request's models load: weights plus working room.
LOAD_HEADROOM_MIB = {"separate": 4 * 1024, "isolate_voice": 3 * 1024, "transcribe": 7 * 1024,
                     "align_lines": 7 * 1024, "align_words": 7 * 1024, "translate": 6 * 1024,
                     "separate_overlap": 4 * 1024, "transcribe_stems": 7 * 1024}
# The worker's loaded-model names start with these, per request.
OP_MODELS = {"separate": "separator:", "isolate_voice": "voice_isolator:", "transcribe": "asr",
             "align_lines": "asr+aligner", "align_words": "asr+aligner", "translate": "translator",
             "separate_overlap": "sr-corrnet:", "transcribe_stems": "asr+aligner"}


def log_dir(runtime) -> Path:
    path = runtime.output_dir / "dub_tools"
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir(runtime) -> Path:
    return (runtime.comfy_dir / "models").resolve()


def prepare(runtime, log: Path, *, report=None) -> Path:
    venv = Path(os.getenv("H3_DUB_TOOLS_VENV") or runtime.script_dir / "h3" / "dub-tools-venv")
    # audio-separator's diffq ships only as source and compiles a C extension.
    return worker_env.prepare_venv(
        venv, log, name="Dub & Translate", label=LABEL, fingerprint=fingerprint(),
        ready_marker=READY_MARKER, install_commands=install_commands, timeout=2400,
        env=worker_env.compiler_env(), report=report)


_SLOT = WorkerSlot()


def stop() -> bool:
    """Exit the resident worker; process exit returns all of its VRAM. True if one was running."""
    return _SLOT.stop()


def release_for_job(family: str) -> None:
    """Every other engine reclaims the GPU; Dub & Translate's own steps keep the worker resident."""
    if family not in FAMILIES:
        stop()


def _op_model_requirements(op: str, payload: dict | None = None) -> tuple[int, str]:
    if op == "separate" and isinstance(payload, dict) and payload.get("model") == layout.VOICE_ISOLATOR_MODEL:
        return LOAD_HEADROOM_MIB["isolate_voice"], OP_MODELS["isolate_voice"]
    return LOAD_HEADROOM_MIB.get(op, 0), OP_MODELS.get(op, "")


def _make_room(op: str, worker, free_gpu, payload: dict | None = None) -> None:
    """Room for ``op``'s models: the worker's idle models go first, then ComfyUI, VoiceDesign and Drama 3.

    Nothing is freed when the op's model is already loaded or the GPU has room.
    """
    from h3_app.gpu_runtime import gpu_memory, release_idle_servers, release_local_gpu_workers

    needed, prefix = _op_model_requirements(op, payload)
    if not needed or any(name.startswith(prefix) for name in worker.loaded):
        return

    def short() -> bool:
        memory = gpu_memory()
        return memory is not None and memory[0] < needed

    if not short():
        return
    for name in sorted(worker.loaded):
        worker.request({"op": "unload", "model": name}, 300)
    if not short():
        return
    release_local_gpu_workers(keep="dub_tools")
    if not short():
        return
    if free_gpu is not None:
        free_gpu()
    audio_tools.stop()
    from . import cohere_transcribe, diarization

    cohere_transcribe.stop()
    diarization.stop()
    if short():
        release_idle_servers()
    if short():
        from h3_app.audio.serving.zonos3_client import release_zonos3_for_job

        release_zonos3_for_job("align_make_room")


def run(op: str, payload: dict, runtime, *, free_gpu, hf_token: str | None = None,
        report=None) -> dict:
    """Send one request to the resident worker, preparing the environment and GPU room first."""
    if not supports_local_gpu("dub_tools"):
        raise H3Error(CPU_ONLY_MESSAGE)
    from h3_app.gpu_runtime import register_local_gpu_worker

    register_local_gpu_worker("dub_tools", stop)
    report = report or (lambda _message: None)
    from h3_app.gpu_runtime import persist_caches
    from h3_app.jobs import JOBS

    JOBS.add_gpu_claim_hook(release_for_job)
    with _SLOT.lock:
        logs = log_dir(runtime)
        if _SLOT.running() is None:
            python = prepare(runtime, logs / f"setup_{time.strftime('%Y%m%d-%H%M%S')}.log", report=report)
            models = models_dir(runtime)
            env = {"HF_HOME": str(layout.models_root(models) / "hf"), "HF_XET_HIGH_PERFORMANCE": "1",
                   **({"HF_TOKEN": hf_token} if hf_token else {})}
            _SLOT.worker = ResidentWorker(python, WORKER, models,
                                          logs / f"worker_{time.strftime('%Y%m%d-%H%M%S')}.log",
                                          env=env, label=LABEL)
        worker = _SLOT.worker

        def make_room_and_request():
            report("Making GPU room for dubbing tools")
            _make_room(op, worker, free_gpu, payload)
            if op == "separate" and payload.get("model") == layout.VOICE_ISOLATOR_MODEL:
                step = "Denoising speech with Inworld Voice Isolator"
            else:
                step = {"separate": "Separating vocals from the background",
                        "isolate_voice": "Denoising voice clips with Inworld Voice Isolator",
                        "transcribe": "Transcribing speech with Qwen3",
                        "align_lines": "Aligning speech with Qwen3", "align_words": "Timing subtitle words with Qwen3",
                        "separate_overlap": "Isolating overlapping voices with SR-CorrNet",
                        "transcribe_stems": "Transcribing and timing isolated voices with Qwen3",
                        "translate": "Translating lines with Hy-MT"}.get(op, op)
            report(step)
            print(f"[{LABEL}] {step}; worker log: {worker.log_path}", flush=True)

            def worker_progress(message):
                print(f"[{LABEL}] {message}", flush=True)
                report(message)

            return worker.request({"op": op, **payload}, runtime.generation_timeout, report=worker_progress)

        reply = _SLOT.reaping(worker, make_room_and_request)
    persist_caches()  # Commit downloaded weights when running on Modal's volume.
    return reply
