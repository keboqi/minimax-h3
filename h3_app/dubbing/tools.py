"""Dub & Translate's isolated tools worker: separation, transcription and Hy-MT translation.

Prepared on first use like the VoiceDesign/Stable Audio environment. The worker
stays resident between requests of one dubbing session; every other GPU job,
and the Drama 3 speech step of a dub, stop it so its VRAM returns at once.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path
import threading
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
                     "align_lines": 3 * 1024, "align_words": 3 * 1024, "translate": 5 * 1024,
                     "separate_overlap": 4 * 1024, "transcribe_stems": 7 * 1024}
ALIGNER_FOOTPRINT_MIB = 2.2 * 1024.0
HYMT2_FOOTPRINT_MIB = 4.5 * 1024.0
_INLINE_AUDIO_LIMIT_BYTES = 32 * 1024 * 1024
_H3_SERVE_LOCK = threading.Lock()
_H3_SERVE_LOADED_RUNTIME = None
_H3_SERVE_LOADED_MODELS: set[str] = set()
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
    """Exit the resident worker and sleep Qwen3-ForcedAligner / Hy-MT2 in `h3-serve` if loaded."""
    global _H3_SERVE_LOADED_RUNTIME
    stopped = _SLOT.stop()
    with _H3_SERVE_LOCK:
        rt = _H3_SERVE_LOADED_RUNTIME
        models = list(_H3_SERVE_LOADED_MODELS)
        _H3_SERVE_LOADED_RUNTIME = None
        _H3_SERVE_LOADED_MODELS.clear()
    if rt is not None and models:
        try:
            from h3_app.serve.client import shared_h3_serve

            mgr = shared_h3_serve(rt)
            for mid in models:
                if mgr.sleep_model(mid):
                    stopped = True
        except Exception:
            pass
    return stopped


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


def _resolve_or_download_hf_weights(
    repo_id: str,
    kind: str,
    label: str,
    runtime,
    *,
    hf_token: str | None = None,
    report=None,
) -> Path:
    """Resolve a HuggingFace model from `<models>/dubbing/hf/hub` or standard caches, downloading if absent."""
    from h3_app.serve.registry import is_complete_checkpoint_dir, resolve_local_checkpoint_dir

    report = report or (lambda _m: None)
    models = models_dir(runtime)
    dub_hf_hub = layout.models_root(models) / "hf" / "hub"

    slug = "models--" + repo_id.replace("/", "--")
    repo_dir = dub_hf_hub / slug
    if repo_dir.is_dir():
        candidates: list[Path] = []
        ref_main = repo_dir / "refs" / "main"
        if ref_main.is_file():
            try:
                sha = ref_main.read_text(encoding="utf-8").strip()
                if sha:
                    candidates.append(repo_dir / "snapshots" / sha)
            except OSError:
                pass
        snaps = repo_dir / "snapshots"
        if snaps.is_dir():
            try:
                for child in sorted(snaps.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
                    if child not in candidates:
                        candidates.append(child)
            except OSError:
                pass
        for cand in candidates:
            if is_complete_checkpoint_dir(cand, kind):
                return cand.resolve()

    existing = resolve_local_checkpoint_dir(repo_id, kind=kind)
    if existing is not None:
        return existing

    report(f"Downloading {label}")
    token = hf_token
    if not token:
        try:
            from h3_models import resolve_hf_token

            token = resolve_hf_token()
        except Exception:
            token = None
    dub_hf_hub.mkdir(parents=True, exist_ok=True)
    prev_off = os.environ.get("HF_HUB_OFFLINE")
    try:
        os.environ["HF_HUB_OFFLINE"] = "0"
        from huggingface_hub import snapshot_download

        snap_dir = snapshot_download(
            repo_id,
            cache_dir=str(dub_hf_hub),
            token=token or None,
        )
    finally:
        if prev_off is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_off
    from h3_app.gpu_runtime import persist_caches

    persist_caches()
    return Path(snap_dir).resolve()


def _resolve_or_download_aligner_weights(runtime, *, hf_token: str | None = None, report=None) -> Path:
    return _resolve_or_download_hf_weights(
        layout.ALIGNER_ID, "qwen_aligner", "Qwen3-ForcedAligner-0.6B", runtime, hf_token=hf_token, report=report
    )


def _resolve_or_download_hymt2_weights(runtime, *, hf_token: str | None = None, report=None) -> Path:
    return _resolve_or_download_hf_weights(
        layout.TRANSLATOR_ID, "hymt2", "Hy-MT2-1.8B", runtime, hf_token=hf_token, report=report
    )


def _record_h3_serve_model(runtime, model_id: str) -> None:
    global _H3_SERVE_LOADED_RUNTIME
    from h3_app.gpu_runtime import register_local_gpu_worker
    from h3_app.jobs import JOBS

    with _H3_SERVE_LOCK:
        _H3_SERVE_LOADED_RUNTIME = runtime
        _H3_SERVE_LOADED_MODELS.add(model_id)
    register_local_gpu_worker("dub_tools", stop)
    JOBS.add_gpu_claim_hook(release_for_job)


def _encode_align_audio_field(mgr, audio_ref: str | Path) -> dict[str, str]:
    src = Path(audio_ref)
    if not src.is_file():
        raise H3Error(f"Audio clip not found for word alignment: {src}")
    if not mgr.settings.endpoint_url and src.stat().st_size > _INLINE_AUDIO_LIMIT_BYTES:
        staged = mgr.stage_reference(src)
        return {"audio_path": str(staged)}
    return {"audio": base64.b64encode(src.read_bytes()).decode("ascii")}


def _post_h3_serve_json(mgr, endpoint: str, req_body: dict, *, label: str, timeout: float) -> dict:
    from h3_app.gpu_runtime import persist_caches

    resp = mgr.post_json(endpoint, req_body, timeout=timeout)
    if int(resp.status_code) >= 400:
        detail = ""
        try:
            err_obj = resp.json().get("error")
            detail = str(err_obj.get("message") if isinstance(err_obj, dict) else err_obj or "")
        except Exception:
            detail = resp.text[:400]
        raise H3Error(f"h3-serve {label} failed (HTTP {resp.status_code}): {detail or resp.text[:400]}")
    persist_caches()
    return resp.json()


def _run_align_via_h3_serve(
    op: str,
    payload: dict,
    runtime,
    *,
    free_gpu,
    hf_token: str | None = None,
    report=None,
) -> dict:
    """Execute `align_lines` or `align_words` natively on unified `h3-serve` (`QwenForcedAlignerRunner`)."""
    from h3_app.serve.client import shared_h3_serve

    report = report or (lambda _message: None)
    mgr = shared_h3_serve(runtime)
    model_path = (
        Path(layout.ALIGNER_ID)
        if mgr.settings.endpoint_url
        else _resolve_or_download_aligner_weights(runtime, hf_token=hf_token, report=report)
    )
    mgr.ensure_model_ready(
        model_id=layout.ALIGNER_ID,
        kind="qwen_aligner",
        model_path=model_path,
        estimated_footprint_mib=ALIGNER_FOOTPRINT_MIB,
        free_gpu=free_gpu,
        progress=report,
        require_triton=False,
    )
    _record_h3_serve_model(runtime, layout.ALIGNER_ID)

    if op == "align_lines":
        report("Aligning speech with Qwen3-ForcedAligner (h3-serve)")
        req_body: dict = {
            "model": layout.ALIGNER_ID,
            **_encode_align_audio_field(mgr, payload["audio"]),
            "lines": list(payload.get("lines") or []),
            "language": str(payload.get("language") or ""),
        }
    else:
        report("Timing subtitle words with Qwen3-ForcedAligner (h3-serve)")
        http_clips: list[dict] = []
        for clip in payload.get("clips") or []:
            entry: dict = {
                **_encode_align_audio_field(mgr, clip["audio"]),
                "text": str(clip.get("text") or ""),
                "language": str(clip.get("language") or ""),
            }
            if clip.get("duration") is not None:
                entry["duration"] = float(clip["duration"])
            http_clips.append(entry)
        req_body = {"model": layout.ALIGNER_ID, "clips": http_clips}

    return _post_h3_serve_json(mgr, "/v1/audio/align", req_body, label="word alignment", timeout=runtime.generation_timeout)


def _run_translate_via_h3_serve(
    payload: dict,
    runtime,
    *,
    free_gpu,
    hf_token: str | None = None,
    report=None,
) -> dict:
    """Execute Hy-MT2-1.8B translation natively on unified `h3-serve` (`HyMT2ModelRunner`)."""
    from h3_app.serve.client import shared_h3_serve

    report = report or (lambda _message: None)
    mgr = shared_h3_serve(runtime)
    model_path = (
        Path(layout.TRANSLATOR_ID)
        if mgr.settings.endpoint_url
        else _resolve_or_download_hymt2_weights(runtime, hf_token=hf_token, report=report)
    )
    mgr.ensure_model_ready(
        model_id=layout.TRANSLATOR_ID,
        kind="hymt2",
        model_path=model_path,
        estimated_footprint_mib=HYMT2_FOOTPRINT_MIB,
        free_gpu=free_gpu,
        progress=report,
        require_triton=False,
    )
    _record_h3_serve_model(runtime, layout.TRANSLATOR_ID)
    report("Translating lines with Hy-MT2 (h3-serve)")
    req_body = {
        "model": layout.TRANSLATOR_ID,
        "texts": list(payload.get("texts") or []),
        "contexts": list(payload.get("contexts") or []),
        "target_language": str(payload.get("target_language") or "English"),
        "notes": str(payload.get("notes") or ""),
        "style": str(payload.get("style") or ""),
    }
    return _post_h3_serve_json(
        mgr, "/v1/text/translate", req_body, label="Hy-MT2 translation", timeout=runtime.generation_timeout
    )


def run(op: str, payload: dict, runtime, *, free_gpu, hf_token: str | None = None,
        report=None) -> dict:
    """Send one request to the resident worker (or unified `h3-serve` for word alignment & Hy-MT2 translation)."""
    if op in {"align_words", "align_lines", "translate"}:
        from h3_app.serve.client import H3ServeSettings

        cfg = H3ServeSettings.from_environment(runtime)
        if not cfg.endpoint_url and not supports_local_gpu("dub_tools"):
            raise H3Error(CPU_ONLY_MESSAGE)
        if op == "translate":
            return _run_translate_via_h3_serve(
                payload,
                runtime,
                free_gpu=free_gpu,
                hf_token=hf_token,
                report=report,
            )
        return _run_align_via_h3_serve(
            op,
            payload,
            runtime,
            free_gpu=free_gpu,
            hf_token=hf_token,
            report=report,
        )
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
