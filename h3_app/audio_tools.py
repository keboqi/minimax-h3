"""Qwen3-TTS VoiceDesign & Stable Audio 3 Medium unified `h3-serve` client, weight layout, and Lip-Sync venv prep.

Qwen3-TTS VoiceDesign and Stable Audio 3 Medium run natively inside unified `h3-serve`
(`QwenVoiceDesignRunner` and `StableAudio3Runner`) in the Studio host CUDA Python runtime,
with continuous / cohort batching and `<0.5s` pinned-RAM `/sleep` & `/wake_up`.
`prepare()` continues to provision `h3/audio-tools-venv` for Lip-Sync (MuseTalk / LatentSync / TBDub).
"""

from __future__ import annotations

import base64
import os
from pathlib import Path
import threading

from h3_app.errors import H3Error
from h3_app.workers import env as worker_env
from h3_app.workers.resident import RequestFailed
from h3_gpu import CPU_ONLY_MESSAGE, supports_local_gpu
from h3_requirements import (
    AUDIO_TOOLS_READY_MARKER as READY_MARKER,
    audio_tools_fingerprint as fingerprint,
    audio_tools_install_commands as install_commands,
)

LABEL = "Qwen VoiceDesign / Stable Audio"
COEXISTING_FAMILIES = {"drama3", "drama3_voice", "drama3_sound", "drama3_preload", "podcast_music"}
LOAD_HEADROOM_MIB = {"voice_design": 6 * 1024, "stable_audio": 8 * 1024}

VOICE_DESIGN_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
STABLE_AUDIO_ID = "stabilityai/stable-audio-3-medium"
T5GEMMA_ID = "google/t5gemma-b-b-ul2"
T5GEMMA_SUBFOLDER = "t5gemma-b-b-ul2"
VOICE_DESIGN_MARKER = ".h3-complete-qwen3-tts-voice-design"
STABLE_AUDIO_FILES = (
    "model_config.json",
    "model.safetensors",
    f"{T5GEMMA_SUBFOLDER}/config.json",
    f"{T5GEMMA_SUBFOLDER}/model.safetensors",
    f"{T5GEMMA_SUBFOLDER}/tokenizer.json",
)
MAX_SOUND_SECONDS = 47
PADDING_SECONDS = 6
LOCAL_BATCH_SECONDS = 2 * (MAX_SOUND_SECONDS + PADDING_SECONDS)

__all__ = [
    "COEXISTING_FAMILIES",
    "LABEL",
    "LOAD_HEADROOM_MIB",
    "LOCAL_BATCH_SECONDS",
    "MAX_SOUND_SECONDS",
    "PADDING_SECONDS",
    "RequestFailed",
    "STABLE_AUDIO_FILES",
    "STABLE_AUDIO_ID",
    "T5GEMMA_ID",
    "T5GEMMA_SUBFOLDER",
    "VOICE_DESIGN_ID",
    "VOICE_DESIGN_MARKER",
    "audio_tools_cache_dir",
    "download",
    "is_complete_voice_design_snapshot",
    "loaded_models",
    "log_dir",
    "models_dir",
    "preload",
    "prepare",
    "release_for_job",
    "resolve_voice_design_snapshot",
    "run",
    "stable_audio_dir",
    "stop",
    "voice_design_cache",
    "weights_ready",
]

_LOCK = threading.Lock()
_LOADED_MODELS: set[str] = set()
_LAST_RUNTIME = None


def voice_design_cache(models_dir: Path | str) -> Path:
    """Hugging Face cache layout, so earlier downloads are reused."""
    return Path(models_dir) / "qwen3_tts"


def stable_audio_dir(models_dir: Path | str) -> Path:
    return Path(models_dir) / "stable_audio3" / "medium"


def audio_tools_cache_dir(models_dir: Path | str) -> Path:
    return Path(models_dir) / ".audio_tools_cache"


def is_complete_voice_design_snapshot(folder: Path) -> bool:
    """True when ``folder`` holds all required Qwen3-TTS 12Hz VoiceDesign configs and weights."""
    return (
        folder.is_dir()
        and (folder / "config.json").is_file()
        and (folder / "model.safetensors").is_file()
        and (folder / "speech_tokenizer" / "config.json").is_file()
        and (folder / "speech_tokenizer" / "model.safetensors").is_file()
    )


def resolve_voice_design_snapshot(cache_dir: Path | str) -> Path | None:
    """Resolve a cached Qwen3-TTS VoiceDesign snapshot directory purely from disk without importing Hub."""
    slug = "models--" + VOICE_DESIGN_ID.replace("/", "--")
    repo_dir = Path(cache_dir) / slug
    if not repo_dir.is_dir():
        return None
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
        if is_complete_voice_design_snapshot(cand):
            return cand.resolve()
    return None


def weights_ready(model: str, models_dir: Path | str) -> bool:
    if model == "voice_design":
        cache = voice_design_cache(models_dir)
        return (cache / VOICE_DESIGN_MARKER).is_file() or resolve_voice_design_snapshot(cache) is not None
    if model == "stable_audio":
        root = stable_audio_dir(models_dir)
        return all((root / name).is_file() for name in STABLE_AUDIO_FILES)
    raise ValueError(f"Unknown audio tools model: {model}")


def download(model: str, models_dir: str) -> None:
    """Fetch one model's weights (hf_xet when the repo supports it) and mark them complete."""
    from huggingface_hub import snapshot_download

    models = Path(models_dir)
    if model == "voice_design":
        cache = voice_design_cache(models)
        snapshot_download(VOICE_DESIGN_ID, cache_dir=str(cache))
        (cache / VOICE_DESIGN_MARKER).write_text(VOICE_DESIGN_ID, encoding="utf-8")
    elif model == "stable_audio":
        snapshot_download(STABLE_AUDIO_ID, local_dir=str(stable_audio_dir(models)))
    else:
        raise ValueError(f"Unknown audio tools model: {model}")
    if not weights_ready(model, models):
        raise RuntimeError(f"{model} download finished without its model files.")


def log_dir(runtime) -> Path:
    path = Path(os.getenv("H3_AUDIO_TOOLS_LOG_DIR") or runtime.output_dir / "audio_tools")
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir(runtime) -> Path:
    return (runtime.comfy_dir / "models").resolve()


def prepare(runtime, log: Path) -> Path:
    """Prepare the shared Lip-Sync CUDA environment (`audio-tools-venv`)."""
    venv = Path(os.getenv("H3_AUDIO_TOOLS_VENV") or runtime.script_dir / "h3" / "audio-tools-venv")
    return worker_env.prepare_venv(
        venv,
        log,
        name="Lip-Sync",
        label="Lip-Sync",
        fingerprint=fingerprint(),
        ready_marker=READY_MARKER,
        install_commands=install_commands,
        timeout=2400,
        env=worker_env.compiler_env(),
    )


def stop() -> bool:
    """Sleep or unload VoiceDesign and Stable Audio 3 Medium in `h3-serve` to reclaim VRAM."""
    with _LOCK:
        had_models = bool(_LOADED_MODELS)
        models_to_sleep = list(_LOADED_MODELS)
        _LOADED_MODELS.clear()
        rt = _LAST_RUNTIME
    if had_models and rt is not None:
        try:
            from h3_app.serve.client import shared_h3_serve

            mgr = shared_h3_serve(rt)
            for key in models_to_sleep:
                mid = VOICE_DESIGN_ID if key == "voice_design" else STABLE_AUDIO_ID
                mgr.sleep_model(mid)
        except Exception:
            pass
    return had_models


def loaded_models() -> set[str]:
    with _LOCK:
        return set(_LOADED_MODELS)


def release_for_job(family: str) -> None:
    """Other engines reclaim the GPU; Drama 3 / Soundstage jobs keep VoiceDesign & Stable Audio co-resident."""
    if family not in COEXISTING_FAMILIES:
        stop()


def _ensure_weights_in_host(model: str, runtime, *, hf_token: str | None = None) -> tuple[str, str, Path]:
    """Ensure `voice_design` or `stable_audio` weights exist locally and return `(model_id, kind, snapshot_dir)`."""
    models = models_dir(runtime)
    if not weights_ready(model, models):
        token = hf_token
        if not token:
            from h3_models import resolve_hf_token

            token = resolve_hf_token()
        prev_tok = os.environ.get("HF_TOKEN")
        prev_off = os.environ.get("HF_HUB_OFFLINE")
        try:
            if token:
                os.environ["HF_TOKEN"] = token
            os.environ["HF_HUB_OFFLINE"] = "0"
            download(model, str(models))
        finally:
            if prev_tok is None:
                os.environ.pop("HF_TOKEN", None)
            else:
                os.environ["HF_TOKEN"] = prev_tok
            if prev_off is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_off
        from h3_app.gpu_runtime import persist_caches

        persist_caches()

    if model == "voice_design":
        snap = resolve_voice_design_snapshot(voice_design_cache(models))
        if snap is None:
            raise H3Error("Qwen3-TTS VoiceDesign weights are incomplete; retry download.")
        return VOICE_DESIGN_ID, "qwen_voice", snap
    if model == "stable_audio":
        return STABLE_AUDIO_ID, "stable_audio3", stable_audio_dir(models)
    raise H3Error(f"Unsupported h3-serve audio_tools model: {model!r}")


def _record_loaded(model: str, runtime) -> None:
    global _LAST_RUNTIME
    from h3_app.gpu_runtime import register_local_gpu_worker
    from h3_app.jobs import JOBS

    with _LOCK:
        _LOADED_MODELS.add(model)
        _LAST_RUNTIME = runtime
    register_local_gpu_worker("audio_tools", stop)
    JOBS.add_gpu_claim_hook(release_for_job)


def run(model: str, payload: dict, runtime, *, free_gpu, hf_token: str | None = None) -> dict:
    """Execute a `voice_design` or `stable_audio` request via unified `h3-serve`."""
    if not supports_local_gpu(model):
        raise H3Error(CPU_ONLY_MESSAGE)
    from h3_app.gpu_runtime import persist_caches
    from h3_app.serve.client import shared_h3_serve

    model_id, kind, model_path = _ensure_weights_in_host(model, runtime, hf_token=hf_token)
    mgr = shared_h3_serve(runtime)
    mgr.ensure_model_ready(
        model_id=model_id,
        kind=kind,
        model_path=model_path,
        estimated_footprint_mib=float(LOAD_HEADROOM_MIB[model]),
        free_gpu=free_gpu,
        require_triton=False,
    )
    _record_loaded(model, runtime)

    if model == "voice_design":
        endpoint = "/v1/audio/voices/design"
        if "items" in payload:
            req_body = {"model": model_id, "items": payload["items"]}
            resp = mgr.post_json(endpoint, req_body, timeout=runtime.generation_timeout)
            if int(resp.status_code) >= 400:
                raise H3Error(f"h3-serve VoiceDesign failed (HTTP {resp.status_code}): {resp.text[:400]}")
            data = resp.json()
            errors: list[str] = []
            outputs: list[str] = []
            for req_it, res_it in zip(payload["items"], data.get("items") or ()):
                err = str(res_it.get("error") or "")
                b64 = str(res_it.get("audio_base64") or "")
                out_p = Path(req_it["output"])
                if not err and b64:
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_bytes(base64.b64decode(b64))
                    outputs.append(str(out_p))
                    errors.append("")
                else:
                    errors.append(err or "Qwen VoiceDesign returned no audio.")
            persist_caches()
            return {"ok": True, "outputs": outputs, "errors": errors}

        req_body = {
            "model": model_id,
            "description": payload.get("description", ""),
            "text": payload.get("text", ""),
            "language": payload.get("language", "Auto"),
            "response_format": "wav",
        }
        resp = mgr.post_json(endpoint, req_body, timeout=runtime.generation_timeout)
        if int(resp.status_code) >= 400:
            raise H3Error(f"h3-serve VoiceDesign failed (HTTP {resp.status_code}): {resp.text[:400]}")
        out_p = Path(payload["output"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(resp.content)
        persist_caches()
        return {"ok": True, "output": str(out_p)}

    if model == "stable_audio":
        endpoint = "/v1/audio/sfx"
        items = payload.get("items") or []
        req_body = {
            "model": model_id,
            "items": items,
            "keep_going": bool(payload.get("keep_going", False)),
        }
        resp = mgr.post_json(endpoint, req_body, timeout=runtime.generation_timeout)
        if int(resp.status_code) >= 400:
            raise H3Error(f"h3-serve Stable Audio 3 failed (HTTP {resp.status_code}): {resp.text[:400]}")
        data = resp.json()
        errors = []
        outputs = []
        for req_it, res_it in zip(items, data.get("items") or ()):
            err = str(res_it.get("error") or "")
            b64 = str(res_it.get("audio_base64") or "")
            out_p = Path(req_it["output"])
            if not err and b64:
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_bytes(base64.b64decode(b64))
                outputs.append(str(out_p))
                errors.append("")
            else:
                errors.append(err or "Stable Audio 3 Medium returned no audio.")
        persist_caches()
        return {"ok": True, "outputs": outputs, "errors": errors}

    raise H3Error(f"Unsupported model {model!r}")


def preload(model: str, runtime, *, free_gpu, hf_token: str | None = None) -> bool:
    """Load ``model`` in `h3-serve` before its first request without evicting active Drama 3 runners."""
    if not supports_local_gpu(model):
        raise H3Error(CPU_ONLY_MESSAGE)
    from h3_app import gpu_runtime
    from h3_app.serve.client import shared_h3_serve

    mem = gpu_runtime.gpu_memory()
    need_mib = float(LOAD_HEADROOM_MIB[model])
    if mem is not None and mem[0] < need_mib:
        free_gpu()
        mem = gpu_runtime.gpu_memory()
        if mem is not None and mem[0] < need_mib:
            return False
    model_id, kind, model_path = _ensure_weights_in_host(model, runtime, hf_token=hf_token)
    shared_h3_serve(runtime).ensure_model_ready(
        model_id=model_id,
        kind=kind,
        model_path=model_path,
        estimated_footprint_mib=need_mib,
        free_gpu=None,
        require_triton=False,
    )
    _record_loaded(model, runtime)
    return True
