"""Dub & Translate tools manager: unified `h3-serve` runners + lightweight `dub-tools-venv` DSP worker.

GPU neural speech/text models run natively in unified single-process `h3-serve`:
- `Qwen3-ASR-1.7B` (`transcribe`, `transcribe_stems`) via `POST /v1/audio/transcriptions`
- `Qwen3-ForcedAligner-0.6B` (`align_lines`, `align_words`) via `POST /v1/audio/align`
- `Tencent Hy-MT2-1.8B` (`translate`) via `POST /v1/text/translate`
- `Inworld Voice Isolator v1.5` (`isolate_voice`, `separate` in Speech Denoise mode) via `POST /v1/audio/separate`
- `SR-CorrNet` (`separate_overlap`) via `POST /v1/audio/separate`

Only `audio-separator` (BS-RoFormer / Mel-Band-RoFormer / UVR-MDX-NET) and `OmniVAD` (`detect_speech`)
run in `dub-tools-venv`.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace

import numpy as np

from h3_app import audio_tools
from h3_app.dubbing import tools_worker as layout
from h3_app.errors import H3Error
from h3_app.serve.audio_io import (
    decode_audio_bytes_mono,
    decode_audio_to_mono_16k,
    decode_riff_wav_bytes,
    encode_pcm16_wav,
    resample_1d,
)
from h3_app.workers import env as worker_env
from h3_app.workers.resident import ResidentWorker, WorkerSlot
from h3_gpu import CPU_ONLY_MESSAGE, supports_local_gpu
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
LOAD_HEADROOM_MIB = {
    "separate": 4 * 1024,
    "isolate_voice": 3 * 1024,
    "transcribe": 7 * 1024,
    "align_lines": 3 * 1024,
    "align_words": 3 * 1024,
    "translate": 5 * 1024,
    "separate_overlap": 4 * 1024,
    "transcribe_stems": 7 * 1024,
    "detect_speech": 0,
}
ASR_FOOTPRINT_MIB = 4.8 * 1024.0
ALIGNER_FOOTPRINT_MIB = 2.2 * 1024.0
HYMT2_FOOTPRINT_MIB = 4.5 * 1024.0
VOICE_ISOLATOR_FOOTPRINT_MIB = 1.2 * 1024.0
SR_CORRNET_FOOTPRINT_MIB = 0.6 * 1024.0
_INLINE_AUDIO_LIMIT_BYTES = 32 * 1024 * 1024
_H3_SERVE_LOCK = threading.Lock()
_H3_SERVE_LOADED_RUNTIME = None
_H3_SERVE_LOADED_MODELS: set[str] = set()
# The worker's loaded-model names start with these, per request.
OP_MODELS = {
    "separate": "separator:",
    "isolate_voice": "voice_isolator:",
    "transcribe": "asr",
    "align_lines": "asr+aligner",
    "align_words": "asr+aligner",
    "translate": "translator",
    "separate_overlap": "sr-corrnet:",
    "transcribe_stems": "asr+aligner",
    "detect_speech": "",
}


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
        venv,
        log,
        name="Dub & Translate",
        label=LABEL,
        fingerprint=fingerprint(),
        ready_marker=READY_MARKER,
        install_commands=install_commands,
        timeout=2400,
        env=worker_env.compiler_env(),
        report=report,
    )


_SLOT = WorkerSlot()


def stop() -> bool:
    """Exit the resident worker and sleep loaded dubbing models in `h3-serve`."""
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
    """Room for ``op``'s models: the worker's idle models go first, then ComfyUI, VoiceDesign and Drama 3."""
    from h3_app.gpu_runtime import gpu_memory, release_idle_servers, release_local_gpu_workers

    needed, prefix = _op_model_requirements(op, payload)
    if not needed or (prefix and any(name.startswith(prefix) for name in worker.loaded)):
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


def _resolve_or_download_qwen_asr_weights(runtime, *, hf_token: str | None = None, report=None) -> Path:
    return _resolve_or_download_hf_weights(
        layout.ASR_ID, "qwen_asr", "Qwen3-ASR-1.7B", runtime, hf_token=hf_token, report=report
    )


def _resolve_or_download_aligner_weights(runtime, *, hf_token: str | None = None, report=None) -> Path:
    return _resolve_or_download_hf_weights(
        layout.ALIGNER_ID, "qwen_aligner", "Qwen3-ForcedAligner-0.6B", runtime, hf_token=hf_token, report=report
    )


def _resolve_or_download_hymt2_weights(runtime, *, hf_token: str | None = None, report=None) -> Path:
    return _resolve_or_download_hf_weights(
        layout.TRANSLATOR_ID, "hymt2", "Hy-MT2-1.8B", runtime, hf_token=hf_token, report=report
    )


def _resolve_or_download_voice_isolator_weights(runtime, *, hf_token: str | None = None, report=None) -> Path:
    return _resolve_or_download_hf_weights(
        layout.VOICE_ISOLATOR_REPO,
        "voice_isolator",
        "Inworld Voice Isolator v1.5",
        runtime,
        hf_token=hf_token,
        report=report,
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
        raise H3Error(f"Audio clip not found: {src}")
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


def _save_wav_bytes_atomic(dst: Path, wav_bytes: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.stem}.", suffix=".tmp.wav", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_bytes(wav_bytes)
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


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
            audio_entry = (
                {"audio": clip["audio_base64"]}
                if clip.get("audio_base64")
                else _encode_align_audio_field(mgr, clip["audio"])
            )
            entry: dict = {
                **audio_entry,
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


def _run_voice_isolator_via_h3_serve(
    op: str,
    payload: dict,
    runtime,
    *,
    free_gpu,
    hf_token: str | None = None,
    report=None,
) -> dict:
    """Execute Inworld Voice Isolator v1.5 (`separate` or `isolate_voice`) natively on unified `h3-serve`."""
    from h3_app.serve.client import shared_h3_serve

    report = report or (lambda _message: None)
    mgr = shared_h3_serve(runtime)
    model_path = (
        Path(layout.VOICE_ISOLATOR_REPO)
        if mgr.settings.endpoint_url
        else _resolve_or_download_voice_isolator_weights(runtime, hf_token=hf_token, report=report)
    )
    mgr.ensure_model_ready(
        model_id=layout.VOICE_ISOLATOR_REPO,
        kind="voice_isolator",
        model_path=model_path,
        estimated_footprint_mib=VOICE_ISOLATOR_FOOTPRINT_MIB,
        free_gpu=free_gpu,
        progress=report,
        require_triton=False,
    )
    _record_h3_serve_model(runtime, layout.VOICE_ISOLATOR_REPO)

    if op == "separate":
        output_dir = Path(payload["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        report("Denoising speech with Inworld Voice Isolator (h3-serve)")
        body = _post_h3_serve_json(
            mgr,
            "/v1/audio/separate",
            {
                "model": layout.VOICE_ISOLATOR_REPO,
                **_encode_align_audio_field(mgr, payload["input"]),
                "return_backing": True,
            },
            label="Inworld Voice Isolator",
            timeout=runtime.generation_timeout,
        )
        vocals_path = output_dir / "vocals.wav"
        backing_path = output_dir / "backing.wav"
        _save_wav_bytes_atomic(vocals_path, base64.b64decode(body["vocals_wav_base64"]))
        _save_wav_bytes_atomic(backing_path, base64.b64decode(body["backing_wav_base64"]))
        return {"vocals": str(vocals_path), "backing": str(backing_path)}

    clips = payload.get("clips")
    if clips is None and payload.get("input") and payload.get("output"):
        clips = [{"input": payload["input"], "output": payload["output"]}]
    if not clips:
        return {"outputs": []}

    outputs: list[str | None] = [None] * len(clips)
    valid_indices: list[int] = []
    valid_clips: list[dict] = []
    out_rates: list[int] = []
    dst_paths: list[Path] = []
    target_sr = layout.VOICE_ISOLATOR_RATE

    for idx, item in enumerate(clips):
        src = Path(item["input"])
        dst = Path(item["output"])
        if not src.is_file():
            continue
        wav = decode_audio_bytes_mono(src.read_bytes(), target_sr=target_sr)
        if wav.size < max(1, target_sr // 10):
            continue
        if not np.isfinite(wav).all() or float(wav.std()) < 1e-5:
            continue
        raw_out_sr = item.get("output_sample_rate")
        out_rate = int(raw_out_sr) if raw_out_sr else target_sr
        valid_indices.append(idx)
        valid_clips.append({"audio": base64.b64encode(encode_pcm16_wav(wav, target_sr)).decode("ascii")})
        out_rates.append(out_rate)
        dst_paths.append(dst)

    if valid_clips:
        report(f"Denoising {len(valid_clips)} voice clip(s) with Inworld Voice Isolator (h3-serve)")
        body = _post_h3_serve_json(
            mgr,
            "/v1/audio/separate",
            {"model": layout.VOICE_ISOLATOR_REPO, "clips": valid_clips, "return_backing": False},
            label="Inworld Voice Isolator",
            timeout=runtime.generation_timeout,
        )
        reply_clips = list(body.get("clips") or ())
        for idx, dst, out_rate, entry in zip(valid_indices, dst_paths, out_rates, reply_clips):
            raw_wav = base64.b64decode(entry["vocals_wav_base64"])
            sr_in = int(entry.get("sample_rate") or target_sr)
            if out_rate != sr_in:
                samples_f32, decoded_sr = decode_riff_wav_bytes(raw_wav, default_sr=sr_in)
                resampled = resample_1d(samples_f32, decoded_sr, out_rate)
                raw_wav = encode_pcm16_wav(resampled, out_rate)
            _save_wav_bytes_atomic(dst, raw_wav)
            outputs[idx] = str(dst)

    return {"outputs": outputs}


def _detect_speech_spans_for_asr(
    runtime,
    samples: np.ndarray,
    audio_path: Path,
    *,
    duration: float,
    merge_gap: float,
    hf_token: str | None = None,
    report=None,
) -> list[tuple[float, float]]:
    try:
        from omnivad import OmniVAD
    except ImportError:
        reply = _run_worker_op(
            "detect_speech",
            {
                "audio": str(audio_path.resolve()),
                "merge_gap": float(merge_gap),
                "min_span_seconds": float(layout.MIN_SPAN_SECONDS),
            },
            runtime,
            free_gpu=None,
            hf_token=hf_token,
            report=report,
        )
        return [(float(s), float(e)) for s, e in (reply.get("spans") or ()) if float(e) > float(s)]

    if report is not None:
        report("Detecting speech with OmniVAD")
    vad = OmniVAD()
    try:
        result = vad.detect(
            samples,
            sample_rate=layout.ASR_RATE,
            chunk_seconds=600 if duration > 600 else 0,
            overlap_seconds=2.0,
        )
    finally:
        close = getattr(vad, "close", None)
        if close is not None:
            close()
    raw_spans = [
        (max(0.0, float(s)), min(duration, float(e)))
        for s, e in (result.get("timestamps") or ())
        if float(e) > float(s)
    ]
    merged = layout.merge_spans(raw_spans, max(0.0, float(merge_gap)))
    return [(s, e) for s, e in merged if e - s >= layout.MIN_SPAN_SECONDS]


def _ensure_qwen_asr_ready(mgr, runtime, *, free_gpu, hf_token: str | None = None, report=None) -> None:
    model_path = (
        Path(layout.ASR_ID)
        if mgr.settings.endpoint_url
        else _resolve_or_download_qwen_asr_weights(runtime, hf_token=hf_token, report=report)
    )
    mgr.ensure_model_ready(
        model_id=layout.ASR_ID,
        kind="qwen_asr",
        model_path=model_path,
        estimated_footprint_mib=ASR_FOOTPRINT_MIB,
        free_gpu=free_gpu,
        progress=report or (lambda _m: None),
        require_triton=False,
    )
    _record_h3_serve_model(runtime, layout.ASR_ID)


def _run_transcribe_via_h3_serve(
    payload: dict,
    runtime,
    *,
    free_gpu,
    hf_token: str | None = None,
    report=None,
) -> dict:
    """Execute `Qwen3-ASR-1.7B` (+ optional `Qwen3-ForcedAligner-0.6B`) transcription on unified `h3-serve`."""
    from h3_app.serve.client import shared_h3_serve

    report = report or (lambda _message: None)
    audio_path = Path(str(payload["audio"]))
    if not audio_path.is_file():
        raise H3Error(f"Audio file not found for transcription: {audio_path}")

    report("Loading audio for Qwen3 speech detection")
    samples, _sha = decode_audio_to_mono_16k(audio_path.read_bytes())
    duration = float(len(samples)) / float(layout.ASR_RATE)
    if samples.size == 0:
        return {"segments": [], "language": "", "spans": 0, "groups": []}

    spans = _detect_speech_spans_for_asr(
        runtime,
        samples,
        audio_path,
        duration=duration,
        merge_gap=float(payload.get("merge_gap", layout.VAD_MERGE_GAP)),
        hf_token=hf_token,
        report=report,
    )
    if not spans:
        return {"segments": [], "language": "", "spans": 0, "groups": []}

    want_aligner = bool(payload.get("aligner", True))
    requested_language = str(payload.get("language") or "").strip()
    resolved_language = layout.asr_language(requested_language)
    language = (resolved_language if resolved_language is not None else requested_language) or None

    mgr = shared_h3_serve(runtime)
    _ensure_qwen_asr_ready(mgr, runtime, free_gpu=free_gpu, hf_token=hf_token, report=report)

    span_entries: list[tuple[float, float, str, str, str]] = []
    languages: list[str] = []
    for first in range(0, len(spans), layout.ASR_BATCH):
        batch = spans[first : first + layout.ASR_BATCH]
        report(
            f"Transcribing speech chunks {first + 1}-{first + len(batch)} of {len(spans)} with Qwen3-ASR (h3-serve)"
        )
        batch_b64 = [
            base64.b64encode(
                encode_pcm16_wav(
                    samples[int(s * layout.ASR_RATE) : int(e * layout.ASR_RATE)],
                    layout.ASR_RATE,
                )
            ).decode("ascii")
            for s, e in batch
        ]
        asr_reply = _post_h3_serve_json(
            mgr,
            "/v1/audio/transcriptions",
            {
                "model": layout.ASR_ID,
                "clips": [{"audio": b64} for b64 in batch_b64],
                "language": language or "auto",
                "response_format": "verbose_json",
            },
            label="Qwen3-ASR transcription",
            timeout=runtime.generation_timeout,
        )
        for (start, end), b64, res in zip(batch, batch_b64, asr_reply.get("clips") or ()):
            text = str(res.get("text") or "").strip()
            if not text:
                continue
            det_lang = str(res.get("language") or "").strip()
            if det_lang:
                languages.append(det_lang.split(",")[0].strip())
            span_entries.append((start, end, text, det_lang or (language or ""), b64))

    aligned_by_idx: dict[int, list[dict]] = {}
    if want_aligner and span_entries:
        align_indices: list[int] = []
        align_clips: list[dict] = []
        for idx, (start, end, text, span_lang, b64) in enumerate(span_entries):
            al_lang = layout.alignment_language(span_lang)
            if al_lang is None:
                continue
            align_indices.append(idx)
            align_clips.append({
                "audio_base64": b64,
                "text": text,
                "language": al_lang,
                "duration": max(0.05, float(end - start)),
            })
        if align_clips:
            try:
                al_reply = _run_align_via_h3_serve(
                    "align_words",
                    {"clips": align_clips},
                    runtime,
                    free_gpu=free_gpu,
                    hf_token=hf_token,
                    report=report,
                )
                for idx, words in zip(align_indices, al_reply.get("words") or ()):
                    if isinstance(words, list) and words:
                        aligned_by_idx[idx] = words
            except Exception:
                pass

    segments: list[dict] = []
    groups: list[dict] = []
    for idx, (start, end, text, span_lang, _b64) in enumerate(span_entries):
        raw_words = aligned_by_idx.get(idx) or []
        items = [
            SimpleNamespace(text=w["text"], start_time=float(w["start"]), end_time=float(w["end"]))
            for w in raw_words
        ]
        parts = layout.lines_from_alignment(items, start, end, text)
        segments.extend(parts)
        if payload.get("word_details"):
            groups.append({
                "start": start,
                "end": end,
                "text": text,
                "language": span_lang,
                "lines": parts,
                "words": [
                    {
                        "text": str(w["text"]).strip(),
                        "start": start + float(w["start"]),
                        "end": min(end, start + float(w["end"])),
                    }
                    for w in raw_words
                    if str(w.get("text") or "").strip()
                    and min(end, start + float(w["end"])) > start + float(w["start"])
                ],
            })

    detected = max(set(languages), key=languages.count) if languages else ""
    return {"segments": segments, "language": detected, "spans": len(spans), "groups": groups}


def _run_transcribe_stems_via_h3_serve(
    payload: dict,
    runtime,
    *,
    free_gpu,
    hf_token: str | None = None,
    report=None,
) -> dict:
    """Execute `transcribe_stems` on isolated overlap stems via unified `h3-serve` (`Qwen3-ASR` + `ForcedAligner`)."""
    from h3_app.serve.client import shared_h3_serve

    report = report or (lambda _message: None)
    clips = list(payload.get("clips") or ())
    if not clips:
        return {"words": []}
    resolved = layout.alignment_language(payload.get("language"))
    if resolved is None:
        return {"words": [[] for _ in clips]}

    found: list[list[dict] | None] = [None] * len(clips)
    valid_indices: list[int] = []
    valid_b64: list[str] = []
    valid_durations: list[float] = []
    for idx, clip_path in enumerate(clips):
        try:
            p = Path(str(clip_path))
            samples, _sha = decode_audio_to_mono_16k(p.read_bytes())
            if samples.size == 0:
                found[idx] = []
                continue
            valid_indices.append(idx)
            valid_b64.append(base64.b64encode(encode_pcm16_wav(samples, layout.ASR_RATE)).decode("ascii"))
            valid_durations.append(float(samples.size) / float(layout.ASR_RATE))
        except Exception:
            found[idx] = None

    if not valid_indices:
        return {"words": found}

    mgr = shared_h3_serve(runtime)
    _ensure_qwen_asr_ready(mgr, runtime, free_gpu=free_gpu, hf_token=hf_token, report=report)
    report("Transcribing isolated overlap voices with Qwen3-ASR (h3-serve)")
    asr_reply = _post_h3_serve_json(
        mgr,
        "/v1/audio/transcriptions",
        {
            "model": layout.ASR_ID,
            "clips": [{"audio": b64} for b64 in valid_b64],
            "language": resolved or "auto",
            "response_format": "verbose_json",
        },
        label="Qwen3-ASR stem transcription",
        timeout=runtime.generation_timeout,
    )

    align_pos: list[int] = []
    align_clips: list[dict] = []
    for idx, b64, dur, res in zip(valid_indices, valid_b64, valid_durations, asr_reply.get("clips") or ()):
        txt = str(res.get("text") or "").strip()
        if not txt:
            found[idx] = []
            continue
        det_lang = resolved or layout.alignment_language(str(res.get("language") or "").split(",")[0].strip()) or ""
        align_pos.append(idx)
        align_clips.append({
            "audio_base64": b64,
            "text": txt,
            "language": det_lang,
            "duration": dur,
        })

    if align_clips:
        al_reply = _run_align_via_h3_serve(
            "align_words",
            {"clips": align_clips},
            runtime,
            free_gpu=free_gpu,
            hf_token=hf_token,
            report=report,
        )
        for idx, words in zip(align_pos, al_reply.get("words") or ()):
            found[idx] = list(words) if isinstance(words, list) else []

    return {"words": found}


def _resolve_or_download_sr_corrnet_weights(
    runtime,
    *,
    repo: str,
    revision: str,
    hf_token: str | None = None,
    report=None,
) -> Path:
    target = layout.models_root(models_dir(runtime)) / "sr_corrnet" / repo.replace("/", "--")
    marker = target / ".h3-complete"
    if marker.is_file() and (target / "config.yaml").is_file() and (target / "model.pt").is_file():
        return target
    target.mkdir(parents=True, exist_ok=True)
    if report is not None:
        report(f"Downloading SR-CorrNet ({repo}) (first use only)")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    from huggingface_hub import hf_hub_download

    for fname in ("config.yaml", "model.pt"):
        hf_hub_download(
            repo_id=repo,
            filename=fname,
            revision=revision,
            local_dir=str(target),
            token=hf_token or None,
        )
    marker.write_text(f"{repo}@{revision}\n", encoding="utf-8")
    return target


def _run_separate_overlap_via_h3_serve(
    payload: dict,
    runtime,
    *,
    free_gpu,
    hf_token: str | None = None,
    report=None,
) -> dict:
    """Execute `SR-CorrNet` overlapping-speaker separation on unified `h3-serve` (`POST /v1/audio/separate`)."""
    from h3_app.serve.client import shared_h3_serve

    report = report or (lambda _message: None)
    count = int(payload["speaker_count"])
    if count not in layout.OVERLAP_MODELS:
        raise H3Error(f"SR-CorrNet supports 2–4 overlapping speakers (got {count}).")
    repo, revision = layout.OVERLAP_MODELS[count]
    windows = [str(w) for w in (payload.get("windows") or ())]
    if not windows:
        return {"stems": []}

    mgr = shared_h3_serve(runtime)
    model_path = (
        Path(repo)
        if mgr.settings.endpoint_url
        else _resolve_or_download_sr_corrnet_weights(
            runtime, repo=repo, revision=revision, hf_token=hf_token, report=report
        )
    )
    mgr.ensure_model_ready(
        model_id=repo,
        kind="sr_corrnet",
        model_path=model_path,
        estimated_footprint_mib=SR_CORRNET_FOOTPRINT_MIB,
        free_gpu=free_gpu,
        progress=report,
        require_triton=False,
    )
    _record_h3_serve_model(runtime, repo)

    results: list[list[str] | None] = [None] * len(windows)
    valid_indices: list[int] = []
    valid_clips: list[dict] = []
    for idx, audio_str in enumerate(windows):
        src = Path(audio_str)
        if not src.is_file():
            continue
        valid_indices.append(idx)
        valid_clips.append({"audio": base64.b64encode(src.read_bytes()).decode("ascii")})

    if valid_clips:
        report(f"Isolating overlapping voices ({count} speakers) with SR-CorrNet (h3-serve)")
        body = _post_h3_serve_json(
            mgr,
            "/v1/audio/separate",
            {"model": repo, "clips": valid_clips, "speaker_count": count},
            label="SR-CorrNet overlap separation",
            timeout=runtime.generation_timeout,
        )
        reply_clips = list(body.get("clips") or ())
        for idx, entry in zip(valid_indices, reply_clips):
            raw_stems = list(entry.get("stems_wav_base64") or ())
            if len(raw_stems) != count:
                results[idx] = []
                continue
            src = Path(windows[idx])
            saved: list[str] = []
            for s_idx, b64 in enumerate(raw_stems):
                dst = src.with_suffix(f".stem{s_idx}.wav")
                _save_wav_bytes_atomic(dst, base64.b64decode(b64))
                saved.append(str(dst))
            results[idx] = saved

    return {"stems": results}


def _run_worker_op(
    op: str,
    payload: dict,
    runtime,
    *,
    free_gpu,
    hf_token: str | None = None,
    report=None,
) -> dict:
    """Send a DSP/separation request (`separate`, `detect_speech`) to `dub-tools-venv`."""
    from h3_app.gpu_runtime import persist_caches, register_local_gpu_worker
    from h3_app.jobs import JOBS

    register_local_gpu_worker("dub_tools", stop)
    report = report or (lambda _message: None)
    JOBS.add_gpu_claim_hook(release_for_job)
    with _SLOT.lock:
        logs = log_dir(runtime)
        if _SLOT.running() is None:
            python = prepare(runtime, logs / f"setup_{time.strftime('%Y%m%d-%H%M%S')}.log", report=report)
            models = models_dir(runtime)
            env = {
                "HF_HOME": str(layout.models_root(models) / "hf"),
                "HF_XET_HIGH_PERFORMANCE": "1",
                **({"HF_TOKEN": hf_token} if hf_token else {}),
            }
            _SLOT.worker = ResidentWorker(
                python,
                WORKER,
                models,
                logs / f"worker_{time.strftime('%Y%m%d-%H%M%S')}.log",
                env=env,
                label=LABEL,
            )
        worker = _SLOT.worker

        def make_room_and_request():
            if LOAD_HEADROOM_MIB.get(op, 0) > 0:
                report("Making GPU room for dubbing tools")
                _make_room(op, worker, free_gpu, payload)
            step = {
                "separate": "Separating vocals from the background",
                "separate_overlap": "Isolating overlapping voices with SR-CorrNet",
                "detect_speech": "Detecting speech turns with OmniVAD",
            }.get(op, op)
            report(step)
            print(f"[{LABEL}] {step}; worker log: {worker.log_path}", flush=True)

            def worker_progress(message):
                print(f"[{LABEL}] {message}", flush=True)
                report(message)

            return worker.request({"op": op, **payload}, runtime.generation_timeout, report=worker_progress)

        reply = _SLOT.reaping(worker, make_room_and_request)
    persist_caches()
    return reply


def run(
    op: str,
    payload: dict,
    runtime,
    *,
    free_gpu,
    hf_token: str | None = None,
    report=None,
) -> dict:
    """Execute a dubbing tools request via unified `h3-serve` or the lightweight `dub-tools-venv` DSP worker."""
    if not os.getenv("H3_SERVE_URL", "").strip() and not supports_local_gpu("dub_tools"):
        raise H3Error(CPU_ONLY_MESSAGE)

    if op == "translate":
        return _run_translate_via_h3_serve(
            payload, runtime, free_gpu=free_gpu, hf_token=hf_token, report=report
        )
    if op in {"align_words", "align_lines"}:
        return _run_align_via_h3_serve(
            op, payload, runtime, free_gpu=free_gpu, hf_token=hf_token, report=report
        )
    if op == "isolate_voice" or (op == "separate" and payload.get("model") == layout.VOICE_ISOLATOR_MODEL):
        return _run_voice_isolator_via_h3_serve(
            op, payload, runtime, free_gpu=free_gpu, hf_token=hf_token, report=report
        )
    if op == "separate_overlap":
        return _run_separate_overlap_via_h3_serve(
            payload, runtime, free_gpu=free_gpu, hf_token=hf_token, report=report
        )
    if op == "transcribe":
        return _run_transcribe_via_h3_serve(
            payload, runtime, free_gpu=free_gpu, hf_token=hf_token, report=report
        )
    if op == "transcribe_stems":
        return _run_transcribe_stems_via_h3_serve(
            payload, runtime, free_gpu=free_gpu, hf_token=hf_token, report=report
        )
    return _run_worker_op(
        op, payload, runtime, free_gpu=free_gpu, hf_token=hf_token, report=report
    )
