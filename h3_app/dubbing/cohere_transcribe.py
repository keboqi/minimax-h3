"""Cohere Transcribe 2.0 (`CohereLabs/cohere-transcribe-2.0`) client backed by unified `h3-serve`."""

from __future__ import annotations

import base64
import os
from pathlib import Path
import threading
from typing import Any, Callable

import numpy as np

from h3_app.errors import H3Error
from h3_app.serve.audio_io import decode_audio_to_mono_16k, encode_pcm16_wav
from h3_app.workers.resident import RequestFailed
from h3_gpu import CPU_ONLY_MESSAGE, supports_local_gpu

from . import cohere_transcribe_worker as layout, segments as segment_tools, tools

LABEL = "Cohere Transcribe 2.0"
FAMILY = "cohere_transcribe"
MODEL_REPO = layout.MODEL_ID
LANGUAGES = layout.LANGUAGES
TRANSCRIPT_MODES = layout.TRANSCRIPT_MODES
DEFAULT_TRANSCRIPT_MODE = layout.DEFAULT_TRANSCRIPT_MODE
LOAD_HEADROOM_MIB = 6.0 * 1024.0

_STATE_LOCK = threading.Lock()
_LOADED_MODELS: set[str] = set()
_LAST_RUNTIME = None


def log_dir(runtime) -> Path:
    path = Path(os.getenv("H3_COHERE_TRANSCRIBE_LOG_DIR") or runtime.output_dir / "cohere_transcribe")
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir(runtime) -> Path:
    return (runtime.comfy_dir / "models").resolve()


def loaded_models() -> set[str]:
    with _STATE_LOCK:
        return set(_LOADED_MODELS)


def stop() -> bool:
    """Sleep the Cohere Transcribe 2.0 runner in `h3-serve` so its VRAM is reclaimed."""
    from h3_app.serve.client import shared_h3_serve

    with _STATE_LOCK:
        active = list(_LOADED_MODELS)
        rt = _LAST_RUNTIME
        _LOADED_MODELS.clear()
    if not active or rt is None:
        return False
    mgr = shared_h3_serve(rt)
    slept = False
    for mid in active:
        slept = mgr.sleep_model(mid) or slept
    return slept


def release_for_job(family: str) -> None:
    """Other GPU job families reclaim VRAM by sleeping the Cohere Transcribe 2.0 runner."""
    if family not in {FAMILY, tools.FAMILY_ANALYZE, "podcast_align"}:
        stop()


def ensure_weights(
    runtime,
    *,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> Path:
    models = models_dir(runtime)
    root = layout.bundle_dir(models)
    if layout.weights_ready(models):
        return root
    if report is not None:
        report(f"Downloading {LABEL} weights…")
    token = hf_token
    if not token:
        from h3_models import resolve_hf_token

        token = resolve_hf_token()
    prev_env = {k: os.environ.get(k) for k in ("HF_TOKEN", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    try:
        if token:
            os.environ["HF_TOKEN"] = token
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        layout.download(str(models))
    finally:
        for k, prev in prev_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
    from h3_app.gpu_runtime import persist_caches

    persist_caches()
    return root


def resolve_language(language: str | None) -> str | None:
    """Resolve ``language`` to a Cohere ISO code or ``None`` (auto-detect); raise H3Error if unsupported."""
    code, supported = layout.resolve_language(language)
    if not supported:
        names = ", ".join(sorted(LANGUAGES.values()))
        raise H3Error(
            f"Cohere Transcribe 2.0 does not support language {str(language).strip()!r}. "
            f"Choose Auto-detect or one of its 14 languages: {names}."
        )
    return code


def normalize_transcript_mode(mode: str | None) -> str:
    try:
        return layout.normalize_transcript_mode(mode)
    except ValueError as exc:
        raise H3Error(str(exc)) from exc


def _detect_speech_spans(
    runtime,
    samples: np.ndarray,
    audio_path: Path,
    *,
    duration: float,
    merge_gap: float,
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> list[tuple[float, float]]:
    try:
        from omnivad import OmniVAD
    except ImportError:
        reply = tools.run(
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
        report("Detecting speech turns with OmniVAD")
    vad = OmniVAD()
    try:
        result = vad.detect(
            samples,
            sample_rate=layout.SAMPLE_RATE,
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


def _shift_words(words: list[dict[str, Any]], offset: float, limit: float) -> list[dict[str, Any]]:
    shifted: list[dict[str, Any]] = []
    for w in words or ():
        if not isinstance(w, dict):
            continue
        txt = str(w.get("text") or "").strip()
        if not txt:
            continue
        st = round(min(limit, max(0.0, float(w["start"]) + offset)), 3)
        en = round(min(limit, max(st, float(w["end"]) + offset)), 3)
        shifted.append({"text": txt, "start": st, "end": en})
    return shifted


def _assemble_transcript_from_clip_results(
    spans: list[tuple[float, float]],
    clip_results: list[dict[str, Any]],
    *,
    lang_code: str | None,
    use_vad: bool,
    duration: float,
) -> dict[str, Any]:
    lang_name = LANGUAGES.get(lang_code, "") if lang_code else ""
    all_texts: list[str] = []
    segments: list[dict[str, Any]] = []
    all_words: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []

    for (span_start, span_end), entry in zip(spans, clip_results):
        span_text = str(entry.get("text") or "").strip()
        if not span_text:
            continue
        all_texts.append(span_text)
        raw_chunks = list(entry.get("chunks") or ())

        if not use_vad and len(raw_chunks) > 1:
            for ch in raw_chunks:
                c_text = str(ch.get("text") or "").strip()
                if not c_text:
                    continue
                c_start = round(float(span_start) + float(ch.get("start") or 0.0), 3)
                c_end = round(min(float(span_end), float(span_start) + float(ch.get("end") or 0.0)), 3)
                c_words = _shift_words(list(ch.get("words") or ()), float(span_start), c_end)
                c_lines = (
                    layout.words_to_segments(c_words)
                    if c_words
                    else layout.proportional_lines(c_start, c_end, c_text)
                )
                segments.extend(c_lines)
                all_words.extend(c_words)
                groups.append({
                    "start": c_start,
                    "end": c_end,
                    "text": c_text,
                    "language": lang_name,
                    "lines": c_lines,
                    "words": c_words,
                })
            continue

        span_words: list[dict[str, Any]] = []
        pending_words: list[dict[str, Any]] = []
        span_lines: list[dict[str, Any]] = []
        if raw_chunks:
            for ch in raw_chunks:
                c_text = str(ch.get("text") or "").strip()
                c_start = float(span_start) + float(ch.get("start") or 0.0)
                c_end = min(float(span_end), float(span_start) + float(ch.get("end") or 0.0))
                c_words = _shift_words(list(ch.get("words") or ()), float(span_start), c_end)
                if c_words:
                    span_words.extend(c_words)
                    pending_words.extend(c_words)
                elif c_text:
                    if pending_words:
                        span_lines.extend(layout.words_to_segments(pending_words))
                        pending_words = []
                    span_lines.extend(layout.proportional_lines(c_start, c_end, c_text))
            if pending_words:
                span_lines.extend(layout.words_to_segments(pending_words))
        else:
            span_words = _shift_words(list(entry.get("words") or ()), float(span_start), float(span_end))
            if span_words:
                span_lines.extend(layout.words_to_segments(span_words))

        if not span_lines:
            span_lines = layout.proportional_lines(span_start, span_end, span_text)
        segments.extend(span_lines)
        all_words.extend(span_words)
        groups.append({
            "start": round(float(span_start), 3),
            "end": round(float(span_end), 3),
            "text": span_text,
            "language": lang_name,
            "lines": span_lines,
            "words": span_words,
        })

    full_text = layout.join_chunk_texts(all_texts, lang_code)
    detected_language = lang_name or layout.infer_language_from_text(full_text)
    if detected_language:
        for group in groups:
            if not group.get("language"):
                group["language"] = detected_language
    if not segments and full_text:
        segments = layout.proportional_lines(0.0, duration, full_text)

    return {
        "text": full_text,
        "language": detected_language,
        "segments": segments,
        "words": all_words,
        "groups": groups,
        "spans": len(spans),
    }


def transcribe(
    runtime,
    audio: str | Path,
    *,
    language: str | None = "",
    align_words: bool = True,
    transcript_mode: str = DEFAULT_TRANSCRIPT_MODE,
    use_vad: bool = True,
    merge_gap: float = layout.VAD_MERGE_GAP,
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Transcribe ``audio`` with Cohere Transcribe 2.0 (+ OmniVAD and 10 ms native word timestamps via `h3-serve`)."""
    global _LAST_RUNTIME
    from h3_app.gpu_runtime import persist_caches, register_local_gpu_worker
    from h3_app.jobs import JOBS
    from h3_app.serve.client import shared_h3_serve

    src = Path(audio)
    if not src.is_file():
        raise H3Error(f"Audio file not found: {src}")
    lang_code = resolve_language(language)
    mode = normalize_transcript_mode(transcript_mode)
    if not os.getenv("H3_SERVE_URL", "").strip() and not supports_local_gpu("cohere_transcribe"):
        raise H3Error(CPU_ONLY_MESSAGE)

    progress = report or (lambda _m: None)
    progress("Loading audio for Cohere Transcribe 2.0")
    samples, _sha = decode_audio_to_mono_16k(src.read_bytes())
    duration = float(len(samples)) / float(layout.SAMPLE_RATE)
    lang_name = LANGUAGES.get(lang_code, "") if lang_code else ""
    if len(samples) == 0:
        return {"text": "", "language": lang_name, "segments": [], "words": [], "groups": [], "spans": 0}

    if use_vad:
        spans = _detect_speech_spans(
            runtime,
            samples,
            src,
            duration=duration,
            merge_gap=float(merge_gap),
            hf_token=hf_token,
            report=report,
        )
        if not spans:
            return {"text": "", "language": lang_name, "segments": [], "words": [], "groups": [], "spans": 0}
    else:
        spans = [(0.0, duration)]

    mgr = shared_h3_serve(runtime)
    if not mgr.settings.endpoint_url:
        root = ensure_weights(runtime, hf_token=hf_token, report=report)
        register_local_gpu_worker(FAMILY, stop)
        JOBS.add_gpu_claim_hook(release_for_job)
    else:
        root = Path(MODEL_REPO)

    mgr.ensure_model_ready(
        model_id=MODEL_REPO,
        kind="cohere_transcribe",
        model_path=root,
        estimated_footprint_mib=LOAD_HEADROOM_MIB,
        free_gpu=free_gpu,
        progress=progress,
        require_triton=False,
    )
    with _STATE_LOCK:
        _LAST_RUNTIME = runtime
        _LOADED_MODELS.add(MODEL_REPO)

    batch_size = layout.BATCH_SIZE
    clip_results: list[dict[str, Any]] = []
    for w0 in range(0, len(spans), batch_size):
        window = spans[w0 : w0 + batch_size]
        if use_vad:
            progress(
                f"Transcribing speech turns {w0 + 1}-{w0 + len(window)} of {len(spans)} with Cohere Transcribe 2.0"
                + (" (10 ms word timing)" if align_words else "")
            )
        else:
            progress(
                "Transcribing audio with Cohere Transcribe 2.0"
                + (" (10 ms word timing)" if align_words else "")
            )
        http_clips = [
            {
                "audio": base64.b64encode(
                    encode_pcm16_wav(
                        samples[int(s * layout.SAMPLE_RATE) : int(e * layout.SAMPLE_RATE)],
                        layout.SAMPLE_RATE,
                    )
                ).decode("ascii"),
                "align_words": bool(align_words),
            }
            for s, e in window
        ]
        resp = mgr.post_json(
            "/v1/audio/transcriptions",
            {
                "model": MODEL_REPO,
                "clips": http_clips,
                "language": lang_code or "auto",
                "transcript_mode": mode,
                "align_words": bool(align_words),
                "response_format": "verbose_json",
            },
            timeout=runtime.generation_timeout,
        )
        if int(resp.status_code) >= 400:
            raise H3Error(f"h3-serve Cohere Transcribe 2.0 failed (HTTP {resp.status_code}): {resp.text[:400]}")
        clip_results.extend(list(resp.json().get("clips") or ()))

    persist_caches()
    return _assemble_transcript_from_clip_results(
        spans,
        clip_results,
        lang_code=lang_code,
        use_vad=use_vad,
        duration=duration,
    )


def transcribe_for_dubbing(
    runtime,
    audio: str | Path,
    *,
    language: str | None = "",
    transcript_mode: str = DEFAULT_TRANSCRIPT_MODE,
    use_vad: bool = True,
    merge_gap: float = layout.VAD_MERGE_GAP,
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Transcribe ``audio`` into a Dubbing transcript dict with OmniVAD groups and native 10 ms words."""
    reply = transcribe(
        runtime,
        audio,
        language=language,
        align_words=True,
        transcript_mode=transcript_mode,
        use_vad=use_vad,
        merge_gap=merge_gap,
        free_gpu=free_gpu,
        hf_token=hf_token,
        report=report,
    )
    raw_segments = list(reply.get("segments") or [])
    if not raw_segments:
        raise H3Error("No speech was found in this source.")
    segments = segment_tools.normalize(
        {"start": seg["start"], "end": seg["end"], "source": seg["text"]}
        for seg in raw_segments
    )
    if not segments:
        raise H3Error("No speech was found in this source.")
    words = [
        {
            "text": str(w["text"]),
            "start": float(w["start"]),
            "end": float(w["end"]),
            "speaker": segment_tools.DEFAULT_SPEAKER,
        }
        for w in (reply.get("words") or [])
        if isinstance(w, dict) and str(w.get("text") or "").strip()
    ]
    return {
        "segments": segments,
        "words": words,
        "groups": list(reply.get("groups") or []),
        "speakers": {segment_tools.DEFAULT_SPEAKER: "Single voice (Cohere Transcribe 2.0)"},
        "language": str(reply.get("language") or ""),
    }


__all__ = [
    "DEFAULT_TRANSCRIPT_MODE",
    "FAMILY",
    "LABEL",
    "LANGUAGES",
    "MODEL_REPO",
    "RequestFailed",
    "TRANSCRIPT_MODES",
    "ensure_weights",
    "loaded_models",
    "log_dir",
    "models_dir",
    "normalize_transcript_mode",
    "release_for_job",
    "resolve_language",
    "stop",
    "transcribe",
    "transcribe_for_dubbing",
]
