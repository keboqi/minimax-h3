"""Cohere Transcribe 2.0 (`CohereLabs/cohere-transcribe-2.0`) isolated resident worker manager."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from h3_app.errors import H3Error
from h3_app.workers.managed import RequestFailed, SingleBundleWorker, SingleBundleWorkerSpec
from h3_requirements import (
    COHERE_TRANSCRIBE_READY_MARKER as READY_MARKER,
    cohere_transcribe_fingerprint as fingerprint,
    cohere_transcribe_install_commands as install_commands,
)

from . import cohere_transcribe_worker as layout, segments as segment_tools, tools

LABEL = "Cohere Transcribe 2.0"
FAMILY = "cohere_transcribe"
MODEL_REPO = layout.MODEL_ID
LANGUAGES = layout.LANGUAGES
TRANSCRIPT_MODES = layout.TRANSCRIPT_MODES
DEFAULT_TRANSCRIPT_MODE = layout.DEFAULT_TRANSCRIPT_MODE
# ~4.3 GB BF16 weights plus encoder/decoder working room.
LOAD_HEADROOM_MIB = 7 * 1024
WORKER = Path(__file__).with_name("cohere_transcribe_worker.py")


class _CohereBundleWorker(SingleBundleWorker):
    def make_room(self, free_gpu) -> None:
        from h3_app import audio_tools, gpu_runtime

        def short() -> bool:
            memory = gpu_runtime.gpu_memory()
            return memory is not None and memory[0] < self.spec.load_headroom_mib

        if not short():
            return
        tools.stop()
        from . import diarization

        diarization.stop()
        if not short():
            return
        audio_tools.stop()
        super().make_room(free_gpu)


_MANAGER = _CohereBundleWorker(
    SingleBundleWorkerSpec(
        family=FAMILY,
        name="Cohere Transcribe 2.0",
        label=LABEL,
        worker_script=WORKER,
        venv_env_var="H3_COHERE_TRANSCRIBE_VENV",
        fallback_venv_env_var="H3_DIARIZATION_VENV",
        default_venv_dirname="diarization-venv",
        log_env_var="H3_COHERE_TRANSCRIBE_LOG_DIR",
        default_log_dirname="cohere_transcribe",
        load_headroom_mib=LOAD_HEADROOM_MIB,
        ready_marker=READY_MARKER,
        fingerprint=fingerprint,
        install_commands=install_commands,
        weights_ready=layout.weights_ready,
        setup_timeout=2400,
        local_gpu_capability="cohere_transcribe",
    )
)

ResidentWorker = _MANAGER.worker_cls
log_dir = _MANAGER.log_dir
models_dir = _MANAGER.models_dir
prepare = _MANAGER.prepare
ensure_weights = _MANAGER.ensure_weights
loaded_models = _MANAGER.loaded_models


def stop() -> bool:
    """Exit the resident worker; process exit returns all of its VRAM. True if one was running."""
    return _MANAGER.stop()


def release_for_job(family: str) -> None:
    """Other GPU job families reclaim VRAM by stopping the worker."""
    if family not in {FAMILY, tools.FAMILY_ANALYZE, "podcast_align"}:
        stop()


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
    """Transcribe ``audio`` with Cohere Transcribe 2.0 (+ OmniVAD and 10 ms native word timestamps)."""
    src = Path(audio)
    if not src.is_file():
        raise H3Error(f"Audio file not found: {src}")
    lang_code = resolve_language(language)
    mode = normalize_transcript_mode(transcript_mode)
    return _MANAGER.run_request(
        {
            "op": "transcribe",
            "audio": str(src.resolve()),
            "language": lang_code,
            "align_words": bool(align_words),
            "transcript_mode": mode,
            "use_vad": bool(use_vad),
            "merge_gap": float(merge_gap),
        },
        runtime=runtime,
        free_gpu=free_gpu,
        release_hook=release_for_job,
        hf_token=hf_token,
        report=report,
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
    "ResidentWorker",
    "TRANSCRIPT_MODES",
    "loaded_models",
    "normalize_transcript_mode",
    "release_for_job",
    "resolve_language",
    "stop",
    "transcribe",
    "transcribe_for_dubbing",
]
