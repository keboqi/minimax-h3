"""Unified Transcribe, Diarization & Vocal Isolation service (`h3_app/audio/transcribe.py`).

Consolidates ASR calls across `/audio/#transcribe`, Soundstage Cast reference auto-transcription,
Storyboard subtitle transcription, Remake source inspection, and Dubbing analysis onto shared checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
import uuid
import wave
from typing import Any, Callable

from h3_app.dubbing import tools as dub_tools
from h3_app.errors import H3Error

from . import pcm

ASR_QWEN3 = "qwen3_asr"
ASR_COHERE = "cohere_transcribe"
ASR_MOSS_DIARIZE = "moss_diarize"
ASR_NEMOTRON = "nemotron_asr"

ASR_ENGINE_CHOICES: tuple[tuple[str, str], ...] = (
    ("Qwen3-ASR 1.7B + OmniVAD (fast)", ASR_QWEN3),
    ("Cohere Transcribe 2.0 + OmniVAD (14 langs · 10ms timing)", ASR_COHERE),
    ("MOSS-Transcribe-Diarize (speaker-aware, up to 90m)", ASR_MOSS_DIARIZE),
    ("Nemotron 3.5 Transcribe 30B (overlapping speakers)", ASR_NEMOTRON),
)

STEM_MODES: tuple[tuple[str, str], ...] = (
    ("Off (raw audio)", "off"),
    ("Fast (UVR-MDX-NET)", "Fast (UVR-MDX-NET)"),
    ("Balanced (BS-Roformer)", "Balanced (BS-Roformer)"),
    ("Quality (Mel-Band-Roformer)", "Quality (Mel-Band-Roformer)"),
)


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: str
    segments: list[dict[str, Any]]
    words: list[dict[str, Any]]
    engine: str
    vocals_path: Path | None = None
    background_path: Path | None = None


def _refine_cohere_groups(
    audio_path: Path,
    groups: list[dict[str, Any]],
    runtime,
    *,
    duration: float,
    report: Callable[[str], None],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Optionally refine Cohere word/line boundaries with Desert Ant Align; return None to keep originals."""
    if not groups or duration <= 0.0:
        return None
    from h3_app.dubbing import refinement, tools_worker

    try:
        refinement.check_runtime()
        prepared = []
        for group in groups:
            prepared.append({
                **group,
                "language_code": refinement.language_code(group.get("language")),
            })
        if not any(g["language_code"] and g.get("words") for g in prepared):
            return None
        root = tools_worker.models_root(dub_tools.models_dir(runtime))
        timeout = float(getattr(runtime, "generation_timeout", 600))
        results = refinement.refine(audio_path, prepared, root, timeout=timeout, report=report)
        if not isinstance(results, list) or len(results) != len(prepared):
            return None
    except (H3Error, OSError, ValueError):
        return None

    refined_segments: list[dict[str, Any]] = []
    refined_words: list[dict[str, Any]] = []
    for group, result in zip(prepared, results):
        try:
            parts, evidence = refinement.apply_group(group, result, duration)
            refined_segments.extend(parts)
            refined_words.extend(evidence.get("words") or group.get("words") or [])
        except (ValueError, KeyError, TypeError):
            refined_segments.extend(group.get("lines") or [])
            refined_words.extend(group.get("words") or [])
    return refined_segments, refined_words


def transcribe_audio(
    source_path: str | Path,
    runtime,
    *,
    engine: str = ASR_QWEN3,
    language: str = "",
    align_words: bool = True,
    transcript_mode: str = "verbatim",
    use_vad: bool = True,
    merge_gap: float = 0.35,
    refine_boundaries: bool = True,
    stem_separation: str = "off",
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> TranscriptionResult:
    """Transcribe speech (with optional vocal isolation, speaker diarization, and word timing)."""
    src = Path(source_path)
    if not src.is_file():
        raise H3Error(f"Audio or video file not found: {src}")

    report = report or (lambda _message: None)
    vocals_out: Path | None = None
    bg_out: Path | None = None
    raw_lang = str(language or "").strip()
    resolved_lang = dub_tools.layout.asr_language(raw_lang)
    lang_arg = resolved_lang if resolved_lang is not None else raw_lang
    if engine == ASR_COHERE:
        from h3_app.dubbing import cohere_transcribe

        cohere_transcribe.resolve_language(raw_lang)
        cohere_transcribe.normalize_transcript_mode(transcript_mode)

    with tempfile.TemporaryDirectory(prefix="unified-asr-") as tmp:
        tmp_dir = Path(tmp)
        mono_16k = pcm.extract_mono_wav(src, tmp_dir / "source_16k.wav", sample_rate=16000)
        asr_input = mono_16k

        if stem_separation and stem_separation.lower() != "off":
            report(f"Separating vocals ({stem_separation})")
            stems_dir = Path(runtime.output_dir) / "audio" / "stems" / uuid.uuid4().hex
            stems_dir.mkdir(parents=True, exist_ok=True)
            sep_reply = dub_tools.run(
                "separate",
                {
                    "input": str(src),
                    "output_dir": str(stems_dir),
                    "model": stem_separation,
                },
                runtime,
                free_gpu=free_gpu,
                hf_token=hf_token,
                report=report,
            )
            if sep_reply.get("vocals") and Path(sep_reply["vocals"]).is_file():
                vocals_out = Path(sep_reply["vocals"])
                asr_input = pcm.extract_mono_wav(vocals_out, tmp_dir / "vocals_16k.wav", sample_rate=16000)
            if sep_reply.get("backing") and Path(sep_reply["backing"]).is_file():
                bg_out = Path(sep_reply["backing"])

        if engine in {ASR_NEMOTRON, ASR_MOSS_DIARIZE}:
            from h3_app.dubbing import moss, nemotron

            with wave.open(str(asr_input), "rb") as source:
                duration = source.getnframes() / source.getframerate()
            if engine == ASR_NEMOTRON:
                report("Transcribing overlapping speakers with Nemotron 3.5 30B")
                reply = nemotron.transcribe(
                    runtime, asr_input, duration=duration, free_gpu=free_gpu, hf_token=hf_token, report=report,
                )
                segments = [{**segment, "text": segment["source"]} for segment in reply["segments"]]
                words = reply["words"] if align_words else []
            else:
                report("Transcribing & diarizing speakers with MOSS")
                segments = moss.transcribe(
                    runtime, asr_input, duration=duration, free_gpu=free_gpu, hf_token=hf_token, report=report,
                )
                words = []
            full_text = "\n".join(
                f"{seg.get('speaker', 'Speaker')}: {seg['text']}" for seg in segments if seg.get("text")
            )
            return TranscriptionResult(full_text, "", segments, words, engine, vocals_out, bg_out)

        if engine == ASR_COHERE:
            from h3_app.dubbing import cohere_transcribe

            report("Transcribing speech with Cohere Transcribe 2.0")
            reply = cohere_transcribe.transcribe(
                runtime,
                asr_input,
                language=raw_lang,
                align_words=bool(align_words),
                transcript_mode=transcript_mode,
                use_vad=bool(use_vad),
                merge_gap=float(merge_gap),
                free_gpu=free_gpu,
                hf_token=hf_token,
                report=report,
            )
            segments = list(reply.get("segments") or [])
            words = list(reply.get("words") or []) if align_words else []
            groups = list(reply.get("groups") or [])
            if align_words and refine_boundaries and groups:
                with wave.open(str(asr_input), "rb") as source:
                    duration = source.getnframes() / source.getframerate()
                refined = _refine_cohere_groups(asr_input, groups, runtime, duration=duration, report=report)
                if refined is not None:
                    segments, words = refined
            full_text = str(reply.get("text") or "").strip() or " ".join(
                str(seg.get("text") or "").strip() for seg in segments if seg.get("text")
            ).strip()
            return TranscriptionResult(
                text=full_text,
                language=str(reply.get("language") or raw_lang or ""),
                segments=segments,
                words=words,
                engine=ASR_COHERE,
                vocals_path=vocals_out,
                background_path=bg_out,
            )

        # Default: Qwen3-ASR 1.7B + OmniVAD (+ Qwen3-ForcedAligner when align_words=True)
        reply = dub_tools.run(
            "transcribe",
            {
                "audio": str(asr_input),
                "language": lang_arg or None,
                "aligner": bool(align_words),
                "word_details": bool(align_words),
            },
            runtime,
            free_gpu=free_gpu,
            hf_token=hf_token,
            report=report,
        )
        segments = list(reply.get("segments") or [])
        groups = list(reply.get("groups") or [])
        words = [w for grp in groups for w in (grp.get("words") or [])]
        full_text = " ".join(str(seg.get("text") or "").strip() for seg in segments if seg.get("text")).strip()
        return TranscriptionResult(
            text=full_text,
            language=str(reply.get("language") or lang_arg or ""),
            segments=segments,
            words=words,
            engine=ASR_QWEN3,
            vocals_path=vocals_out,
            background_path=bg_out,
        )


def transcribe_reference_clip(
    audio_path: str | Path,
    runtime,
    *,
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> str:
    """Fast verbatim reference clip transcription using the shared Qwen3-ASR worker."""
    result = transcribe_audio(
        audio_path,
        runtime,
        engine=ASR_QWEN3,
        align_words=False,
        free_gpu=free_gpu,
        hf_token=hf_token,
        report=report,
    )
    if not result.text.strip():
        raise H3Error("No speech was detected in the reference audio clip.")
    return result.text.strip()
