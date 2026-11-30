"""Unified Transcribe, Diarization & Vocal Isolation service (`h3_app/audio/transcribe.py`).

Consolidates ASR calls across `/audio/#transcribe`, Soundstage Cast reference auto-transcription,
Storyboard subtitle transcription, Remake source inspection, and Dubbing analysis onto shared checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Any, Callable

from h3_app.dubbing import tools as dub_tools
from h3_app.errors import H3Error

from . import pcm

ASR_QWEN3 = "qwen3_asr"
ASR_MOSS_DIARIZE = "moss_diarize"
ASR_NEMOTRON = "nemotron_asr"

ASR_ENGINE_CHOICES: tuple[tuple[str, str], ...] = (
    ("Qwen3-ASR 1.7B + OmniVAD (fast)", ASR_QWEN3),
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


def transcribe_audio(
    source_path: str | Path,
    runtime,
    *,
    engine: str = ASR_QWEN3,
    language: str = "",
    align_words: bool = True,
    stem_separation: str = "off",
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    report: Callable[[str], None] | None = None,
) -> TranscriptionResult:
    """Transcribe speech (with optional vocal isolation, speaker diarization, and word timing)."""
    src = Path(source_path)
    if not src.is_file():
        raise H3Error(f"Audio or video file not found: {src}")

    vocals_out: Path | None = None
    bg_out: Path | None = None
    lang_arg = "" if str(language or "").strip().lower() in {"", "auto", "auto-detect"} else str(language).strip()

    with tempfile.TemporaryDirectory(prefix="unified-asr-") as tmp:
        tmp_dir = Path(tmp)
        mono_16k = pcm.extract_mono_wav(src, tmp_dir / "source_16k.wav", sample_rate=16000)
        asr_input = mono_16k

        if stem_separation and stem_separation.lower() != "off":
            if report:
                report(f"Separating vocals ({stem_separation})")
            stems_dir = Path(runtime.output_dir) / "audio" / "stems"
            stems_dir.mkdir(parents=True, exist_ok=True)
            sep_reply = dub_tools.run(
                "separate",
                {
                    "audio": str(src),
                    "output_dir": str(stems_dir),
                    "quality": stem_separation,
                },
                runtime,
                free_gpu=free_gpu,
                hf_token=hf_token,
                report=report,
            )
            if sep_reply.get("vocals") and Path(sep_reply["vocals"]).is_file():
                vocals_out = Path(sep_reply["vocals"])
                asr_input = vocals_out
            if sep_reply.get("background") and Path(sep_reply["background"]).is_file():
                bg_out = Path(sep_reply["background"])

        if engine == ASR_NEMOTRON:
            from h3_app.dubbing import nemotron

            if report:
                report("Transcribing overlapping speakers with Nemotron 3.5 30B")
            nem_reply = nemotron.transcribe(
                asr_input,
                runtime,
                free_gpu=free_gpu,
                hf_token=hf_token,
                report=report or (lambda _m: None),
            )
            segments = list(nem_reply.get("segments") or [])
            words = [w for seg in segments for w in (seg.get("words") or [])]
            full_text = "\n".join(
                f"{seg.get('speaker', 'Speaker')}: {seg.get('text', '')}".strip(": ")
                for seg in segments
                if seg.get("text")
            )
            return TranscriptionResult(
                text=full_text,
                language=str(nem_reply.get("language") or lang_arg or ""),
                segments=segments,
                words=words,
                engine=ASR_NEMOTRON,
                vocals_path=vocals_out,
                background_path=bg_out,
            )

        if engine == ASR_MOSS_DIARIZE:
            from h3_app.dubbing import moss

            if report:
                report("Transcribing & diarizing speakers with MOSS")
            moss_reply = moss.transcribe(
                asr_input,
                runtime,
                language=lang_arg or None,
                free_gpu=free_gpu,
                hf_token=hf_token,
                report=report or (lambda _m: None),
            )
            segments = list(moss_reply.get("segments") or [])
            words = [w for seg in segments for w in (seg.get("words") or [])]
            full_text = "\n".join(
                f"{seg.get('speaker', 'Speaker')}: {seg.get('text', '')}".strip(": ")
                for seg in segments
                if seg.get("text")
            )
            return TranscriptionResult(
                text=full_text,
                language=str(moss_reply.get("language") or lang_arg or ""),
                segments=segments,
                words=words,
                engine=ASR_MOSS_DIARIZE,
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
