"""Unified Voice Design service supporting Breeze-TTS-2, Qwen3-TTS VoiceDesign, and Drama 3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import secrets
from typing import Callable
import uuid

from h3_app import voice_design as qwen_vd
from h3_app.drama3 import voice_design as drama3_vd
from h3_app.errors import H3Error

from . import pcm
from .breeze_tags import detect_speech_language, strip_breeze_tags
from .tts import BreezeLineSpeaker

ENGINE_BREEZE = "Breeze-TTS-2"
ENGINE_QWEN = drama3_vd.ENGINE_QWEN
ENGINE_DRAMA3 = drama3_vd.ENGINE_DRAMA3
UNIFIED_VOICE_DESIGN_ENGINES: tuple[str, ...] = (ENGINE_BREEZE, ENGINE_QWEN, ENGINE_DRAMA3)


@dataclass(frozen=True)
class VoiceDesignCandidate:
    audio_path: Path | None
    transcript: str
    seed: int
    engine: str
    error: str = ""


def design_voice_candidates(
    description: str,
    preview_text: str,
    runtime,
    *,
    engine: str = ENGINE_BREEZE,
    language: str = "Auto",
    count: int = 2,
    guidance_scale: float = 3.0,
    temperature: float = 0.9,
    free_gpu: Callable[[], None],
    hf_token: str | None = None,
    services=None,
    drama3_request=None,
    report: Callable[[str], None] = lambda _m: None,
) -> list[VoiceDesignCandidate]:
    """Generate 1–4 synthetic voice audition takes across Breeze-TTS-2, Qwen3-TTS, or Drama 3."""
    desc = " ".join(str(description or "").split()).strip()
    text = " ".join(str(preview_text or "").split()).strip()
    if not desc or len(desc) > 2000:
        raise H3Error("Describe the voice in 1–2000 characters.")
    if not text or len(text) > 1000:
        raise H3Error("Add 1–1000 characters of preview speech.")
    takes_count = max(1, min(4, int(count or 1)))

    if engine == ENGINE_BREEZE or str(engine).lower().startswith("breeze"):
        clean_preview = strip_breeze_tags(text)
        lang_code = detect_speech_language(clean_preview, language)
        speaker = BreezeLineSpeaker(runtime)
        for update in speaker.ready(free_gpu, hf_token=hf_token):
            if getattr(update, "status", ""):
                report(str(update.status))

        out_dir = Path(runtime.output_dir) / "drama3_voices"
        out_dir.mkdir(parents=True, exist_ok=True)
        seeds = [secrets.randbelow(2**31 - 10) + 1 for _ in range(takes_count)]
        lines = [(idx, clean_preview, None, "") for idx in range(takes_count)]
        sampling = {
            "instructions": desc,
            "guidance_scale": float(guidance_scale),
            "temperature": float(temperature),
            "top_p": 1.0,
            "top_k": 50,
        }
        results: list[VoiceDesignCandidate | None] = [None] * takes_count
        report(f"Auditioning {takes_count} Breeze-TTS-2 voice candidate(s) ({lang_code})")
        for batch in speaker.speak(
            lines, sampling=sampling, parallel=takes_count, keep_going=True,
            line_seeds=dict(enumerate(seeds)),
        ):
            for spoken in batch:
                idx = int(spoken.key)
                if spoken.samples.size > 0 and not spoken.problem:
                    target = out_dir / f"BreezeVoiceDesign_{uuid.uuid4().hex}.wav"
                    pcm.write_wav(spoken.samples, spoken.rate, target)
                    results[idx] = VoiceDesignCandidate(target, clean_preview, seeds[idx], ENGINE_BREEZE)
                else:
                    results[idx] = VoiceDesignCandidate(
                        None, clean_preview, seeds[idx], ENGINE_BREEZE, spoken.problem or "No audio generated."
                    )
        return [
            r or VoiceDesignCandidate(None, clean_preview, 0, ENGINE_BREEZE, "Cancelled")
            for r in results
        ]

    if engine == ENGINE_DRAMA3:
        if services is None or drama3_request is None:
            raise H3Error("Drama 3 Voice Design is unavailable in this workspace.")
        briefs = {idx: (desc, text) for idx in range(takes_count)}
        drama_out: dict[int, VoiceDesignCandidate] = {}
        for update in drama3_vd.generate_drama3_references(
            briefs, drama3_request, runtime, services, free_gpu=free_gpu, hf_token=hf_token
        ):
            if isinstance(update, drama3_vd.DesignResult):
                idx = int(update.key)
                drama_out[idx] = VoiceDesignCandidate(
                    Path(update.audio) if update.audio else None,
                    update.transcript,
                    idx + 1,
                    ENGINE_DRAMA3,
                    update.error,
                )
            elif getattr(update, "status", ""):
                report(str(update.status))
        return [
            drama_out.get(i, VoiceDesignCandidate(None, text, i + 1, ENGINE_DRAMA3, "No audio"))
            for i in range(takes_count)
        ]

    # Default / Qwen3-TTS VoiceDesign in audio-tools-venv
    qwen_lang = language if language in qwen_vd.LANGUAGES else "Auto"
    report(f"Auditioning {takes_count} Qwen3-TTS VoiceDesign take(s)")
    raw_results = qwen_vd.generate_references(
        [(desc, text, qwen_lang) for _ in range(takes_count)],
        runtime,
        free_gpu=free_gpu,
        hf_token=hf_token,
    )
    return [
        VoiceDesignCandidate(path, transcript, i + 1, ENGINE_QWEN, err)
        for i, (path, transcript, err) in enumerate(raw_results)
    ]
