"""Unified Transcript Translation service (`h3_app/audio/translate.py`).

Reuses the shared translation engines (Hy-MT2 1.8B local GPU, Global LLM, and Gemini API)
from `h3_app/storyboard/subtitles.py` to translate speaker turns or plain transcripts in
Audio Studio (`/audio/#transcribe` and `/audio/#align`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

from h3_app.dubbing.segments import TARGET_LANGUAGES
from h3_app.errors import H3Error
from h3_app.storyboard.subtitles import (
    DEFAULT_TRANSLATION_MODEL,
    SUBTITLE_LAYOUTS,
    TRANSLATION_BATCH,
    TRANSLATION_MODELS,
    TRANSLATOR_GEMINI,
    TRANSLATOR_HYMT,
    TRANSLATOR_LLM,
    TRANSLATORS,
    Translation,
)

__all__ = [
    "DEFAULT_TRANSLATION_MODEL",
    "SUBTITLE_LAYOUTS",
    "TARGET_LANGUAGES",
    "TRANSLATION_MODELS",
    "TRANSLATOR_GEMINI",
    "TRANSLATOR_HYMT",
    "TRANSLATOR_LLM",
    "TRANSLATORS",
    "TranscriptTranslationResult",
    "translate_transcript",
]


@dataclass(frozen=True)
class TranscriptTranslationResult:
    target_language: str
    translator: str
    model: str
    lines: list[dict[str, Any]]
    text: str
    translated_text: str


def _normalize_input_lines(
    lines: Sequence[dict[str, Any]] | None,
    text: str,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    if lines:
        for item in lines:
            if not isinstance(item, dict):
                continue
            words = item.get("words") if isinstance(item.get("words"), list) else []
            line_text = str(
                item.get("text")
                or item.get("source")
                or " ".join(str(w.get("text") or "").strip() for w in words if isinstance(w, dict))
                or ""
            ).strip()
            if not line_text:
                continue
            normalized.append({**item, "text": line_text})
    if not normalized and text:
        for raw_line in str(text).splitlines():
            cleaned = raw_line.strip()
            if cleaned:
                normalized.append({"text": cleaned})
    if not normalized:
        raise H3Error("Transcribe audio or enter transcript text before translating.")
    return normalized


def _format_transcript_text(lines: Sequence[dict[str, Any]], field: str) -> str:
    has_speakers = any(str(ln.get("speaker") or "").strip() for ln in lines)
    out: list[str] = []
    for ln in lines:
        body = str(ln.get(field) or "").strip()
        if not body:
            continue
        if has_speakers:
            speaker = str(ln.get("speaker") or "Speaker").strip()
            out.append(f"{speaker}: {body}")
        else:
            out.append(body)
    return "\n".join(out)


def translate_transcript(
    *,
    lines: Sequence[dict[str, Any]] | None = None,
    text: str = "",
    target_language: str = "",
    translator: str = TRANSLATOR_LLM,
    model: str = "",
    include_context: bool = False,
    gemini_api_key: str = "",
    gpu_available: bool = True,
    runtime=None,
    free_gpu: Callable[[], None] | None = None,
    report: Callable[[str], None] | None = None,
) -> TranscriptTranslationResult:
    """Translate transcript turns or plain lines into ``target_language``."""
    report = report or (lambda _message: None)
    options: dict[str, Any] = {
        "language": str(target_language or "").strip(),
        "translator": str(translator or TRANSLATOR_LLM).strip(),
        "include_context": bool(include_context),
    }
    if model:
        options["model"] = str(model).strip()
    if gemini_api_key:
        options["gemini_api_key"] = str(gemini_api_key)

    config = Translation.from_request(options, gpu_available=gpu_available)
    assert config is not None

    items = _normalize_input_lines(lines, text)
    source_texts = [item["text"] for item in items]
    translated_texts: list[str] = []
    total = len(source_texts)

    for offset in range(0, total, TRANSLATION_BATCH):
        batch = source_texts[offset : offset + TRANSLATION_BATCH]
        if total > TRANSLATION_BATCH:
            end_idx = min(offset + len(batch), total)
            report(f"Translating lines {offset + 1}–{end_idx} of {total} to {config.language}…")
        else:
            report(f"Translating {total} line(s) to {config.language}…")
        translated_texts.extend(
            config.translate(
                batch,
                runtime=runtime,
                free_gpu=free_gpu,
                report=report,
            )
        )

    out_lines = [
        {**item, "translation": translated}
        for item, translated in zip(items, translated_texts, strict=True)
    ]
    return TranscriptTranslationResult(
        target_language=config.language,
        translator=config.translator,
        model=config.model,
        lines=out_lines,
        text=_format_transcript_text(out_lines, "text"),
        translated_text=_format_transcript_text(out_lines, "translation"),
    )
