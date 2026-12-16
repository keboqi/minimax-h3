"""Unified multi-engine speech dispatch descriptors for Soundstage."""

from __future__ import annotations

from h3_app.audio.tts import ENGINE_BREEZE_TTS2, ENGINE_DRAMA3, ENGINE_S2_PRO

SPEECH_ENGINES = (ENGINE_DRAMA3, ENGINE_S2_PRO, ENGINE_BREEZE_TTS2)


def normalize_speech_engine(raw: str | None) -> str:
    value = str(raw or "").strip().lower()
    return value if value in SPEECH_ENGINES else ENGINE_DRAMA3


def speech_engine_supports_word_timing(engine: str | None) -> bool:
    return normalize_speech_engine(engine) in SPEECH_ENGINES
