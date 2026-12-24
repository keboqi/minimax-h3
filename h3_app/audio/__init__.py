"""Unified Audio domain layer shared across `/audio/`, Soundstage, Dubbing, Storyboard, Remake, H3, and Media."""

from __future__ import annotations

from .zonos3_script import (
    DESCRIPTIVE_ASR_PROMPT,
    adapt_drama3_text_for_zonos3,
    detect_speech_language,
    format_turns_as_drama3_script,
    format_turns_as_zonos3_multispeaker,
    parse_zonos3_transcript,
    strip_speech_tags,
)

__all__ = [
    "DESCRIPTIVE_ASR_PROMPT",
    "adapt_drama3_text_for_zonos3",
    "detect_speech_language",
    "format_turns_as_drama3_script",
    "format_turns_as_zonos3_multispeaker",
    "parse_zonos3_transcript",
    "strip_speech_tags",
]
