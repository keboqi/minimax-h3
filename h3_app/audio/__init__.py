"""Unified Audio domain layer shared across `/audio/`, Soundstage, Dubbing, Storyboard, Remake, H3, and Media."""

from __future__ import annotations

from .breeze_tags import (
    BREEZE_CANONICAL_EVENTS,
    BREEZE_TAGS_EN,
    BREEZE_TAGS_ZH,
    detect_speech_language,
    normalize_breeze_tags,
    strip_breeze_tags,
    tags_for_language,
)

__all__ = [
    "BREEZE_CANONICAL_EVENTS",
    "BREEZE_TAGS_EN",
    "BREEZE_TAGS_ZH",
    "detect_speech_language",
    "normalize_breeze_tags",
    "strip_breeze_tags",
    "tags_for_language",
]
