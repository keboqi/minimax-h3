"""Compatibility re-exports from `h3_app.audio.phonemes`."""

from h3_app.audio.phonemes import (
    ARPABET_CONSONANTS,
    ARPABET_VOWELS,
    ENGLISH_WORD_RE,
    HAN_RE,
    MAX_NOTE_PHONEMES,
    MAX_NOTE_SYLLABLES,
    NOTE_RE,
    PHONEME_END,
    PHONEME_START,
    SYLLABLE_RE,
    is_arpabet,
    keep_valid_notes,
    note_problems,
    note_start,
    strip_notes,
    to_phoneme_tags,
)

__all__ = [
    "ARPABET_CONSONANTS",
    "ARPABET_VOWELS",
    "ENGLISH_WORD_RE",
    "HAN_RE",
    "MAX_NOTE_PHONEMES",
    "MAX_NOTE_SYLLABLES",
    "NOTE_RE",
    "PHONEME_END",
    "PHONEME_START",
    "SYLLABLE_RE",
    "is_arpabet",
    "keep_valid_notes",
    "note_problems",
    "note_start",
    "strip_notes",
    "to_phoneme_tags",
]
