"""Language aliases shared by the speech client and the inference worker."""

# Official 43 opt-in languages supported by `zyphra_textnorm` (`zonos3/textnorm.py`)
_ZONOS3_TEXTNORM_CODES: frozenset[str] = frozenset({
    "ar", "bg", "bn", "cs", "da", "de", "el", "en", "es", "fi", "fr", "gu", "he", "hi", "hu",
    "id", "it", "ja", "ka", "kn", "ko", "ml", "mr", "ms", "nb", "nl", "or", "pa", "pl", "pt",
    "ro", "ru", "sk", "sv", "ta", "te", "th", "tl", "tr", "uk", "ur", "vi", "zh",
})
_ZONOS3_TEXTNORM_NAMES: dict[str, str] = {
    "english": "en", "german": "de", "spanish": "es", "french": "fr", "italian": "it",
    "portuguese": "pt", "japanese": "ja", "chinese": "zh", "mandarin": "zh", "mandarin chinese": "zh",
    "simplified chinese": "zh", "traditional chinese": "zh", "简体中文": "zh", "中文": "zh",
    "korean": "ko", "dutch": "nl", "polish": "pl", "turkish": "tr", "ukrainian": "uk",
    "czech": "cs", "danish": "da", "finnish": "fi", "greek": "el", "norwegian": "nb",
    "bokmål": "nb", "norwegian bokmål": "nb", "no": "nb", "romanian": "ro", "slovak": "sk",
    "bulgarian": "bg", "hebrew": "he", "thai": "th", "tagalog": "tl", "filipino": "tl", "fil": "tl",
    "malay": "ms", "georgian": "ka", "tamil": "ta", "gujarati": "gu", "kannada": "kn",
    "malayalam": "ml", "punjabi": "pa", "odia": "or", "oriya": "or", "russian": "ru",
    "swedish": "sv", "hungarian": "hu", "arabic": "ar", "vietnamese": "vi", "indonesian": "id",
    "hindi": "hi", "bengali": "bn", "telugu": "te", "marathi": "mr", "urdu": "ur",
}


def normalize_zonos3_language(language: str | None) -> str:
    """Normalize a language name or BCP-47 tag into one of `zyphra_textnorm`'s 43 codes (or `""`)."""
    if language is None:
        return ""
    key = " ".join(str(language).strip().lower().replace("_", "-").split())
    if not key or key == "auto":
        return ""
    mapped = _ZONOS3_TEXTNORM_NAMES.get(key)
    if mapped:
        return mapped
    base = key.split("-", 1)[0]
    mapped_base = _ZONOS3_TEXTNORM_NAMES.get(base, base)
    return mapped_base if mapped_base in _ZONOS3_TEXTNORM_CODES else ""
