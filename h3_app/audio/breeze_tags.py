"""Official Breeze-TTS-2 34 canonical audio events for English (`en`) and Simplified Chinese (`zh`).

Reference: https://docs.breezeblue.ai/guides/audio-tags
Rules enforced:
- English uses parentheses ``(...)``, e.g. ``(sighs)``, ``(laughs)``, ``(clears throat)``.
- Simplified Chinese uses square brackets ``[...]``, e.g. ``[叹气]``, ``[笑]``, ``[清嗓]``.
- Never mix ``(...)`` and ``[...]`` tags inside a single utterance, and never invent arbitrary tags.
"""

from __future__ import annotations

import re

# 34 canonical events grouped by category, matching docs.breezeblue.ai/guides/audio-tags
BREEZE_TAG_CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Laughter", ("laugh", "chuckle", "giggle")),
    ("Crying & pain", ("cry", "sob", "whimper", "groan", "moan")),
    ("Breathing", ("sigh", "gasp", "inhale", "exhale", "breathe heavily")),
    ("Vocal delivery", ("whisper", "shout", "scream", "sing", "hum", "stutter", "pause")),
    ("Throat & nose", ("clear throat", "cough", "sniffle")),
    ("Mouth sounds", ("lip smack", "click tongue")),
    ("Body reflexes", ("yawn", "sneeze", "hiccup", "burp", "gulp", "gag")),
    ("Reaction sounds", ("grunt", "scoff", "snort")),
)

BREEZE_TAGS_EN: dict[str, str] = {
    "laugh": "(laughs)",
    "chuckle": "(chuckles)",
    "giggle": "(giggles)",
    "cry": "(crying)",
    "sob": "(sobs)",
    "whimper": "(whimpers)",
    "groan": "(groans)",
    "moan": "(moans)",
    "sigh": "(sighs)",
    "gasp": "(gasps)",
    "inhale": "(inhales)",
    "exhale": "(exhales)",
    "breathe heavily": "(breathing heavily)",
    "whisper": "(whispers)",
    "shout": "(shouts)",
    "scream": "(screams)",
    "sing": "(singing)",
    "hum": "(humming)",
    "stutter": "(stutters)",
    "pause": "(pause)",
    "clear throat": "(clears throat)",
    "cough": "(coughs)",
    "sniffle": "(sniffs)",
    "lip smack": "(smacks lips)",
    "click tongue": "(clicks tongue)",
    "yawn": "(yawns)",
    "sneeze": "(sneezes)",
    "hiccup": "(hiccups)",
    "burp": "(burps)",
    "gulp": "(gulps)",
    "gag": "(gags)",
    "grunt": "(grunts)",
    "scoff": "(scoffs)",
    "snort": "(snorts)",
}

BREEZE_TAGS_ZH: dict[str, str] = {
    "laugh": "[笑]",
    "chuckle": "[轻笑]",
    "giggle": "[咯咯笑]",
    "cry": "[哭声]",
    "sob": "[抽泣]",
    "whimper": "[呜咽]",
    "groan": "[呻吟]",
    "moan": "[哀号]",
    "sigh": "[叹气]",
    "gasp": "[惊呼]",
    "inhale": "[吸气]",
    "exhale": "[呼气]",
    "breathe heavily": "[喘息]",
    "whisper": "[耳语]",
    "shout": "[喊叫]",
    "scream": "[惨叫]",
    "sing": "[唱歌]",
    "hum": "[哼歌]",
    "stutter": "[结巴]",
    "pause": "[停顿]",
    "clear throat": "[清嗓]",
    "cough": "[咳嗽]",
    "sniffle": "[吸鼻子]",
    "lip smack": "[咂嘴]",
    "click tongue": "[啧嘴]",
    "yawn": "[打哈欠]",
    "sneeze": "[打喷嚏]",
    "hiccup": "[打嗝]",
    "burp": "[打饱嗝]",
    "gulp": "[吞咽]",
    "gag": "[干呕]",
    "grunt": "[闷哼]",
    "scoff": "[冷笑]",
    "snort": "[哼鼻子]",
}

BREEZE_CANONICAL_EVENTS: tuple[str, ...] = tuple(BREEZE_TAGS_EN.keys())

# Common Drama 3 / colloquial event spellings -> canonical Breeze event key
EVENT_SYNONYMS: dict[str, str] = {
    # English canonical & Drama 3 AUDIBLE_EVENTS / variants
    "laugh": "laugh",
    "laughs": "laugh",
    "laughing": "laugh",
    "small laugh": "chuckle",
    "chuckle": "chuckle",
    "chuckles": "chuckle",
    "chuckling": "chuckle",
    "giggle": "giggle",
    "giggles": "giggle",
    "cry": "cry",
    "crying": "cry",
    "cries": "cry",
    "sob": "sob",
    "sobs": "sob",
    "sobbing": "sob",
    "whimper": "whimper",
    "whimpers": "whimper",
    "groan": "groan",
    "groans": "groan",
    "moan": "moan",
    "moans": "moan",
    "sigh": "sigh",
    "sighs": "sigh",
    "sighing": "sigh",
    "gasp": "gasp",
    "gasps": "gasp",
    "inhale": "inhale",
    "inhales": "inhale",
    "exhale": "exhale",
    "exhales": "exhale",
    "shaky breath": "breathe heavily",
    "breathe heavily": "breathe heavily",
    "breathing heavily": "breathe heavily",
    "panting": "breathe heavily",
    "whisper": "whisper",
    "whispers": "whisper",
    "whispering": "whisper",
    "shout": "shout",
    "shouts": "shout",
    "scream": "scream",
    "screams": "scream",
    "sing": "sing",
    "singing": "sing",
    "hum": "hum",
    "humming": "hum",
    "stutter": "stutter",
    "stutters": "stutter",
    "pause": "pause",
    "beat": "pause",
    "clear throat": "clear throat",
    "clears throat": "clear throat",
    "throat clear": "clear throat",
    "cough": "cough",
    "coughs": "cough",
    "sniff": "sniffle",
    "sniffs": "sniffle",
    "sniffle": "sniffle",
    "lip smack": "lip smack",
    "smacks lips": "lip smack",
    "click tongue": "click tongue",
    "clicks tongue": "click tongue",
    "tsk": "click tongue",
    "yawn": "yawn",
    "yawns": "yawn",
    "sneeze": "sneeze",
    "sneezes": "sneeze",
    "hiccup": "hiccup",
    "hiccups": "hiccup",
    "burp": "burp",
    "burps": "burp",
    "gulp": "gulp",
    "gulps": "gulp",
    "gag": "gag",
    "gags": "gag",
    "grunt": "grunt",
    "grunts": "grunt",
    "scoff": "scoff",
    "scoffs": "scoff",
    "snort": "snort",
    "snorts": "snort",
    # Simplified Chinese canonical & common variants
    "笑": "laugh",
    "大笑": "laugh",
    "轻笑": "chuckle",
    "低笑": "chuckle",
    "咯咯笑": "giggle",
    "哭": "cry",
    "哭声": "cry",
    "哭泣": "cry",
    "抽泣": "sob",
    "呜咽": "whimper",
    "呻吟": "groan",
    "哀号": "moan",
    "哀嚎": "moan",
    "叹气": "sigh",
    "叹息": "sigh",
    "惊呼": "gasp",
    "倒吸气": "gasp",
    "倒吸一口凉气": "gasp",
    "吸气": "inhale",
    "深吸气": "inhale",
    "呼气": "exhale",
    "喘息": "breathe heavily",
    "喘气": "breathe heavily",
    "耳语": "whisper",
    "低语": "whisper",
    "小声": "whisper",
    "喊叫": "shout",
    "大喊": "shout",
    "惨叫": "scream",
    "尖叫": "scream",
    "唱歌": "sing",
    "哼歌": "hum",
    "哼唱": "hum",
    "结巴": "stutter",
    "停顿": "pause",
    "清嗓": "clear throat",
    "清嗓子": "clear throat",
    "咳嗽": "cough",
    "吸鼻子": "sniffle",
    "抽鼻子": "sniffle",
    "咂嘴": "lip smack",
    "啧嘴": "click tongue",
    "打哈欠": "yawn",
    "打喷嚏": "sneeze",
    "打嗝": "hiccup",
    "打饱嗝": "burp",
    "吞咽": "gulp",
    "咽口水": "gulp",
    "干呕": "gag",
    "闷哼": "grunt",
    "冷笑": "scoff",
    "哼鼻子": "snort",
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_PAREN_OR_BRACKET_RE = re.compile(r"\(([^()\r\n]{1,40})\)|\[([^\[\]\r\n]{1,40})\]")

_EXACT_EN_CONTENTS = frozenset(tag[1:-1] for tag in BREEZE_TAGS_EN.values())
_EXACT_ZH_CONTENTS = frozenset(tag[1:-1] for tag in BREEZE_TAGS_ZH.values())
_STRIP_TAG_RE = re.compile(
    r"\((?:" + "|".join(re.escape(item) for item in sorted(_EXACT_EN_CONTENTS, key=len, reverse=True)) + r")\)"
    r"|\[(?:" + "|".join(re.escape(item) for item in sorted(_EXACT_ZH_CONTENTS, key=len, reverse=True)) + r")\]"
)


def detect_speech_language(text: str, hint: str | None = None) -> str:
    """Resolve ``'en'`` or ``'zh'`` for Breeze-TTS-2 tag & instruction matching."""
    normalized_hint = str(hint or "").strip().lower()
    if normalized_hint in {"zh", "zh-cn", "zh-hans", "chinese", "mandarin", "简体中文", "中文"}:
        return "zh"
    if normalized_hint in {"en", "en-us", "en-gb", "english"}:
        return "en"
    stripped = _PAREN_OR_BRACKET_RE.sub(" ", str(text or ""))
    cjk_count = len(_CJK_RE.findall(stripped))
    latin_count = len(_LATIN_RE.findall(stripped))
    if cjk_count > 0 and cjk_count * 2 >= max(1, latin_count):
        return "zh"
    return "en"


def tags_for_language(language: str) -> dict[str, str]:
    """Return canonical event -> exact tag mapping for ``'en'`` or ``'zh'``."""
    return dict(BREEZE_TAGS_ZH if detect_speech_language("", language) == "zh" else BREEZE_TAGS_EN)


def tag_catalog_payload() -> dict[str, object]:
    """Structured EN + Simplified Chinese tag reference for UI pickers and LLM prompts."""
    return {
        "categories": [
            {
                "name": category,
                "events": [
                    {
                        "id": event_id,
                        "en": BREEZE_TAGS_EN[event_id],
                        "zh": BREEZE_TAGS_ZH[event_id],
                    }
                    for event_id in events
                ],
            }
            for category, events in BREEZE_TAG_CATEGORIES
        ],
        "en": dict(BREEZE_TAGS_EN),
        "zh": dict(BREEZE_TAGS_ZH),
    }


def resolve_canonical_event(raw_token: str) -> str | None:
    """Map an inner tag token like ``'sigh'``, ``'laughs'``, or ``'清嗓子'`` to one of the 34 canonical keys."""
    key = " ".join(str(raw_token or "").strip().lower().split())
    return EVENT_SYNONYMS.get(key)


def normalize_breeze_tags(text: str, language: str | None = None, *, drop_unknown_brackets: bool = False) -> str:
    """Normalize vocal event tags in ``text`` to exact ``en`` ``(...)`` or ``zh`` ``[...]`` tags.

    Prevents mixing ``(...)`` and ``[...]`` tag syntaxes in a single request and converts
    close variants like ``(sigh)`` -> ``(sighs)`` or ``[清嗓子]`` -> ``[清嗓]``.
    """
    lang = detect_speech_language(text, language)
    table = BREEZE_TAGS_ZH if lang == "zh" else BREEZE_TAGS_EN

    def _replace(match: re.Match[str]) -> str:
        paren_inner, bracket_inner = match.group(1), match.group(2)
        inner = paren_inner if paren_inner is not None else bracket_inner
        canonical = resolve_canonical_event(inner or "")
        if canonical is not None:
            return table[canonical]
        if bracket_inner is not None and drop_unknown_brackets:
            return ""
        # If opposite-language vocal syntax was accidentally mixed in, strip brackets when unknown
        if lang == "en" and bracket_inner is not None:
            return "" if drop_unknown_brackets else bracket_inner
        return match.group(0)

    out = _PAREN_OR_BRACKET_RE.sub(_replace, str(text or ""))
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out.strip()


def strip_breeze_tags(text: str) -> str:
    """Remove official Breeze-TTS-2 EN/ZH non-speech tags for clean subtitle & ASR comparison text."""
    cleaned = _STRIP_TAG_RE.sub("", str(text or ""))
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()
