"""Deterministic Drama 3 <-> ZONOS3-Small script adapter and descriptive ASR parser.

ZONOS3-Small natively understands freeform natural-language `[...]` inline tags
(e.g. `[laughs]`, `[hushed, uneasy]`, `[dog barking in the background]`,
`[nvidia pronounced en vi dee uh]`), timed `[pause:x]` gaps (>= 0.35s), and
`[speaker:1]` / `[speaker:2]` multi-speaker labels.

Because of this, Drama 3 scripts work directly on ZONOS3-Small with a lightweight
deterministic preprocessor (zero LLM calls required):
- Keep all `[audible events]` and `[delivery cues]` verbatim.
- Convert Drama 3 scoped XML tags (`<whisper>...</whisper>`, `<soft>`, `<fast>`,
  `<slow>`, `<emphasis>`, `<stress>`, `<forceful>`) to inline `[...]` cues so
  ZONOS3-Small does not strip them as HTML.
- Convert Drama 3 `<#seconds#>` pause tags into `[pause:x]` (when >= 0.35s).
- Strip `{pinyin}` / `{ARPABET}` pronunciation notes and vocal-effect tags
  (handled separately by Soundstage's DSP layer).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Sequence

from h3_app.audio.phonemes import strip_notes

DESCRIPTIVE_ASR_PROMPT = (
    "Transcribe every word in the original language and wrap descriptions of who is speaking, "
    "delivery, emotion, breaths, and background sounds in [square brackets]"
)
DESCRIPTIVE_DIARIZED_ASR_PROMPT = (
    "Transcribe every word in the original language and wrap delivery, emotion, breaths, "
    "and background sounds in [square brackets]."
)

MIN_ZONOS3_PAUSE_SECONDS = 0.35
ZONOS3_CLEAN_STUDIO_ACOUSTICS = ""

_SCOPED_OPEN_MAP: dict[str, str] = {
    "whisper": "[whispering]",
    "soft": "[softly]",
    "emphasis": "[emphatic]",
    "stress": "[with stress]",
    "forceful": "[forcefully]",
    "fast": "[speaking quickly]",
    "slow": "[speaking slowly]",
}

_SCOPED_RESET_MAP: dict[str, str] = {
    "whisper": "[normal voice]",
    "soft": "[normal voice]",
    "forceful": "[normal voice]",
    "fast": "[normal pace]",
    "slow": "[normal pace]",
}

_ARPABET_CONSONANT_SPELL: dict[str, str] = {
    "B": "b", "CH": "ch", "D": "d", "DH": "th", "F": "f", "G": "g", "HH": "h", "JH": "j",
    "K": "k", "L": "l", "M": "m", "N": "n", "NG": "ng", "P": "p", "R": "r", "S": "s",
    "SH": "sh", "T": "t", "TH": "th", "V": "v", "W": "w", "Y": "y", "Z": "z", "ZH": "zh",
}
_ARPABET_VOWEL_SPELL: dict[str, str] = {
    "AA": "ah", "AE": "a", "AH": "uh", "AO": "aw", "AW": "ow", "AY": "igh",
    "EH": "eh", "ER": "er", "EY": "ay", "IH": "ih", "IY": "ee", "OW": "oh",
    "OY": "oy", "UH": "uu", "UW": "oo",
}
_ONSET_CLUSTERS: frozenset[tuple[str, str]] = frozenset({
    ("B", "L"), ("B", "R"), ("D", "R"), ("F", "L"), ("F", "R"), ("G", "L"), ("G", "R"),
    ("K", "L"), ("K", "R"), ("K", "W"), ("P", "L"), ("P", "R"), ("S", "K"), ("S", "L"),
    ("S", "M"), ("S", "N"), ("S", "P"), ("S", "T"), ("S", "W"), ("SH", "R"), ("T", "R"),
    ("T", "W"), ("TH", "R"),
})
_PINYIN_TONE_MARKS: dict[str, str] = {
    "a1": "ā", "a2": "á", "a3": "ǎ", "a4": "à",
    "e1": "ē", "e2": "é", "e3": "ě", "e4": "è",
    "i1": "ī", "i2": "í", "i3": "ǐ", "i4": "ì",
    "o1": "ō", "o2": "ó", "o3": "ǒ", "o4": "ò",
    "u1": "ū", "u2": "ú", "u3": "ǔ", "u4": "ù",
    "ü1": "ǖ", "ü2": "ǘ", "ü3": "ǚ", "ü4": "ǜ",
}

# Point-in-time non-speech vocal events (from Drama 3 `AUDIBLE_EVENTS` and official `zonos3/tags.py`):
# these sound where they stand and must NEVER be hoisted to the front of a sentence.
_AUDIBLE_EVENT_KEYS: frozenset[str] = frozenset({
    "laugh", "laughs", "laughing", "laughter", "smalllaugh", "audiencelaughter",
    "chuckle", "chuckles", "chuckling", "giggle", "giggles", "giggling",
    "snicker", "snickers", "cackle", "cackles",
    "sigh", "sighs", "sighing", "shakybreath", "breath", "breathing", "breathes",
    "deepbreath", "heavybreath", "heavybreathing", "softinhale", "quickbreath", "softexhale",
    "inhale", "inhales", "exhale", "exhales",
    "gasp", "gasps", "gasping", "pant", "pants", "panting", "yawn", "yawns", "yawning",
    "cough", "coughs", "coughing", "sneeze", "sneezes", "sniff", "sniffs", "sniffle", "sniffles",
    "throatclearing", "clearsthroat", "clearingthroat", "snort", "snorts",
    "scoff", "scoffs", "groan", "groans", "groaning", "grunt", "grunts", "grunting",
    "moan", "moans", "moaning", "sob", "sobs", "sobbing", "cry", "cries", "crying",
    "whimper", "whimpers", "whimpering", "gulp", "hiccup", "applause", "clapping",
    "cheer", "cheers", "cheering", "hmph", "tsk", "phew", "pff", "pfft", "shh", "shush",
})

_SCOPED_PAIR_RE = re.compile(
    r"<(whisper|soft|emphasis|stress|forceful|fast|slow)>(.*?)</\1>",
    re.IGNORECASE | re.DOTALL,
)
_SCOPED_OPEN_RE = re.compile(
    r"<(whisper|soft|emphasis|stress|forceful|fast|slow)>",
    re.IGNORECASE,
)
_SCOPED_CLOSE_RE = re.compile(
    r"</(whisper|soft|emphasis|stress|forceful|fast|slow)>",
    re.IGNORECASE,
)
_PAUSE_RE = re.compile(r"<#\s*(-?\d+(?:\.\d+)?)\s*#>")
_ZONOS3_PAUSE_RE = re.compile(r"\[pause\s*:\s*(-?\d+(?:\.\d+)?)\s*s?\]", re.IGNORECASE)
_CONTROL_TAG_RE = re.compile(
    r"^\[(?:(?:backchannel\s*:\s*)?speaker\s*[:\s]\s*\d{1,2}(?:\s*:[^\]]*)?|pause\s*:\s*-?\d+(?:\.\d+)?s?)\]$",
    re.IGNORECASE,
)
_QUOTE_PAIRS: dict[str, str] = {
    "\u201c": "\u201d", "\u201e": "\u201c", "\u00ab": "\u00bb", "\u2039": "\u203a",
    "\u300c": "\u300d", "\u300e": "\u300f", "\u2018": "\u2019", '"': '"',
}
_GENERIC_XML_RE = re.compile(r"<[^>\r\n]+>")
_BRACKET_TAG_RE = re.compile(r"\[[^\[\]\r\n]+\]")
_SPEAKER_HEADER_RE = re.compile(
    r"^\[(?:(?:backchannel\s*:\s*)?speaker\s*[:\s]\s*(\d{1,2})(?:\s*:\s*([^\]]+))?)\]$",
    re.IGNORECASE,
)
_INLINE_SPEAKER_RE = re.compile(
    r"[\[\u27e8](?:(?:backchannel\s*:\s*)?speaker\s*[:\s]\s*(\d{1,2})(?:\s*:\s*([^\]\u27e9]+))?)[\]\u27e9]",
    re.IGNORECASE,
)
_REPEAT_LOOP_RE = re.compile(r"(.{4,120}?)(?:\s*\1){4,}", re.DOTALL)
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_WIDE_SCRIPT_CHAR_RE = re.compile(r"[\u3000-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]")
_SENTENCE_SPAN_RE = re.compile(
    r".*?(?:[.!?。！？]+[\u201d\u2019\u300d\u300f\"')）]*(?=\s|$|\[|[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af])|$)",
    re.DOTALL,
)
_WHISPER_HINT_RE = re.compile(r"\b(whisper\w*|hush\w*|soft\w*|quiet\w*|murmur\w*)\b", re.IGNORECASE)
_PROJECT_HINT_RE = re.compile(
    r"\b(shout\w*|yell\w*|scream\w*|loud\w*|project\w*|call\w*|boom\w*|roar\w*|"
    r"whisper\w*|hush\w*|soft\w*|quiet\w*)\b",
    re.IGNORECASE,
)


def detect_speech_language(text: str, language_hint: str = "") -> str:
    """Detect whether spoken text is primarily Chinese (`zh`) or English (`en`)."""
    hint = str(language_hint or "").strip().lower()
    if hint in {"zh", "zh-cn", "zh-tw", "chinese", "mandarin", "中文", "普通话", "汉语"}:
        return "zh"
    if hint in {"en", "en-us", "en-gb", "english", "英文", "英语"}:
        return "en"
    return "zh" if len(_CJK_RE.findall(str(text or ""))) >= 2 else "en"


def infer_transcript_language(text: str, language_hint: str = "") -> str:
    """Infer spoken language name from transcript script when `language_hint` is empty/Auto."""
    hint = str(language_hint or "").strip()
    if hint and hint.lower() != "auto":
        return hint
    sample = strip_speech_tags(str(text or ""))
    if not sample:
        return ""
    if re.search(r"[\u3040-\u30ff]", sample):
        return "Japanese"
    if re.search(r"[\uac00-\ud7af]", sample):
        return "Korean"
    if len(_CJK_RE.findall(sample)) >= 1:
        return "Chinese"
    if re.search(r"[\u0400-\u04ff]", sample):
        return "Russian"
    if re.search(r"[\u0600-\u06ff]", sample):
        return "Arabic"
    if re.search(r"[\u0900-\u097f]", sample):
        return "Hindi"
    if re.search(r"[\u0e00-\u0e7f]", sample):
        return "Thai"
    if re.search(r"[A-Za-z]{2,}", sample):
        return "English"
    return ""


def strip_speech_tags(text: str) -> str:
    """Remove bracketed `[...]` tags, Drama 3 XML/pause tags, and `{pronunciation}` notes."""
    # speaker_effects itself imports audio.pcm during package initialization.
    from h3_app.drama3.serving.speaker_effects import extract_speaker_effects
    cleaned, _effects = extract_speaker_effects(str(text or ""))
    cleaned = strip_notes(cleaned)
    cleaned = _PAUSE_RE.sub(_smart_gap, cleaned)
    cleaned = _SCOPED_OPEN_RE.sub(_smart_gap, cleaned)
    cleaned = _SCOPED_CLOSE_RE.sub(_smart_gap, cleaned)
    cleaned = _GENERIC_XML_RE.sub(_smart_gap, cleaned)
    cleaned = _BRACKET_TAG_RE.sub(_smart_gap, cleaned)
    cleaned = re.sub(
        r"(?<=[\u3000-\u30ff\u3400-\u9fff\uac00-\ud7af\uff00-\uffef])[ \t]+"
        r"(?=[\u3000-\u30ff\u3400-\u9fff\uac00-\ud7af\uff00-\uffef])",
        "",
        cleaned,
    )
    cleaned = re.sub(r"\s+([,.;:!?，。；：！？])", r"\1", cleaned)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def drop_enclosing_quote(text: str) -> str:
    """Match official `zonos3/prompt.py` `drop_enclosing_quote`: strip an opening quotation mark
    (and its matching closing mark) because Chinese text opening with a quote can cause early stop."""
    cleaned = str(text or "").strip()
    close = _QUOTE_PAIRS.get(cleaned[:1])
    if close is None:
        return cleaned
    return cleaned[1:-1].strip() if len(cleaned) > 1 and cleaned.endswith(close) else cleaned[1:].strip()


def _smart_gap(match: re.Match[str]) -> str:
    """Match official `zonos3/tags.py` `_gap`: insert a space only between non-CJK words."""
    left = match.string[match.start() - 1] if match.start() > 0 else " "
    right = match.string[match.end()] if match.end() < len(match.string) else " "
    if not left.isspace() and not right.isspace():
        if _WIDE_SCRIPT_CHAR_RE.match(left) or _WIDE_SCRIPT_CHAR_RE.match(right):
            return ""
        if right not in ",.;:!?，。；：！？)）]”’」』":
            return " "
    return ""


def _is_control_tag(tag: str) -> bool:
    return bool(_CONTROL_TAG_RE.fullmatch(tag.strip()))


def _is_audible_event_tag(tag: str) -> bool:
    inner = tag.strip()
    if inner.startswith("[") and inner.endswith("]"):
        inner = inner[1:-1]
    key = re.sub(r"[\s_\-]+", "", inner.strip().casefold())
    return key in _AUDIBLE_EVENT_KEYS


def _is_delivery_cue_tag(tag: str) -> bool:
    stripped = tag.strip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        return False
    return not _is_control_tag(stripped) and not _is_audible_event_tag(stripped)


def _has_spoken_chars(text: str) -> bool:
    without_tags = _BRACKET_TAG_RE.sub(" ", text)
    return any(ch.isalnum() for ch in without_tags)


def _arpabet_to_respelling(note: str) -> str:
    """Convert CMU Arpabet phonemes (e.g. `SH IH0 V AO1 N`) into natural syllables (`shih vawn`)."""
    phones = [p.strip().upper() for p in note.split() if p.strip()]
    vowel_indices = [
        idx for idx, ph in enumerate(phones)
        if len(ph) >= 2 and ph[-1] in "012" and ph[:-1] in _ARPABET_VOWEL_SPELL
    ]
    if not vowel_indices:
        return " ".join(_ARPABET_CONSONANT_SPELL.get(ph, ph.lower()) for ph in phones)

    # Partition consonants between consecutive vowel nuclei using English maximal-onset splitting
    cuts: list[int] = [0]
    for v_left, v_right in zip(vowel_indices, vowel_indices[1:]):
        inter = phones[v_left + 1 : v_right]
        if not inter:
            cuts.append(v_right)
        elif len(inter) == 1:
            cuts.append(v_left + 1)
        elif (inter[-2], inter[-1]) in _ONSET_CLUSTERS:
            cuts.append(v_right - 2)
        else:
            cuts.append(v_right - 1)
    cuts.append(len(phones))

    syllables: list[str] = []
    for s_start, s_end in zip(cuts, cuts[1:]):
        syl_phones = phones[s_start:s_end]
        pieces: list[str] = []
        for pos, ph in enumerate(syl_phones):
            if len(ph) >= 2 and ph[-1] in "012" and ph[:-1] in _ARPABET_VOWEL_SPELL:
                base = ph[:-1]
                has_coda = pos + 1 < len(syl_phones)
                if base == "AE" and not has_coda:
                    pieces.append("ah")
                elif base == "AY" and len(syl_phones) == 1:
                    pieces.append("eye")
                else:
                    pieces.append(_ARPABET_VOWEL_SPELL[base])
            else:
                pieces.append(_ARPABET_CONSONANT_SPELL.get(ph, ph.lower()))
        syllables.append("".join(pieces))
    return " ".join(s for s in syllables if s)


def _tone3_pinyin_to_marked(syllable: str) -> str:
    """Convert a tone-number Pinyin syllable (`yin2`, `lv4`, `huan2`, `ma5`) to tone-marked Pinyin."""
    s = syllable.strip().lower().replace("u:", "ü")
    if not s:
        return ""
    tone = s[-1] if s[-1] in "12345" else "5"
    body = s[:-1] if s[-1] in "12345" else s
    if "v" in body:
        body = body.replace("v", "u" if body[:1] in ("j", "q", "x", "y") else "ü")
    if tone == "5":
        return body
    for target_v in ("a", "e"):
        if target_v in body:
            return body.replace(target_v, _PINYIN_TONE_MARKS[f"{target_v}{tone}"], 1)
    if "ou" in body:
        return body.replace("o", _PINYIN_TONE_MARKS[f"o{tone}"], 1)
    for idx in range(len(body) - 1, -1, -1):
        ch = body[idx]
        if ch in "iouü":
            return body[:idx] + _PINYIN_TONE_MARKS[f"{ch}{tone}"] + body[idx + 1 :]
    return body


def convert_pronunciation_notes_for_zonos3(text: str) -> str:
    """Convert Drama 3 `{ARPABET}` / `{pinyin}` notes into ZONOS3 `[word pronounced ...] word` tags.

    Official ZONOS3-Small (`hf_model_readme.md`, `zonos3/prompt.py:without_tags`) treats `[...]`
    brackets as non-spoken annotations and expects spoken words outside brackets, e.g.:
    `Siobhan{SH IH0 V AO1 N}` -> `[Siobhan pronounced shih vawn] Siobhan`
    `银行{yin2 hang2}` -> `[银行 pronounced yín háng] 银行`.
    Malformed notes fall back gracefully to `strip_notes` without losing surrounding words.
    """
    raw = str(text or "")
    if "{" not in raw and "}" not in raw:
        return raw
    from h3_app.audio.phonemes import NOTE_RE, is_arpabet, keep_valid_notes, note_start

    valid = keep_valid_notes(raw)
    if "{" not in valid:
        return valid
    pieces: list[str] = []
    cursor = 0
    for match in NOTE_RE.finditer(valid):
        w_start = max(cursor, note_start(valid, match))
        pieces.append(valid[cursor:w_start])
        word = valid[w_start : match.start()]
        note_body = match.group(1).strip()
        if word and is_arpabet(note_body):
            reading = _arpabet_to_respelling(note_body)
            pieces.append(f"[{word} pronounced {reading}] {word}")
        elif word:
            syllables = note_body.replace("ü", "v").replace("u:", "v").split()
            reading = " ".join(_tone3_pinyin_to_marked(s) for s in syllables if s)
            pieces.append(f"[{word} pronounced {reading}] {word}")
        cursor = match.end()
    pieces.append(valid[cursor:])
    return "".join(pieces)


def adapt_drama3_text_for_zonos3(raw_text: str, *, speaker_effects: Sequence[str] = ()) -> str:
    """Deterministically convert Drama 3 TTS line constructs into ZONOS3-Small input strictly as written.

    - Preserves all `[...]` delivery cues and audible events strictly at their written positions.
    - Converts `{ARPABET}` and `{pinyin}` pronunciation notes into `[word pronounced ...] word`.
    - Converts Drama 3's 7 scoped XML tags (`<whisper>`, `<soft>`, `<forceful>`, `<fast>`, `<slow>`,
      `<emphasis>`, `<stress>`) into inline `[...]` cues, adding a mid-line scope reset
      (`[normal voice]` / `[normal pace]`) when `<whisper>`/`<soft>`/`<forceful>`/`<fast>`/`<slow>`
      closes with more spoken words following in the same turn.
    - Strips Soundstage mixer `<speaker_effect>` tags (rendered by Soundstage's DSP/room mixer).
    - Converts standalone `<#x#>` pauses >= 0.35s into `[pause:x]`, drops short `[pause:<0.35]`,
      and drops enclosing quotes per official `zonos3/prompt.py`.
    """
    del speaker_effects  # Rendered by Soundstage's stereo DSP & room mixer, never injected as text tags
    from h3_app.drama3.serving.speaker_effects import extract_speaker_effects

    cleaned, _inline_effects = extract_speaker_effects(str(raw_text or ""))
    cleaned = convert_pronunciation_notes_for_zonos3(cleaned)

    def _replace_pause(match: re.Match[str]) -> str:
        try:
            sec = float(match.group(1))
        except ValueError:
            return _smart_gap(match)
        if sec >= MIN_ZONOS3_PAUSE_SECONDS:
            formatted = f"{sec:.2f}".rstrip("0").rstrip(".")
            return f" [pause:{formatted}] "
        return _smart_gap(match)

    cleaned = _PAUSE_RE.sub(_replace_pause, cleaned)
    cleaned = _ZONOS3_PAUSE_RE.sub(_replace_pause, cleaned)

    while True:
        m = _SCOPED_PAIR_RE.search(cleaned)
        if m is None:
            break
        tag = m.group(1).lower()
        inner = m.group(2).strip()
        if not inner:
            gap = _smart_gap(m)
            cleaned = cleaned[: m.start()] + gap + cleaned[m.end() :]
            continue
        cue = _SCOPED_OPEN_MAP.get(tag, "")
        after = cleaned[m.end() :]
        reset = _SCOPED_RESET_MAP.get(tag, "")
        tail_plain = strip_notes(_GENERIC_XML_RE.sub(" ", _BRACKET_TAG_RE.sub(" ", after)))
        has_more_words = any(ch.isalnum() for ch in tail_plain)
        replacement = f" {cue} {inner}" if cue else inner
        if reset and has_more_words:
            # Place reset cue cleanly after any immediately attached punctuation (e.g. `<slow>girl</slow>. Whatever`)
            punct_m = re.match(r"([,.;:!?，、。；：！？—]+)", after)
            if punct_m:
                punct = punct_m.group(1)
                cleaned = cleaned[: m.start()] + f"{replacement}{punct} {reset} " + after[punct_m.end() :].lstrip()
                continue
            replacement = f"{replacement} {reset} "
        cleaned = cleaned[: m.start()] + replacement + after

    def _replace_scoped_open(match: re.Match[str]) -> str:
        tag = match.group(1).lower()
        cue = _SCOPED_OPEN_MAP.get(tag)
        return f" {cue} " if cue else _smart_gap(match)

    cleaned = _SCOPED_OPEN_RE.sub(_replace_scoped_open, cleaned)
    cleaned = _SCOPED_CLOSE_RE.sub(_smart_gap, cleaned)
    if "<" in cleaned:
        from .zyphra.tags import normalize

        cleaned = normalize(cleaned)
    cleaned = re.sub(r"\s+([,.;:!?，。；：！？])", r"\1", cleaned)
    cleaned = re.sub(
        r"(?<=[\u3000-\u30ff\u3400-\u9fff\uac00-\ud7af\uff00-\uffef])[ \t]+(?=\[)",
        "",
        cleaned,
    )
    cleaned = re.sub(
        r"(?<=\])[ \t]+(?=[\u3000-\u30ff\u3400-\u9fff\uac00-\ud7af\uff00-\uffef])",
        " ",
        cleaned,
    )
    cleaned = re.sub(r"([，。；：！？、])\s+(?=[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    cleaned = drop_enclosing_quote(cleaned)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip() or strip_notes(str(raw_text or "")).strip()


def zonos3_line_instructions(adapted_text: str) -> str:
    """Cloned ZONOS3-Small turns carry no synthetic `<system>` instructions (matches official `zonos3-serve`)."""
    del adapted_text
    return ""


def has_zonos3_pause_tags(text: str) -> bool:
    """Return True when ``text`` contains any valid `[pause:x]` tag (>= 0.35s)."""
    for match in _ZONOS3_PAUSE_RE.finditer(str(text or "")):
        try:
            if float(match.group(1)) >= MIN_ZONOS3_PAUSE_SECONDS:
                return True
        except ValueError:
            continue
    return False


_DROP_INVISIBLE_CHARS = dict.fromkeys(
    [c for c in range(0x20) if c not in (0x09, 0x0A, 0x0D)]
    + [0x7F]
    + list(range(0x80, 0xA0))
    + [
        0x00AD, 0x200B, 0x200E, 0x200F, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E,
        0x2060, 0x2061, 0x2066, 0x2067, 0x2068, 0x2069, 0xFEFF, 0xFFFD,
    ]
    + list(range(0xE000, 0xF900))
)
_DROP_INVISIBLE_CHARS[0x0D] = " "
_SPEAKER_VARIANT_RE = re.compile(r"\[(?:Speaker|SPEAKER)[ _:]?(\d{1,2})\]|\[speaker_(\d{1,2})\]")
_FW_EVENT_MAP: dict[str, str] = {
    "笑": "[Laughter]", "笑い": "[Laughter]", "笑声": "[Laughter]", "웃음": "[Laughter]",
    "拍手": "[Applause]", "音楽": "[Music]", "音乐": "[Music]", "음악": "[Music]", "検閲": "[Bleep]",
}
_FW_SQUARE_RE = re.compile(r"［([^［］\n]{1,60})］|【([^【】\n]{1,60})】")
_STAR_TAG_RE = re.compile(r"\*+(\[[^\[\]\n]{1,60}\])\*+")
_BOLD_RE = re.compile(r"\*\*([^*\n]{1,200})\*\*")
_HEX_COLOR_RE = re.compile(r"\[[0-9A-Fa-f]{6,8}\]")
_EMPTY_SQUARE_RE = re.compile(r"\[\s*\]")
_SPECIAL_SURFACE_STRICT_RE = re.compile(
    r"\[(?P<bc>backchannel:)?speaker[: ](?P<k>\d{1,2})\]|\[pause:(?P<p>\d+(?:\.\d+)?)s?\]"
)


def _normalize_multispeaker_pause_turns(text: str) -> str:
    """Ensure multi-speaker `[speaker:k]` text with `[pause:x]` satisfies official `zonos3/prompt.py` `_tts_mode`.

    Official `zonos3/prompt.py:300` requires speaker-labelled text in pause mode to open with `[speaker:k]`
    and give every turn non-empty text (`TurnsTTS`). If a line opens with `[cue] [speaker:1] ...` or ends
    with an empty `[speaker:2]`, move leading cues inside turn 1 and drop empty speaker headers.
    """
    spk_matches = [
        m for m in _SPECIAL_SURFACE_STRICT_RE.finditer(text)
        if m.group("k") is not None and not m.group("bc")
    ]
    if not spk_matches:
        return text
    lead = text[: spk_matches[0].start()].strip()
    ends = [m.start() for m in spk_matches[1:]] + [len(text)]
    rebuilt: list[str] = []
    for idx, (m, end_pos) in enumerate(zip(spk_matches, ends)):
        turn_body = text[m.end() : end_pos].strip()
        if idx == 0 and lead:
            if not _has_spoken_chars(lead):
                turn_body = f"{lead} {turn_body}".strip()
            else:
                rebuilt.append(f"[speaker:1] {lead}")
        if turn_body:
            rebuilt.append(f"{m.group(0)} {turn_body}")
    return " ".join(rebuilt).strip() or text


def _apply_optional_zyphra_textnorm(text: str, language_code: str) -> str:
    """Apply `zyphra_textnorm` when installed, protecting `[speaker:k]` / `[pause:x]` per `zonos3/textnorm.py`."""
    if not language_code or not text:
        return text
    try:
        import zyphra_textnorm  # type: ignore[import-not-found]
    except ImportError:
        return text
    try:
        if not zyphra_textnorm.supported(language_code):
            return text
        keep, end = "\ue000", "\ue001"
        protected = _SPECIAL_SURFACE_STRICT_RE.sub(lambda m: keep + m.group(0) + end, text)
        normalizer = getattr(_apply_optional_zyphra_textnorm, "_norm", None)
        if normalizer is None:
            normalizer = zyphra_textnorm.Normalizer()
            setattr(_apply_optional_zyphra_textnorm, "_norm", normalizer)
        return str(normalizer.normalize(protected, language_code)).replace(keep, "").replace(end, "")
    except Exception:
        return text


def prepare_zonos3_speech_text(
    raw_text: str,
    *,
    language_code: str = "",
    pauses: bool = False,
    apply_textnorm: bool = False,
) -> str:
    """Prepare TTS input text identically for both `vLLM-Omni` and native `zonos3-serve`.

    Matches official `zonos3/engine.py` `_request_text` + `speak`:
    1. Removes invisible/bidi control chars, `**bold**`, `*[tag]*` asterisks, `[ ]`, and hex colors;
       normalizes `[Speaker 1]` / `[SPEAKER_1]` -> `[speaker:1]` and fullwidth `［笑］` -> `[Laughter]`,
       leaving all square-bracket `[tags]` verbatim as typed (`zonos3/tags.py`).
    2. Optionally normalizes numbers/currencies/dates via `zyphra_textnorm` while protecting
       `[speaker:k]`, `[backchannel:speaker:k]`, and `[pause:x]` (`zonos3/textnorm.py`).
    3. Drops `[pause:x]` shorter than `0.35 s` so BPE never reads `"[pause:0.2]"` aloud (`drop_short_pauses`).
    4. Strips enclosing quotes so Voice Design / CJK speech never stops early (`drop_enclosing_quote`).
    5. Normalizes `[speaker:k]` + `[pause:x]` turn headers so `zonos3-serve` `TurnsTTS` never throws 400.
    """
    text = str(raw_text or "").translate(_DROP_INVISIBLE_CHARS)
    if not text.strip():
        return ""
    if "[" in text:
        text = _SPEAKER_VARIANT_RE.sub(lambda m: f"[speaker:{m.group(1) or m.group(2)}]", text)
    if "［" in text or "【" in text:
        text = _FW_SQUARE_RE.sub(
            lambda m: _FW_EVENT_MAP.get((m.group(1) or m.group(2) or "").strip(), (m.group(1) or m.group(2) or "")),
            text,
        )
    if "*" in text:
        text = _STAR_TAG_RE.sub(lambda m: m.group(1), text)
        text = _BOLD_RE.sub(lambda m: m.group(1), text)
    if "[" in text:
        text = _HEX_COLOR_RE.sub(_smart_gap, text)
        text = _EMPTY_SQUARE_RE.sub(_smart_gap, text)

    def _clean_pause(match: re.Match[str]) -> str:
        try:
            sec = float(match.group(1))
        except ValueError:
            return _smart_gap(match)
        if sec < MIN_ZONOS3_PAUSE_SECONDS:
            return _smart_gap(match)
        formatted = f"{sec:.2f}".rstrip("0").rstrip(".")
        return f"[pause:{formatted}]"

    text = _ZONOS3_PAUSE_RE.sub(_clean_pause, text)
    if apply_textnorm and language_code:
        text = _apply_optional_zyphra_textnorm(text, language_code)
    text = drop_enclosing_quote(re.sub(r"[ \t\u3000]{2,}", " ", text).strip())
    if (pauses or has_zonos3_pause_tags(text)) and any(
        m.group("k") and not m.group("bc") for m in _SPECIAL_SURFACE_STRICT_RE.finditer(text)
    ):
        text = _normalize_multispeaker_pause_turns(text)
    from h3_app.audio.phonemes import normalize_trailing_colon

    return normalize_trailing_colon(re.sub(r"[ \t]{2,}", " ", text).strip())


def split_zonos3_speech_chunks(text: str, max_chars: int = 3800) -> list[str]:
    """Split speech text > 4096 chars into sentence-packed chunks matching Zyphra Studio `splitForReading`."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return []
    limit = max(200, min(4000, int(max_chars)))
    if len(cleaned) <= limit:
        return [cleaned]

    pieces: list[tuple[str, str]] = []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    for para in paragraphs:
        sents = [para] if len(para) <= limit else [
            s.strip() for s in re.split(r"(?<=[.!?;。！？；])\s*", para) if s.strip()
        ]
        for idx, sent in enumerate(sents):
            rem = sent
            sep = "\n\n" if idx == 0 else " "
            while len(rem) > limit:
                cut = rem.rfind(" ", 0, limit)
                if cut <= 0:
                    # Try CJK comma/clause punctuation before hard character cut
                    for p_ch in ("，", "、", ",", "；", ";"):
                        c2 = rem.rfind(p_ch, 0, limit)
                        if c2 > cut:
                            cut = c2 + 1
                at = cut if cut > 0 else limit
                head = rem[:at].strip()
                if head:
                    pieces.append((head, sep))
                rem = rem[at:].strip()
                sep = " "
            if rem:
                pieces.append((rem, sep))

    chunks: list[str] = []
    for piece_txt, sep in pieces:
        if chunks and len(chunks[-1]) + len(sep) + len(piece_txt) <= limit:
            chunks[-1] = f"{chunks[-1]}{sep}{piece_txt}"
        else:
            chunks.append(piece_txt)
    return chunks


@dataclass(frozen=True)
class ParsedTranscriptTurn:
    speaker_index: int
    speaker: str
    speaker_trait: str
    tagged_text: str
    plain_text: str


def _clause_signature(clause: str) -> str:
    """Normalize a clause for repetition-loop detection (strips `[tags]` and punctuation)."""
    bare = _BRACKET_TAG_RE.sub(" ", clause)
    bare = _INLINE_SPEAKER_RE.sub(" ", bare)
    bare = re.sub(r"[\s,.;:!?，。、；：！？「」『』“”\"'()（）\-—…]+", "", bare).lower()
    return bare


def trim_repetition_loop(text: str) -> str:
    """Truncate degenerate ASR repetition loops (both short exact loops and multi-sentence conversational loops)."""
    raw = str(text or "")
    if not raw:
        return raw

    # 1. Multi-sentence / multi-clause loop detection (catches 4-10 sentence paragraphs
    #    repeating with minor 1-word or [tag] variations in descriptive ASR).
    clause_re = re.compile(r"[^。！？.!?\n]+[。！？.!?\n]*")
    clauses = [m for m in clause_re.finditer(raw) if m.group(0).strip()]
    if len(clauses) >= 6:
        sigs = [_clause_signature(m.group(0)) for m in clauses]
        n = len(clauses)
        # Try block lengths W from 2..16 clauses; if block [i : i+W] repeats 2+ more times
        # consecutively (>=3 total occurrences, or >=2 occurrences for blocks >=4 clauses & >=60 chars)
        for i in range(n):
            if len(sigs[i]) < 2:
                continue
            max_w = min(18, (n - i) // 2)
            for w in range(2, max_w + 1):
                block = sigs[i : i + w]
                block_chars = sum(len(x) for x in block)
                if block_chars < 20:
                    continue
                repeats = 1
                pos = i + w
                while pos + w <= n:
                    cand = sigs[pos : pos + w]
                    # Allow up to 1 minor clause variation in longer blocks (w >= 5)
                    matches = sum(1 for a, b in zip(block, cand) if a == b or (len(a) >= 6 and (a in b or b in a)))
                    if matches >= w or (w >= 5 and matches >= w - 1):
                        repeats += 1
                        pos += w
                    else:
                        break
                min_needed = 2 if (w >= 4 and block_chars >= 55) else 3
                if repeats >= min_needed:
                    cut_at = clauses[i + w - 1].end()
                    raw = raw[:cut_at].strip()
                    break
            else:
                continue
            break

    # 2. Short exact phrase / token loop guard (e.g. "日本人と日本人と...")
    match = _REPEAT_LOOP_RE.search(raw)
    if match:
        raw = (raw[: match.start()] + match.group(1)).strip()
    return raw


def parse_zonos3_transcript(raw_text: str) -> list[ParsedTranscriptTurn]:
    """Parse a ZONOS3-Small speaker-labeled or descriptive ASR transcript into turns.

    Handles both:
    - Standard `speaker_labels=true` output (`[speaker:1] Hello... [speaker:2] Hi...`)
    - Descriptive ASR output (`[Speaker 1: male]\\n[loud, demanding]\\nWhere's my super suit?`)
    - Plain untagged text (returned as a single `speaker1` turn).
    """
    text = str(raw_text or "").strip()
    if not text:
        return []

    matches = list(_INLINE_SPEAKER_RE.finditer(text))
    if not matches:
        plain = strip_speech_tags(text)
        return [
            ParsedTranscriptTurn(
                speaker_index=1,
                speaker="speaker1",
                speaker_trait="",
                tagged_text=" ".join(text.split()),
                plain_text=plain or " ".join(text.split()),
            )
        ]

    turns: list[ParsedTranscriptTurn] = []
    traits: dict[int, str] = {}
    leading_prefix = ""
    if matches[0].start() > 0:
        head = " ".join(text[: matches[0].start()].split()).strip()
        if head:
            head_plain = strip_speech_tags(head)
            if head_plain:
                # Spoken words before the first `[speaker:k]` tag (e.g. continuation window):
                # keep them as an initial `speaker1` turn instead of dropping them.
                turns.append(
                    ParsedTranscriptTurn(
                        speaker_index=1,
                        speaker="speaker1",
                        speaker_trait="",
                        tagged_text=head,
                        plain_text=head_plain,
                    )
                )
            else:
                # Opening scene/music/delivery `[tags]` before `[speaker:1]`: attach to first turn.
                leading_prefix = head

    for idx, match in enumerate(matches):
        spk_num = int(match.group(1))
        trait = " ".join(str(match.group(2) or "").split()).strip()
        if trait and spk_num not in traits:
            traits[spk_num] = trait
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = " ".join(text[start:end].split()).strip()
        if leading_prefix:
            body = f"{leading_prefix} {body}".strip() if body else leading_prefix
            leading_prefix = ""
        if not body:
            continue
        plain = strip_speech_tags(body)
        turns.append(
            ParsedTranscriptTurn(
                speaker_index=spk_num,
                speaker=f"speaker{spk_num}",
                speaker_trait=traits.get(spk_num, trait),
                tagged_text=body,
                plain_text=plain or body,
            )
        )
    return turns


def format_turns_as_drama3_script(turns: list[ParsedTranscriptTurn], *, include_tags: bool = True) -> str:
    """Format parsed ZONOS3-Small turns into Drama 3 / Soundstage `speaker: text` lines."""
    lines: list[str] = []
    for turn in turns:
        body = turn.tagged_text if include_tags else turn.plain_text
        body = " ".join(str(body or "").split()).strip()
        if not body:
            continue
        lines.append(f"{turn.speaker}: {body}")
    return "\n".join(lines)


def format_turns_as_zonos3_multispeaker(turns: list[ParsedTranscriptTurn], *, include_tags: bool = True) -> str:
    """Format parsed turns into ZONOS3-Small native `[speaker:k]` multi-speaker TTS input."""
    blocks: list[str] = []
    for turn in turns:
        body = turn.tagged_text if include_tags else turn.plain_text
        body = " ".join(str(body or "").split()).strip()
        if not body:
            continue
        blocks.append(f"[speaker:{turn.speaker_index}] {body}")
    return "\n".join(blocks)


def build_zonos3_segments(
    turns: list[ParsedTranscriptTurn],
    duration: float,
    *,
    include_tags: bool = True,
) -> list[dict[str, Any]]:
    """Build proportional segment dicts from ZONOS3-Small turns when exact timestamps are unavailable."""
    if not turns:
        return []
    total_dur = max(0.0, float(duration or 0.0))
    weights = [max(1, len(t.plain_text or t.tagged_text)) for t in turns]
    total_w = float(sum(weights)) or 1.0
    cursor = 0.0
    segments: list[dict[str, Any]] = []
    for idx, (turn, weight) in enumerate(zip(turns, weights)):
        seg_dur = total_dur * (weight / total_w) if total_dur > 0 else 0.0
        start = round(cursor, 3)
        end = round(total_dur if idx == len(turns) - 1 else min(total_dur, cursor + seg_dur), 3)
        cursor = end
        entry: dict[str, Any] = {
            "start": start,
            "end": end,
            "speaker": turn.speaker,
            "text": turn.tagged_text if include_tags else turn.plain_text,
            "plain_text": turn.plain_text,
            "tagged_text": turn.tagged_text,
        }
        if turn.speaker_trait:
            entry["speaker_trait"] = turn.speaker_trait
        segments.append(entry)
    return segments


__all__ = [
    "DESCRIPTIVE_ASR_PROMPT",
    "DESCRIPTIVE_DIARIZED_ASR_PROMPT",
    "MIN_ZONOS3_PAUSE_SECONDS",
    "ParsedTranscriptTurn",
    "ZONOS3_CLEAN_STUDIO_ACOUSTICS",
    "adapt_drama3_text_for_zonos3",
    "build_zonos3_segments",
    "convert_pronunciation_notes_for_zonos3",
    "detect_speech_language",
    "drop_enclosing_quote",
    "format_turns_as_drama3_script",
    "format_turns_as_zonos3_multispeaker",
    "has_zonos3_pause_tags",
    "infer_transcript_language",
    "parse_zonos3_transcript",
    "prepare_zonos3_speech_text",
    "split_zonos3_speech_chunks",
    "strip_speech_tags",
    "trim_repetition_loop",
    "zonos3_line_instructions",
]
