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
ZONOS3_CLEAN_STUDIO_ACOUSTICS = "Clean, full-bandwidth studio recording."

_SCOPED_OPEN_MAP: dict[str, str] = {
    "whisper": "[whispering]",
    "soft": "[softly]",
    "emphasis": "[emphatic]",
    "stress": "[with pointed stress]",
    "forceful": "[forcefully]",
    "fast": "[speaking quickly]",
    "slow": "[speaking slowly]",
}

_EFFECT_ACTING_MAP: dict[str, str] = {
    "intimate_whisper": "[whispering]",
    "megaphone": "[calling out, projecting]",
    "stadium_announcement": "[calling out, projecting]",
    "far": "[calling out, projecting]",
    "monster_voice": "[low, menacing growl]",
    "ghost_spirit": "[hushed, ethereal]",
    "dream_sequence": "[hushed, ethereal]",
    "giant_titan": "[deep, commanding]",
    "ancient_god": "[deep, commanding]",
    "fairy_tiny": "[light, bright]",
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


def _join_around_removed_cue(before: str, after: str) -> str:
    left = before.rstrip()
    right = after.lstrip()
    if not left:
        return right
    if not right:
        return left
    if right[0] in ",.;:!?，。；：！？":
        return f"{left}{right}"
    if _WIDE_SCRIPT_CHAR_RE.match(left[-1]) and (
        _WIDE_SCRIPT_CHAR_RE.match(right[0]) or right[0] in "“‘「『（("
    ):
        return f"{left}{right}"
    if left[-1] in "，、。！？；：“‘「『（(":
        return f"{left}{right}"
    return f"{left} {right}"


def _hoist_drama3_sentence_opening_cue(sentence: str) -> str:
    """Move a Drama 3 post-opening delivery cue to the front of its sentence for ZONOS3-Small.

    Drama 3's script rules forbid opening a line with `[cue]`, forcing writers and `lint.py`
    to place a sentence's primary emotion cue after its opening words or first comma
    (e.g. `I got [bursting with excitement] the job.`, `我在桥边，[urgent, low] 别走大路。`).
    ZONOS3-Small is trained with sentence/turn delivery cues preceding the words they shape;
    leaving the opening words un-cued makes ZONOS3-Small start in the calm reference voice's
    neutral prosody and dampens the emotional shift.
    """
    lead_ws_len = len(sentence) - len(sentence.lstrip())
    lead_ws = sentence[:lead_ws_len]
    body = sentence[lead_ws_len:]
    if not body:
        return sentence

    # Preserve any leading `[speaker:k]` control token at index 0.
    speaker_prefix = ""
    first_tag = _BRACKET_TAG_RE.match(body)
    if first_tag and _is_control_tag(first_tag.group(0)) and "speaker" in first_tag.group(0).lower():
        speaker_prefix = body[: first_tag.end()].rstrip() + " "
        body = body[first_tag.end() :].lstrip()

    tags = list(_BRACKET_TAG_RE.finditer(body))
    if not tags:
        return sentence

    # If a delivery cue already stands before the first spoken character, keep native order.
    for m in tags:
        if _has_spoken_chars(body[: m.start()]):
            break
        if _is_delivery_cue_tag(m.group(0)):
            return sentence

    # Inspect the first delivery cue in this sentence.
    first_delivery = next((m for m in tags if _is_delivery_cue_tag(m.group(0))), None)
    if first_delivery is None:
        return sentence
    before = body[: first_delivery.start()]
    after = body[first_delivery.end() :]
    if not _has_spoken_chars(after):
        return sentence
    # Never hoist across an explicit `[pause:x]` gap.
    if has_zonos3_pause_tags(before):
        return sentence

    before_plain = _BRACKET_TAG_RE.sub(" ", before).strip()
    # Allow at most one short opening phrase/clause (<=8 words, <=12 CJK chars, <=1 internal comma).
    wide_count = len(_WIDE_SCRIPT_CHAR_RE.findall(before_plain))
    word_count = sum(
        1 for tok in _WIDE_SCRIPT_CHAR_RE.sub(" ", before_plain).split() if any(c.isalnum() for c in tok)
    )
    trimmed_clause = before_plain.rstrip(",，、;；:：— ")
    internal_breaks = sum(ch in ",，、;；:：—" for ch in trimmed_clause)
    if wide_count > 12 or word_count > 8 or internal_breaks > 0:
        return sentence

    joined = _join_around_removed_cue(before, after)
    return f"{lead_ws}{speaker_prefix}{first_delivery.group(0)} {joined}".rstrip()


def _hoist_sentence_cues(text: str) -> str:
    """Apply `_hoist_drama3_sentence_opening_cue` across each sentence span without splitting `[tags]`."""
    spans: list[str] = []
    pos = 0
    n = len(text)
    # Walk sentence terminators outside `[...]` brackets.
    in_bracket = 0
    for idx, ch in enumerate(text):
        if ch == "[":
            in_bracket += 1
        elif ch == "]":
            in_bracket = max(0, in_bracket - 1)
        elif not in_bracket and ch in ".!?。！？":
            # Consume consecutive terminators/closing quotes (`?!`, `。”`, `！」`).
            nxt = idx + 1
            if nxt < n and text[nxt] in ".!?。！？":
                continue
            end = nxt
            while end < n and text[end] in "\u201d\u2019\u300d\u300f\"')）":
                end += 1
            spans.append(text[pos:end])
            pos = end
    if pos < n:
        spans.append(text[pos:])
    if not spans:
        return text
    rebuilt = [_hoist_drama3_sentence_opening_cue(span) for span in spans]
    out = ""
    for piece in rebuilt:
        if not piece:
            continue
        if out and not out[-1].isspace() and not piece[0].isspace():
            if not _WIDE_SCRIPT_CHAR_RE.match(out[-1]):
                out += " "
        out += piece
    return out.strip()


def _effect_acting_cue(effects: Sequence[str], existing_delivery_cues: list[str]) -> str:
    """Translate vocal/proximity `<effect>` tags into a vocal-acting `[cue]` when not redundant."""
    joined = " ".join(existing_delivery_cues)
    for raw_eff in effects:
        eff = str(raw_eff or "").strip().lower()
        cue = _EFFECT_ACTING_MAP.get(eff)
        if not cue:
            continue
        if eff == "intimate_whisper":
            if not _WHISPER_HINT_RE.search(joined):
                return cue
        elif eff in ("megaphone", "stadium_announcement", "far"):
            if not _PROJECT_HINT_RE.search(joined):
                return cue
        elif not existing_delivery_cues:
            return cue
    return ""


def adapt_drama3_text_for_zonos3(raw_text: str, *, speaker_effects: Sequence[str] = ()) -> str:
    """Deterministically adapt one Drama 3 line into ZONOS3-Small native TTS input.

    - Preserves all `[...]` delivery cues and audible events verbatim.
    - Hoists Drama 3 post-opening delivery cues (`Opening words, [cue] rest`) to open their
      sentence so ZONOS3-Small enters the intended emotion from syllable 1 instead of locking
      to the calm reference clip's prosody.
    - Unwraps word-level `<emphasis>` / `<stress>` cleanly when the line already carries a
      delivery cue (preventing `[emphatically]` from overwriting `[softly]` / `[quietly amazed]`),
      while converting `<whisper>`, `<soft>`, `<forceful>`, `<fast>`, `<slow>` without inserting
      spurious ASCII spaces inside CJK text.
    - Translates vocal-acting effect tags (`<intimate_whisper>`, `<far>`, `<megaphone>`, etc.)
      into non-redundant acting cues while leaving channel/room DSP tags to Soundstage's mixer.
    - Converts `<#x#>` pauses >= 0.35s into `[pause:x]`, drops short `[pause:x]` (< 0.35s) and
      enclosing quotes per official `zonos3/prompt.py`, and strips `{pronunciation}` notes.
    """
    from h3_app.drama3.serving.speaker_effects import extract_speaker_effects
    cleaned, inline_effects = extract_speaker_effects(str(raw_text or ""))
    all_effects = tuple(dict.fromkeys([*(str(e).lower() for e in speaker_effects if e), *inline_effects]))
    cleaned = strip_notes(cleaned)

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

    has_explicit_delivery = any(
        _is_delivery_cue_tag(m.group(0)) for m in _BRACKET_TAG_RE.finditer(cleaned)
    ) or bool(re.search(r"<(?:whisper|soft|forceful|fast|slow)>", cleaned, re.IGNORECASE))

    def _replace_scoped_pair(match: re.Match[str]) -> str:
        tag = match.group(1).lower()
        inner = match.group(2).strip()
        if not inner:
            return _smart_gap(match)
        if tag in ("emphasis", "stress") and has_explicit_delivery:
            return inner
        cue = _SCOPED_OPEN_MAP.get(tag)
        return f" {cue} {inner}" if cue else inner

    cleaned = _SCOPED_PAIR_RE.sub(_replace_scoped_pair, cleaned)

    def _replace_scoped_open(match: re.Match[str]) -> str:
        tag = match.group(1).lower()
        if tag in ("emphasis", "stress") and has_explicit_delivery:
            return _smart_gap(match)
        cue = _SCOPED_OPEN_MAP.get(tag)
        return f" {cue} " if cue else _smart_gap(match)

    cleaned = _SCOPED_OPEN_RE.sub(_replace_scoped_open, cleaned)
    cleaned = _SCOPED_CLOSE_RE.sub(_smart_gap, cleaned)
    cleaned = _GENERIC_XML_RE.sub(_smart_gap, cleaned)
    cleaned = re.sub(r"\s+([,.;:!?，。；：！？])", r"\1", cleaned)
    cleaned = re.sub(r"([，。；：！？、])\s+(?=[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    cleaned = drop_enclosing_quote(cleaned)
    cleaned = _hoist_sentence_cues(cleaned)

    if all_effects:
        current_cues = [m.group(0) for m in _BRACKET_TAG_RE.finditer(cleaned) if _is_delivery_cue_tag(m.group(0))]
        acting_cue = _effect_acting_cue(all_effects, current_cues)
        if acting_cue and cleaned:
            cleaned = f"{acting_cue} {cleaned}"

    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned or strip_notes(str(raw_text or "")).strip()


def zonos3_line_instructions(adapted_text: str) -> str:
    """Build `<system>` `instructions` for one cloned ZONOS3-Small turn from its adapted cues.

    - Plain lines without cues keep `ZONOS3_STUDIO_INSTRUCTION` verbatim (preserving existing
      saved-take keys and clean close-mic studio quality).
    - Single-emotion lines opening with a delivery `[cue]` mirror that cue in `<system>`
      (matching official Zyphra Studio `dialogue.ts` / `grid.ts` / `director.ts` per-line
      `instructions`) paired with `"Clean, full-bandwidth studio recording."` instead of
      `"Close-miked delivery..."` (which otherwise dampens shouting, projection, and excitement).
    - Multi-cue or mid-line shifting lines prime expressive cue-following without locking the
      entire turn to only one half of the shift.
    """
    from h3_app.audio.serving import ZONOS3_STUDIO_INSTRUCTION, ensure_zonos3_studio_instruction

    text = str(adapted_text or "").strip()
    tags = [m for m in _BRACKET_TAG_RE.finditer(text)]
    delivery_matches = [m for m in tags if _is_delivery_cue_tag(m.group(0))]
    audible_matches = [m for m in tags if _is_audible_event_tag(m.group(0))]

    if not delivery_matches and not audible_matches:
        return ZONOS3_STUDIO_INSTRUCTION

    unique_cues: list[str] = []
    for m in delivery_matches:
        inner = " ".join(m.group(0)[1:-1].split()).strip()
        if inner and inner.casefold() not in {c.casefold() for c in unique_cues}:
            unique_cues.append(inner)

    if len(unique_cues) == 1:
        first_m = delivery_matches[0]
        opens_turn = not _has_spoken_chars(text[: first_m.start()])
        if opens_turn:
            cue = unique_cues[0]
            sentence = cue[:1].upper() + cue[1:]
            if sentence[-1:] not in ".!?。！？":
                sentence += "."
            # If the cue already names an acoustic space, respect it; else add clean studio acoustics
            # without "Close-miked delivery" fighting high-energy/projected acting.
            if ensure_zonos3_studio_instruction(cue) == cue:
                return sentence
            return f"{sentence} {ZONOS3_CLEAN_STUDIO_ACOUSTICS}"

    if unique_cues:
        return f"Expressive performance following inline delivery cues. {ZONOS3_CLEAN_STUDIO_ACOUSTICS}"
    return f"Natural expressive performance. {ZONOS3_CLEAN_STUDIO_ACOUSTICS}"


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
    return re.sub(r"[ \t]{2,}", " ", text).strip()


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
