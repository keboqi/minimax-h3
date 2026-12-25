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
from typing import Any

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

_SCOPED_OPEN_MAP: dict[str, str] = {
    "whisper": "[whispering]",
    "soft": "[softly]",
    "emphasis": "[emphatically]",
    "stress": "[with pointed stress]",
    "forceful": "[forcefully]",
    "fast": "[speaking quickly]",
    "slow": "[speaking slowly]",
}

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
_QUOTE_PAIRS: dict[str, str] = {
    "\u201c": "\u201d", "\u201e": "\u201c", "\u00ab": "\u00bb", "\u2039": "\u203a",
    "\u300c": "\u300d", "\u300e": "\u300f", "\u2018": "\u2019", '"': '"',
}
_GENERIC_XML_RE = re.compile(r"<[^>\r\n]+>")
_BRACKET_TAG_RE = re.compile(r"\[[^\[\]\r\n]+\]")
_SPEAKER_HEADER_RE = re.compile(
    r"^\[(?:speaker\s*[:\s]\s*(\d+)(?:\s*:\s*([^\]]+))?)\]$",
    re.IGNORECASE,
)
_INLINE_SPEAKER_RE = re.compile(
    r"[\[\u27e8](?:speaker\s*[:\s]\s*(\d+)(?:\s*:\s*([^\]\u27e9]+))?)[\]\u27e9]",
    re.IGNORECASE,
)
_REPEAT_LOOP_RE = re.compile(r"(.{4,120}?)(?:\s*\1){4,}", re.DOTALL)
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")


def detect_speech_language(text: str, language_hint: str = "") -> str:
    """Detect whether spoken text is primarily Chinese (`zh`) or English (`en`)."""
    hint = str(language_hint or "").strip().lower()
    if hint in {"zh", "zh-cn", "zh-tw", "chinese", "mandarin", "中文", "普通话", "汉语"}:
        return "zh"
    if hint in {"en", "en-us", "en-gb", "english", "英文", "英语"}:
        return "en"
    return "zh" if len(_CJK_RE.findall(str(text or ""))) >= 2 else "en"


def strip_speech_tags(text: str) -> str:
    """Remove bracketed `[...]` tags, Drama 3 XML/pause tags, and `{pronunciation}` notes."""
    # speaker_effects itself imports audio.pcm during package initialization.
    from h3_app.drama3.serving.speaker_effects import extract_speaker_effects
    cleaned, _effects = extract_speaker_effects(str(text or ""))
    cleaned = strip_notes(cleaned)
    cleaned = _PAUSE_RE.sub(" ", cleaned)
    cleaned = _SCOPED_OPEN_RE.sub(" ", cleaned)
    cleaned = _SCOPED_CLOSE_RE.sub(" ", cleaned)
    cleaned = _GENERIC_XML_RE.sub(" ", cleaned)
    cleaned = _BRACKET_TAG_RE.sub(" ", cleaned)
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


def adapt_drama3_text_for_zonos3(raw_text: str) -> str:
    """Deterministically adapt one Drama 3 line into ZONOS3-Small native TTS input.

    Preserves all `[...]` delivery cues and audible events verbatim, converts
    Drama 3 scoped XML tags to inline `[...]` cues, converts `<#x#>` pauses >= 0.35s
    into `[pause:x]`, drops short `[pause:x]` (< 0.35s) and enclosing quotes per official
    `zonos3/prompt.py`, and strips `{pronunciation}` notes and DSP vocal-effect tags.
    """
    from h3_app.drama3.serving.speaker_effects import extract_speaker_effects
    cleaned, _effects = extract_speaker_effects(str(raw_text or ""))
    cleaned = strip_notes(cleaned)

    def _replace_pause(match: re.Match[str]) -> str:
        try:
            sec = float(match.group(1))
        except ValueError:
            return " "
        if sec >= MIN_ZONOS3_PAUSE_SECONDS:
            formatted = f"{sec:.2f}".rstrip("0").rstrip(".")
            return f" [pause:{formatted}] "
        return " "

    cleaned = _PAUSE_RE.sub(_replace_pause, cleaned)
    cleaned = _ZONOS3_PAUSE_RE.sub(_replace_pause, cleaned)

    def _replace_scoped_open(match: re.Match[str]) -> str:
        tag = match.group(1).lower()
        cue = _SCOPED_OPEN_MAP.get(tag)
        return f" {cue} " if cue else " "

    cleaned = _SCOPED_OPEN_RE.sub(_replace_scoped_open, cleaned)
    cleaned = _SCOPED_CLOSE_RE.sub(" ", cleaned)
    cleaned = _GENERIC_XML_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?，。；：！？])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    cleaned = drop_enclosing_quote(cleaned)
    return cleaned or strip_notes(str(raw_text or "")).strip()


def has_zonos3_pause_tags(text: str) -> bool:
    """Return True when ``text`` contains any `[pause:x]` tag."""
    return bool(re.search(r"\[pause\s*:\s*\d+(?:\.\d+)?\]", str(text or ""), re.IGNORECASE))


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
    for idx, match in enumerate(matches):
        spk_num = int(match.group(1))
        trait = " ".join(str(match.group(2) or "").split()).strip()
        if trait and spk_num not in traits:
            traits[spk_num] = trait
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = " ".join(text[start:end].split()).strip()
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
    "adapt_drama3_text_for_zonos3",
    "build_zonos3_segments",
    "detect_speech_language",
    "drop_enclosing_quote",
    "format_turns_as_drama3_script",
    "format_turns_as_zonos3_multispeaker",
    "has_zonos3_pause_tags",
    "parse_zonos3_transcript",
    "strip_speech_tags",
    "trim_repetition_loop",
]
