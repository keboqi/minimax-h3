"""Pure segment helpers: timestamps, model replies, subtitles and the editor table.

A segment is ``{"start", "end", "speaker", "source", "translation", "dub"}`` with
times in seconds. ``dub`` False keeps the original voice for that line.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any, Iterable

from h3_app.audio.phonemes import keep_valid_notes

TABLE_HEADERS = ["#", "Start", "End", "Speaker", "Original", "Translation", "Dub"]
TABLE_TYPES = ["number", "str", "str", "str", "str", "str", "bool"]
DEFAULT_SPEAKER = "speaker1"
# "Dub into" this to keep the spoken language and fix or rewrite lines instead of translating them.
SAME_LANGUAGE = "Same as spoken"
TARGET_LANGUAGES = ("English", "Chinese", "Japanese", "Korean", "Spanish", "French", "German", "Portuguese",
                    "Italian", "Russian", "Arabic", "Indonesian", "Vietnamese", "Thai", "Cantonese")
MIN_SEGMENT_SECONDS = 0.05
LINE_VOICE_DIR = "line_voices"
LINE_VOICE_AUDIO_SUFFIXES = frozenset({".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus", ".webm"})
_LINE_VOICE_FILE_RE = re.compile(
    r"^line_voices/[0-9a-f]{12,64}\.(?:wav|flac|mp3|ogg|m4a|aac|opus|webm)$"
)


def normalize_line_voice(value: Any) -> dict | None:
    """Validate an optional per-line voice override (``library`` preset or session-owned ``upload``)."""
    if not isinstance(value, dict):
        return None
    kind = str(value.get("kind") or "").strip().lower()
    if kind == "library":
        key = str(value.get("key") or "").strip()
        if not key or len(key) > 256:
            return None
        out: dict[str, str] = {"kind": "library", "key": key}
        label = " ".join(str(value.get("label") or "").split()).strip()[:160]
        if label:
            out["label"] = label
        return out
    if kind == "upload":
        rel = str(value.get("file") or "").strip().replace("\\", "/")
        if not _LINE_VOICE_FILE_RE.fullmatch(rel):
            return None
        name = " ".join(str(value.get("name") or "").split()).strip()[:160] or rel.rsplit("/", 1)[-1]
        out = {"kind": "upload", "file": rel, "name": name}
        transcript = " ".join(str(value.get("transcript") or "").splitlines()).strip()[:1000]
        if transcript:
            out["transcript"] = transcript
        return out
    return None


def matching_updates(lines, updates, identity):
    """Match delayed results once each, preferring the old position and skipping ambiguous moves."""
    positions = {}
    for index, line in enumerate(lines):
        positions.setdefault(identity(line), set()).add(index)
    for (old_index, *key), update in updates.items():
        candidates = positions.get(tuple(key))
        if not candidates:
            continue
        if old_index in candidates:
            index = old_index
        elif len(candidates) == 1:
            index = next(iter(candidates))
        else:
            continue
        candidates.remove(index)
        yield lines[index], update


def parse_time(value: Any) -> float | None:
    """Seconds from ``73.5``, ``"01:13.500"``, ``"0:01:13,5"`` or ``"73.5s"``; None when unreadable."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    text = str(value).strip().lower().removesuffix("s").replace(",", ".")
    if not text:
        return None
    try:
        total = 0.0
        for part in text.split(":"):
            total = total * 60 + float(part.strip() or 0)
        return max(0.0, total)
    except ValueError:
        return None


def format_time(seconds: float, *, hours: bool = False) -> str:
    milliseconds = max(0, int(round(float(seconds) * 1000)))
    h, rest = divmod(milliseconds, 3_600_000)
    m, rest = divmod(rest, 60_000)
    s, ms = divmod(rest, 1000)
    if hours or h:
        return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
    return f"{m:02d}:{s:02d}.{ms:03d}"


def srt_time(seconds: float) -> str:
    milliseconds = max(0, int(round(float(seconds) * 1000)))
    h, rest = divmod(milliseconds, 3_600_000)
    m, rest = divmod(rest, 60_000)
    s, ms = divmod(rest, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def speaker_id(value: Any, fallback: int = 1) -> str:
    """``"Speaker 2"``, ``2`` or ``"spk_2"`` → ``speaker2``; free names are kept, trimmed."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 1:
        return f"speaker{int(value)}"
    text = str(value or "").strip()
    if not text:
        return f"speaker{max(1, fallback)}"
    match = re.fullmatch(r"(?:speaker|spk|s)[\s_-]*(\d+)", text, re.IGNORECASE)
    return f"speaker{int(match.group(1))}" if match else text[:40]


def _visual_speaker(value: Any, start: float, end: float) -> dict | None:
    """A frame reference for the line's speaker, when a video reply provides one."""
    if not isinstance(value, dict):
        return None
    time = parse_time(value.get("time"))
    visibility = value.get("visibility")
    if time is None or not math.isfinite(time) or not start <= time <= end:
        return None
    if visibility not in ("on_screen", "off_screen", "uncertain"):
        return None
    hint = {"time": round(time, 3), "visibility": visibility}
    if visibility == "on_screen":
        center = value.get("face_center")
        if not isinstance(center, list) or len(center) != 2 or not all(
            type(point) in (int, float) and 0 <= point <= 1 for point in center
        ):
            return None
        hint["face_center"] = center.copy()
    return hint


def normalize(segments: Iterable[dict]) -> list[dict]:
    """Sorted, valid segments with consistent keys; unreadable or empty rows are dropped."""
    cleaned = []
    for raw in segments:
        if not isinstance(raw, dict):
            continue
        start = parse_time(raw.get("start", raw.get("start_time")))
        end = parse_time(raw.get("end", raw.get("end_time")))
        source = str(raw.get("source", raw.get("source_text", raw.get("text", ""))) or "").strip()
        translation = str(raw.get("translation", raw.get("translated_text", "")) or "").strip()
        if start is None or end is None or not (source or translation):
            continue
        segment = {
            "start": round(start, 3),
            "end": round(max(end, start + MIN_SEGMENT_SECONDS), 3),
            "speaker": speaker_id(raw.get("speaker")),
            "source": source,
            "translation": translation,
            "dub": bool(raw.get("dub", True)),
        }
        hint = _visual_speaker(raw.get("visual_speaker"), segment["start"], segment["end"])
        if hint is not None:
            segment["visual_speaker"] = hint
        drama3_text = " ".join(str(raw.get("drama3_text") or "").splitlines()).strip()
        if drama3_text:
            segment["drama3_text"] = drama3_text
        breeze_text = " ".join(str(raw.get("breeze_text") or "").splitlines()).strip()
        if breeze_text:
            segment["breeze_text"] = breeze_text
        breeze_instructions = " ".join(str(raw.get("breeze_instructions") or "").split()).strip()
        if breeze_instructions:
            segment["breeze_instructions"] = breeze_instructions
        voice = normalize_line_voice(raw.get("voice"))
        if voice is not None:
            segment["voice"] = voice
        cleaned.append(segment)
    cleaned.sort(key=lambda segment: (segment["start"], segment["end"]))
    return cleaned


# ---------------------------------------------------------------------------
# Model replies
# ---------------------------------------------------------------------------


def _json_payload(text: str) -> Any:
    text = str(text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # A reply that wraps the JSON in prose: take the outermost object or array.
    pairs = [(text.find(opener), opener, closer) for opener, closer in (("{", "}"), ("[", "]"))]
    for first, _opener, closer in sorted(pair for pair in pairs if pair[0] != -1):
        last = text.rfind(closer)
        if last > first:
            try:
                return json.loads(text[first:last + 1])
            except json.JSONDecodeError:
                continue
    from h3_app.llm import repair_json
    repaired = repair_json(text)
    if repaired is not None:
        return repaired
    raise ValueError("The reply is not valid JSON.")


def parse_transcript_reply(text: str) -> tuple[list[dict], dict[str, str]]:
    """Segments and ``{speaker: description}`` from a transcription reply.

    Accepts ``{"speakers": [...], "segments": [...]}`` or a bare segment array.
    """
    transcript = parse_transcript(text)
    return transcript["segments"], transcript["speakers"]


def parse_transcript(text: str) -> dict:
    data = _json_payload(text)
    speakers: dict[str, str] = {}
    transcript = {"speakers": speakers}
    if isinstance(data, dict):
        if isinstance(data.get("overlaps"), list):
            transcript["overlaps"] = data["overlaps"]
        for index, entry in enumerate(data.get("speakers") or [], 1):
            entry = entry if isinstance(entry, dict) else {"description": str(entry)}
            key = speaker_id(entry.get("id") or entry.get("speaker") or entry.get("name"), index)
            speakers[key] = str(entry.get("description") or "").strip()
        data = data.get("segments")
    if not isinstance(data, list):
        raise ValueError("The reply has no segments array.")
    found = normalize(data)
    from .enhance import clean_breeze_fields, clean_drama3_text, strip_drama3_to_plain

    for segment in found:
        if "drama3_text" in segment:
            segment["translation"] = strip_drama3_to_plain(segment["translation"])
            cleaned_d3 = clean_drama3_text(
                segment["drama3_text"],
                plain_fallback=segment["translation"] or segment["source"],
                verify_words=False,
            )
            if cleaned_d3:
                segment["drama3_text"] = cleaned_d3
            else:
                segment.pop("drama3_text", None)
        else:
            segment["translation"] = keep_valid_notes(segment["translation"])
        if "breeze_text" in segment or "breeze_instructions" in segment:
            b_txt, b_inst = clean_breeze_fields(
                segment.get("breeze_text", ""),
                segment.get("breeze_instructions", ""),
            )
            if b_txt:
                segment["breeze_text"] = b_txt
            else:
                segment.pop("breeze_text", None)
            if b_inst:
                segment["breeze_instructions"] = b_inst
            else:
                segment.pop("breeze_instructions", None)
    return {**transcript, "segments": found}


def transcript_overlaps(raw: list, speakers: set[str], duration: float = 0.0) -> list[dict]:
    """Validated Gemini overlap hints on the media timeline."""
    def timestamp(value: Any) -> float | None:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                return float(value) if math.isfinite(value) and value >= 0 else None
            except OverflowError:
                return None
        if isinstance(value, str) and re.fullmatch(r"\d+(?::\d+){0,2}(?:[.,]\d+)?s?", value.strip()):
            parsed = parse_time(value)
            if parsed is not None and math.isfinite(parsed):
                return parsed
        return None

    found = {}
    for row in raw:
        if not isinstance(row, dict) or not isinstance(row.get("speakers"), list):
            continue
        ids = row["speakers"]
        if not all(isinstance(speaker, str) and speaker.strip() for speaker in ids):
            continue
        ids = tuple(sorted({speaker_id(speaker) for speaker in ids}))
        if not set(ids).issubset(speakers):
            continue
        start, end = timestamp(row.get("start")), timestamp(row.get("end"))
        if start is None or end is None:
            continue
        start, end = round(start, 3), round(end, 3)
        if end > start and len(ids) >= 2 and (not duration or end <= duration):
            found[start, end, ids] = {"start": start, "end": end, "speakers": list(ids)}
    return [found[key] for key in sorted(found)]


def parse_translation_reply(text: str, count: int) -> list[str]:
    """``count`` translations from a JSON array reply (strings, or objects with a text field)."""
    data = _json_payload(text)
    if isinstance(data, dict):
        data = data.get("translations") or data.get("lines") or data.get("items")
    if not isinstance(data, list):
        raise ValueError("The reply is not a JSON array.")
    texts = []
    for item in data:
        if isinstance(item, dict):
            item = item.get("translation") or item.get("text") or item.get("translated_text") or ""
        texts.append(keep_valid_notes(str(item or "").strip()))
    if len(texts) != count:
        raise ValueError(f"Expected {count} translations, got {len(texts)}.")
    return texts


def parse_lines_reply(text: str, count: int) -> list[dict[str, str]]:
    """``count`` line replies from a JSON array of strings or objects with translation/drama3/breeze fields."""
    from .enhance import strip_drama3_to_plain

    data = _json_payload(text)
    if isinstance(data, dict):
        for key in ("items", "translations", "lines", "segments"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        raise ValueError("The reply is not a JSON array.")
    entries: list[dict[str, str]] = []
    for item in data:
        if isinstance(item, dict):
            raw_tr = None
            for key in ("translation", "translated_text", "text"):
                if key in item and item[key] is not None:
                    raw_tr = str(item[key]).strip()
                    break
            raw_d3 = None
            for key in ("drama3_text", "drama3"):
                if key in item and item[key] is not None:
                    raw_d3 = " ".join(str(item[key]).splitlines()).strip()
                    break
            raw_bt = (
                " ".join(str(item["breeze_text"]).splitlines()).strip()
                if item.get("breeze_text") is not None else None
            )
            raw_bi = (
                " ".join(str(item["breeze_instructions"]).split()).strip()
                if item.get("breeze_instructions") is not None else None
            )
            plain = strip_drama3_to_plain(raw_tr) if (raw_tr and raw_d3 is not None) else keep_valid_notes(raw_tr or "")
            entry: dict[str, str] = {"translation": plain}
            if raw_d3 is not None:
                entry["drama3_text"] = raw_d3
            if raw_bt is not None:
                entry["breeze_text"] = raw_bt
            if raw_bi is not None:
                entry["breeze_instructions"] = raw_bi
            entries.append(entry)
        else:
            entries.append({"translation": keep_valid_notes(str(item or "").strip())})
    if len(entries) != count:
        raise ValueError(f"Expected {count} lines, got {len(entries)}.")
    return entries


# ---------------------------------------------------------------------------
# Subtitles
# ---------------------------------------------------------------------------


def to_srt(segments: Iterable[dict], field: str) -> str:
    blocks = []
    for segment in segments:
        text = str(segment.get(field) or "").strip()
        if text:
            blocks.append(f"{len(blocks) + 1}\n{srt_time(segment['start'])} --> {srt_time(segment['end'])}\n{text}\n")
    return "\n".join(blocks)


# ---------------------------------------------------------------------------
# Editor table
# ---------------------------------------------------------------------------


def to_rows(segments: Iterable[dict]) -> list[list]:
    return [[index, format_time(s["start"]), format_time(s["end"]), s["speaker"], s["source"],
             s["translation"], bool(s.get("dub", True))] for index, s in enumerate(segments, 1)]


def _cell(row, index, default=""):
    try:
        value = row[index]
    except (IndexError, KeyError, TypeError):
        return default
    return default if value is None or value != value else value  # NaN from pandas → default


def _truthy(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "no", "off"}
    return bool(value)


def row_segment(row) -> dict | None:
    """One editor row as a segment; None while it lacks a readable start, end or any text."""
    start, end = parse_time(_cell(row, 1)), parse_time(_cell(row, 2))
    source, translation = str(_cell(row, 4)).strip(), str(_cell(row, 5)).strip()
    if start is None or end is None or not (source or translation):
        return None
    return {"start": start, "end": end, "speaker": _cell(row, 3) or DEFAULT_SPEAKER,
            "source": source, "translation": translation, "dub": _truthy(_cell(row, 6, True))}


def table_rows(rows: Any) -> list:
    """The editor's rows as lists, from lists, a pandas DataFrame or Gradio's ``{"data": ...}``."""
    if hasattr(rows, "values") and hasattr(rows, "columns"):
        rows = rows.values.tolist()
    if isinstance(rows, dict):
        rows = rows.get("data") or []
    return list(rows or [])


def from_rows(rows: Any) -> list[dict]:
    """Segments from the editor's rows (lists, or a pandas DataFrame), keeping the user's edits."""
    return normalize(segment for segment in map(row_segment, table_rows(rows)) if segment is not None)


def parse_line_numbers(text: str, count: int) -> list[int]:
    """Zero-based indices from ``"3, 5-7"`` (one-based, as the table shows them); empty means none."""
    indices: set[int] = set()
    for part in re.split(r"[,\s]+", str(text or "").strip()):
        if not part:
            continue
        first, _, last = part.partition("-")
        try:
            low, high = int(first), int(last or first)
        except ValueError as exc:
            raise ValueError(f"{part!r} is not a line number or range.") from exc
        indices.update(range(min(low, high) - 1, max(low, high)))
    bad = sorted(index + 1 for index in indices if not 0 <= index < count)
    if bad:
        raise ValueError(f"No line {bad[0]}; the table has {count} line(s).")
    return sorted(indices)
