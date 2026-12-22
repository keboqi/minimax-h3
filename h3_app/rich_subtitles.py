"""Shared rich subtitle style specification, defaults, and option validation.

Single source of truth for the 9 subtitle styles (classic, vn, rpg, cinema, ensemble,
bubble, kinetic, lower_third, caption) and unified appearance/avatar/speaker options
used across Soundstage, Storyboard, and Dubbing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from h3_app.errors import H3Error

SUBTITLE_STYLES: tuple[tuple[str, str], ...] = (
    ("classic", "Classic"),
    ("vn", "Visual Novel"),
    ("rpg", "RPG Box"),
    ("cinema", "Cinematic"),
    ("ensemble", "Ensemble Lanes"),
    ("bubble", "Speech Bubble"),
    ("kinetic", "Kinetic Pop"),
    ("lower_third", "Lower-Third"),
    ("caption", "Broadcast CC"),
)
SUBTITLE_STYLE_IDS: tuple[str, ...] = tuple(key for key, _ in SUBTITLE_STYLES)
AVATAR_FREE_STYLES: frozenset[str] = frozenset()

DEFAULT_SOUNDSTAGE_SUBTITLE_STYLE = "cinema"
DEFAULT_VIDEO_SUBTITLE_STYLE = "classic"
DEFAULT_SUBTITLE_SIZE = 100
DEFAULT_AVATAR_SIZE = 50
DEFAULT_AVATAR_HOLD = 18
AVATAR_HOLD_RANGE = (0, 86400)
DEFAULT_DIALOGUE_OPACITY = 30
DEFAULT_CLASSIC_OPACITY = 66
DEFAULT_SPEAKER_NAME = "Narrator"

SUBTITLE_SIZES: tuple[int, int, int] = (50, 200, 10)
AVATAR_SIZES: tuple[int, int, int] = (50, 160, 10)
DIALOGUE_OPACITIES: tuple[int, int, int] = (0, 100, 5)
SECONDARY_SIZES: tuple[int, int, int] = (60, 110, 5)
DEFAULT_SECONDARY_SIZE = 78
AVATAR_MODES: tuple[str, ...] = ("per_speaker", "single")
TRANSLATION_DISPLAY_MODES: tuple[str, ...] = ("original", "bilingual", "translated")
DEFAULT_TRANSLATION_DISPLAY = "bilingual"
BILINGUAL_ORDERS: tuple[str, ...] = ("original_first", "translation_first")
DEFAULT_BILINGUAL_ORDER = "original_first"

_TRANSLATION_DISPLAY_ALIASES: dict[str, str] = {
    "source": "original",
    "both": "bilingual",
    "translation": "translated",
}


def normalize_translation_display(value: Any, *, default: str = DEFAULT_TRANSLATION_DISPLAY) -> str:
    key = str(value or "").strip().lower()
    key = _TRANSLATION_DISPLAY_ALIASES.get(key, key)
    if key in TRANSLATION_DISPLAY_MODES:
        return key
    return default if default in TRANSLATION_DISPLAY_MODES else DEFAULT_TRANSLATION_DISPLAY


def normalize_bilingual_order(value: Any, *, default: str = DEFAULT_BILINGUAL_ORDER) -> str:
    key = str(value or "").strip().lower()
    if key in BILINGUAL_ORDERS:
        return key
    return default if default in BILINGUAL_ORDERS else DEFAULT_BILINGUAL_ORDER


def normalize_subtitle_style(value: Any, *, default: str = DEFAULT_VIDEO_SUBTITLE_STYLE) -> str:
    key = str(value or "").strip().lower()
    if key in SUBTITLE_STYLE_IDS:
        return key
    return default if default in SUBTITLE_STYLE_IDS else DEFAULT_VIDEO_SUBTITLE_STYLE


def style_supports_avatars(style: str) -> bool:
    return normalize_subtitle_style(style) not in AVATAR_FREE_STYLES


def subtitle_styles_payload() -> list[dict[str, str]]:
    return [{"id": key, "label": label} for key, label in SUBTITLE_STYLES]


def clamp_int(value: Any, *, default: int, low: int, high: int, error_message: str) -> int:
    if value is None or value == "":
        return default
    try:
        parsed = int(round(float(value)))
    except (TypeError, ValueError, OverflowError) as exc:
        raise H3Error(error_message) from exc
    return max(low, min(high, parsed))


@dataclass(frozen=True)
class RichSubtitleOptions:
    """Unified rich subtitle rendering options shared across studios."""

    style: str = DEFAULT_VIDEO_SUBTITLE_STYLE
    size: int = DEFAULT_SUBTITLE_SIZE
    opacity: int = DEFAULT_CLASSIC_OPACITY
    karaoke: bool = True
    show_speaker: bool = False
    default_speaker: str = DEFAULT_SPEAKER_NAME
    show_avatar: bool = False
    avatar_mode: str = "single"
    avatar_id: str = ""
    avatar_flip_x: bool = False
    avatar_size: int = DEFAULT_AVATAR_SIZE
    speaker_avatars: dict[str, str] = field(default_factory=dict)
    avatar_hold: int = DEFAULT_AVATAR_HOLD
    translation_display: str = DEFAULT_TRANSLATION_DISPLAY
    bilingual_order: str = DEFAULT_BILINGUAL_ORDER
    secondary_size: int = DEFAULT_SECONDARY_SIZE
    secondary_karaoke: bool = True
    auto_split: bool = False

    @property
    def uses_canvas_overlay(self) -> bool:
        """True when burn-in requires the Canvas overlay renderer rather than plain FFmpeg libass."""
        return self.style != "classic" or self.has_active_avatar

    @property
    def has_active_avatar(self) -> bool:
        if not self.show_avatar or not style_supports_avatars(self.style):
            return False
        if self.avatar_mode == "single":
            return bool(self.avatar_id.strip())
        return bool(self.speaker_avatars)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(
        cls,
        raw: Any,
        *,
        default_style: str = DEFAULT_VIDEO_SUBTITLE_STYLE,
        default_opacity: int | None = None,
        default_show_speaker: bool = False,
        default_show_avatar: bool = False,
        default_translation_display: str = DEFAULT_TRANSLATION_DISPLAY,
        default_bilingual_order: str = DEFAULT_BILINGUAL_ORDER,
    ) -> "RichSubtitleOptions":
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise H3Error("Invalid subtitle options.")

        raw_style = raw.get("style", raw.get("subtitle_style"))
        if raw_style is not None and str(raw_style).strip():
            style_key = str(raw_style).strip().lower()
            if style_key not in SUBTITLE_STYLE_IDS:
                raise H3Error(f"Choose a valid subtitle style ({', '.join(SUBTITLE_STYLE_IDS)}).")
            style = style_key
        else:
            style = normalize_subtitle_style(default_style)

        size = clamp_int(
            raw.get("size", raw.get("subtitle_size")),
            default=DEFAULT_SUBTITLE_SIZE,
            low=SUBTITLE_SIZES[0],
            high=SUBTITLE_SIZES[1],
            error_message="Subtitle size must be a percentage.",
        )

        # Backwards compatibility: map legacy boolean `backdrop: false` to opacity 0.
        raw_opacity = raw.get("opacity", raw.get("dialogue_opacity"))
        if raw_opacity is None and "backdrop" in raw:
            raw_opacity = DEFAULT_CLASSIC_OPACITY if raw.get("backdrop") else 0
        fallback_opacity = (
            default_opacity
            if default_opacity is not None
            else (DEFAULT_CLASSIC_OPACITY if style == "classic" else DEFAULT_DIALOGUE_OPACITY)
        )
        opacity = clamp_int(
            raw_opacity,
            default=fallback_opacity,
            low=DIALOGUE_OPACITIES[0],
            high=DIALOGUE_OPACITIES[1],
            error_message="Subtitle opacity must be between 0 and 100.",
        )

        karaoke = bool(raw.get("karaoke", True))
        show_speaker = bool(raw.get("show_speaker", default_show_speaker))
        default_speaker = str(raw.get("default_speaker") or DEFAULT_SPEAKER_NAME).strip() or DEFAULT_SPEAKER_NAME
        show_avatar = bool(raw.get("show_avatar", default_show_avatar))
        avatar_mode = str(raw.get("avatar_mode") or "single").strip().lower()
        if avatar_mode not in AVATAR_MODES:
            avatar_mode = "single"
        avatar_id = str(raw.get("avatar_id") or "").strip()
        assignments = raw.get("speaker_avatars", {})
        if not isinstance(assignments, dict) or any(
            not isinstance(name, str) or not isinstance(host, str) for name, host in assignments.items()
        ):
            raise H3Error("Choose a virtual host for each speaker.")
        speaker_avatars = {
            name.strip(): host.strip() for name, host in assignments.items() if name.strip() and host.strip()
        }
        avatar_flip_x = bool(raw.get("avatar_flip_x", False))
        avatar_size = clamp_int(
            raw.get("avatar_size"),
            default=DEFAULT_AVATAR_SIZE,
            low=AVATAR_SIZES[0],
            high=AVATAR_SIZES[1],
            error_message="Avatar size must be a percentage.",
        )
        raw_display = raw.get("translation_display", raw.get("layout"))
        if raw_display is not None and str(raw_display).strip():
            norm_display = _TRANSLATION_DISPLAY_ALIASES.get(str(raw_display).strip().lower(), str(raw_display).strip().lower())
            if norm_display not in TRANSLATION_DISPLAY_MODES:
                raise H3Error(f"Choose a valid translation display ({', '.join(TRANSLATION_DISPLAY_MODES)}).")
            translation_display = norm_display
        else:
            translation_display = normalize_translation_display(default_translation_display)

        raw_order = raw.get("bilingual_order")
        if raw_order is not None and str(raw_order).strip():
            order_key = str(raw_order).strip().lower()
            if order_key not in BILINGUAL_ORDERS:
                raise H3Error(f"Choose a valid bilingual order ({', '.join(BILINGUAL_ORDERS)}).")
            bilingual_order = order_key
        else:
            bilingual_order = normalize_bilingual_order(default_bilingual_order)

        secondary_size = clamp_int(
            raw.get("secondary_size"),
            default=DEFAULT_SECONDARY_SIZE,
            low=SECONDARY_SIZES[0],
            high=SECONDARY_SIZES[1],
            error_message="Secondary subtitle size must be a percentage.",
        )
        secondary_karaoke = bool(raw.get("secondary_karaoke", True))
        auto_split = bool(raw.get("auto_split", False))
        return cls(
            style=style,
            size=size,
            opacity=opacity,
            karaoke=karaoke,
            show_speaker=show_speaker,
            default_speaker=default_speaker,
            show_avatar=show_avatar,
            avatar_mode=avatar_mode,
            avatar_id=avatar_id,
            speaker_avatars=speaker_avatars,
            avatar_flip_x=avatar_flip_x,
            avatar_size=avatar_size,
            avatar_hold=clamp_int(
                raw.get("avatar_hold"), default=DEFAULT_AVATAR_HOLD,
                low=AVATAR_HOLD_RANGE[0], high=AVATAR_HOLD_RANGE[1],
                error_message="Avatar hold must be a number of seconds.",
            ),
            translation_display=translation_display,
            bilingual_order=bilingual_order,
            secondary_size=secondary_size,
            secondary_karaoke=secondary_karaoke,
            auto_split=auto_split,
        )


def resolve_speaker_label(
    speaker: Any,
    *,
    show_speaker: bool,
    default_speaker: str = DEFAULT_SPEAKER_NAME,
) -> str | None:
    """Return the display speaker name, falling back to `default_speaker` when speaker is on."""
    if not show_speaker:
        return None
    name = str(speaker or "").strip()
    return name or default_speaker or DEFAULT_SPEAKER_NAME


def _is_wide_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x2E80 <= code <= 0x9FFF
        or 0xAC00 <= code <= 0xD7AF
        or 0xF900 <= code <= 0xFAFF
        or 0xFE30 <= code <= 0xFE6F
        or 0xFF00 <= code <= 0xFFEF
    )


def visual_text_units(text: str) -> float:
    """Approximate visual width in Latin-character units (CJK/fullwidth counts as 2)."""
    return sum(2.0 if _is_wide_char(ch) else 1.0 for ch in str(text or ""))


def _split_budget(*, portrait: bool = False, style: str = DEFAULT_VIDEO_SUBTITLE_STYLE) -> float:
    norm = normalize_subtitle_style(style)
    if norm in ("caption", "lower_third"):
        return 42.0 if portrait else 68.0
    if norm in ("bubble", "ensemble"):
        return 44.0 if portrait else 74.0
    return 48.0 if portrait else 84.0


_SENTENCE_BREAK_CHARS = frozenset("。！？.!?")
_CLAUSE_BREAK_CHARS = frozenset("，；,;—–:")


def _best_split_index(text: str, target_idx: int, min_idx: int, max_idx: int) -> int:
    """Pick the most natural split point near `target_idx` within `[min_idx, max_idx]`."""
    n = len(text)
    lo = max(1, min(min_idx, n - 1))
    hi = max(lo, min(max_idx, n - 1))

    # 1. Sentence-ending punctuation (split right after the punctuation)
    best_sent = -1
    best_sent_dist = n + 1
    for i in range(lo, hi + 1):
        if text[i - 1] in _SENTENCE_BREAK_CHARS:
            dist = abs(i - target_idx)
            if dist < best_sent_dist:
                best_sent = i
                best_sent_dist = dist
    if best_sent != -1:
        return best_sent

    # 2. Clause punctuation (split right after the punctuation)
    best_clause = -1
    best_clause_dist = n + 1
    for i in range(lo, hi + 1):
        if text[i - 1] in _CLAUSE_BREAK_CHARS:
            dist = abs(i - target_idx)
            if dist < best_clause_dist:
                best_clause = i
                best_clause_dist = dist
    if best_clause != -1:
        return best_clause

    # 3. Whitespace boundary (for space-delimited languages)
    best_space = -1
    best_space_dist = n + 1
    for i in range(lo, hi + 1):
        if text[i - 1].isspace() or (i < n and text[i].isspace()):
            dist = abs(i - target_idx)
            if dist < best_space_dist:
                best_space = i
                best_space_dist = dist
    if best_space != -1:
        return best_space

    # 4. CJK or unbroken token: split right at target
    return max(lo, min(hi, target_idx))


def split_text_balanced(text: str, page_count: int) -> list[str]:
    """Split `text` into `page_count` natural, visually balanced segments."""
    clean = " ".join(str(text or "").split())
    if not clean or page_count <= 1:
        return [clean] if clean else []
    pages: list[str] = []
    remaining = clean
    for left in range(page_count, 1, -1):
        if not remaining:
            break
        rem_units = visual_text_units(remaining)
        target_units = rem_units / left
        acc = 0.0
        target_idx = max(1, len(remaining) // left)
        for idx, ch in enumerate(remaining, start=1):
            acc += 2.0 if _is_wide_char(ch) else 1.0
            if acc >= target_units:
                target_idx = idx
                break
        margin = max(4, int(len(remaining) * 0.28 / left) + 4)
        split_at = _best_split_index(
            remaining,
            target_idx,
            max(1, target_idx - margin),
            min(len(remaining) - 1, target_idx + margin),
        )
        head = remaining[:split_at].strip()
        tail = remaining[split_at:].strip()
        if not head or not tail:
            pages.append(remaining)
            remaining = ""
            break
        pages.append(head)
        remaining = tail
    if remaining:
        pages.append(remaining)
    return pages


def _slice_words_for_pages(
    pages: list[str],
    words: Any,
    start: float,
    end: float,
) -> tuple[list[tuple[float, float]], list[Any]]:
    """Map split text pages to (start, end) spans and sliced word-timing structures."""
    dur = max(0.0, end - start)
    units = [max(1.0, visual_text_units(p)) for p in pages]
    total_units = sum(units) or 1.0

    # Normalize words into a flat list of {text, start, end} items if present.
    word_items: list[dict[str, Any]] | None = None
    is_dict_format = isinstance(words, dict) and isinstance(words.get("items"), list)
    if is_dict_format:
        word_items = [w for w in words["items"] if isinstance(w, dict)]
    elif isinstance(words, list) and words:
        word_items = [w for w in words if isinstance(w, dict)]

    if word_items:
        # Match word items sequentially to each page by counting non-space characters.
        def _alnum_count(s: str) -> int:
            return sum(1 for ch in s if ch.isalnum())

        page_counts = [_alnum_count(p) for p in pages]
        if sum(page_counts) > 0:
            sliced_words: list[Any] = []
            spans: list[tuple[float, float]] = []
            cursor = 0
            total_items = len(word_items)
            for idx, target_chars in enumerate(page_counts):
                chunk_items: list[dict[str, Any]] = []
                acc = 0
                if idx == len(page_counts) - 1:
                    chunk_items = word_items[cursor:]
                    cursor = total_items
                else:
                    while cursor < total_items and (acc < target_chars or not chunk_items):
                        item = word_items[cursor]
                        chunk_items.append(item)
                        acc += _alnum_count(str(item.get("text") or ""))
                        cursor += 1
                        if acc >= target_chars:
                            break
                if chunk_items:
                    c_start = float(chunk_items[0].get("start", start))
                    c_end = float(chunk_items[-1].get("end", end))
                    spans.append((max(start, c_start), min(end, max(c_start, c_end))))
                    if is_dict_format:
                        lead = words.get("lead", "") if idx == 0 else ""
                        sliced_words.append({"lead": lead, "items": chunk_items})
                    else:
                        sliced_words.append(chunk_items)
                else:
                    prev_end = spans[-1][1] if spans else start
                    spans.append((prev_end, min(end, prev_end + dur * units[idx] / total_units)))
                    sliced_words.append(None)
            # Ensure contiguous coverage of [start, end] with no gaps between pages.
            if spans:
                spans[0] = (start, spans[0][1])
                for i in range(1, len(spans)):
                    mid = max(spans[i - 1][1], spans[i][0])
                    spans[i - 1] = (spans[i - 1][0], mid)
                    spans[i] = (mid, max(mid, spans[i][1]))
                spans[-1] = (spans[-1][0], end)
            return spans, sliced_words

    # Proportional fallback when untimed
    spans = []
    t = start
    for idx, u in enumerate(units):
        nxt = end if idx == len(units) - 1 else start + dur * (sum(units[: idx + 1]) / total_units)
        spans.append((t, max(t, nxt)))
        t = nxt
    return spans, [None] * len(pages)


def auto_split_long_lines(
    lines: list[dict[str, Any]],
    *,
    enabled: bool = True,
    portrait: bool = False,
    style: str = DEFAULT_VIDEO_SUBTITLE_STYLE,
    max_units: float | None = None,
) -> list[dict[str, Any]]:
    """Split overly long subtitle lines into timed, balanced pages (syncing secondary rows)."""
    if not enabled or not lines:
        return list(lines or [])
    budget = float(max_units) if max_units is not None else _split_budget(portrait=portrait, style=style)
    out: list[dict[str, Any]] = []
    for line in lines:
        text = str(line.get("text") or "").strip()
        start = float(line.get("start") or 0.0)
        end = float(line.get("end") or 0.0)
        sec = line.get("secondary") if isinstance(line.get("secondary"), dict) else None
        sec_text = str(sec.get("text") or "").strip() if sec else ""

        p_units = visual_text_units(text)
        s_units = visual_text_units(sec_text) * 0.85 if sec_text else 0.0
        peak = max(p_units, s_units)
        if peak <= budget or end <= start:
            out.append(line)
            continue

        page_count = max(2, int((peak + budget - 1e-6) // budget))
        p_pages = split_text_balanced(text, page_count) if text else [""] * page_count
        if len(p_pages) <= 1 and not sec_text:
            out.append(line)
            continue

        actual_pages = len(p_pages)
        p_spans, p_words = _slice_words_for_pages(p_pages, line.get("words"), start, end)

        s_pages: list[str] = []
        s_spans: list[tuple[float, float]] = []
        s_words: list[Any] = []
        if sec and sec_text:
            s_start = float(sec.get("start", start))
            s_end = float(sec.get("end", end))
            s_pages = split_text_balanced(sec_text, actual_pages)
            while len(s_pages) < actual_pages:
                s_pages.append("")
            s_spans, s_words = _slice_words_for_pages(s_pages, sec.get("words"), s_start, s_end)

        for idx in range(actual_pages):
            p_start, p_end = p_spans[idx]
            entry = {
                **line,
                "text": p_pages[idx],
                "start": p_start,
                "end": p_end,
                "words": p_words[idx],
            }
            if sec and sec_text:
                st = s_pages[idx] if idx < len(s_pages) else ""
                if st:
                    ss, se = s_spans[idx]
                    entry["secondary"] = {
                        **sec,
                        "text": st,
                        "start": ss,
                        "end": se,
                        "words": s_words[idx],
                    }
                else:
                    entry.pop("secondary", None)
            out.append(entry)
    return out
