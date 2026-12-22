"""Unit tests for unified translation display, auto-splitting, LLM subtitle refiner, and Soundstage translations."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from h3_app.dubbing.results import Player
from h3_app.dubbing.text import dub_rich_lines, dub_subtitles
from h3_app.rich_subtitles import (
    DEFAULT_SECONDARY_SIZE,
    RichSubtitleOptions,
    auto_split_long_lines,
)
from h3_app.storyboard import subtitles as sb_subtitles
from h3_app.subtitle_refiner import project_word_timings, refine_subtitles
from h3_ui.soundstage.page_subtitles import (
    attach_translations,
    build_soundstage_rich_lines,
    subtitle_translations_summary,
)


def test_rich_subtitle_translation_display_options_and_aliases():
    opts = RichSubtitleOptions.from_dict({
        "translation_display": "both",
        "bilingual_order": "translation_first",
        "secondary_size": 95,
        "secondary_karaoke": False,
        "auto_split": False,
    })
    assert opts.translation_display == "bilingual"
    assert opts.bilingual_order == "translation_first"
    assert opts.secondary_size == 95
    assert opts.secondary_karaoke is False
    assert opts.auto_split is False

    # Aliases and clamping
    opts2 = RichSubtitleOptions.from_dict({
        "layout": "source",
        "secondary_size": 200,
    })
    assert opts2.translation_display == "original"
    assert opts2.secondary_size == 110
    assert opts2.auto_split is False

    defaults = RichSubtitleOptions.from_dict(None)
    assert defaults.secondary_size == DEFAULT_SECONDARY_SIZE == 78
    assert defaults.bilingual_order == "original_first"
    assert defaults.auto_split is False


def test_auto_split_long_lines_splits_bilingual_and_preserves_word_timings():
    long_en = (
        "We walked down the quiet avenue as the streetlights flickered on, "
        "and everyone stopped to watch the rain fall across the empty square."
    )
    long_zh = "我们沿着安静的大道走着，路灯闪烁亮起，所有人都停下来看着雨水落满空旷的广场。"
    words = [
        {"text": w, "start": i * 0.25, "end": (i + 1) * 0.25}
        for i, w in enumerate(long_en.split())
    ]
    lines = [{
        "speaker": "Elena",
        "text": long_en,
        "start": 0.0,
        "end": len(words) * 0.25,
        "words": words,
        "secondary": {"text": long_zh, "start": 0.0, "end": len(words) * 0.25},
    }]
    split = auto_split_long_lines(lines, enabled=True, portrait=False, style="classic")
    assert len(split) >= 2
    assert split[0]["start"] == pytest.approx(0.0)
    assert split[-1]["end"] == pytest.approx(len(words) * 0.25)
    assert all(item.get("secondary", {}).get("text") for item in split)
    assert all(item.get("words") for item in split)
    # Disabled leaves line intact
    assert len(auto_split_long_lines(lines, enabled=False)) == 1


def test_storyboard_and_dubbing_bilingual_order_and_secondary_size():
    captions = [
        {"speaker": "Alice", "text": "Good morning", "translation": "早上好", "start": 0.0, "end": 2.0, "words": []},
    ]
    opts_trans_first = sb_subtitles.SubtitleExportOptions.from_request({
        "layout": "bilingual",
        "bilingual_order": "translation_first",
        "secondary_size": 90,
    })
    rich = sb_subtitles.build_rich_lines(captions, opts_trans_first)
    assert rich[0]["text"] == "早上好"
    assert rich[0]["secondary"]["text"] == "Good morning"
    ass = sb_subtitles.render_ass(captions, width=1280, height=720, options=opts_trans_first)
    assert "早上好" in ass and "Good morning" in ass

    player = Player(
        video=Path("v.mp4"),
        dub=Path("d.mp3"),
        original=Path("o.mp3"),
        music=None,
        duration=4.0,
        lines=[{
            "speaker": "speaker1",
            "start": 0.0,
            "end": 2.0,
            "shown_start": 0.0,
            "shown_end": 2.0,
            "source": "Hello world",
            "translation": "你好世界",
        }],
    )
    dub_orig_first = dub_rich_lines(player, "both", {"bilingual_order": "original_first"})
    assert dub_orig_first[0]["text"] == "Hello world"
    assert dub_orig_first[0]["secondary"]["text"] == "你好世界"

    dub_ass = dub_subtitles(player, "both", 1280, 720, options={"bilingual_order": "original_first", "secondary_size": 90})
    assert dub_ass is not None
    assert "Hello world" in dub_ass and "你好世界" in dub_ass


def test_subtitle_refiner_translation_bisect_and_split_long():
    lines = [
        {"speaker": "A", "text": "Hello there friend.", "translation": "你好朋友。", "start": 0.0, "end": 2.0},
        {"speaker": "B", "text": "How are you doing today?", "translation": "你今天过得怎么样？", "start": 2.0, "end": 4.0},
    ]
    calls = []

    def fake_call_once(batch, **kwargs):
        calls.append(len(batch))
        if len(batch) == 2:
            raise ValueError("Expected 2 items, got 1.")
        return [f"Refined: {batch[0]['translation']}"], "mock-llm"

    with patch("h3_app.subtitle_refiner._call_llm_once", side_effect=fake_call_once):
        res = refine_subtitles(lines, target="translation", preset="concise", target_language="Chinese")
    assert calls == [2, 1, 1]
    assert res.changed_count == 2
    assert res.lines[0]["translation"] == "Refined: 你好朋友。"
    assert res.lines[1]["translation"] == "Refined: 你今天过得怎么样？"

    # Test split_long with || marker preserving timing
    long_line = [{
        "speaker": "Narrator",
        "text": "First sentence here. Second sentence follows.",
        "translation": "第一句在这里。第二句紧随其后。",
        "start": 0.0,
        "end": 4.0,
    }]

    def fake_split_once(batch, **kwargs):
        return [{
            "text": "First sentence here. || Second sentence follows.",
            "translation": "第一句在这里。 || 第二句紧随其后。",
        }], "mock-llm"

    with patch("h3_app.subtitle_refiner._call_llm_once", side_effect=fake_split_once):
        res2 = refine_subtitles(long_line, target="bilingual", preset="split_long", allow_split=True)
    assert res2.split_count == 1
    assert len(res2.lines) == 2
    assert res2.lines[0]["text"] == "First sentence here."
    assert res2.lines[0]["translation"] == "第一句在这里。"
    assert res2.lines[1]["text"] == "Second sentence follows."
    assert res2.lines[1]["translation"] == "第二句紧随其后。"
    assert res2.lines[0]["start"] == pytest.approx(0.0)
    assert res2.lines[1]["end"] == pytest.approx(4.0)


def test_soundstage_translation_attachment_and_bilingual_lines():
    raw_lines = [
        {"speaker": "Elena", "text": "Watch the horizon.", "start": 0.0, "end": 2.0, "words": None},
        {"speaker": "Marcus", "text": "The storm is here.", "start": 2.0, "end": 4.0, "words": None},
    ]
    digest = sb_subtitles.source_digest([{"text": ln["text"]} for ln in raw_lines])
    data = {
        "video_subtitle_translation_language": "Chinese (Simplified)",
        "video_subtitle_translation_display": "bilingual",
        "video_subtitle_bilingual_order": "translation_first",
        "subtitle_translations": {
            "Chinese (Simplified)": {
                "source": digest,
                "translator": "llm",
                "model": "test-model",
                "texts": ["看着地平线。", "风暴来了。"],
            }
        },
    }
    attached = attach_translations(raw_lines, data)
    assert attached[0]["translation"] == "看着地平线。"
    summary = subtitle_translations_summary(data, raw_lines)
    assert summary["has_active"] is True
    assert summary["active_language"] == "Chinese (Simplified)"

    rich = build_soundstage_rich_lines(raw_lines, data, {})
    assert rich[0]["text"] == "看着地平线。"
    assert rich[0]["secondary"]["text"] == "Watch the horizon."


def test_word_level_alignment_projection_and_seamless_split():
    from h3_app.burned_subtitles import word_pieces

    aligned_words = [
        {"text": "We", "start": 0.0, "end": 0.2},
        {"text": "gonna", "start": 0.2, "end": 0.6},
        {"text": "watch", "start": 0.6, "end": 1.0},
        {"text": "their", "start": 1.0, "end": 1.3},
        {"text": "sky", "start": 1.3, "end": 1.8},
    ]
    # Typo + contraction expansion: unchanged words keep exact acoustic times, replaced words interpolate smoothly.
    projected = project_word_timings("We are going to watch there, sky!", aligned_words, 0.0, 1.8)
    assert isinstance(projected, list) and len(projected) == 7
    assert projected[0]["start"] == pytest.approx(0.0)
    assert projected[0]["end"] == pytest.approx(0.2)
    assert projected[4]["start"] == pytest.approx(0.6)  # "watch" kept exact acoustic start
    assert projected[4]["end"] == pytest.approx(1.0)
    assert projected[6]["start"] == pytest.approx(1.3)  # "sky" kept exact acoustic start
    assert word_pieces("We are going to watch there, sky!", projected) is not None

    # Seamless word-aligned split in Soundstage dict format ({lead, items})
    ss_line = [{
        "speaker": "Elena",
        "text": "First part here second part now",
        "start": 0.0,
        "end": 3.0,
        "words": {
            "lead": "",
            "items": [
                {"text": "First ", "start": 0.0, "end": 0.5},
                {"text": "part ", "start": 0.5, "end": 1.0},
                {"text": "here ", "start": 1.0, "end": 1.5},
                {"text": "second ", "start": 1.5, "end": 2.0},
                {"text": "part ", "start": 2.0, "end": 2.5},
                {"text": "now", "start": 2.5, "end": 3.0},
            ],
        },
    }]

    def fake_split(batch, **kwargs):
        return ["First part here. || Second part now!"], "mock-llm"

    with patch("h3_app.subtitle_refiner._call_llm_once", side_effect=fake_split):
        res = refine_subtitles(ss_line, target="original", preset="split_long")
    assert len(res.lines) == 2
    assert res.lines[0]["start"] == pytest.approx(0.0)
    assert res.lines[0]["end"] == pytest.approx(1.5)
    assert res.lines[1]["start"] == pytest.approx(1.5)
    assert res.lines[1]["end"] == pytest.approx(3.0)
    assert isinstance(res.lines[0]["words"], dict) and len(res.lines[0]["words"]["items"]) == 3
    assert isinstance(res.lines[1]["words"], dict) and len(res.lines[1]["words"]["items"]) == 3
    assert word_pieces(res.lines[0]["text"], res.lines[0]["words"]["items"]) is not None
    assert word_pieces(res.lines[1]["text"], res.lines[1]["words"]["items"]) is not None
