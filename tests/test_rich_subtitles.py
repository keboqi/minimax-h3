"""Unit tests for the unified rich subtitle contract and Storyboard/Dubbing integrations."""

from __future__ import annotations

from pathlib import Path
import pytest

from h3_app.dubbing.results import Player
from h3_app.dubbing.text import dub_rich_lines, dub_subtitles
from h3_app.errors import H3Error
from h3_app.rich_subtitles import (
    DEFAULT_CLASSIC_OPACITY,
    DEFAULT_DIALOGUE_OPACITY,
    DEFAULT_SPEAKER_NAME,
    DEFAULT_VIDEO_SUBTITLE_STYLE,
    SUBTITLE_STYLE_IDS,
    RichSubtitleOptions,
    resolve_speaker_label,
)
from h3_app.storyboard import subtitles as sb_subtitles


def test_rich_subtitle_defaults_to_classic_for_video_studios():
    opts = RichSubtitleOptions.from_dict(None)
    assert opts.style == DEFAULT_VIDEO_SUBTITLE_STYLE == "classic"
    assert opts.size == 100
    assert opts.avatar_hold == 18
    assert opts.opacity == DEFAULT_CLASSIC_OPACITY
    assert opts.karaoke is True
    assert opts.show_speaker is False
    assert opts.default_speaker == DEFAULT_SPEAKER_NAME == "Narrator"
    assert opts.show_avatar is False
    assert opts.uses_canvas_overlay is False
    assert opts.has_active_avatar is False


def test_rich_subtitle_all_9_styles_and_validation():
    assert len(SUBTITLE_STYLE_IDS) == 9
    for style_id in SUBTITLE_STYLE_IDS:
        opts = RichSubtitleOptions.from_dict({"style": style_id})
        assert opts.style == style_id
        assert opts.uses_canvas_overlay is (style_id != "classic")
        if style_id == "classic":
            assert opts.opacity == DEFAULT_CLASSIC_OPACITY
        else:
            assert opts.opacity == DEFAULT_DIALOGUE_OPACITY

    with pytest.raises(H3Error):
        RichSubtitleOptions.from_dict({"style": "unknown_style"})


def test_rich_subtitle_legacy_backdrop_and_single_avatar_mode():
    no_box = RichSubtitleOptions.from_dict({"backdrop": False})
    assert no_box.opacity == 0

    single_av = RichSubtitleOptions.from_dict({
        "style": "vn",
        "show_avatar": True,
        "avatar_mode": "single",
        "avatar_id": "host_alice",
        "avatar_size": 120,
        "avatar_hold": 0,
    })
    assert single_av.has_active_avatar is True
    assert single_av.avatar_id == "host_alice"
    assert single_av.avatar_size == 120
    assert single_av.to_dict()["avatar_hold"] == 0

    # Classic only needs the canvas when an avatar is assigned.
    classic_av = RichSubtitleOptions.from_dict({
        "style": "classic",
        "show_avatar": True,
        "avatar_mode": "single",
        "avatar_id": "host_alice",
    })
    assert classic_av.has_active_avatar is True
    assert classic_av.uses_canvas_overlay is True


def test_resolve_speaker_label_defaults_to_narrator_when_on():
    assert resolve_speaker_label("", show_speaker=False) is None
    assert resolve_speaker_label("Alice", show_speaker=False) is None
    assert resolve_speaker_label("", show_speaker=True) == "Narrator"
    assert resolve_speaker_label(None, show_speaker=True) == "Narrator"
    assert resolve_speaker_label("Alice", show_speaker=True) == "Alice"
    assert resolve_speaker_label("", show_speaker=True, default_speaker="Host") == "Host"


def test_storyboard_preserves_rich_options_and_legacy_backdrop():
    options = sb_subtitles.SubtitleExportOptions.from_request({
        "layout": "original", "style": "vn", "backdrop": False,
        "default_speaker": "Host", "avatar_flip_x": True, "avatar_id": "host_1",
    })
    assert options.opacity == 0
    assert options.to_dict() == {**options.rich_options().to_dict(), "layout": "original", "backdrop": False}
    assert sb_subtitles.SubtitleExportOptions.from_request(options.to_dict()) == options


def test_storyboard_subtitle_options_and_speaker_parsing():
    opts = sb_subtitles.SubtitleExportOptions.from_request({
        "layout": "bilingual",
        "style": "cinema",
        "size": 120,
        "opacity": 40,
        "karaoke": False,
        "show_speaker": True,
        "show_avatar": True,
        "avatar_id": "host_1",
    })
    assert opts.style == "cinema"
    assert opts.size == 120
    assert opts.opacity == 40
    assert opts.karaoke is False
    assert opts.show_speaker is True
    assert opts.rich_options().uses_canvas_overlay is True

    take = {
        "inputs": {"prompt": "<d>[Elena] Watch the sky!</d> <d>The storm is coming.</d>", "seconds": 4.0},
        "duration": 4.0,
    }
    lines = sb_subtitles.take_lines(take)
    assert len(lines) == 2
    assert lines[0]["speaker"] == "Elena"
    assert lines[0]["text"] == "Watch the sky!"
    assert "speaker" not in lines[1]

    captions = [
        {"speaker": "", "text": "Hello world", "translation": "你好世界", "start": 0.0, "end": 2.0, "words": []},
    ]
    ass_with_speaker = sb_subtitles.render_ass(
        captions,
        width=1280,
        height=720,
        options=sb_subtitles.SubtitleExportOptions(show_speaker=True, opacity=50),
    )
    assert "Narrator:" in ass_with_speaker
    rich_lines = sb_subtitles.build_rich_lines(captions, sb_subtitles.SubtitleExportOptions(layout="bilingual"))
    assert len(rich_lines) == 1
    assert rich_lines[0]["text"] == "Hello world"
    assert rich_lines[0]["secondary"]["text"] == "你好世界"


def test_dubbing_rich_lines_and_ass_options():
    player = Player(
        video=Path("v.mp4"),
        dub=Path("d.mp3"),
        original=Path("o.mp3"),
        music=None,
        duration=5.0,
        lines=[
            {
                "speaker": "speaker1",
                "start": 0.5,
                "end": 2.0,
                "shown_start": 0.4,
                "shown_end": 2.3,
                "source": "Hello there",
                "source_words": [{"text": "Hello", "start": 0.5, "end": 1.0}, {"text": "there", "start": 1.1, "end": 1.8}],
                "translation": "你好呀",
                "translation_words": [],
            },
            {
                "speaker": "",
                "start": 2.5,
                "end": 4.0,
                "shown_start": 2.5,
                "shown_end": 4.0,
                "source": "Look out",
                "translation": "小心",
            },
        ],
    )
    both = dub_rich_lines(player, "both")
    assert len(both) == 2
    assert both[0]["speaker"] == "Speaker 1"
    assert both[0]["text"] == "你好呀"
    assert both[0]["start"] == pytest.approx(0.4)
    assert both[0]["end"] == pytest.approx(2.3)
    assert both[0]["secondary"]["text"] == "Hello there"
    assert both[0]["secondary"]["start"] == pytest.approx(0.5)
    assert len(both[0]["secondary"]["words"]["items"]) == 2

    ass_text = dub_subtitles(
        player,
        "translation",
        1280,
        720,
        options={"style": "classic", "size": 110, "opacity": 50, "show_speaker": True},
    )
    assert ass_text is not None
    assert "Speaker 1:" in ass_text
    assert "Narrator:" in ass_text


def test_per_speaker_avatars_round_trip_and_enable_classic_canvas():
    options = sb_subtitles.SubtitleExportOptions.from_request({
        "show_avatar": True, "avatar_mode": "per_speaker",
        "speaker_avatars": {" Mia ": " host-rin ", "Leo": "host-ren", "Guest": ""},
    })
    assert options.speaker_avatars == {"Mia": "host-rin", "Leo": "host-ren"}
    assert options.rich_options().uses_canvas_overlay
    assert sb_subtitles.SubtitleExportOptions.from_request(options.to_dict()) == options
    for patch in ({"show_avatar": False}, {"speaker_avatars": {}}):
        assert not RichSubtitleOptions.from_dict({**options.to_dict(), **patch}).uses_canvas_overlay
    with pytest.raises(H3Error):
        RichSubtitleOptions.from_dict({"speaker_avatars": {"Mia": ["host-rin"]}})


def test_classic_soundstage_export_includes_assigned_hosts_only_when_enabled():
    from h3_ui.soundstage.page_video import dialogue_export_config

    settings = {"subtitles": True, "subtitle_style": "classic"}
    data = {"shown_slots": 2, "voice_0_avatar_id": "host-rin", "voice_1_avatar_id": "host-ren"}
    config = dialogue_export_config(data, settings, None)
    assert [s["avatar"]["avatar_id"] for s in config["speakers"]] == ["host-rin", "host-ren"]
    data.update(voice_0_avatar_enabled=False, voice_1_avatar_enabled=False)
    assert dialogue_export_config(data, settings, None) is None


def test_overlay_serves_host_models_and_textures():
    from urllib.request import urlopen
    from h3_app.rich_subtitle_overlay import _serve_overlay_assets

    class Store:
        def read_model_json(self, avatar_id):
            return {"id": avatar_id}

        def read_texture_bytes(self, avatar_id, path, *, small):
            assert path == "parts/face 1.png" and small
            return avatar_id.encode(), "image/png"

    server = _serve_overlay_assets(Store())
    try:
        base = f"http://127.0.0.1:{server.server_port}/api/avatars"
        with urlopen(f"{base}/host-rin/model.json", timeout=5) as response:
            assert response.read() == b'{"id": "host-rin"}'
        with urlopen(f"{base}/host-ren/tex/parts/face%201.png?size=small", timeout=5) as response:
            assert response.read() == b"host-ren"
    finally:
        server.shutdown()
        server.server_close()
