"""Unified Song & Instrumental Music helpers shared across `/audio/` and Soundstage."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from h3_app import song_brief
from h3_app.errors import H3Error

from . import pcm

INSTRUMENTAL_UNDERSCORE_PREFIX = "Instrumental underscore. No singing, no spoken words, no humming or choir.\n"


def build_underscore_caption(
    prompt_or_script: str,
    *,
    enhance_fn: Callable[..., tuple[str, str, str]] | None = None,
    writer_kwargs: dict | None = None,
) -> str:
    """Build an instrumental-only Music 3 caption from either a direct music prompt or a story script."""
    cleaned = str(prompt_or_script or "").strip()
    if not cleaned:
        raise H3Error("Describe the instrumental underscore or add a script first.")
    if enhance_fn is None:
        return INSTRUMENTAL_UNDERSCORE_PREFIX + cleaned
    caption, _lyrics, status = enhance_fn(cleaned, "", **(writer_kwargs or {}))
    if str(status).startswith("Prompt enhancement failed:"):
        raise H3Error(str(status))
    return INSTRUMENTAL_UNDERSCORE_PREFIX + str(caption or cleaned).strip()


def evaluate_song_brief(
    *,
    engine: str,
    description: str,
    lyrics: str,
    max_seconds: float,
    vocals: str = "Female lead",
    use: str = "Full song",
    score_lyrics: str = "",
):
    """Run the shared Song Brief producer check used by `/song/` and `/audio/#song`."""
    return song_brief.check_song(
        engine=engine,
        description=description,
        lyrics=lyrics,
        max_seconds=max_seconds,
        vocals=vocals,
        use=use,
        score_lyrics=score_lyrics,
    )


def mix_underscore_bed(
    speech_audio: Path,
    music_track: Path,
    output_mp3: Path,
    *,
    volume_percent: float = 24.0,
    ducking: bool = True,
    duck_depth_db: float = 6.0,
) -> Path:
    return pcm.mix_underscore_with_speech(
        speech_audio,
        music_track,
        output_mp3,
        volume_percent=volume_percent,
        ducking=ducking,
        duck_depth_db=duck_depth_db,
    )


__all__ = [
    "INSTRUMENTAL_UNDERSCORE_PREFIX",
    "build_underscore_caption",
    "evaluate_song_brief",
    "mix_underscore_bed",
]
