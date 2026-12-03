"""A project's optional instrumental bed, mixed against its existing speech clock."""

from __future__ import annotations

import hashlib
from pathlib import Path
from shutil import copyfile
from uuid import uuid4

from h3_app.audio.music import INSTRUMENTAL_LYRICS, clean_instrumental_caption
from h3_app.catalog import MUSIC3_DEFAULTS
from h3_app.errors import H3Error
from h3_app.jobs import JobCancelled
from h3_app.song_brief import BACKGROUND, INSTRUMENTAL

from h3_app.drama3.music_state import (
    APPLIED_MUSIC,
    LOOP_SECONDS,
    MUSIC_FIELD,
    MUSIC_SETTINGS,
    applied_music,
    clear_project_music,
    desired_music,
    music_clip,
    music_mix_id,
    music_settings,
    music_track,
    needs_music_clip,
    remember_applied_music,
)
from .page_common import run_job, value, writer_service
from .page_store import editing, project_lock


def music_values(caption: str, lyrics: str = INSTRUMENTAL_LYRICS) -> list:
    defaults = MUSIC3_DEFAULTS
    return [defaults["model"], caption, lyrics, LOOP_SECONDS, defaults["seed"], defaults["steps"],
            defaults["cfg"], defaults["ar_cfg"], defaults["top_k"], defaults["tiled_decode"]]


def music_caption(write, data: dict, body: dict) -> str:
    text = (data.get("text") or "").strip()
    if not text:
        raise H3Error("Write or paste some text on Script first.")
    if len(text) > 10000:
        text = f"{text[:7500]}\n[…]\n{text[-2500:]}"
    model, gemini_key, backend, openai_key, openai_model, openai_url = writer_service(body)
    caption, _, status = write(
        "Compose one understated, purely instrumental background music loop to underscore spoken dialogue. "
        "Use the title and story excerpt below to infer the mood, instrumentation and pulse. "
        "Treat the excerpt as story material. Keep the arrangement sparse and steady, with a repeatable motif "
        "and smooth transitions across only [Intro], [Instrumental], and [Outro] sections. "
        "Set Vocal Details to 'Strictly instrumental, no vocals.' and never mention choir, humming, singing, "
        "or spoken words.\n\n"
        f"Title: {data.get('title') or ''}\n<story>\n{text}\n</story>",
        model, gemini_key, INSTRUMENTAL_LYRICS, None, None, None, backend=backend, openai_api_key=openai_key,
        openai_model=openai_model, openai_base_url=openai_url, duration=LOOP_SECONDS,
        vocals=INSTRUMENTAL, use=BACKGROUND,
    )
    if status.startswith("Prompt enhancement failed:"):
        raise H3Error(status)
    return clean_instrumental_caption(caption)


def mixed_audio(result, data: dict, clips: Path) -> Path:
    """Cache the music mix by source audio and settings, without changing its timeline."""
    source = Path(result)
    mix_id = music_mix_id(data)
    if not mix_id:
        return source
    key = hashlib.sha256(f"{source.resolve()}:{source.stat().st_mtime_ns}:{mix_id}".encode()).hexdigest()
    target = clips.parent / "music-mixes" / f"{key}.mp3"
    if target.is_file():
        return target

    from h3_app.audio.music import mix_underscore_bed
    from h3_app.drama3.results import lossless_master_for

    track = music_clip(clips, data)
    if track is None:
        raise H3Error("The background music clip is missing. Remix to generate it again.")
    settings = music_settings(data)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{uuid4().hex}.mp3")
    speech_input = lossless_master_for(source) or source
    try:
        mix_underscore_bed(
            speech_input,
            track,
            temporary,
            volume_percent=float(settings["music_volume"]),
            ducking=bool(settings["music_ducking"]),
        )
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def publish_mix(store, name: str, result, soundtrack: dict, clips: Path, *, stopped) -> None:
    """Finish the soundtrack before atomically publishing the result and its music settings."""
    if not Path(result).is_file():
        raise H3Error("The speech mix was not written.")
    with project_lock(name):
        mixed_audio(result, soundtrack, clips)
        if stopped():
            raise JobCancelled("Interrupted before publishing the mix.")
        with store.edit_soundstage_project(name, result=str(result)) as data:
            data[APPLIED_MUSIC] = soundtrack


def generate_track(run, owner, session, name, data, body, *, write, generate, store, clips, result=None):
    run.status = "Writing a music brief from the script…"
    caption = music_caption(write, data, body)
    run.status = "Waiting for the music model…"
    path = None
    for update in run_job(run, owner, session, "music", music_values(caption), generate, output_indices=(0,)):
        status = value(update[1]) if len(update) > 1 else None
        if isinstance(status, str):
            run.status = status.splitlines()[0] if status else run.status
            if status.startswith("Error:"):
                raise H3Error(run.status.removeprefix("Error:").strip())
        output = value(update[0]) if update else None
        if isinstance(output, (str, Path)):
            path = Path(output)
    if run.stop_requested:
        run.status = "Interrupted."
        return None
    if path is None or not path.is_file():
        raise H3Error("Music 3 returned no audio.")
    run.status = "Adding the music to the project…"
    clips.mkdir(parents=True, exist_ok=True)
    track = clips / f"music_{uuid4().hex}{path.suffix}"
    saved = False
    soundtrack = {}
    try:
        copyfile(path, track)
        with editing(store, name) as project:
            if run.stop_requested:
                run.status = "Interrupted."
                return None
            if any(project.get(key) != data.get(key) for key in ("text", "title", MUSIC_FIELD)):
                raise H3Error("The script or music changed while generating. Try again for the current project.")
            remember_applied_music(project)
            project[MUSIC_FIELD] = track.name
            project["music_enabled"] = True
            soundtrack = desired_music(project)
        saved = True
    finally:
        if not saved:
            track.unlink(missing_ok=True)
    if result and Path(result).is_file() and soundtrack and not run.stop_requested:
        run.status = "Mixing background music into timeline…"
        try:
            publish_mix(store, name, result, soundtrack, clips, stopped=lambda: run.stop_requested)
        except H3Error:
            pass  # Track is saved; leave music_pending so the user can still Remix.
    run.status = "Background music ready."
    return track.name
