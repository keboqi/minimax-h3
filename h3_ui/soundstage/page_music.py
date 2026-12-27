"""A project's optional instrumental bed, mixed against its existing speech clock."""

from __future__ import annotations

from pathlib import Path
from shutil import copyfile
from uuid import uuid4

from h3_app import stable_audio
from h3_app.audio import background_music as bgm_store
from h3_app.audio.music import (
    BACKGROUND_MUSIC_MODEL_LABELS,
    INSTRUMENTAL_LYRICS,
    MUSIC_MODEL_ACE_MUSIC_FLASH,
    MUSIC_MODEL_MUSIC3,
    MUSIC_MODEL_YUE2,
    ace_music_flash_job_values,
    clamp_music_duration,
    clean_instrumental_caption,
    music3_job_values,
    normalize_music_model,
    write_background_music_brief,
    yue2_job_values,
)
from h3_app.audio.preset_files import AUDIO_SUFFIXES
from h3_app.errors import H3Error
from h3_app.jobs import JobCancelled
from h3_app.song_brief import BACKGROUND, INSTRUMENTAL

from h3_app.soundstage.music_state import (
    APPLIED_MUSIC,
    LOOP_SECONDS,
    MUSIC_FIELD,
    desired_music,
    music_clip,
    music_mix_id,
    music_settings,
    remember_applied_music,
)
from h3_app.soundstage.results import music_mix_filename
from .page_audition import select_take, take_count, take_records
from .page_common import run_job, value, writer_service
from .page_store import editing, project_lock


def music_values(caption: str, lyrics: str = INSTRUMENTAL_LYRICS, *, duration: int | float = LOOP_SECONDS) -> list:
    return music3_job_values(caption, duration=duration, lyrics=lyrics)


def music_caption(write, data: dict, body: dict, *, duration: int | float = LOOP_SECONDS) -> str:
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
        openai_model=openai_model, openai_base_url=openai_url, duration=duration,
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
    target = clips.parent / "music-mixes" / music_mix_filename(source, source.stat().st_mtime_ns, mix_id)
    if target.is_file():
        return target

    from h3_app.audio.music import mix_underscore_bed
    from h3_app.soundstage.results import dialogue_activity_for, lossless_master_for

    track = music_clip(clips, data)
    if track is None:
        raise H3Error("The background music clip is missing. Remix to generate it again.")
    settings = music_settings(data)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{uuid4().hex}.mp3")
    speech_input = lossless_master_for(source) or source
    activity = None
    activity_path = dialogue_activity_for(source)
    if activity_path is not None:
        try:
            import numpy as np

            activity = np.load(activity_path)
        except Exception:
            activity = None
    try:
        mix_kwargs: dict = {
            "volume_percent": float(settings["music_volume"]),
            "ducking": bool(settings["music_ducking"]),
        }
        if activity is not None:
            mix_kwargs["dialogue_activity"] = activity
        mix_underscore_bed(
            speech_input,
            track,
            temporary,
            **mix_kwargs,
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
            from h3_app.soundstage.projects import bump_revision

            data[APPLIED_MUSIC] = soundtrack
            bump_revision(data, "performance")


def attach_music_clip(
    store,
    name: str,
    source_path: str | Path,
    clips: Path,
    *,
    result=None,
    model: str = "upload",
    preset_name: str = "",
    prompt: str = "",
    runtime=None,
    save_to_library: bool = False,
    save_name: str = "",
) -> tuple[str, str]:
    """Copy an uploaded or saved background music clip into project clips and enable it."""
    src = Path(source_path)
    if not src.is_file():
        raise H3Error("The selected background music file does not exist.")
    suffix = src.suffix.lower() or ".wav"
    if suffix not in AUDIO_SUFFIXES:
        raise H3Error("Upload a WAV, FLAC, MP3, OGG, M4A, AAC, Opus or WebM audio track.")
    clips.mkdir(parents=True, exist_ok=True)
    track = clips / f"music_{uuid4().hex}{suffix}"
    saved_track = False
    saved_preset = preset_name
    soundtrack: dict = {}
    try:
        copyfile(src, track)
        if save_to_library and runtime is not None:
            lib_name = (save_name or preset_name or name or "Background Music").strip()
            preset = bgm_store.save_background_music(
                lib_name,
                track,
                runtime,
                description=prompt,
                model=model,
                source="uploaded" if model == "upload" else "generated",
            )
            saved_preset = preset.name
        with editing(store, name) as project:
            remember_applied_music(project)
            project[MUSIC_FIELD] = track.name
            project["music_enabled"] = True
            project["music_model"] = model
            if saved_preset:
                project["music_preset"] = saved_preset
            else:
                project.pop("music_preset", None)
            if prompt:
                project["music_prompt"] = prompt[:2000]
            soundtrack = desired_music(project)
        saved_track = True
    finally:
        if not saved_track:
            track.unlink(missing_ok=True)
    if result and Path(result).is_file() and soundtrack:
        try:
            publish_mix(store, name, result, soundtrack, clips, stopped=lambda: False)
        except H3Error:
            pass
    return track.name, saved_preset


def generate_track(
    run,
    owner,
    session,
    name,
    data,
    body,
    *,
    write=None,
    generate=None,
    write_yue2=None,
    generate_yue2=None,
    write_ace_music_flash=None,
    generate_ace_music_flash=None,
    runtime=None,
    free_gpu=None,
    hf_token=None,
    store,
    clips,
    result=None,
    model_id: str | None = None,
):
    chosen_model = normalize_music_model(model_id or body.get("model") or data.get("music_model") or MUSIC_MODEL_MUSIC3)
    duration_s = clamp_music_duration(chosen_model, body.get("duration") if body.get("duration") is not None else LOOP_SECONDS)
    model_label = BACKGROUND_MUSIC_MODEL_LABELS.get(chosen_model, "Music 3")

    run.status = f"Writing a {model_label} brief from the script…"
    text = (data.get("text") or "").strip()
    if not text:
        raise H3Error("Write or paste some text on Script first.")

    if chosen_model == MUSIC_MODEL_MUSIC3:
        caption = music_caption(write, data, body, duration=duration_s)
        lyrics = INSTRUMENTAL_LYRICS
    else:
        w_model, gemini_key, backend, openai_key, openai_model, openai_url = writer_service(body)
        caption, lyrics = write_background_music_brief(
            chosen_model,
            title=str(data.get("title") or name or ""),
            content=text,
            kind="story",
            duration=duration_s,
            writer_model=w_model,
            gemini_api_key=gemini_key,
            backend=backend,
            openai_api_key=openai_key,
            openai_model=openai_model,
            openai_base_url=openai_url,
            write_music3=write,
            write_yue2=write_yue2,
            write_ace_music_flash=write_ace_music_flash,
            runtime=runtime,
        )

    def render_take():
        if chosen_model == MUSIC_MODEL_MUSIC3:
            family, build, callback = "music", music_values, generate
        elif chosen_model == MUSIC_MODEL_YUE2:
            family, build, callback = "yue2", yue2_job_values, generate_yue2
        elif chosen_model == MUSIC_MODEL_ACE_MUSIC_FLASH:
            family, build, callback = "ace_music_flash", ace_music_flash_job_values, generate_ace_music_flash
        else:
            if runtime is None:
                raise H3Error("Stable Audio 3 Medium is unavailable here.")
            tok = hf_token() if callable(hf_token) else hf_token
            return stable_audio.generate_sound_reference(
                caption, duration_s, runtime, free_gpu=free_gpu or (lambda: None), hf_token=tok)

        path = None
        values = build(caption, duration=duration_s, lyrics=lyrics)
        for update in run_job(run, owner, session, family, values, callback, output_indices=(0,)):
            status = value(update[1]) if len(update) > 1 else None
            if isinstance(status, str) and status:
                run.status = status.splitlines()[0]
                if status.startswith("Error:"):
                    raise H3Error(run.status.removeprefix("Error:").strip())
            output = value(update[0]) if update else None
            if isinstance(output, (str, Path)):
                path = Path(output)
        return path

    count = take_count(data, "music") if data.get("music_takes") is not None else take_count(data, "sound")
    paths = []
    clips.mkdir(parents=True, exist_ok=True)
    saved = False
    saved_preset_name = ""
    soundtrack: dict = {}
    try:
        if (
            chosen_model == "stable_audio"
            and count > 1
            and runtime is not None
            and stable_audio.generate_sound_reference is stable_audio._default_generate_sound_reference
        ):
            if run.stop_requested:
                run.status = "Interrupted."
                return None
            run.status = f"Generating {count} {model_label} takes in parallel…"
            tok = hf_token() if callable(hf_token) else hf_token
            batch_paths = stable_audio.generate_sound_references(
                [(caption, duration_s)] * count,
                runtime,
                free_gpu=free_gpu or (lambda: None),
                hf_token=tok,
            )
            for path in batch_paths:
                if path is not None and path.is_file():
                    paths.append(clips / f"music_{uuid4().hex}{path.suffix}")
                    copyfile(path, paths[-1])
        else:
            for number in range(1, count + 1):
                if run.stop_requested:
                    run.status = "Interrupted."
                    return None
                run.status = f"Generating {model_label} take {number}/{count}…"
                path = render_take()
                if path is not None and path.is_file():
                    # A backend can reuse its output filename on the next call.
                    paths.append(clips / f"music_{uuid4().hex}{path.suffix}")
                    copyfile(path, paths[-1])
        if run.stop_requested:
            run.status = "Interrupted."
            return None
        if not paths:
            raise H3Error(f"{model_label} returned no audio.")
        run.status = "Google Decision is scoring music takes…"
        index, scores, note = select_take(paths, description=caption, music=True)
        track = paths[index]
        takes = take_records([path.name for path in paths], scores, index, model=chosen_model, prompt=caption[:2000])
        if run.stop_requested:
            run.status = "Interrupted."
            return None
        run.status = "Adding the music to the project…"
        if bool(body.get("save_to_library")) and runtime is not None:
            lib_name = str(body.get("save_name") or data.get("title") or name or "Background Music").strip()
            preset = bgm_store.save_background_music(
                lib_name,
                track,
                runtime,
                description=caption,
                model=chosen_model,
                duration=duration_s,
                source="generated",
            )
            saved_preset_name = preset.name
        with editing(store, name) as project:
            if run.stop_requested:
                run.status = "Interrupted."
                return None
            if any(project.get(key) != data.get(key) for key in ("text", "title", MUSIC_FIELD)):
                raise H3Error("The script or music changed while generating. Try again for the current project.")
            remember_applied_music(project)
            project["music_auditions"] = [*takes, *project.get("music_auditions", [])]
            project["music_take_id"] = takes[index]["id"]
            project[MUSIC_FIELD] = track.name
            project["music_enabled"] = True
            project["music_model"] = chosen_model
            project["music_prompt"] = caption[:2000]
            if saved_preset_name:
                project["music_preset"] = saved_preset_name
            else:
                project.pop("music_preset", None)
            soundtrack = desired_music(project)
        saved = True
    finally:
        if not saved:
            for path in paths:
                path.unlink(missing_ok=True)
    if result and Path(result).is_file() and soundtrack and not run.stop_requested:
        run.status = "Mixing background music into timeline…"
        try:
            publish_mix(store, name, result, soundtrack, clips, stopped=lambda: run.stop_requested)
        except H3Error:
            pass  # Track is saved; leave music_pending so the user can still Remix.
    run.status = f"Background music ready. {note}" if count > 1 else "Background music ready."
    return track.name
