"""Thin FastAPI route installer for Soundstage background music settings, uploads, and library presets."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any, Callable

from fastapi import Body, FastAPI, File, Form, Request, UploadFile

from h3_app.audio import background_music as bgm_store
from h3_app.audio import music as audio_music
from h3_app.audio import preset_files
from h3_app.errors import H3Error
from h3_app.soundstage.music_state import (
    MUSIC_FIELD,
    desired_music,
    music_clip,
    music_settings,
    needs_music_clip,
    remember_applied_music,
)

from ..page_routes import owner_of
from ..page_runs import guarded
from .page_audition import find_take
from .page_common import apply_fields
from .page_music import attach_music_clip, publish_mix
from .page_store import editing


def install_music_routes(
    app: FastAPI,
    *,
    api: str,
    store,
    clips: Path,
    admission_lock,
    runs,
    video_runs,
    project: Callable[[str], tuple[dict[str, Any], str | None]],
    payload: Callable[[str, str], dict[str, Any]],
    resolved_runtime: Callable[[], Any],
) -> None:
    """Install Soundstage project background-music settings, upload, preset apply/save, and removal routes."""

    def _sync_applied_music(name: str, data: dict[str, Any], result) -> None:
        if not result or not Path(result).is_file():
            return
        soundtrack = desired_music(data)
        if needs_music_clip(clips, soundtrack):
            return
        try:
            publish_mix(store, name, result, soundtrack, clips, stopped=lambda: False)
        except H3Error:
            pass

    @app.post(f"{api}/project/music/take", include_in_schema=False)
    @guarded
    def pick_music_take(name: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        with admission_lock:
            if runs.active(owner, name) or (video_runs is not None and video_runs.active(owner, name)):
                raise H3Error("Wait for the current run to finish.")
            with editing(store, name) as data:
                row = find_take(data, "music", body.get("id"), clips)
                remember_applied_music(data)
                data[MUSIC_FIELD] = row["audio"]
                data["music_take_id"] = row["id"]
                data["music_enabled"] = True
                data["music_model"] = row["model"]
                data["music_prompt"] = row["prompt"]
                data.pop("music_preset", None)
        data, result = project(name)
        _sync_applied_music(name, data, result)
        return payload(owner, name)

    @app.patch(f"{api}/project/music", include_in_schema=False)
    @guarded
    def save_music_settings(name: str, request: Request, body: dict = Body(...), patch: bool = False):
        from h3_app.soundstage.music_state import applied_music, music_mix_id, music_model
        from h3_app.soundstage.projects import layer_revisions

        owner = owner_of(request)
        with editing(store, name) as data:
            settings = music_settings(data)
            if any(key in body and body[key] is None for key in settings):
                raise H3Error("Set a volume from 0 to 100 and choose whether to duck the music.")
            apply_fields(
                settings,
                body,
                {"music_enabled": bool, "music_volume": int, "music_ducking": bool},
                {"music_volume": (0, 100)},
            )
            if "music_model" in body and body["music_model"]:
                raw_m = str(body["music_model"]).strip().lower()
                if raw_m in audio_music.BACKGROUND_MUSIC_MODEL_IDS:
                    data["music_model"] = raw_m
            remember_applied_music(data)
            data.update(settings)
        data, result = project(name)
        _sync_applied_music(name, data, result)
        if patch:
            data, result = project(name)
            desired = desired_music(data)
            mix_id = music_mix_id(applied_music(data))
            return {
                "name": name,
                "music_model": music_model(data),
                "music_settings": music_settings(data),
                "music_pending": bool(result) and (mix_id != music_mix_id(desired) or needs_music_clip(clips, desired)),
                "revisions": layer_revisions(data),
            }
        return payload(owner, name)

    @app.post(f"{api}/project/music/upload", include_in_schema=False)
    @guarded
    async def upload_project_music(
        name: str,
        request: Request,
        music_name: str = Form(""),
        description: str = Form(""),
        save_to_library: bool = Form(True),
        file: UploadFile = File(...),
    ):
        owner = owner_of(request)
        with admission_lock:
            if runs.active(owner, name) or (video_runs is not None and video_runs.active(owner, name)):
                raise H3Error("Wait for the project’s current run to finish.")
            _, result = project(name)
        suffix = Path(file.filename or "music.wav").suffix.lower() or ".wav"
        if suffix not in preset_files.AUDIO_SUFFIXES:
            raise H3Error("Upload a WAV, FLAC, MP3, OGG, M4A, AAC, Opus or WebM audio track.")
        stem = Path(file.filename or "Background Music").stem
        with tempfile.TemporaryDirectory(prefix="soundstage-bgm-up-") as tmp:
            raw_path = Path(tmp) / f"upload{suffix}"
            written = 0
            with raw_path.open("wb") as out:
                while chunk := file.file.read(1024 * 256):
                    written += len(chunk)
                    if written > 100 * 1024 * 1024:
                        raise H3Error("Background music upload exceeds the 100 MB limit.")
                    out.write(chunk)
            if written == 0:
                raise H3Error("Uploaded audio file is empty.")
            _track_name, saved_preset = attach_music_clip(
                store,
                name,
                raw_path,
                clips,
                result=result,
                model="upload",
                prompt=description,
                runtime=resolved_runtime(),
                save_to_library=save_to_library,
                save_name=(music_name or "").strip() or stem,
            )
        msg = (
            f'Uploaded background music and saved "{saved_preset}" to the shared library.'
            if saved_preset
            else "Uploaded background music to this project."
        )
        return {**payload(owner, name), "message": msg, "saved_preset": saved_preset}

    @app.post(f"{api}/project/music/apply", include_in_schema=False)
    @guarded
    def apply_project_music(name: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        with admission_lock:
            if runs.active(owner, name) or (video_runs is not None and video_runs.active(owner, name)):
                raise H3Error("Wait for the project’s current run to finish.")
            _, result = project(name)
        preset_name = str(body.get("preset_name") or body.get("name") or "").strip()
        preset = bgm_store.load_background_music(preset_name, resolved_runtime())
        attach_music_clip(
            store,
            name,
            preset.audio,
            clips,
            result=result,
            model=preset.model or "upload",
            preset_name=preset.name,
            prompt=preset.description,
        )
        return {**payload(owner, name), "message": f'Applied saved background music "{preset.name}".'}

    @app.post(f"{api}/project/music/save-preset", include_in_schema=False)
    @guarded
    def save_project_music_preset(name: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        data, _ = project(name)
        track = music_clip(clips, data)
        if track is None:
            raise H3Error("Generate or upload a background music track before saving it to the library.")
        preset_name = str(body.get("name") or data.get("music_preset") or data.get("title") or name or "Background Music").strip()
        description = str(body.get("description") if "description" in body else data.get("music_prompt") or "")
        model = str(data.get("music_model") or "music")
        source = "uploaded" if model == "upload" else "generated"
        saved = bgm_store.save_background_music(
            preset_name,
            track,
            resolved_runtime(),
            description=description,
            model=model,
            source=source,
        )
        with editing(store, name) as latest:
            latest["music_preset"] = saved.name
            if description.strip():
                latest["music_prompt"] = description.strip()[:2000]
        return {
            **payload(owner, name),
            "saved": bgm_store.serialize_background_music(saved),
            "message": f'Saved "{saved.name}" to the shared background music library.',
        }

    @app.delete(f"{api}/project/music", include_in_schema=False)
    @guarded
    def remove_music(name: str, request: Request):
        owner = owner_of(request)
        with admission_lock:
            if runs.active(owner, name) or (video_runs is not None and video_runs.active(owner, name)):
                raise H3Error("Wait for the project’s current run to finish.")
            with editing(store, name) as data:
                remember_applied_music(data)
                data.pop(MUSIC_FIELD, None)
                data.pop("music_preset", None)
                data["music_enabled"] = False
        data, result = project(name)
        _sync_applied_music(name, data, result)
        return payload(owner, name)
