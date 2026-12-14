"""Audio Studio voice and sound library routes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TYPE_CHECKING
import uuid

from fastapi import Body, FastAPI, HTTPException, Request

from h3_app.audio import library as audio_library
from h3_app.audio import pcm as audio_pcm
from h3_app.audio import transcribe as audio_transcribe
from h3_app.errors import H3Error

from ..page_routes import file_response, file_version, owner_of
from ..page_runs import guarded

if TYPE_CHECKING:
    from .page import AudioPageState


def install_library_routes(app: FastAPI, pages: AudioPageState, api: str) -> None:
    @app.get(f"{api}/voices")
    @guarded
    def get_voices(request: Request, group: str | None = None):
        del request
        runtime = pages.services.runtime()
        return {
            "groups": audio_library.list_voice_groups(runtime),
            "voices": [audio_library.serialize_voice(v) for v in audio_library.list_voices(runtime, group)],
        }

    @app.get(f"{api}/voices/audio")
    def stream_voice_audio(key: str, request: Request):
        try:
            preset = audio_library.load_voice(key, pages.services.runtime())
        except H3Error as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return file_response(
            preset.audio,
            request=request,
            version=file_version(preset.audio),
            unversioned_cache="no-cache",
        )

    @app.post(f"{api}/voices/save")
    @guarded
    def save_voice_preset(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        runtime = pages.services.runtime()
        source_path = pages.require_media(owner, body.get("audio_path"))
        start_sec = body.get("start")
        end_sec = body.get("end")
        audio_to_save: str | Path = source_path
        if start_sec is not None and end_sec is not None and float(end_sec) > float(start_sec):
            rate = 24000
            samples = audio_pcm.load_audio_file(source_path, rate, stereo=False)
            first = max(0, min(len(samples), int(round(float(start_sec) * rate))))
            last = max(first, min(len(samples), int(round(float(end_sec) * rate))))
            if last - first < int(0.4 * rate):
                raise H3Error("Select a speaker segment at least 0.4 seconds long.")
            slice_dest = pages.uploads(owner) / f"voice_turn_{uuid.uuid4().hex[:10]}.wav"
            audio_pcm.write_wav(samples[first:last], rate, slice_dest)
            audio_to_save = slice_dest
        transcript = str(body.get("transcript") or "").strip()
        if not transcript and bool(body.get("auto_transcribe", False)):
            transcript = audio_transcribe.transcribe_reference_clip(
                audio_to_save,
                runtime,
                free_gpu=pages.services.free_gpu,
                hf_token=pages.services.hf_token(),
            )
        preset = audio_library.save_voice(
            name=str(body.get("name") or ""),
            audio=str(audio_to_save),
            transcript=transcript,
            runtime=runtime,
            description=str(body.get("description") or ""),
            group=str(body.get("group") or "Global"),
        )
        return {
            "saved": audio_library.serialize_voice(preset),
            "voices": [audio_library.serialize_voice(v) for v in audio_library.list_voices(runtime)],
            "groups": audio_library.list_voice_groups(runtime),
        }

    @app.post(f"{api}/voices/update")
    @guarded
    def update_voice_preset(request: Request, body: dict[str, Any] = Body(default={})):
        owner_of(request)
        runtime = pages.services.runtime()
        updated = audio_library.update_voice(
            key=str(body.get("key") or ""),
            name=str(body.get("name") or ""),
            transcript=str(body.get("transcript") or ""),
            description=str(body.get("description") or ""),
            runtime=runtime,
        )
        return {
            "saved": audio_library.serialize_voice(updated),
            "voices": [audio_library.serialize_voice(v) for v in audio_library.list_voices(runtime)],
            "groups": audio_library.list_voice_groups(runtime),
        }

    @app.post(f"{api}/voices/copy")
    @guarded
    def copy_voice_preset(request: Request, body: dict[str, Any] = Body(default={})):
        owner_of(request)
        runtime = pages.services.runtime()
        copied = audio_library.copy_voice(
            key=str(body.get("key") or ""),
            group=str(body.get("group") or "Global"),
            runtime=runtime,
        )
        return {
            "saved": audio_library.serialize_voice(copied),
            "voices": [audio_library.serialize_voice(v) for v in audio_library.list_voices(runtime)],
            "groups": audio_library.list_voice_groups(runtime),
        }

    @app.post(f"{api}/voices/groups")
    @guarded
    def create_voice_group_route(request: Request, body: dict[str, Any] = Body(default={})):
        owner_of(request)
        runtime = pages.services.runtime()
        group = audio_library.create_voice_group(str(body.get("name") or ""), runtime)
        return {
            "group": group,
            "groups": audio_library.list_voice_groups(runtime),
            "voices": [audio_library.serialize_voice(v) for v in audio_library.list_voices(runtime)],
        }

    @app.post(f"{api}/voices/groups/delete")
    @guarded
    def delete_voice_group_route(request: Request, body: dict[str, Any] = Body(default={})):
        owner_of(request)
        runtime = pages.services.runtime()
        audio_library.delete_voice_group(str(body.get("group") or ""), runtime)
        return {
            "groups": audio_library.list_voice_groups(runtime),
            "voices": [audio_library.serialize_voice(v) for v in audio_library.list_voices(runtime)],
        }

    @app.post(f"{api}/voices/delete")
    @guarded
    def remove_voice_preset(request: Request, body: dict[str, Any] = Body(default={})):
        owner_of(request)
        runtime = pages.services.runtime()
        audio_library.delete_voice(str(body.get("key") or ""), runtime)
        return {
            "voices": [audio_library.serialize_voice(v) for v in audio_library.list_voices(runtime)],
            "groups": audio_library.list_voice_groups(runtime),
        }

    @app.get(f"{api}/sounds")
    @guarded
    def get_sounds(request: Request):
        owner = owner_of(request)
        runtime = pages.services.runtime()
        return {"sounds": pages.sound_library(owner, runtime)}

    @app.get(f"{api}/sounds/audio")
    def stream_sound_audio(name: str, request: Request):
        try:
            preset = audio_library.load_sound_preset(name, pages.services.runtime())
        except H3Error as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return file_response(
            preset.audio,
            request=request,
            version=file_version(preset.audio),
            unversioned_cache="no-cache",
        )

    @app.post(f"{api}/sounds/save")
    @guarded
    def save_sound_route(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        runtime = pages.services.runtime()
        preset = audio_library.save_sound_preset(
            name=str(body.get("name") or ""),
            audio=pages.require_media(owner, body.get("audio_path")),
            description=str(body.get("description") or ""),
            duration=float(body.get("duration") or 5),
            runtime=runtime,
        )
        return {
            "saved": audio_library.serialize_sound(preset),
            "sounds": pages.sound_library(owner, runtime),
        }

    @app.post(f"{api}/sounds/delete")
    @guarded
    def remove_sound_route(request: Request, body: dict[str, Any] = Body(default={})):
        owner = owner_of(request)
        runtime = pages.services.runtime()
        audio_library.delete_sound_preset(str(body.get("name") or ""), runtime)
        return {"sounds": pages.sound_library(owner, runtime)}
