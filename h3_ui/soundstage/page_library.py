"""The Soundstage page's voice library: manage saved speakers and sounds, and try new voices.

These are the tab's library operations (``speakers``, ``sounds``, ``generate_soundstage_voice_takes``).
A change to a saved speaker also points the open project's speaker slots at it again, as the tab
updates its slots, so a renamed voice stays in use and a deleted one is let go.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import tempfile
from typing import Any, Callable

from fastapi import Body, FastAPI, File, Form, Request, UploadFile

from h3_app.audio import background_music as bgm_store
from h3_app.audio import preset_files
from h3_app.errors import H3Error
from h3_gpu import supports_local_assist

from ..job_bindings import owned_generation
from ..page_runs import Runs, guarded
from .controls import SOUNDSTAGE_VOICE_SLOTS, UPLOAD_VOICE
from .page_common import SKIP, PageRun, file_response, file_version, found, not_found, run_job, value
from .page_store import editing

MAX_TAKES = 4


@dataclass
class TakesRun(PageRun):
    """New voices tried for a saved speaker: their clips, and the brief they were made from."""

    key: str | None = None
    takes: list[str | None] = field(default_factory=list)
    brief: dict | None = None

    def public(self, scene_id) -> dict[str, Any]:
        return {**super().public(scene_id), "key": self.key,
                "takes": [f"/soundstage/api/library/take?run={self.id}&index={index}" if take else None
                          for index, take in enumerate(self.takes)]}


def install_library_routes(app: FastAPI, actions, *, api: str, store, owner_of, session_of, payload,
                           runtime: Callable[[], Any], voice_settings: Callable[[dict], list], gpu: bool,
                           interrupt) -> Runs:
    """The library routes. ``voice_settings`` gives a project's voice generator and sampling. Returns the runs."""
    from h3_app.soundstage import sounds as soundstage_sounds
    from h3_app.soundstage import speakers as soundstage_speakers

    runs = Runs(busy="New voices are already being made for this speaker.")

    def repoint(project: str | None, old: str, new: str | None) -> None:
        """Point the project's slots that used ``old`` at ``new``, or let them go when it was deleted."""
        if not project:
            return
        with editing(store, project) as data:
            for slot in range(SOUNDSTAGE_VOICE_SLOTS):
                if data.get(f"voice_{slot}_preset") == old:
                    data[f"voice_{slot}_preset"] = new or UPLOAD_VOICE

    def answer(request: Request, project: str | None, message: str, **extra):
        reply = {"message": message, **extra}
        if project:
            reply["project"] = payload(owner_of(request), project)
        return reply

    def speaker_row(preset) -> dict:
        return {"key": preset.key, "name": preset.name, "group": preset.group, "description": preset.description,
                "transcript": preset.transcript, "audio_version": file_version(preset.audio)}

    @app.get(f"{api}/library/manage", include_in_schema=False)
    @guarded
    def manage(request: Request, group: str = "Global"):
        """A group's own saved speakers (Global's are listed under Global), saved sounds, and saved background music."""
        owner_of(request)
        config = runtime()
        return {"groups": soundstage_speakers.list_groups(config),
                "speakers": [speaker_row(preset) for preset in soundstage_speakers.list_speakers(config, group or "Global")],
                "sounds": [{"name": preset.name, "description": preset.description, "duration": preset.duration,
                            "audio_version": file_version(preset.audio)}
                           for preset in soundstage_sounds.list_sounds(config)],
                "music": [bgm_store.serialize_background_music(preset)
                          for preset in bgm_store.list_background_music(config)]}

    @app.get(f"{api}/library/clip", include_in_schema=False)
    def library_clip(kind: str, key: str, request: Request):
        with found():
            owner_of(request)
            if kind == "voice":
                saved = soundstage_speakers.load_speaker(key, runtime())
            elif kind == "music":
                saved = bgm_store.load_background_music(key, runtime())
            else:
                saved = soundstage_sounds.load_sound(key, runtime())
        return file_response(saved.audio, request=request, version=file_version(saved.audio))

    @app.post(f"{api}/library/speaker/update", include_in_schema=False)
    @guarded
    def update_speaker(request: Request, body: dict = Body(...)):
        owner_of(request)
        key = str(body.get("key") or "")
        saved = soundstage_speakers.update_speaker(key, body.get("name") or "", body.get("transcript") or "",
                                               body.get("description") or "", runtime())
        if saved.key != key:
            repoint(body.get("project"), key, saved.key)
        return answer(request, body.get("project"), f'Saved changes to "{saved.name}" in "{saved.group}".',
                      key=saved.key)

    @app.post(f"{api}/library/speaker/copy", include_in_schema=False)
    @guarded
    def copy_speaker(request: Request, body: dict = Body(...)):
        owner_of(request)
        saved = soundstage_speakers.copy_speaker(str(body.get("key") or ""), body.get("group") or "Global", runtime())
        return answer(request, None, f'Copied "{saved.name}" to "{saved.group}".', key=saved.key)

    @app.post(f"{api}/library/speaker/delete", include_in_schema=False)
    @guarded
    def delete_speaker(request: Request, body: dict = Body(...)):
        owner_of(request)
        key = str(body.get("key") or "")
        source = soundstage_speakers.load_speaker(key, runtime())
        soundstage_speakers.delete_speaker(key, runtime())
        repoint(body.get("project"), key, None)
        return answer(request, body.get("project"), f'Deleted "{source.name}" from "{source.group}".')

    @app.post(f"{api}/library/group/delete", include_in_schema=False)
    @guarded
    def delete_group(request: Request, body: dict = Body(...)):
        owner_of(request)
        group = str(body.get("group") or "")
        removed = soundstage_speakers.delete_group(group, runtime())
        project = body.get("project")
        if project:
            for preset in removed:
                repoint(project, preset.key, None)
            with editing(store, project) as data:
                if (data.get("speaker_group") or "Global").casefold() == group.casefold():
                    data["speaker_group"] = "Global"
        return answer(request, project, f'Deleted group "{group}" and its {len(removed)} saved speakers.')

    @app.post(f"{api}/library/sound/delete", include_in_schema=False)
    @guarded
    def delete_sound(request: Request, body: dict = Body(...)):
        owner_of(request)
        name = str(body.get("name") or "")
        soundstage_sounds.delete_sound(name, runtime())
        project = body.get("project")
        if project:
            with editing(store, project) as data:
                for key in [key for key, item in data.items() if key.startswith("sound_") and key.endswith("_preset") and item == name]:
                    data[key] = None
        return answer(request, project, f'Deleted saved sound "{name}".')

    @app.post(f"{api}/library/music/upload", include_in_schema=False)
    @guarded
    async def upload_library_music(
        request: Request,
        name: str = Form(""),
        description: str = Form(""),
        file: UploadFile = File(...),
    ):
        owner_of(request)
        suffix = Path(file.filename or "music.wav").suffix.lower() or ".wav"
        if suffix not in preset_files.AUDIO_SUFFIXES:
            raise H3Error("Upload a WAV, FLAC, MP3, OGG, M4A, AAC, Opus or WebM audio track.")
        preset_name = (name or "").strip() or Path(file.filename or "Background Music").stem
        with tempfile.TemporaryDirectory(prefix="h3-music-lib-up-") as tmp:
            clip = Path(tmp) / f"music{suffix}"
            written = 0
            with clip.open("wb") as out:
                while chunk := file.file.read(1024 * 256):
                    written += len(chunk)
                    if written > 100 * 1024 * 1024:
                        raise H3Error("Background music upload exceeds the 100 MB limit.")
                    out.write(chunk)
            if written == 0:
                raise H3Error("Uploaded audio file is empty.")
            saved = bgm_store.save_background_music(
                preset_name,
                clip,
                runtime(),
                description=description,
                model="upload",
                source="uploaded",
            )
        return {
            "saved": bgm_store.serialize_background_music(saved),
            "message": f'Saved "{saved.name}" to the shared background music library.',
        }

    @app.post(f"{api}/library/music/update", include_in_schema=False)
    @guarded
    def update_library_music(request: Request, body: dict = Body(...)):
        owner_of(request)
        old_name = str(body.get("old_name") or body.get("key") or "")
        new_name = str(body.get("name") or old_name)
        description = str(body.get("description") or "")
        saved = bgm_store.update_background_music(old_name, new_name, description, runtime())
        project = body.get("project")
        if project and old_name and saved.name != old_name:
            with editing(store, project) as data:
                if str(data.get("music_preset") or "").casefold() == old_name.casefold():
                    data["music_preset"] = saved.name
        return answer(request, project, f'Saved changes to "{saved.name}".', music_name=saved.name)

    @app.post(f"{api}/library/music/delete", include_in_schema=False)
    @guarded
    def delete_library_music(request: Request, body: dict = Body(...)):
        owner_of(request)
        name = str(body.get("name") or "")
        bgm_store.delete_background_music(name, runtime())
        project = body.get("project")
        if project:
            with editing(store, project) as data:
                if str(data.get("music_preset") or "").casefold() == name.casefold():
                    data.pop("music_preset", None)
        return answer(request, project, f'Deleted saved background music "{name}".')

    # Try new voices ----------------------------------------------------------
    @app.post(f"{api}/library/speaker/takes", include_in_schema=False)
    @guarded
    def try_voices(request: Request, body: dict = Body(...)):
        """Design one to four new voices for a saved speaker, without touching its clip."""
        if not (gpu or supports_local_assist("voice_design")):
            raise H3Error("Open Soundstage in Studio to make voices on the GPU.")
        owner = owner_of(request)
        key = str(body.get("key") or "")
        soundstage_speakers.load_speaker(key, runtime())
        count = max(1, min(MAX_TAKES, int(body.get("count") or 1)))
        description, transcript = str(body.get("description") or ""), str(body.get("transcript") or "")
        if not description.strip() or not transcript.strip():
            raise H3Error("Add a voice description and an exact clip transcript first.")
        data = store.soundstage_project(body["project"])[0] if body.get("project") else {}
        engine, temperature, top_p, top_k, max_frames, parallel = voice_settings(data)
        values = [key, count, description, transcript, engine, temperature, top_p, top_k, max_frames, parallel]
        session = session_of(request)
        callback = owned_generation(actions.generate_soundstage_voice_takes, "drama3_voice")

        def work(run):
            for update in run_job(run, owner, session, "drama3_voice", values, callback):
                update = list(update)
                clips, brief, status = update[:MAX_TAKES], value(update[MAX_TAKES + 1]), value(update[MAX_TAKES + 2])
                run.takes = [value(clip) if isinstance(value(clip), str) else None for clip in clips][:count]
                if brief is not SKIP:
                    run.brief = brief
                if isinstance(status, str):
                    run.status = status
                run.revision += 1
            if not any(run.takes):
                run.error = run.status

        run = TakesRun(owner, key, "takes", key=key)
        run.status = f"Generating {count} new voice{'s' if count > 1 else ''}…"
        runs.start(run, work)
        return {"takes_run": run.public(None)}

    def owned_run(request: Request, run_id: str) -> TakesRun:
        owner = owner_of(request)
        run = runs.items.get(run_id)
        if run is None or run.owner != owner:
            raise H3Error("Those voices are gone; generate new ones.")
        return run

    @app.get(f"{api}/library/takes", include_in_schema=False)
    @guarded
    def read_takes(request: Request, run: str):
        return {"takes_run": owned_run(request, run).public(None)}

    @app.get(f"{api}/library/take", include_in_schema=False)
    def take_clip(request: Request, run: str, index: int):
        if index < 0:
            raise not_found()
        with found():
            file = owned_run(request, run).takes[index]
        return file_response(file, request=request, immutable=True)

    @app.post(f"{api}/library/speaker/use-take", include_in_schema=False)
    @guarded
    def use_take(request: Request, body: dict = Body(...)):
        """Replace the saved clip with the chosen new voice, with the brief it was made from."""
        run = owned_run(request, str(body.get("run") or ""))
        index = int(body.get("index", -1))
        if not 0 <= index < len(run.takes) or not run.takes[index] or not run.brief:
            raise H3Error("That voice is no longer available; generate new ones.")
        source = soundstage_speakers.load_speaker(run.key, runtime())
        saved = soundstage_speakers.save_speaker(source.name, run.takes[index], run.brief["transcript"], runtime(),
                                             run.brief["description"], source.group)
        return answer(request, body.get("project"), f'"{saved.name}" now uses voice {index + 1}.', key=saved.key)

    @app.post(f"{api}/library/speaker/upload", include_in_schema=False)
    @guarded
    def upload_speaker(request: Request, body: dict = Body(...)):
        """CPU-safe idempotent upload of a locked voice clip into the Soundstage speaker library."""
        owner_of(request)
        config = runtime()
        name = str(body.get("name") or "").strip()
        group = str(body.get("group") or "Global").strip() or "Global"
        transcript = str(body.get("transcript") or "").strip()
        description = str(body.get("description") or "").strip()
        expected_sha = str(body.get("sha256") or "").strip().lower()
        existing = next((p for p in soundstage_speakers.list_speakers(config, group)
                         if p.name.casefold() == name.casefold()), None)
        if existing is not None and existing.audio.is_file():
            existing_sha = hashlib.sha256(existing.audio.read_bytes()).hexdigest().lower()
            if (not expected_sha or existing_sha == expected_sha) and existing.transcript.strip() == transcript:
                return {"saved": False, "reused": True, "key": existing.key,
                        "message": f'Reused existing voice "{existing.name}" in "{existing.group}".'}
        raw_b64 = str(body.get("audio_b64") or "")
        if not raw_b64:
            raise H3Error("Voice upload requires audio_b64.")
        if not name:
            raise H3Error("Voice upload requires a speaker name.")
        suffix = Path(str(body.get("filename") or "voice.wav")).suffix.lower() or ".wav"
        try:
            data = base64.b64decode(raw_b64.encode("ascii"), validate=True)
        except Exception as exc:
            raise H3Error("Invalid base64 audio payload.") from exc
        with tempfile.TemporaryDirectory(prefix="h3-voice-upload-") as tmp:
            clip = Path(tmp) / f"voice{suffix}"
            clip.write_bytes(data)
            saved = soundstage_speakers.save_speaker(name, clip, transcript, config, description, group)
        return {"saved": True, "reused": False, "key": saved.key,
                "message": f'Uploaded voice "{saved.name}" to "{saved.group}".'}

    @app.post(f"{api}/library/sound/upload", include_in_schema=False)
    @guarded
    def upload_sound(request: Request, body: dict = Body(...)):
        """CPU-safe idempotent upload of a locked sound clip into the Soundstage sound library."""
        owner_of(request)
        config = runtime()
        name = str(body.get("name") or "").strip()
        description = str(body.get("description") or "").strip()
        duration = body.get("duration", 5)
        expected_sha = str(body.get("sha256") or "").strip().lower()
        existing = soundstage_sounds.find_sound(name, config)
        if existing is not None and existing.audio.is_file():
            existing_sha = hashlib.sha256(existing.audio.read_bytes()).hexdigest().lower()
            if not expected_sha or existing_sha == expected_sha:
                return {"saved": False, "reused": True, "name": existing.name,
                        "message": f'Reused existing sound "{existing.name}".'}
        raw_b64 = str(body.get("audio_b64") or "")
        if not raw_b64:
            raise H3Error("Sound upload requires audio_b64.")
        if not name:
            raise H3Error("Sound upload requires a sound name.")
        suffix = Path(str(body.get("filename") or "sound.wav")).suffix.lower() or ".wav"
        try:
            data = base64.b64decode(raw_b64.encode("ascii"), validate=True)
        except Exception as exc:
            raise H3Error("Invalid base64 audio payload.") from exc
        with tempfile.TemporaryDirectory(prefix="h3-sound-upload-") as tmp:
            clip = Path(tmp) / f"sound{suffix}"
            clip.write_bytes(data)
            saved = soundstage_sounds.save_sound(name, clip, description, duration, config)
        return {"saved": True, "reused": False, "name": saved.name,
                "message": f'Uploaded sound "{saved.name}".'}

    @app.post(f"{api}/library/takes/interrupt", include_in_schema=False)
    @guarded
    def stop_takes(request: Request, body: dict = Body(...)):
        run = owned_run(request, str(body.get("run") or ""))
        if run.finished_at is not None or run.job_id is None or interrupt is None:
            return {"message": "Nothing to stop."}
        return {"message": interrupt(session_of(request), family=run.family, job_id=run.job_id)}

    return runs
