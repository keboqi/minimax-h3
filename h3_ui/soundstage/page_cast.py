"""The Soundstage page's Cast & sounds step: speakers, sounds, their clips and the jobs that make them.

The project keeps each speaker and sound in a slot, as the Soundstage tab does. Voices, sounds
and transcripts are made by the tab's own handlers on the usual job path; each clip they make is
kept with the project's clips and written into its slot as it arrives, so a page that polls, or
opens later, finds it there.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Any, Callable
import uuid

from fastapi import Body, FastAPI, File, Request, UploadFile

from h3_app.soundstage.slots import sound_slot_count
from h3_app.catalog import AUDIO_EXTENSIONS
from h3_app.drama3.voice_design import ENGINE_QWEN, ENGINE_ZONOS3, VOICE_DESIGN_ENGINES
from h3_app.errors import H3Error
from h3_app.prompt_writers.soundstage import DRAMA3_SCRIPT_ADVANCED
from h3_app.voice_design import LANGUAGES
from h3_gpu import supports_local_assist
from h3_models import DEFAULT_DRAMA3_ASR, DRAMA3_ASR_CHOICES

from ..job_bindings import owned_generation
from ..page_runs import Runs, guarded
from .controls import SOUNDSTAGE_VOICE_SLOTS, UPLOAD_SOUND, UPLOAD_VOICE
from .page_common import (SKIP, PageRun, apply_fields, check_proposal, proposal_token,
                          file_response, file_version, found, run_job, speech_value)
from .page_adapter import CastProgress
from .page_audition import audition, cast_winner, find_take, public_takes, take_count
from .page_store import edit_project, editing, slot_contents


def _keep_clip(path, directory: Path) -> str:
    """Keep a clip with the project's clips under its content digest; returns its file name."""
    import os

    from h3_app.storyboard.service import file_digest

    source = Path(path)
    target = directory / (file_digest(source) + source.suffix.lower())
    if not target.exists():
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / uuid.uuid4().hex
        try:
            shutil.copyfile(source, temporary)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return target.name


VOICE_FIELDS = {"save_name": str, "description": str, "preview_text": str, "language": str, "transcript": str,
                "avatar_id": str, "avatar_enabled": bool, "avatar_flip": bool}
SOUND_FIELDS = {"save_name": str, "description": str, "duration": int}
SOUND_RANGES = {"duration": (1, 47)}
CAST_SETTINGS = {"voice_engine": str, "asr_model": str, "skip_existing": bool, "skip_existing_sounds": bool,
                 "speaker_group": str, "isolate_voices": bool, "voice_takes": int, "sound_takes": int,
                 "music_takes": int}
CAST_DEFAULTS = {"voice_engine": ENGINE_QWEN, "asr_model": DEFAULT_DRAMA3_ASR, "skip_existing": True,
                 "skip_existing_sounds": True, "speaker_group": "Global", "isolate_voices": False,
                 "voice_takes": 1, "sound_takes": 1, "music_takes": 1}
# What a cast run makes: one voice, all voices, one sound, one transcript, or everything missing.
VOICE, VOICES, SOUND, SOUNDS, TRANSCRIBE, PREPARE = "voice", "voices", "sound", "sounds", "transcribe", "prepare"


@dataclass
class CastRun(PageRun):
    """A cast job, with the latest word from each slot it works on (``voice:0``, ``sound:2``)."""

    target: str | None = None
    slots: dict[str, str] = field(default_factory=dict)

    def public(self, scene_id) -> dict[str, Any]:
        return {**super().public(scene_id), "target": self.target, "slots": dict(self.slots)}


@dataclass(frozen=True)
class CastJobs:
    """The cast runs, and the pieces Auto runs in its own order."""

    runs: Runs
    job_for: Callable
    execute: Callable
    save_all: Callable
    match_all: Callable


def _setting(data: dict, key: str):
    current = data.get(key)
    if current is None and key == "music_takes":
        current = data.get("sound_takes")
    return CAST_DEFAULTS[key] if current is None else current


def _is_saved(preset, upload) -> bool:
    return bool(preset) and preset != upload


def slot_keys(kind: str, slot: int) -> tuple[str, str]:
    """A slot's key prefix in the project (``voice_0``) and the preset that means "no saved one"."""
    return (f"voice_{slot}", UPLOAD_VOICE) if kind == "voice" else (f"sound_{slot}", UPLOAD_SOUND)


def clip_url(name: str, kind: str, slot: int, version) -> str:
    from urllib.parse import quote

    return f"/soundstage/api/clip?name={quote(name)}&kind={kind}&slot={slot}&v={quote(str(version))}"


def library_clip_url(kind: str, key: str, version: str = "") -> str:
    from urllib.parse import quote

    base = f"/soundstage/api/library/clip?kind={quote(kind)}&key={quote(key)}"
    return f"{base}&v={quote(str(version))}" if version else base


def speakers_payload(name: str, data: dict, clip: Callable[[Any], str | None], runtime) -> list[dict]:
    """Every shown speaker slot: who it is, where its voice comes from and whether it has one."""
    from h3_app.soundstage import speakers as soundstage_speakers

    speakers = []
    for slot in range(min(int(data.get("shown_slots") or 1), SOUNDSTAGE_VOICE_SLOTS)):
        preset = data.get(f"voice_{slot}_preset")
        entry = {"slot": slot, "preset": None, "source": "describe", "clip": None, "saved_name": None,
                 **{key: data.get(f"voice_{slot}_{key}") or "" for key in ("save_name", "description", "preview_text", "language", "transcript")}}
        avatar_id = str(data.get(f"voice_{slot}_avatar_id") or "").strip()
        avatar_enabled = data.get(f"voice_{slot}_avatar_enabled")
        entry["avatar"] = {
            "avatar_id": avatar_id,
            "enabled": True if avatar_enabled is None else bool(avatar_enabled),
            "flip_x": bool(data.get(f"voice_{slot}_avatar_flip")),
        }
        entry["language"] = entry["language"] or "Auto"
        if _is_saved(preset, UPLOAD_VOICE):
            entry.update(preset=preset, source="saved")
            try:
                saved = soundstage_speakers.load_speaker(preset, runtime())
                saved_audio = getattr(saved, "audio", None)
                entry.update(saved_name=saved.name, transcript=saved.transcript,
                             description=saved.description or entry["description"],
                             clip=library_clip_url("voice", preset, file_version(saved_audio) if saved_audio else ""))
            except (H3Error, AttributeError, TypeError):
                entry["missing"] = True
        else:
            audio = clip(data.get(f"voice_{slot}_audio"))
            if audio:
                entry.update(source="clip", clip=clip_url(name, "voice", slot, Path(audio).name))
        entry["name"] = entry["saved_name"] or entry["save_name"] or f"Speaker {slot}"
        entry["ready"] = bool(entry["clip"])
        entry["needs_transcript"] = bool(entry["clip"] and entry["source"] == "clip" and not entry["transcript"].strip())
        entry["takes"] = public_takes(data, f"voice_{slot}",
                                      data.get(f"voice_{slot}_audio") if entry["source"] == "clip" else None)
        entry["proposal"] = f"voice:{slot}" in (data.get("_cast_proposals") or {})
        speakers.append(entry)
    return speakers


def cast_voices(data: dict, runtime) -> dict[str, str]:
    """Each described speaker's voice (gender, age, manner) under the label the mix's lines carry."""
    from h3_app.workflows.drama3 import speaker_label

    return {speaker_label(entry["slot"], {entry["slot"]: entry["name"]}): " ".join(entry["description"].split())
            for entry in speakers_payload("", data, lambda _audio: None, runtime) if entry["description"].strip()}


def sounds_payload(name: str, data: dict, clip: Callable[[Any], str | None], runtime=None) -> list[dict]:
    """Every shown sound slot, with whether the script loops it and whether it has a clip."""
    from h3_app.drama3.serving.tree import clean_sound_slot_name, extract_script_sounds

    loops = {}
    if data.get("script_mode") == DRAMA3_SCRIPT_ADVANCED:
        try:
            loops = {item["name"].casefold(): bool(item.get("loop")) for item in extract_script_sounds(data.get("text") or "")}
        except Exception:  # A half-typed script may not parse; the slots stay.
            loops = {}
    sounds = []
    for slot in range(int(data.get("shown_sound_slots") or 1)):
        preset = data.get(f"sound_{slot}_preset")
        entry = {"slot": slot, "preset": None, "source": "describe", "clip": None,
                 "save_name": clean_sound_slot_name(data.get(f"sound_{slot}_save_name") or ""),
                 "description": data.get(f"sound_{slot}_description") or "",
                 "duration": int(data.get(f"sound_{slot}_duration") or 5)}
        if _is_saved(preset, UPLOAD_SOUND):
            entry.update(preset=preset, source="saved")
            if runtime is None:
                entry["clip"] = library_clip_url("sound", preset)
            else:
                from h3_app.soundstage.sounds import find_sound
                saved_sound = find_sound(preset, runtime())
                if saved_sound is not None:
                    saved_audio = getattr(saved_sound, "audio", None)
                    entry["clip"] = library_clip_url("sound", preset, file_version(saved_audio) if saved_audio else "")
                else:
                    entry["missing"] = True
        else:
            audio = clip(data.get(f"sound_{slot}_audio"))
            if audio:
                entry.update(source="clip", clip=clip_url(name, "sound", slot, Path(audio).name))
        entry["name"] = entry["save_name"] or (preset if entry["source"] == "saved" else "") or entry["description"]
        entry["open"] = slot == data.get("_open_sound_slot")
        if not entry["name"] and not entry["clip"] and not entry["open"]:
            continue  # An empty slot is no sound yet, unless Add sound just opened it.
        entry["loop"] = loops.get(str(entry["name"]).casefold())
        entry["ready"] = bool(entry["clip"])
        entry["takes"] = public_takes(data, f"sound_{slot}",
                                      data.get(f"sound_{slot}_audio") if entry["source"] == "clip" else None)
        entry["proposal"] = f"sound:{slot}" in (data.get("_cast_proposals") or {})
        sounds.append(entry)
    return sounds


def cast_settings(data: dict) -> dict:
    return {key: _setting(data, key) for key in CAST_SETTINGS}


def boot_payload() -> dict:
    return {"default_voice_engine": CAST_DEFAULTS["voice_engine"],
            "voice_engines": list(VOICE_DESIGN_ENGINES), "qwen_engine": ENGINE_QWEN, "languages": list(LANGUAGES),
            "asr_models": list(DRAMA3_ASR_CHOICES), "slots": {"voices": SOUNDSTAGE_VOICE_SLOTS, "sounds": None}}


def install_cast_routes(app: FastAPI, actions, *, api: str, store, owner_of, session_of, payload, clips: Path,
                        clip: Callable[[Any], str | None], runtime: Callable[[], Any], gpu: bool, interrupt,
                        blocked: Callable[[str, str], str | None] | None = None, admission_lock=None) -> CastJobs:
    """The Cast & sounds routes; ``blocked`` names what keeps a cast job from starting (Auto running).

    Returns the cast runs and jobs, which the project payload and Auto use.
    """
    from h3_app.soundstage import sounds as soundstage_sounds
    from h3_app.soundstage import speakers as soundstage_speakers

    runs = Runs(busy="This project is already making voices or sounds.", lock=admission_lock,
                blocked=lambda run: blocked(run.owner, run.storyboard_id) if blocked else None,
                shared=True)

    def edit(name: str, change: Callable[[dict], Any]):
        return edit_project(store, name, change)

    def match_saved(data: dict, slot: int, match: Callable | None = None) -> None:
        """Give a voiceless speaker the saved voice of the same name in the group (or Global), as the tab does.

        ``match`` is a name lookup over the project's group, made once for several slots.
        """
        preset = data.get(f"voice_{slot}_preset")
        if _is_saved(preset, UPLOAD_VOICE) or clip(data.get(f"voice_{slot}_audio")):
            return
        if runtime is None:
            return
        avatar_id = str(data.get(f"voice_{slot}_avatar_id") or "").strip()
        if avatar_id:
            try:
                from h3_app.virtual_hosts import store as vh_store
                from h3_app.audio import library as voice_library

                rt = runtime()
                dv = vh_store.VirtualHostStore.for_runtime(rt).get_default_voice(avatar_id)
                if dv:
                    saved = voice_library.load_voice(dv, rt)
                    data[f"voice_{slot}_preset"] = saved.key
                    if not (data.get(f"voice_{slot}_save_name") or "").strip():
                        data[f"voice_{slot}_save_name"] = saved.name
                    if saved.description and not (data.get(f"voice_{slot}_description") or "").strip():
                        data[f"voice_{slot}_description"] = saved.description
                    return
            except Exception:
                pass
        name = data.get(f"voice_{slot}_save_name") or ""
        if not name.strip():
            return
        try:
            saved = (match or soundstage_speakers.speaker_matcher(runtime(), _setting(data, "speaker_group")))(name)
        except (H3Error, OSError):
            return
        if saved:
            data[f"voice_{slot}_preset"] = saved.key
            data[f"voice_{slot}_save_name"] = saved.name
            if saved.description:
                data[f"voice_{slot}_description"] = saved.description

    def match_all(name: str) -> None:
        """Give every voiceless speaker of ``name`` the group's saved voice of the same name.

        Auto runs this before making voices, so a project prepared before an earlier one saved
        its speakers (a later chapter of a series, say) reuses them instead of designing new ones.
        """
        if runtime is None:
            return

        def change(data):
            try:
                match = soundstage_speakers.speaker_matcher(runtime(), _setting(data, "speaker_group"))
            except (H3Error, OSError):
                return
            for slot in range(min(int(data.get("shown_slots") or 1), SOUNDSTAGE_VOICE_SLOTS)):
                match_saved(data, slot, match)

        edit(name, change)

    def slot_of(kind: str, slot, *, name=None, data=None) -> int:
        slot = int(slot)
        limit = SOUNDSTAGE_VOICE_SLOTS
        if kind == "sound":
            limit = sound_slot_count(data if data is not None else store.soundstage_project(name)[0])
        if not 0 <= slot < limit:
            raise H3Error("No such slot.")
        return slot

    def keep(audio) -> str:
        return _keep_clip(str(audio), clips)

    def spool(upload: UploadFile, directory: str) -> Path:
        suffix = Path(upload.filename or "").suffix.lower()
        if suffix not in AUDIO_EXTENSIONS:
            raise H3Error(f"{upload.filename} isn't an audio file ({', '.join(sorted(AUDIO_EXTENSIONS))}).")
        path = Path(directory) / f"{uuid.uuid4().hex}{suffix}"
        with path.open("wb") as handle:
            shutil.copyfileobj(upload.file, handle)
        return path

    # Speakers and sounds ---------------------------------------------------
    @app.patch(f"{api}/project/cast-settings", include_in_schema=False)
    @guarded
    def save_cast_settings(name: str, request: Request, body: dict = Body(...)):
        if "voice_engine" in body and body["voice_engine"] not in VOICE_DESIGN_ENGINES:
            raise H3Error("Unknown voice generator.")

        def change(data):
            group_before = _setting(data, "speaker_group")
            if "sound_takes" in body and "music_takes" not in body and data.get("music_takes") is None:
                data["music_takes"] = _setting(data, "music_takes")
            apply_fields(data, body, CAST_SETTINGS, choices={"voice_takes": (1, 2, 3), "sound_takes": (1, 2, 3),
                                                            "music_takes": (1, 2, 3),
                                                            "voice_engine": VOICE_DESIGN_ENGINES,
                                                            "asr_model": DRAMA3_ASR_CHOICES})
            if _setting(data, "speaker_group") != group_before:
                # A new group's saved voices fill the speakers that have none, as the tab matches them.
                for slot in range(min(int(data.get("shown_slots") or 1), SOUNDSTAGE_VOICE_SLOTS)):
                    match_saved(data, slot)

        edit(name, change)
        return payload(owner_of(request), name)

    @app.patch(f"{api}/project/slot", include_in_schema=False)
    @guarded
    def save_slot(name: str, kind: str, slot: int, request: Request, body: dict = Body(...)):
        """A speaker's or sound's details; ``source`` "upload" lets go of a saved voice or sound."""
        slot = slot_of(kind, slot, name=name)
        fields = VOICE_FIELDS if kind == "voice" else SOUND_FIELDS
        prefix, upload = slot_keys(kind, slot)

        def change(data):
            old_name = str(data.get(f"{prefix}_save_name") or "").strip() if kind == "voice" else ""
            values = {}
            apply_fields(values, body, fields,
                         ranges=SOUND_RANGES if kind == "sound" else None,
                         choices={"language": LANGUAGES} if kind == "voice" else None)
            data.update({f"{prefix}_{key}": val for key, val in values.items()})
            if "transcript" in values:
                update_take_transcript(data, prefix)
            if body.get("source") == "upload":
                data[f"{prefix}_preset"] = upload
            elif kind == "voice" and "avatar_id" in values and values["avatar_id"]:
                if not _is_saved(data.get(f"{prefix}_preset"), upload) and not data.get(f"{prefix}_audio"):
                    try:
                        from h3_app.virtual_hosts import store as vh_store
                        from h3_app.audio import library as voice_library

                        rt = runtime() if runtime is not None else None
                        if rt is not None:
                            dv = vh_store.VirtualHostStore.for_runtime(rt).get_default_voice(values["avatar_id"])
                            if dv:
                                voice_library.load_voice(dv, rt)
                                data[f"{prefix}_preset"] = dv
                    except Exception:
                        pass
            elif kind == "voice" and "save_name" in body:
                match_saved(data, slot)
            new_name = str(values.get("save_name") or "").strip() if kind == "voice" else ""
            if kind == "voice" and body.get("rename_in_script") and old_name and new_name and old_name != new_name:
                import re
                pattern = re.compile(rf"^(\s*){re.escape(old_name)}(\s*[:：])", re.IGNORECASE)
                lines = str(data.get("text") or "").splitlines()
                replaced = [pattern.sub(lambda m: f"{m.group(1)}{new_name}{m.group(2)}", line) for line in lines]
                updated_text = "\n".join(replaced)
                if updated_text != (data.get("text") or ""):
                    data["text"] = updated_text
                    data["_script_rev"] = int(data.get("_script_rev") or 0) + 1

        edit(name, change)
        return payload(owner_of(request), name)

    @app.delete(f"{api}/project/slot", include_in_schema=False)
    @guarded
    def delete_slot(name: str, kind: str, slot: int, request: Request):
        """Remove any speaker or sound slot by index, compacting voice slots cleanly."""
        slot = slot_of(kind, slot, name=name)

        def change(data):
            if kind == "sound":
                prefix = f"sound_{slot}_"
                for key in [k for k in list(data) if k.startswith(prefix)]:
                    data.pop(key, None)
                if data.get("_open_sound_slot") == slot:
                    data.pop("_open_sound_slot", None)
                return
            shown = int(data.get("shown_slots") or 1)
            if shown <= 1:
                raise H3Error("Keep at least one speaker slot.")
            if slot >= shown:
                return
            for idx in range(slot, shown - 1):
                dst_prefix, src_prefix = f"voice_{idx}_", f"voice_{idx + 1}_"
                for key in [k for k in list(data) if k.startswith(dst_prefix)]:
                    data.pop(key, None)
                for key in [k for k in list(data) if k.startswith(src_prefix)]:
                    data[dst_prefix + key[len(src_prefix):]] = data.pop(key)
            last_prefix = f"voice_{shown - 1}_"
            for key in [k for k in list(data) if k.startswith(last_prefix)]:
                data.pop(key, None)
            data["shown_slots"] = max(1, shown - 1)

        edit(name, change)
        return payload(owner_of(request), name)

    @app.post(f"{api}/project/cast/sync-from-script", include_in_schema=False)
    @guarded
    def sync_cast_from_script(name: str, request: Request):
        """Create speaker slots for any speakers named in the script that are not yet in Cast."""
        import re

        speaker_re = re.compile(r"^\s*([^:<>\[\]\n]{1,40}?)\s*[:：]\s*\S")

        def change(data):
            text = str(data.get("text") or "")
            found_names: list[str] = []
            seen_fold: set[str] = set()
            for raw_line in text.splitlines():
                m = speaker_re.match(raw_line)
                if not m:
                    continue
                candidate = " ".join(m.group(1).split())
                if not candidate or candidate.casefold().startswith("speaker "):
                    continue
                fold = candidate.casefold()
                if fold not in seen_fold:
                    seen_fold.add(fold)
                    found_names.append(candidate)
            shown = min(int(data.get("shown_slots") or 1), SOUNDSTAGE_VOICE_SLOTS)
            existing = set()
            for s in range(shown):
                label = str(data.get(f"voice_{s}_save_name") or "").strip()
                if label:
                    existing.add(label.casefold())
            missing = [n for n in found_names if n.casefold() not in existing]
            if not missing:
                return
            match = soundstage_speakers.speaker_matcher(runtime(), _setting(data, "speaker_group")) if runtime else None
            for spk in missing:
                empty = next(
                    (s for s in range(shown)
                     if not str(data.get(f"voice_{s}_save_name") or "").strip()
                     and not _is_saved(data.get(f"voice_{s}_preset"), UPLOAD_VOICE)
                     and not clip(data.get(f"voice_{s}_audio"))),
                    None,
                )
                if empty is not None:
                    target = empty
                elif shown < SOUNDSTAGE_VOICE_SLOTS:
                    target = shown
                    shown += 1
                    data["shown_slots"] = shown
                else:
                    break
                data[f"voice_{target}_save_name"] = spk
                match_saved(data, target, match)

        edit(name, change)
        return payload(owner_of(request), name)

    def set_clip(name: str, kind: str, slot: int, kept: str | None) -> None:
        """Give a slot its own clip (or none), letting go of a saved one; a voice's transcript goes with it."""
        prefix, upload = slot_keys(kind, slot)

        def change(data):
            if kept is None:
                data.pop(f"{prefix}_audio", None)
            else:
                data[f"{prefix}_audio"] = kept
            data[f"{prefix}_preset"] = upload
            data.pop(f"{prefix}_take_id", None)
            if kind == "voice":
                data[f"{prefix}_transcript"] = ""

        edit(name, change)

    @app.post(f"{api}/project/slot/upload", include_in_schema=False)
    @guarded
    def upload_clip(name: str, kind: str, slot: int, request: Request, file: UploadFile = File(...)):
        """A reference clip or sound clip of your own; a new voice clip needs its own transcript."""
        slot = slot_of(kind, slot, name=name)
        with TemporaryDirectory(prefix="h3-soundstage-") as directory:
            kept = keep(spool(file, directory))
        set_clip(name, kind, slot, kept)
        return payload(owner_of(request), name)

    @app.delete(f"{api}/project/slot/clip", include_in_schema=False)
    @guarded
    def remove_clip(name: str, kind: str, slot: int, request: Request):
        set_clip(name, kind, slot_of(kind, slot, name=name), None)
        return payload(owner_of(request), name)

    @app.post(f"{api}/project/cast/set-host-default-voice", include_in_schema=False)
    @guarded
    def set_host_default_voice(name: str, slot: int, request: Request):
        """Promote this speaker's voice clip (or saved voice) to be its bound Virtual Host's default voice."""
        from h3_app.audio import library as voice_library
        from h3_app.virtual_hosts import store as vh_store

        slot = slot_of("voice", slot, name=name)
        rt = runtime() if runtime is not None else None
        if rt is None:
            raise H3Error("Runtime configuration is unavailable.")
        data, _ = store.soundstage_project(name)
        avatar_id = str(data.get(f"voice_{slot}_avatar_id") or "").strip()
        if not avatar_id:
            raise H3Error("Assign a Virtual Host avatar to this speaker first.")
        av_store = vh_store.VirtualHostStore.for_runtime(rt)
        host = av_store.get_avatar(avatar_id)
        if host is None:
            raise H3Error(f"Virtual host '{avatar_id}' not found.")

        preset = data.get(f"voice_{slot}_preset")
        if _is_saved(preset, UPLOAD_VOICE):
            voice_library.load_voice(preset, rt)
            voice_key = str(preset)
        else:
            audio_path = clip(data.get(f"voice_{slot}_audio"))
            if not audio_path or not Path(audio_path).is_file():
                raise H3Error("Generate or upload a voice clip for this speaker first.")
            save_name = str(data.get(f"voice_{slot}_save_name") or host.get("name") or avatar_id).strip()[:60]
            transcript = str(data.get(f"voice_{slot}_transcript") or "").strip()
            description = str(data.get(f"voice_{slot}_description") or "").strip()
            saved = voice_library.save_voice(
                save_name,
                audio_path,
                transcript,
                rt,
                description=description,
                group="Virtual Hosts",
            )
            voice_key = saved.key
        updated = av_store.set_default_voice(avatar_id, voice_key)
        out = payload(owner_of(request), name)
        out.update(
            avatar=updated,
            avatars=av_store.list_presets(),
            voice_key=voice_key,
            status=f"Set '{voice_key}' as default voice for virtual host '{updated['name']}'.",
        )
        return out

    @app.post(f"{api}/project/cast/add-character", include_in_schema=False)
    @guarded
    def add_existing_character(name: str, request: Request, body: dict = Body(...)):
        """Add (or fill an empty) speaker slot pre-populated from an existing Virtual Host."""
        from h3_app.virtual_hosts import store as vh_store
        from h3_app.audio import library as voice_library

        avatar_id = str(body.get("avatar_id") or "").strip()
        if not avatar_id:
            raise H3Error("Choose an existing virtual host avatar first.")
        rt = runtime() if runtime is not None else None
        if rt is None:
            raise H3Error("Runtime configuration is unavailable.")
        av_store = vh_store.VirtualHostStore.for_runtime(rt)
        host = av_store.get_avatar(avatar_id)
        if host is None:
            raise H3Error(f"Virtual host '{avatar_id}' not found.")

        chosen_slot: list[int] = []

        def change(data):
            shown = max(1, min(int(data.get("shown_slots") or 1), SOUNDSTAGE_VOICE_SLOTS))
            target = None
            for slot in range(shown):
                has_name = bool(str(data.get(f"voice_{slot}_save_name") or "").strip())
                has_preset = _is_saved(data.get(f"voice_{slot}_preset"), UPLOAD_VOICE)
                has_audio = bool(data.get(f"voice_{slot}_audio"))
                has_avatar = bool(str(data.get(f"voice_{slot}_avatar_id") or "").strip())
                if not (has_name or has_preset or has_audio or has_avatar):
                    target = slot
                    break
            if target is None:
                if shown >= SOUNDSTAGE_VOICE_SLOTS:
                    raise H3Error(f"Maximum of {SOUNDSTAGE_VOICE_SLOTS} speaker slots reached.")
                target = shown
                data["shown_slots"] = shown + 1
            data[f"voice_{target}_save_name"] = str(host.get("name") or avatar_id).strip()
            data[f"voice_{target}_avatar_id"] = host["id"]
            data[f"voice_{target}_avatar_enabled"] = True
            dv = str(host.get("default_voice_key") or "").strip()
            if dv:
                try:
                    saved = voice_library.load_voice(dv, rt)
                    data[f"voice_{target}_preset"] = saved.key
                    if saved.description:
                        data[f"voice_{target}_description"] = saved.description
                except Exception:
                    pass
            chosen_slot.append(target)

        edit(name, change)
        out = payload(owner_of(request), name)
        out["added_slot"] = chosen_slot[0] if chosen_slot else 0
        return out

    @app.post(f"{api}/project/slots", include_in_schema=False)
    @guarded
    def resize(name: str, kind: str, request: Request, body: dict = Body(...)):
        """Add a slot, or remove the last one (its details stay, as the tab keeps them)."""
        key = "shown_slots" if kind == "voice" else "shown_sound_slots"
        step = 1 if body.get("add") else -1

        def change(data):
            shown = int(data.get(key) or 1)
            limit = sound_slot_count(data) if kind == "sound" else SOUNDSTAGE_VOICE_SLOTS
            if kind == "sound" and step > 0:
                # The page lists only sounds with a name or clip, so a new sound takes the first empty
                # slot, which stays listed (as open) until it is filled or another one is opened.
                data.pop("_open_sound_slot", None)
                listed = {entry["slot"] for entry in sounds_payload(name, {**data, key: limit}, clip, runtime)}
                free = next((slot for slot in range(limit) if slot not in listed), limit)
                data["_open_sound_slot"] = free
                data[key] = max(shown, free + 1)
                return
            data[key] = max(1, min(limit, shown + step))
            if kind == "sound" and int(data.get("_open_sound_slot") or 0) >= data[key]:
                data.pop("_open_sound_slot", None)

        edit(name, change)
        return payload(owner_of(request), name)

    # Saved voices and sounds -----------------------------------------------
    @app.get(f"{api}/library", include_in_schema=False)
    @guarded
    def library(request: Request, group: str = "Global"):
        owner_of(request)
        config = runtime()
        groups = soundstage_speakers.list_groups(config)
        seen, speakers = set(), []
        for scope in dict.fromkeys([group or "Global", "Global"]):
            for preset in soundstage_speakers.list_speakers(config, scope):
                if preset.key not in seen:
                    seen.add(preset.key)
                    speakers.append({"key": preset.key, "name": preset.name, "group": preset.group,
                                     "description": preset.description})
        sounds = [{"key": preset.name, "name": preset.name, "description": preset.description,
                   "duration": preset.duration} for preset in soundstage_sounds.list_sounds(config)]
        return {"groups": groups, "speakers": speakers, "sounds": sounds}

    @app.post(f"{api}/library/groups", include_in_schema=False)
    @guarded
    def create_group(request: Request, body: dict = Body(...)):
        owner_of(request)
        return {"group": soundstage_speakers.create_group(str(body.get("name") or ""), runtime()),
                "groups": soundstage_speakers.list_groups(runtime())}

    @app.post(f"{api}/project/slot/use-saved", include_in_schema=False)
    @guarded
    def use_saved(name: str, kind: str, slot: int, request: Request, body: dict = Body(...)):
        slot = slot_of(kind, slot, name=name)
        key = str(body.get("key") or "")
        if kind == "voice":
            saved = soundstage_speakers.load_speaker(key, runtime())

            def change(data):
                data[f"voice_{slot}_preset"] = saved.key
                data[f"voice_{slot}_save_name"] = saved.name
                if saved.description:
                    data[f"voice_{slot}_description"] = saved.description
        else:
            saved = soundstage_sounds.load_sound(key, runtime())

            def change(data):
                data[f"sound_{slot}_preset"] = saved.name
                data[f"sound_{slot}_save_name"] = saved.name
                data[f"sound_{slot}_description"] = saved.description
                data[f"sound_{slot}_duration"] = int(saved.duration)

        edit(name, change)
        return payload(owner_of(request), name)

    @app.post(f"{api}/project/slot/save", include_in_schema=False)
    @guarded
    def save_to_library(name: str, kind: str, slot: int, request: Request, body: dict = Body(default={})):
        """Keep a speaker in the selected group, or a sound in the sound library, and use the saved one."""
        slot = slot_of(kind, slot, name=name)
        data, _ = store.soundstage_project(name)
        if kind == "voice":
            audio = clip(data.get(f"voice_{slot}_audio"))
            saved = soundstage_speakers.save_speaker(
                data.get(f"voice_{slot}_save_name") or f"Speaker {slot}", audio, data.get(f"voice_{slot}_transcript") or "",
                runtime(), data.get(f"voice_{slot}_description") or "", body.get("group") or _setting(data, "speaker_group"))
            key, message = saved.key, f'Saved speaker "{saved.name}" to {saved.group}.'
        else:
            audio = clip(data.get(f"sound_{slot}_audio"))
            saved = soundstage_sounds.save_sound(data.get(f"sound_{slot}_save_name") or f"sound_{slot}", audio,
                                             data.get(f"sound_{slot}_description") or "",
                                             data.get(f"sound_{slot}_duration") or 5, runtime())
            key, message = saved.name, f'Saved sound "{saved.name}".'

        def change(current):
            current[f"{slot_keys(kind, slot)[0]}_preset"] = key

        edit(name, change)
        return {**payload(owner_of(request), name), "message": message}

    @app.get(f"{api}/clip", include_in_schema=False)
    def slot_clip(name: str, kind: str, slot: int, request: Request):
        """A slot's clip: the project's own, or the saved voice or sound it uses."""
        with found():
            owner_of(request)
            slot = slot_of(kind, slot, name=name)
            data, _ = store.soundstage_project(name)
            prefix, upload = slot_keys(kind, slot)
            preset = data.get(f"{prefix}_preset")
            if _is_saved(preset, upload):
                saved = (soundstage_speakers.load_speaker(preset, runtime()) if kind == "voice"
                         else soundstage_sounds.load_sound(preset, runtime()))
                file = saved.audio
            else:
                file = clip(data.get(f"{prefix}_audio"))
        accepted = (Path(file).name,) if file else ()
        return file_response(file, request=request, version=file_version(file), accepted_versions=accepted)

    def take_prefix(kind, slot, data):
        if kind == "music" and slot == 0:
            return "music"
        if kind not in (VOICE, SOUND):
            raise H3Error("Unknown take type.")
        slot_of(kind, slot, data=data)
        shown = "shown_slots" if kind == VOICE else "shown_sound_slots"
        if slot >= int(data.get(shown) or 1):
            raise H3Error("No such slot.")
        return f"{kind}_{slot}"

    @app.get(f"{api}/project/take/audio", include_in_schema=False)
    def take_audio(name: str, kind: str, slot: int, id: str, request: Request):
        with found():
            owner_of(request)
            data, _ = store.soundstage_project(name)
            row = find_take(data, take_prefix(kind, slot, data), id, clips)
            return file_response(clips / row["audio"], request=request, version=id)

    @app.post(f"{api}/project/slot/take", include_in_schema=False)
    @guarded
    def pick_slot_take(name: str, kind: str, slot: int, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        if kind not in (VOICE, SOUND):
            raise H3Error("Choose a voice or sound.")
        with editing(store, name) as data:
            prefix = take_prefix(kind, slot, data)
            row = find_take(data, prefix, body.get("id"), clips)
            data[f"{prefix}_audio"] = row["audio"]
            data[f"{prefix}_preset"] = UPLOAD_VOICE if kind == VOICE else UPLOAD_SOUND
            data[f"{prefix}_take_id"] = row["id"]
            if kind == VOICE:
                data[f"{prefix}_transcript"] = row["transcript"]
        return payload(owner, name)

    # Making voices, sounds and transcripts ---------------------------------
    def voice_values(data: dict, *, skip_existing: bool | None = None,
                     selected_slots: set[int] | None = None) -> list[Any]:
        """``generate_soundstage_voices``' inputs: design settings, parallel, shown slots, skip, then each slot."""
        settings = [_setting(data, "voice_engine"),
                    *(speech_value(data, key) for key in ("temperature", "top_p", "top_k", "max_frames"))]
        skip = True if selected_slots is not None else (
            bool(_setting(data, "skip_existing")) if skip_existing is None else bool(skip_existing)
        )
        values = [*settings, data.get("parallel") or 16, int(data.get("shown_slots") or 1), skip]
        for slot in range(SOUNDSTAGE_VOICE_SLOTS):
            has_clip = (slot not in selected_slots) if selected_slots is not None else (clip(data.get(f"voice_{slot}_audio")) is not None)
            values += [data.get(f"voice_{slot}_preset") or UPLOAD_VOICE, has_clip,
                       data.get(f"voice_{slot}_description") or "", data.get(f"voice_{slot}_preview_text") or "",
                       data.get(f"voice_{slot}_language") or "Auto"]
        return values

    def sound_values(data: dict, selected_slots=None) -> list[Any]:
        skip = selected_slots is not None or bool(_setting(data, "skip_existing_sounds"))
        values = [int(data.get("shown_sound_slots") or 1), skip]
        for slot in range(sound_slot_count(data)):
            has_clip = (slot not in selected_slots if selected_slots is not None
                        else clip(data.get(f"sound_{slot}_audio")) is not None)
            values += [data.get(f"sound_{slot}_preset") or UPLOAD_SOUND, has_clip,
                       data.get(f"sound_{slot}_save_name") or "", data.get(f"sound_{slot}_description") or "",
                       data.get(f"sound_{slot}_duration") or 5]
        return values

    def update_take_transcript(data, prefix):
        current = data.get(f"{prefix}_take_id")
        if current:
            for row in data.get(f"{prefix}_auditions", []):
                if row["id"] == current and row["audio"] == data.get(f"{prefix}_audio"):
                    row["transcript"] = data[f"{prefix}_transcript"]
                    break

    def apply_clip_patch(data, prefix, patch):
        history = f"{prefix}_auditions"
        if history in patch:
            patch = {**patch, history: patch[history] + data.get(history, [])}
        data.update(patch)
        if history not in patch and f"{prefix}_transcript" in patch:
            update_take_transcript(data, prefix)

    def save_generated(run, name, kind, slot, patch):
        key = f"{kind}:{slot}"
        with editing(store, name) as data:
            version = (data.get("_slot_versions") or {}).get(key, 0)
            if (version, slot_contents(data).get(key)) != run.expected_slots[key]:
                data.setdefault("_cast_proposals", {})[key] = {"id": uuid.uuid4().hex, "patch": patch}
                run.error = "The slot changed while generating. The result is kept for review in Cast & sounds."
                return
            apply_clip_patch(data, f"{kind}_{slot}", patch)
        # editing() has now committed this snapshot and assigned its actual revision.
        version = (data.get("_slot_versions") or {}).get(key, 0)
        run.expected_slots[key] = (version, slot_contents(data).get(key))

    def apply_outputs(run: CastRun, name: str, target: str, progress: CastProgress, expected) -> None:
        """Apply named progress; the adapter owns Gradio's component layout."""
        for item in progress.slots:
            key = f"{item.kind}:{item.slot}"
            if isinstance(item.audio, str) and item.audio:
                clip_key = f"{item.kind}-clip:{item.slot}"
                if run.slots.get(clip_key) != item.audio:
                    run.slots[clip_key] = item.audio
                    prefix, upload = slot_keys(item.kind, item.slot)
                    if not item.takes:
                        item, _ = cast_winner([item], expected)
                    takes = [{**row, "audio": keep(row["audio"])} for row in item.takes]
                    winner = next(row for row in takes if row["auto"])
                    patch = {f"{prefix}_audio": winner["audio"], f"{prefix}_preset": upload,
                             f"{prefix}_take_id": winner["id"], f"{prefix}_auditions": takes}
                    if item.kind == VOICE:
                        patch[f"{prefix}_transcript"] = winner["transcript"]
                    save_generated(run, name, item.kind, item.slot, patch)
            elif target == TRANSCRIBE and item.transcript is not SKIP and item.transcript is not None:
                save_generated(run, name, "voice", item.slot, {f"voice_{item.slot}_transcript": str(item.transcript)})
            if item.status is not SKIP and item.status:
                run.slots[key] = str(item.status)
                if target not in (PREPARE, VOICES, SOUNDS):
                    run.status = str(item.status)
        if progress.status:
            run.status = progress.status.split("\n\n")[0]
            run.message = progress.status
        if progress.error:
            run.error = progress.error
        run.revision += 1

    def job_for(data: dict, target: str, slot=None, *, regenerate_all: bool = False, slots=None):
        """The job family, callback and inputs that make ``target``; refuses what can't be made yet."""
        if target == VOICE:
            slot = slot_of("voice", slot)
            if not (data.get(f"voice_{slot}_description") or "").strip() or not (data.get(f"voice_{slot}_preview_text") or "").strip():
                raise H3Error("Add a voice description and the line it reads first.")
            settings = voice_values(data)[:5]
            return slot, "drama3_voice", actions.generate_soundstage_voice, [
                data.get(f"voice_{slot}_description"), data.get(f"voice_{slot}_preview_text"),
                data.get(f"voice_{slot}_language") or "Auto", *settings]
        if target == VOICES:
            if actions.generate_soundstage_voices is None:
                raise H3Error("Batch voice generation isn't available here.")
            shown = max(0, min(int(data.get("shown_slots") or 1), SOUNDSTAGE_VOICE_SLOTS))
            selected_slots: set[int] | None = None
            if slots is not None:
                if not isinstance(slots, (list, tuple, set)):
                    raise H3Error("Choose one or more speakers first.")
                selected_slots = {slot_of("voice", item) for item in slots}
                if not selected_slots:
                    raise H3Error("Choose one or more speakers first.")
            skip = False if (regenerate_all or selected_slots is not None) else bool(_setting(data, "skip_existing"))
            eligible = 0
            for idx in range(shown):
                if selected_slots is not None and idx not in selected_slots:
                    continue
                preset = data.get(f"voice_{idx}_preset") or UPLOAD_VOICE
                if preset and preset != UPLOAD_VOICE:
                    continue
                if skip and clip(data.get(f"voice_{idx}_audio")) is not None:
                    continue
                if (data.get(f"voice_{idx}_description") or "").strip() and (data.get(f"voice_{idx}_preview_text") or "").strip():
                    eligible += 1
            if eligible == 0:
                raise H3Error("No described speakers need a voice. Add a voice description and preview speech first.")
            return None, "drama3_voice", actions.generate_soundstage_voices, voice_values(
                data, skip_existing=skip, selected_slots=selected_slots
            )
        if target == SOUNDS:
            if actions.generate_soundstage_sounds is None:
                raise H3Error("Batch sound generation isn't available here.")
            eligible = {sound["slot"] for sound in sounds_payload("", data, clip)
                        if sound["source"] != "saved" and sound["description"].strip()}
            if slots is not None:
                if not isinstance(slots, list) or not slots or any(type(i) is not int for i in slots):
                    raise H3Error("Choose one or more sounds first.")
                if not set(slots) <= eligible:
                    raise H3Error("Select described sounds that are not linked to the library.")
                eligible = set(slots)
            elif not regenerate_all or not eligible:
                raise H3Error("Choose described sounds or regenerate all.")
            return None, "drama3_sound", actions.generate_soundstage_sounds, sound_values(data, eligible)
        if target == SOUND:
            slot = slot_of("sound", slot, data=data)
            if not (data.get(f"sound_{slot}_description") or "").strip():
                raise H3Error("Describe the sound first.")
            return slot, "drama3_sound", actions.generate_soundstage_sound, [
                data.get(f"sound_{slot}_description"), data.get(f"sound_{slot}_duration") or 5]
        if target == TRANSCRIBE:
            slot = slot_of("voice", slot)
            audio = clip(data.get(f"voice_{slot}_audio"))
            if not audio:
                raise H3Error("Upload a reference clip first.")
            return slot, "drama3_voice", actions.transcribe_soundstage_voice, [audio, _setting(data, "asr_model")]
        if target == PREPARE:
            if actions.prepare_soundstage_cast is None:
                raise H3Error("Making the whole cast isn't available here.")
            return None, "drama3_prepare", actions.prepare_soundstage_cast, [
                data.get("script_mode"), *voice_values(data), *sound_values(data)]
        raise H3Error("Unknown request.")

    def execute(run, owner: str, session, name: str, target: str, slot, family: str, callback, values, *, expected=None) -> None:
        """Run one cast job to its end on the usual job path, writing each frame into the project."""
        from h3_app.audio.voice_design import voice_isolation_context

        expected = expected if expected is not None else store.soundstage_project(name)[0]
        versions = expected.get("_slot_versions") or {}
        run.expected_slots = {key: (versions.get(key, 0), contents)
                              for key, contents in slot_contents(expected).items()}
        clean_voices = target in (VOICE, VOICES, PREPARE) and bool(_setting(expected, "isolate_voices"))
        counts = {
            VOICE: take_count(expected, VOICE) if target in (VOICE, VOICES, PREPARE) else 1,
            SOUND: take_count(expected, SOUND) if target in (SOUND, SOUNDS) or (
                target == PREPARE and expected.get("script_mode") == DRAMA3_SCRIPT_ADVANCED) else 1,
        }

        def generate(number):
            inputs = values
            if target == PREPARE and number > min(counts.values()):
                voices, sounds = voice_values(expected), sound_values(expected)
                if number > counts[VOICE]:
                    voices[6] = 0  # shown speakers
                if number > counts[SOUND]:
                    sounds[0] = 0
                inputs = [expected.get("script_mode"), *voices, *sounds]
            for update in run_job(run, owner, session, family, inputs, owned_generation(callback, family)):
                yield CastProgress.read(target, slot, update if isinstance(update, (list, tuple)) else (update,))

        with voice_isolation_context(clean_voices):
            for progress in audition(generate, counts, expected, run, batch=target in (VOICES, SOUNDS, PREPARE)):
                apply_outputs(run, name, target, progress, expected)
        if run.error is None:
            failed = [note for key, note in run.slots.items() if "-clip:" not in key and "failed" in note]
            if target in (VOICE, SOUND) and failed:
                run.error = failed[-1]
            run.status = run.status if run.error else (run.status or "Done.")

    def save_all(name: str) -> str:
        """Keep every voiced speaker in the selected group and use the saved voice, as the tab's Save all does."""
        saved, errors = 0, []
        with editing(store, name) as data:
            group = _setting(data, "speaker_group")
            for slot in range(min(int(data.get("shown_slots") or 1), SOUNDSTAGE_VOICE_SLOTS)):
                preset = data.get(f"voice_{slot}_preset")
                try:
                    if _is_saved(preset, UPLOAD_VOICE):
                        source = soundstage_speakers.load_speaker(preset, runtime())
                        speaker, audio, transcript, description = (source.name, source.audio, source.transcript,
                                                                   source.description)
                    else:
                        audio = clip(data.get(f"voice_{slot}_audio"))
                        speaker = data.get(f"voice_{slot}_save_name") or f"Speaker {slot}"
                        transcript = data.get(f"voice_{slot}_transcript") or ""
                        description = data.get(f"voice_{slot}_description") or ""
                    if not audio:
                        continue
                    kept = soundstage_speakers.save_speaker(speaker, audio, transcript, runtime(), description, group)
                    data[f"voice_{slot}_preset"] = kept.key
                    saved += 1
                except H3Error as exc:
                    errors.append(f"Speaker {slot}: {exc}")
        return " ".join([f'Saved {saved} speaker{"s" if saved != 1 else ""} to "{group}".', *errors])

    @app.post(f"{api}/project/make", include_in_schema=False)
    @guarded
    def make(name: str, request: Request, body: dict = Body(...)):
        """Make one speaker's voice, one sound, one transcript, or everything missing."""
        target = body.get("target")
        data, _ = store.soundstage_project(name)
        can_voice = bool(gpu or supports_local_assist("voice_design"))
        can_sound = bool(gpu or supports_local_assist("stable_audio"))
        if target in (VOICE, VOICES):
            allowed = can_voice
        elif target in (SOUND, SOUNDS):
            allowed = can_sound
        elif target == PREPARE:
            advanced = data.get("script_mode") == DRAMA3_SCRIPT_ADVANCED
            shown_voices = min(int(data.get("shown_slots") or 1), SOUNDSTAGE_VOICE_SLOTS)
            skip_voices = bool(_setting(data, "skip_existing"))
            needs_voice = any(
                not _is_saved(data.get(f"voice_{idx}_preset"), UPLOAD_VOICE)
                and not (skip_voices and clip(data.get(f"voice_{idx}_audio")) is not None)
                and (data.get(f"voice_{idx}_description") or "").strip()
                and (data.get(f"voice_{idx}_preview_text") or "").strip()
                for idx in range(shown_voices)
            )
            shown_sounds = min(int(data.get("shown_sound_slots") or 1), sound_slot_count(data)) if advanced else 0
            skip_sounds = bool(_setting(data, "skip_existing_sounds"))
            needs_sound = advanced and any(
                not _is_saved(data.get(f"sound_{idx}_preset"), UPLOAD_SOUND)
                and not (skip_sounds and clip(data.get(f"sound_{idx}_audio")) is not None)
                and (data.get(f"sound_{idx}_description") or "").strip()
                for idx in range(shown_sounds)
            )
            allowed = (can_voice or can_sound) and (not needs_voice or can_voice) and (not needs_sound or can_sound)
        else:
            allowed = bool(gpu)
        if not allowed:
            raise H3Error("Open Soundstage in Studio to make voices and sounds on the GPU.")
        owner = owner_of(request)
        if blocked is not None and (reason := blocked(owner, name)):
            raise H3Error(reason)
        slot, family, callback, values = job_for(
            data, target, body.get("slot"),
            regenerate_all=bool(body.get("regenerate_all")),
            slots=body.get("slots"),
        )
        session = session_of(request)
        run = CastRun(owner, name, "cast", target=f"{target}:{slot}" if slot is not None else target)
        run.status = "Waiting for the GPU…"
        runs.start(run, lambda run: execute(run, owner, session, name, target, slot, family, callback, values, expected=data))
        return {"cast_run": run.public(None)}

    @app.get(f"{api}/project/slot/proposal", include_in_schema=False)
    @guarded
    def slot_proposal(name: str, kind: str, slot: int, request: Request):
        owner_of(request)
        slot = slot_of(kind, slot, name=name)
        data, _ = store.soundstage_project(name)
        proposal = (data.get("_cast_proposals") or {}).get(f"{kind}:{slot}")
        if not proposal:
            raise H3Error("There is no saved result for this slot.")
        patch = proposal.get("patch", proposal)
        audio = patch.get(f"{kind}_{slot}_audio")
        return {"id": proposal_token(proposal), "transcript": patch.get(f"{kind}_{slot}_transcript"), "audio": bool(audio)}

    @app.get(f"{api}/project/slot/proposal/audio", include_in_schema=False)
    def slot_proposal_audio(name: str, kind: str, slot: int, request: Request, id: str):
        with found():
            owner_of(request)
            slot = slot_of(kind, slot, name=name)
            data, _ = store.soundstage_project(name)
            proposal = (data.get("_cast_proposals") or {}).get(f"{kind}:{slot}", {})
            check_proposal(proposal, id)
            patch = proposal.get("patch", proposal)
            audio = clip(patch.get(f"{kind}_{slot}_audio"))
            return file_response(
                audio,
                request=request,
                version=id,
                accepted_versions=(file_version(audio),),
                cache="private, no-cache",
            )

    @app.post(f"{api}/project/slot/proposal", include_in_schema=False)
    @guarded
    def apply_slot_proposal(name: str, kind: str, slot: int, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        slot = slot_of(kind, slot, name=name)
        with editing(store, name) as data:
            count = "shown_slots" if kind == "voice" else "shown_sound_slots"
            if slot >= int(data.get(count) or 1):
                raise H3Error("Add this slot again before applying its saved result.")
            proposals = data.get("_cast_proposals") or {}
            proposal = proposals.get(f"{kind}:{slot}")
            if not proposal:
                raise H3Error("There is no saved result for this slot.")
            check_proposal(proposal, body.get("id"))
            patch = proposal.get("patch", proposal)
            proposals.pop(f"{kind}:{slot}")
            apply_clip_patch(data, f"{kind}_{slot}", patch)
        return payload(owner, name)

    @app.post(f"{api}/project/save-all", include_in_schema=False)
    @guarded
    def save_all_speakers(name: str, request: Request):
        return {**payload(owner_of(request), name), "message": save_all(name)}

    @app.post(f"{api}/project/make/interrupt", include_in_schema=False)
    @guarded
    def stop_making(name: str, request: Request):
        if interrupt is None:
            raise H3Error("Nothing can run here.")
        owner = owner_of(request)
        run = runs.active(owner, name, "cast")
        if run is not None:
            run.stop_requested = True
        if run is None:
            message = "This project isn't making anything."
        elif run.job_id is None:
            message = "The run is still starting. Try again in a moment."
        else:
            message = interrupt(session_of(request), family=run.family, job_id=run.job_id)
        return {"message": message}

    return CastJobs(runs=runs, job_for=job_for, execute=execute, save_all=save_all, match_all=match_all)
