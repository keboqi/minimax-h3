"""The Soundstage page and its JSON API, outside Gradio, as Remake's and Storyboard's are.

It works on saved Soundstage projects: the page reads a project, plays its mix with the
timeline and lines in the browser, and speaks, remixes or regenerates a line from the project
as last saved. A run takes the same job path as every other generation, in a thread here, and
the page polls it, so it outlives the page that started it.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from functools import wraps
import hashlib
import json
import re
from pathlib import Path
import tempfile
from threading import RLock
from types import SimpleNamespace
from typing import Any, Callable

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response

from h3_app.audio import background_music as bgm_store
from h3_app.audio import music as audio_music
from h3_app.audio import preset_files

from h3_app.audio.breeze_script import (
    BREEZE_TRANSLATE_MODES,
    BREEZE_TRANSLATE_MODELS,
    DEFAULT_BREEZE_MODEL_BY_MODE,
    DEFAULT_BREEZE_TRANSLATE_MODE,
    DEFAULT_BREEZE_TRANSLATE_MODEL,
    GEMMA_LINE_BY_LINE_DEFAULT_MODEL,
    GEMMA_SINGLE_DEFAULT_MODEL,
    TRANSLATE_MODE_LINE_BY_LINE,
    TRANSLATE_MODE_SINGLE,
    TRANSLATE_MODE_SKIP,
    resolve_translate_model,
)
from h3_app.audio.tts import ENGINE_BREEZE_TTS2, ENGINE_DRAMA3, ENGINE_S2_PRO
from h3_app.soundstage.music_state import (
    MUSIC_FIELD, applied_music, desired_music, music_clip, music_mix_id, music_model,
    music_settings, music_track, needs_music_clip, remember_applied_music,
)
from h3_app.soundstage.results import clips_dir, planning_audio, result_settings, take_keys
from h3_app.errors import H3Error
from h3_app.generation import ace_music_flash as ace_music_flash_generation
from h3_app.generation.requests import AceMusicFlashRequest
from h3_app.project_transfer import clear_local_project_history_takes
from h3_app.take_cleanup import register_project_busy_check
from h3_app.prompt_writers.soundstage import SOUNDSTAGE_PROMPT_FAILED, DRAMA3_SCRIPT_ADVANCED
from h3_gpu import is_cpu_only

from ..job_bindings import owned_generation
from ..page_routes import install_static_page, owner_of, session_of
from ..page_runs import Runs, guarded
from .controls import DRAMA3_SAMPLING_PRESETS
from .page_cast import boot_payload as cast_boot_payload, cast_settings, install_cast_routes, sounds_payload, speakers_payload
from .page_common import (
    IMMUTABLE_MEDIA_CACHE,
    PageRun,
    apply_fields,
    conditional_response,
    file_response,
    file_version,
    found,
    not_found,
    run_job,
    speech_value,
    timeline_payload,
    value,
)
from .page_script import boot_payload, install_script_routes, rewrite_project, script_payload
from .page_library import install_library_routes
from .page_music import attach_music_clip, generate_track, mixed_audio, publish_mix
from .page_store import editing, project_lock
from .page_video import boot_payload as video_boot_payload, install_video_routes, video_payload
from .result_view import clean_line
from .page_adapter import generation_values, project_clip, SpeechProgress
from .page_batch import Batches
from .project_visuals import can_reuse_script, carry_project_stills, planning_mix

STATIC = Path(__file__).with_name("page")
VIRTUAL_HOSTS_DIR = Path(__file__).resolve().parent.parent / "virtual_hosts"
STATIC_TYPES = {name: "application/javascript" for name in ("app.js", "workspace.js", "saves.js", "transport.js",
                  "script.js", "scriptview.js", "jump.js", "cast.js", "mix.js", "mix_audio.js", "browser_export.js", "export_settings.js", "export_gpu.js", "mp4-muxer.js", "video.js", "effects.js",
                  "effects_presets.js", "effects_canvas2d.js", "effects_shaders.js", "effects_webgpu.js",
                  "effects_picker.js", "effects_pass.js",
                  "library.js", "project.js", "batch.js", "fullscreen.js", "layout.js", "stage.js", "stage_interact.js",
                  "dialogue_stage.js", "host_loader.js", "hyperframe_host.js", "motion_studio.js")}
STATIC_TYPES["app.css"] = "text/css"
STATIC_TYPES.update({f"effect-demo-{kind}.webp": "image/webp" for kind in ("camera", "atmosphere", "lighting")})
EXTRA_STATIC = {
    "avatar.js": (VIRTUAL_HOSTS_DIR / "avatar.js", "application/javascript"),
    "avatar_picker.js": (VIRTUAL_HOSTS_DIR / "avatar_picker.js", "application/javascript"),
    "avatar_picker.css": (VIRTUAL_HOSTS_DIR / "avatar_picker.css", "text/css"),
}
GENERATE, REMIX, REGENERATE = "generate", "remix", "regenerate"
SETTING_FIELDS = {"temperature": float, "top_p": float, "top_k": int, "word_timing": bool, "parallel": int,
                  "retries": int, "max_frames": int, "auto_save_speakers": bool, "auto_illustrate": bool,
                  "tts_engine": str, "breeze_translate_mode": str, "breeze_translate_model": str,
                  "breeze_guidance_scale": float}
# The Speak step's slider ranges, which the page draws and saved values are kept inside.
SETTING_RANGES = {"temperature": (0.0, 2.0, 0.05), "top_p": (0.05, 1.0, 0.05), "top_k": (0, 4096, 1),
                  "parallel": (1, 32, 1), "retries": (0, 4, 1), "max_frames": (1, 8192, 1),
                  "breeze_guidance_scale": (0.5, 6.0, 0.1)}
SETTING_CHOICES = {
    "tts_engine": (ENGINE_DRAMA3, ENGINE_S2_PRO, ENGINE_BREEZE_TTS2),
    "breeze_translate_mode": BREEZE_TRANSLATE_MODES,
    "breeze_translate_model": BREEZE_TRANSLATE_MODELS,
}
S2PRO_SAMPLING_PRESETS = {
    "Calm": (0.7, 0.75, 20),
    "Natural": (0.8, 0.8, 30),
    "Expressive": (0.95, 0.9, 30),
}
BREEZE_SAMPLING_PRESETS = {
    "Calm": (0.7, 0.9, 50),
    "Natural": (0.9, 0.95, 50),
    "Expressive": (1.1, 1.0, 50),
}
RUN_KIND = "speak"


@dataclass
class SpeakRun(PageRun):
    """Speaking, or Auto, which rewrites, makes the cast and speaks in turn (``stage``)."""

    auto: bool = False
    task: str = "speak"
    stage: str | None = None
    slots: dict[str, str] = field(default_factory=dict)

    def public(self, scene_id) -> dict[str, Any]:
        return {**super().public(scene_id), "auto": self.auto, "task": self.task, "stage": self.stage,
                "slots": dict(self.slots)}


def _take_status(chunk: dict) -> str:
    if not chunk.get("ok", True) or chunk.get("warnings"):
        return "flagged"
    return "reused" if chunk.get("reused") else "new"


_MEDIA_CACHE = IMMUTABLE_MEDIA_CACHE


def _mix_version(path, mix_id="") -> str:
    # Nanosecond timestamps lose precision if passed through a JavaScript number.
    file = Path(path)
    stat = file.stat()
    version = f"{file.name}-{stat.st_mtime_ns}-{stat.st_size}"
    return f"{version}-{mix_id}" if mix_id else version


def _media_cache(request: Request, version: str) -> str:
    return _MEDIA_CACHE if version and request.query_params.get("v") == version else "private, no-cache"


def result_payload(path: str | Path | None, settings: dict | None = None) -> dict | None:
    """What the page draws for a mix: its lines, sounds and takes on the timeline."""
    if not path or not Path(path).is_file():
        return None
    if settings is None:
        settings = result_settings(path)
    takes = []
    for chunk in settings.get("chunks") or []:
        if not chunk.get("take"):
            continue
        takes.append({"key": chunk["take"], "number": len(takes) + 1,
                      "speaker": str(chunk.get("name") or f"Speaker {chunk.get('speaker', 0)}"),
                      "text": clean_line(chunk.get("text", "")), "seconds": chunk.get("seconds"),
                      "status": _take_status(chunk), "warnings": list(chunk.get("warnings") or []),
                      "start": chunk.get("start"), "end": chunk.get("end"),
                      **({"breeze_instructions": chunk["breeze_instructions"]} if chunk.get("breeze_instructions") else {}),
                      **({"breeze_text": chunk["breeze_text"]} if chunk.get("breeze_text") else {})})
    file = Path(path)
    return {**timeline_payload(settings), "file": file.name, "version": _mix_version(file),
            "title": settings.get("title") or "", "word_timing": bool(settings.get("word_timing")),
            **({"tts_engine": settings["tts_engine"]} if settings.get("tts_engine") else {}),
            **({"breeze_translate_mode": settings["breeze_translate_mode"]} if settings.get("breeze_translate_mode") else {}),
            **({"breeze_translate_model": settings["breeze_translate_model"]} if settings.get("breeze_translate_model") else {}),
            "takes": takes}


def _preset(data: dict) -> str | None:
    current = tuple(float(speech_value(data, key)) for key in ("temperature", "top_p", "top_k"))
    engine = speech_value(data, "tts_engine")
    if engine == ENGINE_BREEZE_TTS2:
        table = BREEZE_SAMPLING_PRESETS
    elif engine == ENGINE_S2_PRO:
        table = S2PRO_SAMPLING_PRESETS
    else:
        table = DRAMA3_SAMPLING_PRESETS
    return next((name for name, values in table.items()
                 if tuple(float(value) for value in values) == current), None)


def project_payload(name: str, data: dict, result, clips: Path, runtime=None, *, mix_settings=None) -> dict:
    text = str(speech_value(data, "text"))
    speakers = speakers_payload(name, data, lambda value: project_clip(clips, value), runtime)
    track = music_track(data)
    desired = desired_music(data)
    mix = result_payload(result, mix_settings)
    mix_id = music_mix_id(applied_music(data))
    if mix and mix_id:
        mix["version"] = f"{mix['version']}-{mix_id}"
        mix["music"] = {"start": 0, "end": mix["duration"]}
    return {
        "name": name,
        "title": speech_value(data, "title"),
        "script_mode": speech_value(data, "script_mode"),
        "lines": sum(1 for line in text.splitlines() if line.strip()),
        # The speakers who are someone: named, or with a voice.
        "cast": [speaker for speaker in speakers if speaker["save_name"] or speaker["saved_name"] or speaker["ready"]],
        "speakers": speakers,
        "sounds": sounds_payload(name, data, lambda value: project_clip(clips, value), runtime),
        "cast_settings": cast_settings(data),
        "settings": {**{key: kind(speech_value(data, key)) for key, kind in SETTING_FIELDS.items()},
                     "preset": _preset(data)},
        "result": mix,
        "background_music": bool(track),
        "background_music_file": track,
        "music_model": music_model(data),
        "music_preset": str(data.get("music_preset") or ""),
        "music_prompt": str(data.get("music_prompt") or ""),
        "music_settings": music_settings(data),
        "music_pending": bool(mix) and (mix_id != music_mix_id(desired)
                                         or needs_music_clip(clips, desired)),
        "script": script_payload(data),
    }


def natural_key(name: str) -> list:
    """Sort "Chapter 2" before "Chapter 10": digit runs compare as numbers, the rest ignoring case."""
    return [(0, int(part), "") if part.isdigit() else (1, 0, part.casefold())
            for part in re.split(r"(\d+)", str(name)) if part]


def batch_row(name: str, generated: bool, data: dict, clip, runtime, *, busy: bool = False) -> dict:
    """What Auto would do for one project, for the batch list."""
    text = str(speech_value(data, "text"))
    speakers = speakers_payload(name, data, clip, runtime)
    advanced = speech_value(data, "script_mode") == DRAMA3_SCRIPT_ADVANCED
    return {
        "name": name, "generated": bool(generated), "busy": busy,
        "lines": sum(1 for line in text.splitlines() if line.strip()),
        "prepared": bool(data.get("prepared")),
        # The speakers who are someone without a voice yet, and sounds without a clip (Advanced only).
        "voices": sum(1 for speaker in speakers if (speaker["save_name"] or speaker["saved_name"]) and not speaker["ready"]),
        "sounds": sum(1 for sound in sounds_payload(name, data, clip, runtime) if not sound["ready"]) if advanced else 0,
    }


def install_soundstage_page(app: FastAPI, actions, *, store, output_dir, takes_dir: Callable[[], Path],
                            runtime_config: Callable[[], Any] | None = None, gpu: bool = True,
                            interrupt=None, video_export=None, music=None, yue2=None,
                            ace_music_flash=None, generation_services=None,
                            free_gpu=None, hf_token=None, library=None) -> None:
    """Serve the page at ``/soundstage/`` and its API under ``/soundstage/api``.

    ``actions`` holds Soundstage's speech actions; ``store`` keeps the saved projects and
    ``output_dir`` their clips, as the Soundstage tab saves them; ``takes_dir`` is where line
    takes are kept. ``video_export`` is the tab's illustrated video export; without it the page has none.
    """
    admission_lock = RLock()

    def has_gpu() -> bool:
        return bool(gpu and not is_cpu_only())

    if is_cpu_only():
        gpu = False
    raw_interrupt = interrupt
    if raw_interrupt is not None:
        from ..api_images import interrupt_api_image

        def safe_interrupt(session, *, family="image", job_id=None):
            if not has_gpu():
                return interrupt_api_image(session, family=family, job_id=job_id)
            return raw_interrupt(session, family=family, job_id=job_id)

        interrupt = safe_interrupt

    def speak_blocked(run):
        if video_runs is not None and video_runs.active(run.owner, run.storyboard_id):
            return "Wait for illustration planning, drawing or saving to finish."
        if run.auto and cast_jobs is not None and cast_jobs.runs.active(run.owner, run.storyboard_id, "cast"):
            return "Wait for the voices and sounds being made, then run Auto."
        return None

    runs = Runs(busy="This project is already speaking.", lock=admission_lock, blocked=speak_blocked, shared=True)
    clips = clips_dir(output_dir)
    generate_music = owned_generation(music.generate_music3, "music") if gpu and music is not None else None
    generate_yue2 = owned_generation(yue2.generate_yue2, "yue2") if gpu and yue2 is not None else None

    def _resolved_runtime():
        rt = runtime_config() if callable(runtime_config) else runtime_config
        if rt is not None:
            return rt
        root = Path(output_dir)
        return SimpleNamespace(output_dir=root, outputs_dir=root)

    if gpu and ace_music_flash is not None:
        generate_ace_music_flash = owned_generation(
            ace_music_flash.generate_ace_music_flash, "ace_music_flash"
        )
    elif gpu and generation_services is not None:
        def _generate_ace_music_flash(*values):
            request = AceMusicFlashRequest(*values)
            yield from ace_music_flash_generation.generate_ace_music_flash(
                request, generation_services(), _resolved_runtime(),
            )

        generate_ace_music_flash = owned_generation(
            _generate_ace_music_flash,
            "ace_music_flash",
            input_names=tuple(AceMusicFlashRequest.__dataclass_fields__),
        )
    else:
        generate_ace_music_flash = None

    def _music_models() -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        gpu_ready = has_gpu()
        for spec in audio_music.BACKGROUND_MUSIC_MODELS:
            mid = spec["id"]
            if mid == audio_music.MUSIC_MODEL_MUSIC3:
                avail = bool(gpu_ready and generate_music is not None)
            elif mid == audio_music.MUSIC_MODEL_YUE2:
                avail = bool(gpu_ready and generate_yue2 is not None)
            elif mid == audio_music.MUSIC_MODEL_ACE_MUSIC_FLASH:
                avail = bool(gpu_ready and generate_ace_music_flash is not None)
            else:
                avail = bool(gpu_ready and runtime_config is not None)
            rows.append({**spec, "available": avail})
        return rows

    def clip(value) -> str | None:
        return project_clip(clips, value)

    callbacks = {
        GENERATE: actions.generate_soundstage,
        REMIX: actions.remix_soundstage,
        REGENERATE: actions.regenerate_soundstage_line,
    }
    api = "/soundstage/api"

    def project(name: str) -> tuple[dict, str | None]:
        data, result = store.soundstage_project(name)
        return data, result if result and Path(result).is_file() else None

    def latest(source: Runs | None, owner, name):
        run = source.latest(owner, name) if source is not None else None
        return run.public(None) if run is not None else None

    def run_payload(owner, name):
        return latest(runs, owner, name)

    def payload(owner, name):
        data, result = project(name)
        mix_settings = result_settings(result) if result else None
        snapshot = project_payload(name, data, result, clips, runtime_config, mix_settings=mix_settings)
        return {**snapshot,
                "run": run_payload(owner, name),
                "cast_run": latest(cast_jobs.runs if cast_jobs is not None else None, owner, name),
                "video": video_payload(name, data, result, video_export, store=store, result_snapshot=mix_settings,
                                       timeline=snapshot["result"])
                if video_export else None,
                "video_run": latest(video_runs, owner, name)}

    def voice_settings(data: dict) -> list:
        """The Cast's voice generator with the speech sampling, as the tab's voice tries use them."""
        from h3_app.drama3.voice_design import ENGINE_QWEN

        return [data.get("voice_engine") or ENGINE_QWEN,
                *(speech_value(data, key) for key in ("temperature", "top_p", "top_k", "max_frames", "parallel"))]

    def auto_running(owner, name) -> str | None:
        run = runs.active(owner, name, RUN_KIND)
        return "Auto is running; it makes the voices and sounds itself." if getattr(run, "auto", False) else None

    cast_jobs = None
    video_runs = None

    # The page --------------------------------------------------------------
    install_static_page(app, "/soundstage", STATIC, STATIC_TYPES, extra_files=EXTRA_STATIC)

    @app.get(f"{api}/boot", include_in_schema=False)
    @guarded
    def boot(request: Request):
        owner_of(request)
        music_models = _music_models()
        return {"gpu": has_gpu(),
                "background_music": any(m["available"] for m in music_models),
                "music_models": music_models,
                "tts_engines": [{"id": ENGINE_DRAMA3, "label": "Drama 3"},
                                {"id": ENGINE_S2_PRO, "label": "S2 Pro"},
                                {"id": ENGINE_BREEZE_TTS2, "label": "Breeze-TTS-2"}],
                "breeze_translate": {
                    "modes": [
                        {"id": TRANSLATE_MODE_SINGLE, "label": "Single request (all lines)",
                         "default_model": GEMMA_SINGLE_DEFAULT_MODEL},
                        {"id": TRANSLATE_MODE_LINE_BY_LINE, "label": "Line by line",
                         "default_model": GEMMA_LINE_BY_LINE_DEFAULT_MODEL},
                        {"id": TRANSLATE_MODE_SKIP, "label": "Skip"},
                    ],
                    "models": list(BREEZE_TRANSLATE_MODELS),
                    "default_mode": DEFAULT_BREEZE_TRANSLATE_MODE,
                    "default_model": DEFAULT_BREEZE_TRANSLATE_MODEL,
                    "default_model_by_mode": dict(DEFAULT_BREEZE_MODEL_BY_MODE),
                },
                "capabilities": {"prepare": True, "library_upload": True, "batch_resume": True, "breeze_tts2": True, "s2_pro": True},
                "projects": [{"name": name, "generated": generated} for name, generated in store.soundstage_projects()],
                "presets": {name: list(values) for name, values in DRAMA3_SAMPLING_PRESETS.items()},
                "s2pro_presets": {name: list(values) for name, values in S2PRO_SAMPLING_PRESETS.items()},
                "breeze_presets": {name: list(values) for name, values in BREEZE_SAMPLING_PRESETS.items()},
                "ranges": {key: list(bounds) for key, bounds in SETTING_RANGES.items()},
                "video": video_boot_payload(video_export.engines) if video_export else None,
                **boot_payload(), **cast_boot_payload()}

    @app.get(f"{api}/capabilities", include_in_schema=False)
    @guarded
    def capabilities_route(request: Request):
        """Authoritative Soundstage schema & presets so skills never hardcode drifting catalogs."""
        from h3_app.soundstage.visual_effects import EFFECT_PRESETS
        from . import visuals

        owner_of(request)
        effect_kinds = {
            preset_id: spec["kind"]
            for preset_id, spec in EFFECT_PRESETS.items()
            if isinstance(spec, dict) and preset_id and spec.get("kind")
        }
        return {
            "gpu": has_gpu(),
            "features": {"prepare": True, "library_upload": True, "batch_resume": True},
            "effect_kinds": effect_kinds,
            "style_presets": list(visuals.STYLE_PRESETS.keys()),
            "setting_ranges": {key: list(bounds) for key, bounds in SETTING_RANGES.items()},
        }

    def example_blocked(owner, name):
        return (runs.active(owner, name)
                or (cast_jobs is not None and cast_jobs.runs.active(owner, name))
                or (video_runs is not None and video_runs.active(owner, name)))

    install_script_routes(app, actions, api=api, store=store, owner_of=owner_of, payload=payload, clip=clip,
                          runtime=runtime_config, admission_lock=admission_lock, example_blocked=example_blocked)
    cast_jobs = install_cast_routes(app, actions, api=api, store=store, owner_of=owner_of, session_of=session_of,
                                    payload=payload, clips=clips, clip=clip,
                                    runtime=runtime_config, gpu=gpu, interrupt=interrupt, blocked=auto_running, admission_lock=admission_lock)
    install_library_routes(app, actions, api=api, store=store, owner_of=owner_of, session_of=session_of,
                           payload=payload, runtime=_resolved_runtime, voice_settings=voice_settings, gpu=gpu,
                           interrupt=interrupt)
    if video_export is not None:
        video_runs = install_video_routes(app, video_export, api=api, store=store, owner_of=owner_of,
                                          session_of=session_of, payload=payload, project=project, gpu=gpu,
                                          interrupt=interrupt, admission_lock=admission_lock, music_clips=clips,
                                          blocked=lambda owner, name: "Wait for speech or Auto to finish."
                                          if runs.active(owner, name) else None)

    # Projects --------------------------------------------------------------
    @app.get(f"{api}/project", include_in_schema=False)
    @guarded
    def read_project(name: str, request: Request):
        return payload(owner_of(request), name)

    @app.patch(f"{api}/project/settings", include_in_schema=False)
    @guarded
    def save_settings(name: str, request: Request, body: dict = Body(...)):
        """Keep the speech settings with the project, as Save project in the tab does."""
        owner = owner_of(request)
        with editing(store, name) as data:
            apply_fields(data, body, SETTING_FIELDS, SETTING_RANGES, choices=SETTING_CHOICES)
        return payload(owner, name)

    def _plan_sidecar_paths(project_name: str) -> tuple[Path, Path]:
        from h3_app.soundstage.visuals import plan_path, stills_dir

        root = video_export.deps.runtime_config().output_dir if video_export else output_dir
        audio = planning_audio(project_name, root)
        return plan_path(audio), stills_dir(audio, root)

    @app.patch(f"{api}/project/rename", include_in_schema=False)
    @guarded
    def rename_project(name: str, request: Request, body: dict = Body(...)):
        """Rename a Soundstage project and migrate its pre-speech plan/stills sidecars."""
        import shutil
        owner = owner_of(request)
        new_name = " ".join(str(body.get("new_name") or "").split())
        if not new_name:
            raise H3Error("Enter a project name.")
        with admission_lock:
            if example_blocked(owner, name):
                raise H3Error("Wait for the project's active run to finish before renaming.")
            with project_lock(name):
                store.rename_soundstage_project(name, new_name)
                if new_name != name:
                    old_plan, old_stills = _plan_sidecar_paths(name)
                    new_plan, new_stills = _plan_sidecar_paths(new_name)
                    if old_plan.is_file() and not new_plan.exists():
                        new_plan.parent.mkdir(parents=True, exist_ok=True)
                        try:
                            old_plan.replace(new_plan)
                        except OSError:
                            shutil.move(str(old_plan), str(new_plan))
                    if old_stills.is_dir() and not new_stills.exists():
                        new_stills.parent.mkdir(parents=True, exist_ok=True)
                        try:
                            old_stills.replace(new_stills)
                        except OSError:
                            shutil.move(str(old_stills), str(new_stills))
        return {
            **payload(owner, new_name),
            "projects": [{"name": n, "generated": g} for n, g in store.soundstage_projects()],
        }

    @app.post(f"{api}/project/duplicate", include_in_schema=False)
    @guarded
    def duplicate_project(name: str, request: Request, body: dict = Body(default={})):
        """Clone a Soundstage project's script, cast, sounds, and settings into a new project."""
        owner = owner_of(request)
        new_name = " ".join(str(body.get("new_name") or "").split()) or f"{name} (copy)"
        with project_lock(name):
            cloned, _ = store.soundstage_project(name)
        for ephemeral in ("_prepare_digest", "_prepare_revision", "_writer_proposal", "applied_music"):
            cloned.pop(ephemeral, None)
        with project_lock(new_name):
            store.create_soundstage_project(new_name, cloned)
        return {
            **payload(owner, new_name),
            "projects": [{"name": n, "generated": g} for n, g in store.soundstage_projects()],
        }

    @app.delete(f"{api}/project", include_in_schema=False)
    @guarded
    def delete_project(name: str, request: Request):
        """Delete a Soundstage project and clean up orphaned pre-speech plan/stills."""
        import shutil
        owner = owner_of(request)
        with admission_lock:
            if example_blocked(owner, name):
                raise H3Error("Wait for the project's active run to finish before deleting.")
            with project_lock(name):
                store.delete_soundstage_project(name)
                old_plan, old_stills = _plan_sidecar_paths(name)
                old_plan.unlink(missing_ok=True)
                if old_stills.is_dir():
                    shutil.rmtree(old_stills, ignore_errors=True)
        return {"deleted": name, "projects": [{"name": n, "generated": g} for n, g in store.soundstage_projects()]}

    @app.post(f"{api}/project/prepare", include_in_schema=False)
    @guarded
    def prepare_project(name: str, request: Request, body: dict = Body(...)):
        """Atomic CPU-safe validate-and-apply for Workshop handoffs with digest and revision checks."""
        from .controls import SOUNDSTAGE_VOICE_SLOTS
        from .page_script import NEW_PROJECT, apply_writer_reply, failed as reply_failed
        from .page_video import VIDEO_FIELDS, VIDEO_RANGES, video_settings
        from h3_app.soundstage.visual_plan import check_plan_reply

        owner = owner_of(request)
        input_digest = str(body.get("input_digest") or "").strip() or None
        expected_revision = body.get("expected_revision")
        reply_raw = str(body.get("reply") or "")
        if not reply_raw.strip():
            raise H3Error("Prepare requires a writer reply.")

        existing_names = {proj_name for proj_name, _ in store.soundstage_projects()}
        created_new = name not in existing_names
        if created_new:
            store.create_soundstage_project(name, dict(NEW_PROJECT))
        else:
            current_data, current_result = project(name)
            if current_result is not None or example_blocked(owner, name):
                raise H3Error(f"Workshop project {name!r} has production work; prepare revisions in a new project/title.")
            saved_digest = current_data.get("_prepare_digest")
            saved_rev = current_data.get("_prepare_revision")
            if input_digest and saved_digest == input_digest:
                proj = payload(owner, name)
                return {"project": proj, "prepare_revision": saved_rev, "prepare_digest": saved_digest,
                        "reused": True}
            if expected_revision is not None and saved_rev != expected_revision:
                raise H3Error(f"Workshop project {name!r} changed since handoff (revision {saved_rev} != {expected_revision}).")

        try:
            with editing(store, name) as data:
                if body.get("source") is not None:
                    data["text"] = str(body.get("source") or "")
                if body.get("script_mode"):
                    data["script_mode"] = str(body["script_mode"])
                if body.get("title") is not None:
                    data["title"] = str(body.get("title") or "")
                if body.get("group"):
                    data["speaker_group"] = str(body["group"])
                if body.get("engine"):
                    data["voice_engine"] = str(body["engine"])
                data["skip_existing"] = True
                data["skip_existing_sounds"] = True
                data["strict_source"] = bool(body.get("strict_source", False))

                status = apply_writer_reply(actions, data, reply_raw, clip)
                if reply_failed(status):
                    raise H3Error(status)

                language = body.get("language")
                if language:
                    for slot in range(SOUNDSTAGE_VOICE_SLOTS):
                        if data.get(f"voice_{slot}_save_name") or data.get(f"voice_{slot}_description"):
                            data[f"voice_{slot}_language"] = str(language)

                sampling = body.get("sampling")
                if isinstance(sampling, dict):
                    apply_fields(data, sampling, SETTING_FIELDS, SETTING_RANGES)

                visuals_body = body.get("visuals")
                if isinstance(visuals_body, dict) and video_export is not None:
                    vsettings = visuals_body.get("settings")
                    if isinstance(vsettings, dict):
                        apply_fields(data, vsettings, VIDEO_FIELDS, VIDEO_RANGES)
                    vreply = str(visuals_body.get("reply") or "")
                    if vreply.strip():
                        _, mix_settings = planning_mix(name, data, None, video_export, store=None)
                        resolved = video_settings(data, video_export.engines)
                        parsed_plan, _ = check_plan_reply(vreply, mix_settings, int(resolved["limit"]))
                        data["video_limit"] = len(parsed_plan["shots"])
                        data["visual_plan"] = {"style": resolved["style"], "limit": len(parsed_plan["shots"]),
                                               "plan": parsed_plan}
                    data["auto_illustrate"] = True
                    data["auto_save_speakers"] = True

                next_rev = int(data.get("_prepare_revision") or 0) + 1
                data["_prepare_revision"] = next_rev
                if input_digest:
                    data["_prepare_digest"] = input_digest
        except Exception:
            if created_new and hasattr(store, "delete_soundstage_project"):
                try:
                    store.delete_soundstage_project(name)
                except Exception:
                    pass
            raise

        proj = payload(owner, name)
        return {"project": proj, "prepare_revision": next_rev, "prepare_digest": input_digest, "reused": False}

    # Files -----------------------------------------------------------------
    @app.get(f"{api}/audio", include_in_schema=False)
    def project_audio(name: str, request: Request):
        version = ""
        with found():
            owner_of(request)
            with project_lock(name):
                data, result = project(name)
                if result:
                    soundtrack = applied_music(data)
                    version = _mix_version(result, music_mix_id(soundtrack))
                    exporting = request.query_params.get("export") == "1"
                    if exporting and request.query_params.get("v") != version:
                        raise HTTPException(409, "The mix changed. Refresh before exporting.")
                    try:
                        path = mixed_audio(result, soundtrack, clips)
                    except H3Error:
                        if music_clip(clips, soundtrack) is None and not exporting:
                            path = Path(result)
                            version = ""
                        else:
                            raise
                else:
                    path = None
        return file_response(path, request=request, cache=_media_cache(request, version))

    @app.post(f"{api}/project/send-to-avatar", include_in_schema=False)
    @guarded
    def send_project_to_avatar(request: Request, body: dict = Body(...)):
        from h3_app import vidu_s3

        owner = owner_of(request)
        name = str(body.get("name") or "").strip()
        if not name:
            raise H3Error("Select a Soundstage project first.")
        with project_lock(name):
            data, result = project(name)
            if not result:
                raise H3Error("Generate the Soundstage mix first before animating in Avatar.")
            soundtrack = applied_music(data)
            try:
                audio_path = mixed_audio(result, soundtrack, clips)
            except H3Error:
                audio_path = Path(result)
            portrait = None
            raw_portrait = body.get("portrait")
            if raw_portrait and Path(raw_portrait).is_file():
                portrait = str(raw_portrait)
            vidu_s3.receive_handoff(
                owner,
                audio=str(audio_path),
                portrait=portrait,
                label=f"{name} (Soundstage)",
                source_kind="soundstage",
                direction_brief=str(body.get("direction_brief") or f"Expressive voice performance for {name}."),
            )
        return {"ok": True, "url": "/avatar/"}

    @app.get(f"{api}/take", include_in_schema=False)
    def take_audio(name: str, key: str, request: Request):
        """One line's saved take, before staging and effects; only takes of the project's mix."""
        with found():
            owner_of(request)
            data, result = project(name)
        if not key.isalnum() or key not in take_keys(result_settings(result)):
            raise not_found()
        take_path = Path(takes_dir()) / f"{key}.wav"
        mix_version = _mix_version(result, music_mix_id(applied_music(data)))
        return file_response(
            take_path,
            request=request,
            media_type="audio/wav",
            version=key,
            accepted_versions=(file_version(take_path), mix_version),
        )

    @app.get(f"{api}/project/music/audio", include_in_schema=False)
    def project_music_audio(name: str, request: Request):
        """Stream the project's standalone background music clip for audition."""
        with found():
            owner_of(request)
            with project_lock(name):
                data, _ = project(name)
                path = music_clip(clips, data)
        if path is None or not path.is_file():
            raise not_found()
        return file_response(
            path,
            request=request,
            version=music_track(data),
            accepted_versions=(file_version(path),),
        )

    @app.get(f"{api}/subtitles", include_in_schema=False)
    def project_subtitles(name: str, request: Request, format: str = "srt"):
        """Download timed subtitles (.srt or .vtt) for the project's generated mix."""
        with found():
            owner_of(request)
            _, result = project(name)
        if not result:
            raise not_found()
        fmt = str(format or "srt").lower()
        if fmt not in ("srt", "vtt"):
            raise not_found()
        tl = timeline_payload(result_settings(result))
        lines = tl.get("lines") or []

        def _ts(sec: float, sep: str) -> str:
            total_ms = max(0, int(round(float(sec) * 1000)))
            h, rem = divmod(total_ms, 3600000)
            m, rem = divmod(rem, 60000)
            s, ms = divmod(rem, 1000)
            return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"

        out = ["WEBVTT", ""] if fmt == "vtt" else []
        sep = "." if fmt == "vtt" else ","
        for idx, line in enumerate(lines, 1):
            start = float(line.get("start") or 0)
            end = max(start + 0.05, float(line.get("end") or start + 0.05))
            speaker = str(line.get("speaker") or "").strip()
            text = str(line.get("text") or "").strip()
            body = f"{speaker}: {text}" if speaker else text
            if fmt == "srt":
                out.append(str(idx))
            out.append(f"{_ts(start, sep)} --> {_ts(end, sep)}")
            out.append(body)
            out.append("")
        safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "soundstage"
        media_type = "text/vtt; charset=utf-8" if fmt == "vtt" else "application/x-subrip; charset=utf-8"
        return Response(
            content="\n".join(out),
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{safe_stem}.{fmt}"'},
        )

    @app.post(f"{api}/project/clear-history-takes", include_in_schema=False)
    @guarded
    def clear_history_takes(name: str, request: Request):
        owner = owner_of(request)
        with admission_lock:
            project(name)
            if runs.active(owner, name) is not None:
                raise H3Error("Wait for speaking to finish before clearing history takes.")
            if video_runs is not None and video_runs.active(owner, name) is not None:
                raise H3Error("Wait for illustration rendering to finish before clearing history takes.")
            if cast_jobs is not None and cast_jobs.runs.active(owner, name) is not None:
                raise H3Error("Wait for voice and sound generation to finish before clearing history takes.")
            runtime = runtime_config() if callable(runtime_config) else runtime_config
            if runtime is None:
                root = Path(output_dir)
                runtime = SimpleNamespace(output_dir=root, outputs_dir=root)
            outcome = clear_local_project_history_takes(
                "soundstage", name, store=store, runtime=runtime, takes_dir=Path(takes_dir()),
            )
            return {**payload(owner, name), "outcome": outcome, "message": outcome["message"]}

    # Speaking --------------------------------------------------------------
    @app.get(f"{api}/run", include_in_schema=False)
    @guarded
    def read_run(name: str, request: Request):
        return {"run": run_payload(owner_of(request), name)}

    def require_music(model_id: str = audio_music.MUSIC_MODEL_MUSIC3) -> str:
        chosen = audio_music.normalize_music_model(model_id)
        if not has_gpu():
            raise H3Error("Open Soundstage in Studio to generate background music.")
        if chosen == audio_music.MUSIC_MODEL_MUSIC3 and generate_music is None:
            raise H3Error("Music 3 is unavailable here.")
        if chosen == audio_music.MUSIC_MODEL_YUE2 and generate_yue2 is None:
            raise H3Error("YuE2 is unavailable here.")
        if chosen == audio_music.MUSIC_MODEL_ACE_MUSIC_FLASH and generate_ace_music_flash is None:
            raise H3Error("ACE Music V1 Flash is unavailable here.")
        if chosen == audio_music.MUSIC_MODEL_STABLE_AUDIO and runtime_config is None:
            raise H3Error("Stable Audio 3 Medium is unavailable here.")
        return chosen

    @app.post(f"{api}/project/music", include_in_schema=False)
    @guarded
    def start_music(name: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        data, result = project(name)
        chosen = require_music(body.get("model") or data.get("music_model") or audio_music.MUSIC_MODEL_MUSIC3)
        if not (data.get("text") or "").strip():
            raise H3Error("Write or paste some text on Script first.")
        session = session_of(request)
        runs.start(SpeakRun(owner, name, RUN_KIND, task="music"),
                   lambda run: generate_track(
                       run, owner, session, name, data, body,
                       write=getattr(music, "enhance_music3_prompt", None) if music is not None else None,
                       generate=generate_music,
                       write_yue2=getattr(yue2, "enhance_yue2_prompt", None) if yue2 is not None else None,
                       generate_yue2=generate_yue2,
                       write_ace_music_flash=(
                           getattr(ace_music_flash, "enhance_ace_music_flash_prompt", None)
                           if ace_music_flash is not None
                           else None
                       ),
                       generate_ace_music_flash=generate_ace_music_flash,
                       runtime=_resolved_runtime(),
                       free_gpu=free_gpu,
                       hf_token=hf_token,
                       store=store, clips=clips, result=result, model_id=chosen,
                   ))
        return {"run": run_payload(owner, name)}

    def _sync_applied_music(name: str, data: dict, result) -> None:
        """Apply music setting changes to an existing mix immediately on CPU when no new track is needed."""
        if not result or not Path(result).is_file():
            return
        soundtrack = desired_music(data)
        if needs_music_clip(clips, soundtrack):
            return
        try:
            publish_mix(store, name, result, soundtrack, clips, stopped=lambda: False)
        except H3Error:
            pass

    @app.patch(f"{api}/project/music", include_in_schema=False)
    @guarded
    def save_music_settings(name: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        with editing(store, name) as data:
            settings = music_settings(data)
            if any(key in body and body[key] is None for key in settings):
                raise H3Error("Set a volume from 0 to 100 and choose whether to duck the music.")
            apply_fields(settings, body, {"music_enabled": bool, "music_volume": int, "music_ducking": bool},
                         {"music_volume": (0, 100)})
            if "music_model" in body and body["music_model"]:
                raw_m = str(body["music_model"]).strip().lower()
                if raw_m in audio_music.BACKGROUND_MUSIC_MODEL_IDS:
                    data["music_model"] = raw_m
            remember_applied_music(data)
            data.update(settings)
        data, result = project(name)
        _sync_applied_music(name, data, result)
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
                runtime=_resolved_runtime(),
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
        preset = bgm_store.load_background_music(preset_name, _resolved_runtime())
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
            _resolved_runtime(),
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

    def speak_job(run, owner: str, session, name: str, action: str, line=None, body=None) -> None:
        """Speak, remix or regenerate a line from the project as it is saved now."""
        data, previous_result = project(name)
        start_script_rev = int(data.get("_script_rev") or 0)
        soundtrack = desired_music(data) if action != REGENERATE else applied_music(data)
        if action != REGENERATE and needs_music_clip(clips, soundtrack):
            chosen = require_music((body or {}).get("model") or data.get("music_model") or audio_music.MUSIC_MODEL_MUSIC3)
            run.stage, run.job_id = "music", None
            track = generate_track(
                run, owner, session, name, data, body or {},
                write=getattr(music, "enhance_music3_prompt", None) if music is not None else None,
                generate=generate_music,
                write_yue2=getattr(yue2, "enhance_yue2_prompt", None) if yue2 is not None else None,
                generate_yue2=generate_yue2,
                write_ace_music_flash=(
                    getattr(ace_music_flash, "enhance_ace_music_flash_prompt", None)
                    if ace_music_flash is not None
                    else None
                ),
                generate_ace_music_flash=generate_ace_music_flash,
                runtime=_resolved_runtime(),
                free_gpu=free_gpu,
                hf_token=hf_token,
                store=store, clips=clips, model_id=chosen,
            )
            if track is None or run.stop_requested:
                return
            soundtrack[MUSIC_FIELD] = track
            run.stage, run.job_id = "speak", None
        if video_export is not None and previous_result:
            # Upgrade an older timestamp plan against its own audio before replacing the mix.
            planning_mix(name, data, previous_result, video_export, store=store)
        values = generation_values(name, data, clips)
        if action == REGENERATE:
            values = [line, *values]
        # The page publishes after both speech and music have finished. Scripted callers
        # keep the generation handler's normal project publication.
        callback = callbacks[action]
        chosen_tts_engine = str((body or {}).get("tts_engine") or speech_value(data, "tts_engine") or ENGINE_DRAMA3)
        raw_writer = (body or {}).get("writer") if isinstance(body, dict) else None
        translate_mode = str(
            (body or {}).get("breeze_translate_mode")
            or speech_value(data, "breeze_translate_mode")
            or DEFAULT_BREEZE_TRANSLATE_MODE
        )
        translate_model = resolve_translate_model(
            (body or {}).get("breeze_translate_model") or speech_value(data, "breeze_translate_model"),
            translate_mode,
        )
        raw_guidance = (body or {}).get("breeze_guidance_scale") if isinstance(body, dict) else None
        guidance_scale = float(
            raw_guidance if raw_guidance is not None else speech_value(data, "breeze_guidance_scale")
        )
        voice_descriptions = (
            tuple(
                (entry["slot"], entry["description"])
                for entry in speakers_payload(name, data, clip, runtime_config)
                if entry["description"].strip()
            )
            if chosen_tts_engine == ENGINE_BREEZE_TTS2
            else ()
        )

        @wraps(callback)
        def render(*values):
            if chosen_tts_engine == ENGINE_DRAMA3:
                return callback(*values, publish=False)
            return callback(
                *values,
                publish=False,
                tts_engine=chosen_tts_engine,
                writer_config=raw_writer,
                breeze_translate_mode=translate_mode,
                breeze_translate_model=translate_model,
                breeze_guidance_scale=guidance_scale,
                voice_descriptions=voice_descriptions,
            )

        wrapped = owned_generation(render, "drama3")
        result = None
        for update in run_job(run, owner, session, "drama3", values, wrapped, output_indices=(0,)):
            progress = SpeechProgress.read(update)
            if progress.status:
                run.status = progress.status.splitlines()[0]
            if progress.error:
                run.error = progress.error
            output = value(progress.output)
            if isinstance(output, (str, Path)) and output:
                result = output
        if run.error is not None:
            return
        if run.stop_requested:
            run.status = "Interrupted."
            return
        if result is None:
            raise H3Error("Speech returned no audio.")
        if music_mix_id(soundtrack):
            run.status = "Mixing background music…"
        publish_mix(store, name, result, soundtrack, clips, stopped=lambda: run.stop_requested)
        run.revision += 1
        current_data, _ = project(name)
        script_changed = int(current_data.get("_script_rev") or 0) != start_script_rev
        if script_changed:
            run.message = "Speech ready, but the script was edited while speaking. Speak again to match your latest edits."
        elif video_export is not None:
            try:
                carry_project_stills(store, name, previous_result, result, video_export)
            except H3Error as exc:
                run.message = f"Speech ready. Illustrations need review: {exc}"
        run.status = "Done."

    @app.post(f"{api}/speak", include_in_schema=False)
    @guarded
    def speak(name: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        action = body.get("action")
        if not callbacks.get(action):
            raise H3Error("Unknown speech request.")
        if not gpu and action != REMIX:
            raise H3Error("Open Soundstage in Studio to speak on the GPU.")
        _, result = project(name)
        if action == REGENERATE:
            if body.get("line") not in take_keys(result_settings(result)):
                raise H3Error("Choose a line of this mix first.")
        elif action == REMIX and result is None:
            raise H3Error("Speak the project once before remixing it.")
        session = session_of(request)
        runs.start(SpeakRun(owner, name, RUN_KIND),
                   lambda run: speak_job(run, owner, session, name, action, body.get("line"), body))
        return {"run": run_payload(owner, name)}

    def start_auto(owner: str, name: str, session, body: dict | None) -> SpeakRun:
        """Auto: rewrite the script (unless it is prepared), make every missing voice and sound, then speak.

        Each step starts only after the one before it worked, as the tab's Auto does; ``body``
        carries the writer service for the rewrite, as the page's request does.
        """
        if not gpu:
            raise H3Error("Open Soundstage in Studio to run Auto on the GPU.")
        if cast_jobs.runs.active(owner, name, "cast") is not None:
            raise H3Error("Wait for the voices and sounds being made, then run Auto.")
        data, _ = project(name)
        if not (data.get("text") or "").strip():
            raise H3Error("Write or paste some text on Script first.")
        body = dict(body or {})
        illustrate = body.get("illustrate")
        illustrate = data.get("auto_illustrate", False) if illustrate is None else bool(illustrate)
        if illustrate and (video_export is None or not video_export.engines):
            raise H3Error("No image model is available for automatic illustrations.")

        def stopped(run) -> bool:
            if run.stop_requested:
                run.status = "Auto interrupted."
            return run.stop_requested

        def work(run):
            data, previous = project(name)
            planned = can_reuse_script(data, previous, runtime_config)
            if data.get("prepared") or planned:
                run.status = "Using the saved script with its wording corrections." if planned else "Using the prepared script."
            else:
                run.status = "Rewriting the script…"
                _, status, refused = rewrite_project(actions, store, name, body, clip)
                run.revision += 1
                if refused:
                    run.error = "The writer stopped: " + status.removeprefix(SOUNDSTAGE_PROMPT_FAILED).strip()
                    return
            if stopped(run):
                return
            run.stage, run.status = "cast", "Making the missing voices and sounds…"
            # Speakers the group already has a voice for (saved by an earlier chapter, say) reuse it.
            cast_jobs.match_all(name)
            data, _ = project(name)
            _, family, callback, values = cast_jobs.job_for(data, "prepare")
            cast_jobs.execute(run, owner, session, name, "prepare", None, family, callback, values, expected=data)
            if run.error or stopped(run):
                return
            # The cast job's own summary is in the slots' notes; Auto's message is only what it saved.
            run.message = cast_jobs.save_all(name) if data.get("auto_save_speakers") else None
            if stopped(run):
                return
            run.stage, run.status, run.job_id = "speak", "Speaking…", None
            speak_job(run, owner, session, name, GENERATE, body=body)
            if run.error or stopped(run):
                return
            if illustrate:
                video_runs.produce(run, owner, name, session, body)
                if run.error or stopped(run):
                    return
                run.message = " ".join(filter(None, [run.message, "Illustrations ready."]))
            run.status = "Done."

        return runs.start(SpeakRun(owner, name, RUN_KIND, auto=True, stage="script"), work)

    @app.post(f"{api}/auto", include_in_schema=False)
    @guarded
    def auto(name: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        start_auto(owner, name, session_of(request), body)
        return {"run": run_payload(owner, name)}

    # Batch produce ---------------------------------------------------------
    batches = Batches(
        start_auto,
        interrupt=(None if interrupt is None else
                   lambda session, run: interrupt(session, family=run.family or "drama3", job_id=run.job_id)),
        store=store)
    batch_payload = batches.payload

    @app.get(f"{api}/batch", include_in_schema=False)
    @guarded
    def read_batch(request: Request, projects: bool = True):
        """The batch queue, and with ``projects`` what Auto would do for each project."""
        owner = owner_of(request)
        if not projects:
            return {"batch": batch_payload(owner)}
        rows = []
        # In name order, so a series' chapters run in turn and later ones reuse earlier ones' voices.
        for name, generated in sorted(store.soundstage_projects(), key=lambda row: natural_key(row[0])):
            try:
                data, _ = project(name)
            except (H3Error, ValueError, KeyError):
                continue
            rows.append(batch_row(name, generated, data, clip, runtime_config,
                                  busy=runs.active(owner, name) is not None
                                  or cast_jobs.runs.active(owner, name) is not None
                                  or (video_runs is not None and video_runs.active(owner, name) is not None)))
        return {"batch": batch_payload(owner), "projects": rows}

    @app.post(f"{api}/batch", include_in_schema=False)
    @guarded
    def start_batch(request: Request, body: dict = Body(...)):
        if not gpu:
            raise H3Error("Open Soundstage in Studio to produce projects on the GPU.")
        owner = owner_of(request)
        names = body.get("names")
        if not isinstance(names, list):
            raise H3Error("Select at least one project to produce.")
        writer = body.get("writer") if isinstance(body.get("writer"), dict) else {}
        batches.start(owner, names, session_of(request), writer, illustrate=body.get("illustrate"))
        return {"batch": batch_payload(owner)}

    @app.post(f"{api}/batch/stop", include_in_schema=False)
    @guarded
    def stop_batch(request: Request):
        owner = owner_of(request)
        message = batches.stop(owner, session_of(request))
        return {"message": message, "batch": batch_payload(owner)}

    @app.post(f"{api}/batch/resume", include_in_schema=False)
    @guarded
    def resume_batch(request: Request):
        if not gpu:
            raise H3Error("Open Soundstage in Studio to resume batch production on the GPU.")
        owner = owner_of(request)
        batches.resume(owner, session_of(request))
        return {"batch": batch_payload(owner)}

    @app.post(f"{api}/words", include_in_schema=False)
    @guarded
    def repair_words(name: str, request: Request):
        """Time every word of the mix from its saved takes, without speaking or remixing again."""
        if not gpu:
            raise H3Error("Open Soundstage in Studio to align words on the GPU.")
        if actions.repair_soundstage_words is None:
            raise H3Error("Word alignment isn't available here.")
        owner = owner_of(request)
        _, result = project(name)
        if result is None:
            raise H3Error("Speak the project first.")
        session = session_of(request)
        callback = owned_generation(actions.repair_soundstage_words, "drama3_words")

        def work(run):
            for update in run_job(run, owner, session, "drama3_words", [result], callback):
                progress = SpeechProgress.read(update, alignment=True)
                if progress.status:
                    run.status = progress.status.splitlines()[0]
                if progress.error:
                    run.error = progress.error
            run.revision += 1

        run = SpeakRun(owner, name, RUN_KIND, task="words")
        run.status = "Aligning words…"
        runs.start(run, work)
        return {"run": run_payload(owner, name)}

    @app.post(f"{api}/interrupt", include_in_schema=False)
    @guarded
    def stop(name: str, request: Request):
        if interrupt is None:
            raise H3Error("Nothing can run here.")
        owner = owner_of(request)
        run = runs.active(owner, name, RUN_KIND)
        if run is None:
            message = "This project isn't speaking."
        else:
            run.stop_requested = True
            if run.job_id is None:
                if run.auto:
                    message = "Auto stops when the writer answers."
                elif run.task == "music" or run.stage == "music":
                    message = "Music generation stops when the writer answers."
                else:
                    message = "The run is still starting. Try again in a moment."
            else:
                message = interrupt(session_of(request), family=run.family or "drama3", job_id=run.job_id)
        return {"message": message, "run": run_payload(owner, name)}

    def _is_soundstage_busy(project_id: str) -> str | None:
        if any(item.storyboard_id == project_id and item.finished_at is None for item in runs.items.values()):
            return "Wait for speaking to finish before clearing history takes."
        if video_runs is not None and any(
            item.storyboard_id == project_id and item.finished_at is None for item in video_runs.items.values()
        ):
            return "Wait for illustration rendering to finish before clearing history takes."
        if cast_jobs is not None and any(
            item.storyboard_id == project_id and item.finished_at is None for item in cast_jobs.runs.items.values()
        ):
            return "Wait for voice and sound generation to finish before clearing history takes."
        return None

    # --- Virtual Host (`.bcpuppet`) Shared Store, Routes & Lip-Sync Tracks ---
    from h3_app.virtual_hosts import store as virtual_host_store
    from ..virtual_hosts import routes as virtual_host_routes

    avatar_runs = Runs(busy="An avatar creation job is already running.", shared=True)
    avatar_run_progress: dict[str, dict[str, Any]] = {}

    def _avatar_store() -> virtual_host_store.VirtualHostStore:
        return virtual_host_store.VirtualHostStore.for_runtime(_resolved_runtime())

    def _set_avatar_run_progress(run_id: str, *, stage: str | None = None, percent: int | None = None) -> None:
        with avatar_runs.lock:
            entry = avatar_run_progress.setdefault(run_id, {})
            if stage is not None:
                entry["stage"] = stage
                run = avatar_runs.items.get(run_id)
                if run is not None:
                    run.status = stage
            if percent is not None:
                entry["percent"] = max(0, min(100, int(percent)))

    def _public_avatar_run(run: PageRun, project_id: str) -> dict[str, Any]:
        prog = avatar_run_progress.get(run.id) or {}
        return {
            **run.public(project_id),
            "stage": prog.get("stage") or run.status,
            "percent": prog.get("percent"),
            "result": getattr(run, "result", None),
        }

    def _launch_avatar_job(*, owner: str, session: Any, project_id: str, kind: str,
                           family: str, values: list[Any], status: str, work_gen: Callable) -> PageRun:
        run = PageRun(owner, project_id, kind)
        run.family = family
        run.status = status
        run.result = None

        def _work(active_run: PageRun) -> None:
            for msg in work_gen(active_run):
                if isinstance(msg, str) and msg:
                    active_run.status = msg
            active_run.revision += 1

        avatar_runs.start(run, _work)
        return run

    def _assign_avatar(owner: str, pid: str, role: str, avatar_id: str) -> dict[str, Any]:
        if not pid or not role:
            return {}
        raw_slot = role.split(":", 1)[1] if ":" in role else role
        try:
            slot = int(raw_slot)
        except ValueError:
            return {}
        if slot < 0:
            return {}

        def _bind(data: dict) -> None:
            data[f"voice_{slot}_avatar_id"] = str(avatar_id or "").strip()
            if avatar_id:
                data[f"voice_{slot}_avatar_enabled"] = True

        with editing(store, pid) as data:
            _bind(data)
        return payload(owner, pid)

    _gen_services_fn = getattr(getattr(video_export, "deps", None), "generation_services", None)
    _avatar_services = SimpleNamespace(
        runtime=_resolved_runtime,
        generation_services=_gen_services_fn,
        library=library,
        free_gpu=free_gpu or (lambda: None),
    )

    virtual_host_routes.install_avatar_routes(
        app,
        api=api,
        avatar_store=_avatar_store,
        assign=_assign_avatar,
        services=_avatar_services,
        launch_job=_launch_avatar_job,
        set_run_progress=_set_avatar_run_progress,
        public_run=_public_avatar_run,
    )

    @app.get(f"{api}/runs/{{run_id}}", include_in_schema=False)
    @guarded
    def read_avatar_run(run_id: str, request: Request):
        owner = owner_of(request)
        with avatar_runs.lock:
            run = avatar_runs.items.get(run_id)
            if run is None or run.owner != owner:
                return not_found("Run not found.")
            return {"run": _public_avatar_run(run, run.storyboard_id)}

    avatar_tracks_cache: OrderedDict[tuple[str, str, str], bytes] = OrderedDict()
    avatar_tracks_lock = RLock()

    @app.get(f"{api}/avatar-tracks", include_in_schema=False)
    @guarded
    def soundstage_avatar_tracks(name: str, request: Request):
        owner_of(request)
        data, result = project(name)
        if not result:
            return not_found("Speak the project first.")
        soundtrack = applied_music(data)
        audio_path = Path(mixed_audio(result, soundtrack, clips))
        version = _mix_version(result, music_mix_id(soundtrack))
        cache_hdr = _media_cache(request, version)
        audio_ver = file_version(audio_path)
        cache_key = (str(audio_path), audio_ver, version)
        etag = f'"{hashlib.sha256(f"ss-tracks:{version}:{audio_ver}".encode()).hexdigest()[:24]}"'
        with avatar_tracks_lock:
            cached = avatar_tracks_cache.get(cache_key)
            if cached is not None:
                avatar_tracks_cache.move_to_end(cache_key)
        if cached is None:
            lines = timeline_payload(result_settings(result))["lines"]
            tracks = virtual_host_store.build_soundstage_avatar_tracks(audio_path, lines)
            cached = json.dumps(tracks, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            with avatar_tracks_lock:
                avatar_tracks_cache[cache_key] = cached
                avatar_tracks_cache.move_to_end(cache_key)
                while len(avatar_tracks_cache) > 24:
                    avatar_tracks_cache.popitem(last=False)
        return conditional_response(
            request,
            cached,
            media_type="application/json",
            etag=etag,
            cache=cache_hdr,
        )

    register_project_busy_check(app, "soundstage", _is_soundstage_busy)
