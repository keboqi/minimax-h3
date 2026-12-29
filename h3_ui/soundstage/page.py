"""The Soundstage page and its JSON API, outside Gradio, as Remake's and Storyboard's are.

It works on saved Soundstage projects: the page reads a project, plays its mix with the
timeline and lines in the browser, and speaks, remixes or regenerates a line from the project
as last saved. A run takes the same job path as every other generation, in a thread here, and
the page polls it, so it outlives the page that started it.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from functools import wraps
import hashlib
import logging
from time import perf_counter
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

from h3_app.audio.tts import ENGINE_DRAMA3, ENGINE_S2_PRO, ENGINE_ZONOS3
from h3_app.soundstage.music_state import (
    MUSIC_FIELD, applied_music, desired_music, music_clip, music_mix_id, music_model,
    music_settings, music_track, needs_music_clip, remember_applied_music,
)
from h3_app.soundstage.projects import layer_revisions
from h3_app.soundstage.results import clips_dir, lossless_master_for, planning_audio, result_settings, script_fingerprint, take_keys
from h3_app.errors import H3Error
from h3_app.hosted_image import API_IMAGE_ENGINES
from h3_app.generation import ace_music_flash as ace_music_flash_generation
from h3_app.generation.requests import AceMusicFlashRequest
from h3_app.project_transfer import clear_local_project_history_takes
from h3_app.take_cleanup import register_project_busy_check
from h3_app.prompt_writers.soundstage import SOUNDSTAGE_PROMPT_FAILED, DRAMA3_SCRIPT_ADVANCED
from h3_gpu import has_full_studio, is_cpu_only, local_gpu_summary, runtime_capabilities, supports_local_assist

from ..job_bindings import owned_generation
from ..page_progress import ProgressRuns
from ..page_queue import WAITING
from ..page_routes import install_static_page, owner_of, session_of
from ..page_runs import Runs, guarded
from .controls import DRAMA3_SAMPLING_PRESETS
from .page_audition import public_takes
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
from .page_video import boot_payload as video_boot_payload, install_video_routes, video_payload, video_settings
from .page_subtitles import (
    attach_translations,
    build_soundstage_rich_lines,
    install_subtitle_routes,
    subtitle_translations_summary,
)
from .result_view import clean_line
from .page_adapter import generation_values, project_clip, SpeechProgress
from .page_avatars import install_soundstage_avatar_routes
from .page_batch import Batches
from .page_music_routes import install_music_routes
from .page_production import install_production_tool_routes
from .project_visuals import can_reuse_script, carry_project_stills, planning_mix

STATIC = Path(__file__).with_name("page")
VIRTUAL_HOSTS_DIR = Path(__file__).resolve().parent.parent / "virtual_hosts"
STATIC_TYPES = {name: "application/javascript" for name in ("app.js", "workspace.js", "editing.js", "production.js", "review.js", "saves.js", "transport.js",
                  "script.js", "scriptview.js", "jump.js", "cast.js", "mix.js", "mix_audio.js", "browser_export.js", "export_settings.js", "export_gpu.js", "mp4-muxer.js", "export_video.js", "mediabunny-mp4.js", "video.js", "effects.js",
                  "effects_presets.js", "effects_canvas2d.js", "effects_geometry.js", "effects_lens.js",
                  "effects_shaders.js", "effects_webgpu.js",
                  "effects_picker.js", "effects_pass.js",
                  "library.js", "project.js", "batch.js", "fullscreen.js", "layout.js", "stage.js", "stage_interact.js",
                  "dialogue_stage.js", "dialogue_export.js", "subtitle_renderer.js", "host_loader.js", "hyperframe_host.js", "motion_studio.js",
                  "generation_center.js")}
STATIC_TYPES["app.css"] = "text/css"
STATIC_TYPES.update({f"effect-demo-{kind}.webp": "image/webp" for kind in ("camera", "atmosphere", "lighting")})
EXTRA_STATIC = {
    "avatar.js": (VIRTUAL_HOSTS_DIR / "avatar.js", "application/javascript"),
    "avatar_picker.js": (VIRTUAL_HOSTS_DIR / "avatar_picker.js", "application/javascript"),
    "avatar_picker.css": (VIRTUAL_HOSTS_DIR / "avatar_picker.css", "text/css"),
}
GENERATE, REMIX, REGENERATE = "generate", "remix", "regenerate"
SETTING_FIELDS = {"temperature": float, "top_p": float, "top_k": int, "word_timing": bool, "parallel": int,
                  "retries": int, "speech_takes": int, "max_frames": int, "auto_save_speakers": bool, "auto_illustrate": bool,
                  "auto_vfx_layers": bool,
                  "tts_engine": str, "zonos3_reference_cfg": float, "zonos3_instruction_cfg": float,
                  "zonos3_tag_cfg": float}
# The Speak step's slider ranges, which the page draws and saved values are kept inside.
SETTING_RANGES = {"temperature": (0.0, 2.0, 0.05), "top_p": (0.05, 1.0, 0.05), "top_k": (0, 4096, 1),
                  "parallel": (1, 32, 1), "retries": (0, 4, 1), "speech_takes": (1, 3, 1), "max_frames": (1, 8192, 1),
                  "zonos3_reference_cfg": (1.0, 5.0, 0.25), "zonos3_instruction_cfg": (1.0, 5.0, 0.25),
                  "zonos3_tag_cfg": (1.0, 5.0, 0.25)}
SETTING_CHOICES = {
    "tts_engine": (ENGINE_DRAMA3, ENGINE_S2_PRO, ENGINE_ZONOS3),
}
S2PRO_SAMPLING_PRESETS = {
    "Calm": (0.7, 0.75, 20),
    "Natural": (0.8, 0.8, 30),
    "Expressive": (0.95, 0.9, 30),
}
ZONOS3_SAMPLING_PRESETS = {
    "Calm": (0.6, 0.6, 80),
    "Natural": (0.75, 0.69, 80),
    "Expressive": (0.85, 0.75, 80),
}
RUN_KIND = "speak"


@dataclass
class CloudRun(PageRun):
    """The independent illustration job and the mix its stills belong to."""

    stage: str = "plan"
    source_result: str | None = None


@dataclass
class SpeakRun(PageRun):
    """Speaking, or Auto, which rewrites, makes the cast and speaks in turn (``stage``)."""

    auto: bool = False
    task: str = "speak"
    stage: str | None = None
    slots: dict[str, str] = field(default_factory=dict)
    cloud: CloudRun | None = None
    stop_cloud: Callable[[], None] | None = None

    def request_stop(self):
        self.stop_requested = True
        cancel = self.stop_cloud
        if cancel:
            cancel()

    def public(self, scene_id) -> dict[str, Any]:
        payload = {**super().public(scene_id), "auto": self.auto, "task": self.task, "stage": self.stage,
                   "slots": dict(self.slots)}
        cloud = self.cloud
        if cloud is not None:
            payload["revision"] += cloud.revision
            payload["status"] = f"{self.status} · Cloud illustrations: {cloud.status}"
        return payload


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
                      "auditions": [{**row, "active": row["id"] == chunk["take"]}
                                    for row in chunk.get("auditions", ())],
                      "speaker": str(chunk.get("name") or f"Speaker {chunk.get('speaker', 0)}"),
                      "text": clean_line(chunk.get("text", "")), "seconds": chunk.get("seconds"),
                      "status": _take_status(chunk), "warnings": list(chunk.get("warnings") or []),
                      "start": chunk.get("start"), "end": chunk.get("end")})
    file = Path(path)
    return {**timeline_payload(settings), "file": file.name, "version": _mix_version(file),
            "title": settings.get("title") or "", "word_timing": bool(settings.get("word_timing")),
            **({"tts_engine": settings["tts_engine"]} if settings.get("tts_engine") else {}),
            "takes": takes}


def _preset(data: dict) -> str | None:
    current = tuple(float(speech_value(data, key)) for key in ("temperature", "top_p", "top_k"))
    engine = speech_value(data, "tts_engine")
    if engine == ENGINE_ZONOS3:
        table = ZONOS3_SAMPLING_PRESETS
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
    if result and mix_settings is None and Path(result).is_file():
        mix_settings = result_settings(result)
    mix = result_payload(result, mix_settings)
    if mix and (mix_settings or {}).get("script_fingerprint"):
        mix["script_outdated"] = mix_settings["script_fingerprint"] != script_fingerprint(text)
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
        "music_takes": public_takes(data, "music", track),
        "music_model": music_model(data),
        "music_preset": str(data.get("music_preset") or ""),
        "music_prompt": str(data.get("music_prompt") or ""),
        "music_settings": music_settings(data),
        "music_pending": bool(mix) and (mix_id != music_mix_id(desired)
                                         or needs_music_clip(clips, desired)),
        "script": script_payload(data),
        "revisions": layer_revisions(data),
        "review": _review_state(data),
    }


def _review_state(data: dict) -> dict:
    from h3_app.soundstage.review import normalize_review_approval, normalize_review_ignored, normalize_review_notes
    return {
        "notes": normalize_review_notes(data.get("review_notes")),
        "ignored": normalize_review_ignored(data.get("review_ignored")),
        "approval": normalize_review_approval(data.get("review_approval")),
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
        return bool(gpu and not is_cpu_only() and has_full_studio())

    if is_cpu_only() or not has_full_studio():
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
                avail = bool((gpu_ready or supports_local_assist("stable_audio")) and runtime_config is not None)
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

    def payload(owner, name, *, view: str = "full"):
        started = perf_counter()
        # Snapshot run activity before reading project/sidecars so a poll that sees
        # active=False is guaranteed to read the state published before finished_at was set.
        run_state = run_payload(owner, name)
        cast_run_state = latest(cast_jobs.runs if cast_jobs is not None else None, owner, name)
        video_run_state = latest(video_runs, owner, name)
        data, result = project(name)
        fetched = perf_counter()
        mix_settings = result_settings(result) if result else None
        metadata = perf_counter()
        snapshot = project_payload(name, data, result, clips, runtime_config, mix_settings=mix_settings)
        if snapshot.get("result") and isinstance(snapshot["result"].get("lines"), list):
            raw_lines = snapshot["result"]["lines"]
            snapshot = {
                **snapshot,
                "result": {**snapshot["result"], "lines": attach_translations(raw_lines, data)},
                "subtitle_translations": subtitle_translations_summary(data, raw_lines),
            }
        else:
            snapshot = {**snapshot, "subtitle_translations": subtitle_translations_summary(data, [])}
        logging.getLogger(__name__).debug(
            "soundstage project fetch_ms=%.2f metadata_ms=%.2f payload_ms=%.2f spoken=%s view=%s",
            (fetched - started) * 1000, (metadata - fetched) * 1000,
            (perf_counter() - metadata) * 1000, bool(result), view)
        return {**snapshot,
                "run": run_state,
                "cast_run": cast_run_state,
                "video": video_payload(name, data, result, video_export, store=store, result_snapshot=mix_settings,
                                       timeline=snapshot["result"], view=view, owner=owner)
                if video_export else None,
                "video_run": video_run_state}

    def voice_settings(data: dict) -> list:
        """The Cast's voice generator with the speech sampling, as the tab's voice tries use them."""
        return [cast_settings(data)["voice_engine"],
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
                "local_gpu": local_gpu_summary(),
                "voice_design_gpu": has_gpu() or supports_local_assist("voice_design"),
                "stable_audio_gpu": has_gpu() or supports_local_assist("stable_audio"),
                "align_gpu": has_gpu() or supports_local_assist("dub_tools"),
                "runtime_capabilities": runtime_capabilities(),
                "background_music": any(m["available"] for m in music_models),
                "music_models": music_models,
                "tts_engines": [{"id": ENGINE_DRAMA3, "label": "Drama 3"},
                                {"id": ENGINE_S2_PRO, "label": "S2 Pro"},
                                {"id": ENGINE_ZONOS3, "label": "ZONOS3-Small"}],
                "capabilities": {"prepare": True, "library_upload": True, "batch_resume": True, "zonos3_small": True, "s2_pro": True},
                "projects": [{"name": name, "generated": generated} for name, generated in store.soundstage_projects()],
                "presets": {name: list(values) for name, values in DRAMA3_SAMPLING_PRESETS.items()},
                "s2pro_presets": {name: list(values) for name, values in S2PRO_SAMPLING_PRESETS.items()},
                "zonos3_presets": {name: list(values) for name, values in ZONOS3_SAMPLING_PRESETS.items()},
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

    from .production_tools import install_checkpoints, install_review_routes
    install_checkpoints(app, api, owner_of, store, _resolved_runtime, admission_lock, example_blocked)
    install_review_routes(app, api, owner_of, store, _resolved_runtime)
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
                                          interrupt=interrupt, admission_lock=admission_lock, music_clips=clips, takes_dir=takes_dir,
                                          blocked=lambda owner, name: "Wait for speech or Auto to finish."
                                          if runs.active(owner, name) else None)
    install_subtitle_routes(
        app,
        api=api,
        store=store,
        owner_of=owner_of,
        project=project,
        payload=payload,
        runtime=_resolved_runtime,
        gpu=gpu,
    )

    # Projects --------------------------------------------------------------
    @app.get(f"{api}/project", include_in_schema=False)
    @guarded
    def read_project(name: str, request: Request, view: str = "full"):
        return payload(owner_of(request), name, view=view)

    @app.get(f"{api}/project/dependencies", include_in_schema=False)
    @guarded
    def read_project_dependencies(name: str, request: Request):
        """Pure read-only surgical dependency & staleness graph between Draft, Performance, and Render Spec."""
        from h3_app.soundstage.dependencies import compute_invalidation_plan
        from h3_app.soundstage.visuals import read_stills

        owner_of(request)
        data, result = project(name)
        mix_settings = result_settings(result) if result else None
        root = _assets_root()
        audio = Path(result) if result else planning_audio(name, root)
        stills_rec = read_stills(audio, root)
        plan = compute_invalidation_plan(data, mix_settings=mix_settings, stills_record=stills_rec)
        return {"name": name, "revisions": layer_revisions(data), "dependencies": plan.to_dict()}

    @app.patch(f"{api}/project/settings", include_in_schema=False)
    @guarded
    def save_settings(name: str, request: Request, body: dict = Body(...), patch: bool = False):
        """Keep the speech settings with the project, as Save project in the tab does."""
        owner = owner_of(request)
        with editing(store, name) as data:
            apply_fields(data, body, SETTING_FIELDS, SETTING_RANGES, choices=SETTING_CHOICES)
        if patch:
            data, _ = project(name)
            return {
                "name": name,
                "settings": {**{key: kind(speech_value(data, key)) for key, kind in SETTING_FIELDS.items()},
                             "preset": _preset(data)},
                "revisions": layer_revisions(data),
            }
        return payload(owner, name)

    def _assets_root() -> Path:
        return Path(video_export.deps.runtime_config().output_dir if video_export else output_dir)

    @app.patch(f"{api}/project/rename", include_in_schema=False)
    @guarded
    def rename_project(name: str, request: Request, body: dict = Body(...)):
        """Rename a Soundstage project and migrate its pre-speech plan/stills sidecars."""
        from h3_app.soundstage.projects import rename_project_assets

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
                    rename_project_assets(name, new_name, _assets_root())
        return {
            **payload(owner, new_name),
            "projects": [{"name": n, "generated": g} for n, g in store.soundstage_projects()],
        }

    @app.post(f"{api}/project/duplicate", include_in_schema=False)
    @guarded
    def duplicate_project(name: str, request: Request, body: dict = Body(default={})):
        """Clone a Soundstage project's script, cast, sounds, settings, and visual sidecars into a new project."""
        from h3_app.soundstage.projects import clone_project_assets

        owner = owner_of(request)
        new_name = " ".join(str(body.get("new_name") or "").split()) or f"{name} (copy)"
        with project_lock(name):
            cloned, source_result = store.soundstage_project(name)
        for ephemeral in ("_prepare_digest", "_prepare_revision", "_writer_proposal", "applied_music"):
            cloned.pop(ephemeral, None)
        with project_lock(new_name):
            store.create_soundstage_project(new_name, cloned)
            clone_project_assets(name, source_result, new_name, _assets_root())
        return {
            **payload(owner, new_name),
            "projects": [{"name": n, "generated": g} for n, g in store.soundstage_projects()],
        }

    @app.delete(f"{api}/project", include_in_schema=False)
    @guarded
    def delete_project(name: str, request: Request):
        """Delete a Soundstage project and clean up orphaned pre- and post-speech sidecar trees."""
        from h3_app.soundstage.projects import purge_project_assets

        owner = owner_of(request)
        with admission_lock:
            if example_blocked(owner, name):
                raise H3Error("Wait for the project's active run to finish before deleting.")
            with project_lock(name):
                try:
                    _, old_result = store.soundstage_project(name)
                except ValueError:
                    old_result = None
                store.delete_soundstage_project(name)
                other_results = []
                for other_name, generated in store.soundstage_projects():
                    if generated:
                        try:
                            other_results.append(store.soundstage_project(other_name)[1])
                        except ValueError:
                            continue
                purge_project_assets(name, old_result, _assets_root(), other_project_results=other_results)
        return {"deleted": name, "projects": [{"name": n, "generated": g} for n, g in store.soundstage_projects()]}

    @app.post(f"{api}/project/prepare", include_in_schema=False)
    @guarded
    def prepare_project(name: str, request: Request, body: dict = Body(...)):
        """Atomic CPU-safe validate-and-apply for Workshop handoffs with digest and revision checks."""
        from .controls import SOUNDSTAGE_VOICE_SLOTS
        from .page_script import NEW_PROJECT, apply_writer_reply, failed as reply_failed
        from .page_video import VIDEO_FIELDS, VIDEO_RANGES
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
    def project_subtitles(name: str, request: Request, format: str = "srt", layout: str = "", language: str = ""):
        """Download timed subtitles (.srt or .vtt) for the project's generated mix."""
        with found():
            owner_of(request)
            data, result = project(name)
        if not result:
            raise not_found()
        fmt = str(format or "srt").lower()
        if fmt not in ("srt", "vtt"):
            raise not_found()
        tl = timeline_payload(result_settings(result))
        raw_lines = tl.get("lines") or []
        effective_data = {**data, "video_subtitle_translation_language": language} if language else data
        effective_cfg = {
            "subtitle_translation_display": layout or data.get("video_subtitle_translation_display") or "original",
            "subtitle_bilingual_order": data.get("video_subtitle_bilingual_order") or "original_first",
            "subtitle_auto_split": data.get("video_subtitle_auto_split") is True,
            "subtitle_style": data.get("video_subtitle_style") or "cinema",
        }
        lines = build_soundstage_rich_lines(raw_lines, effective_data, effective_cfg)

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
            sec = line.get("secondary")
            if isinstance(sec, dict) and str(sec.get("text") or "").strip():
                body = f"{body}\n{str(sec['text']).strip()}"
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
        if chosen == audio_music.MUSIC_MODEL_STABLE_AUDIO:
            if not (has_gpu() or supports_local_assist("stable_audio")):
                raise H3Error("Open Soundstage in Studio to generate background music.")
            if runtime_config is None:
                raise H3Error("Stable Audio 3 Medium is unavailable here.")
            return chosen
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

    install_music_routes(
        app,
        api=api,
        store=store,
        clips=clips,
        admission_lock=admission_lock,
        runs=runs,
        video_runs=video_runs,
        project=project,
        payload=payload,
        resolved_runtime=_resolved_runtime,
    )

    def speak_job(run, owner: str, session, name: str, action: str, line=None, body=None, *, before_publish=None) -> None:
        """Speak, remix or regenerate a line from the project as it is saved now."""
        data, previous_result = project(name)
        start_script_rev = int(data.get("_script_rev") or 0)
        pick = (body or {}).get("speech_pick") if action == REMIX else None
        soundtrack = applied_music(data) if action == REGENERATE or pick else desired_music(data)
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
        if video_export is not None and previous_result and before_publish is None:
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
        raw_ref_cfg = (body or {}).get("zonos3_reference_cfg") if isinstance(body, dict) else None
        raw_inst_cfg = (body or {}).get("zonos3_instruction_cfg") if isinstance(body, dict) else None
        raw_tag_cfg = (body or {}).get("zonos3_tag_cfg") if isinstance(body, dict) else None
        ref_cfg = float(raw_ref_cfg if raw_ref_cfg is not None else speech_value(data, "zonos3_reference_cfg"))
        inst_cfg = float(raw_inst_cfg if raw_inst_cfg is not None else speech_value(data, "zonos3_instruction_cfg"))
        tag_cfg = float(raw_tag_cfg if raw_tag_cfg is not None else speech_value(data, "zonos3_tag_cfg"))
        voice_descriptions = (
            tuple(
                (entry["slot"], entry["description"])
                for entry in speakers_payload(name, data, clip, runtime_config)
                if entry["description"].strip()
            )
            if chosen_tts_engine == ENGINE_ZONOS3
            else ()
        )

        @wraps(callback)
        def render(*values):
            return callback(
                *values,
                publish=False,
                tts_engine=chosen_tts_engine,
                writer_config=raw_writer,
                zonos3_reference_cfg=ref_cfg,
                zonos3_instruction_cfg=inst_cfg,
                zonos3_tag_cfg=tag_cfg,
                voice_descriptions=voice_descriptions,
                speech_takes=speech_value(data, "speech_takes"),
                speech_pick=(line, pick) if pick else None,
            )

        family = "drama3_remix" if action == REMIX else "drama3"
        wrapped = owned_generation(render, family)
        result = None
        for update in run_job(run, owner, session, family, values, wrapped, output_indices=(0,)):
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
        if before_publish is not None:
            # GPU admission has ended. Finish writing the source stills before
            # replacing the mix and rebinding those stills to the speech clock.
            previous_result = before_publish()
            if run.stop_requested:
                run.status = "Auto interrupted."
                return
        if music_mix_id(soundtrack):
            run.status = "Mixing background music…"
        publish_mix(store, name, result, soundtrack, clips, stopped=lambda: run.stop_requested)
        run.revision += 1
        current_data, _ = project(name)
        script_changed = int(current_data.get("_script_rev") or 0) != start_script_rev
        if script_changed:
            run.message = "Speech ready, but the script was edited while speaking. Speak again to match your latest edits."
            if before_publish is not None:
                run.error = run.message
        elif video_export is not None:
            try:
                carry_project_stills(store, name, previous_result, result, video_export)
            except H3Error as exc:
                run.message = f"Speech ready. Illustrations need review: {exc}"
                if before_publish is not None:
                    run.error = run.message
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
        regen_target: Any = body.get("line")
        if action == REGENERATE:
            valid = {c["take"] for c in result_settings(result).get("chunks", []) if c.get("take")}
            raw_lines = body.get("lines")
            if isinstance(raw_lines, list) and raw_lines:
                picked_keys = list(dict.fromkeys(str(k) for k in raw_lines if str(k) in valid))
                if not picked_keys:
                    raise H3Error("Choose one or more lines of this mix first.")
                regen_target = picked_keys
            elif body.get("line") not in valid:
                raise H3Error("Choose a line of this mix first.")
        elif action == REMIX and result is None:
            raise H3Error("Speak the project once before remixing it.")
        elif action == REMIX and body.get("speech_pick"):
            if not any(c.get("take") == regen_target and any(
                row.get("id") == body["speech_pick"] and row.get("ok", True)
                for row in c.get("auditions", ())) for c in result_settings(result).get("chunks", [])):
                raise H3Error("Choose a usable take from the current line.")
        session = session_of(request)
        runs.start(SpeakRun(owner, name, RUN_KIND, task=REMIX if action == REMIX else "speak"),
                   lambda run: speak_job(run, owner, session, name, action, regen_target, body))
        return {"run": run_payload(owner, name)}

    def start_auto(owner: str, name: str, session, body: dict | None) -> SpeakRun:
        """Prepare the script, then overlap cloud illustrations with the audio pipeline."""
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
        vfx_layers = body.get("vfx_layers")
        vfx_layers = data.get("auto_vfx_layers", False) if vfx_layers is None else bool(vfx_layers)
        raw_stages = body.get("stages")
        active_stages = (
            {str(s) for s in raw_stages}
            if isinstance(raw_stages, (list, tuple, set)) and raw_stages
            else {"prepare", "cast_and_audio", "speech", "illustrate", "vfx_layers"}
        )
        if illustrate and "illustrate" in active_stages and (video_export is None or not video_export.engines):
            raise H3Error("No image model is available for automatic illustrations.")

        def stopped(run) -> bool:
            if run.stop_requested:
                run.status = "Auto interrupted."
            return run.stop_requested

        def work(run):
            data, previous = project(name)
            if "prepare" in active_stages:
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
            draw = illustrate and "illustrate" in active_stages
            settings = video_settings(project(name)[0], video_export.engines) if draw else None
            if draw and "speech" in active_stages and settings["engine"] in API_IMAGE_ENGINES:
                parallel_audio(run, settings)
            else:
                audio_steps(run)
                if draw and not run.error and not stopped(run):
                    video_runs.produce(run, owner, name, session, body)
            if run.error or stopped(run):
                return
            if draw:
                run.message = " ".join(filter(None, [run.message, "Illustrations ready."]))
            if vfx_layers and "vfx_layers" in active_stages and video_runs is not None and video_runs.produce_vfx_layers:
                video_runs.produce_vfx_layers(run, owner, name, session, body)
                if run.error or stopped(run):
                    return
                run.message = " ".join(filter(None, [run.message, "4B VFX & 4C 2.5D depth layers ready."]))
            run.status = "Done."

        def audio_steps(run, before_publish=None):
            if "cast_and_audio" in active_stages:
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
            if "speech" in active_stages:
                run.stage, run.status, run.job_id = "speak", "Speaking…", None
                speak_job(run, owner, session, name, GENERATE, body=body, before_publish=before_publish)

        def parallel_audio(run, settings):
            # Keep the GPU job ID on the parent so both jobs remain interruptible.
            cloud = CloudRun(owner, name, "illustrate", status="Preparing…")
            run.cloud = cloud

            def cancel_cloud():
                if cloud.stop_requested or cloud.done.is_set():
                    return
                cloud.stop_requested = True
                if interrupt is not None and cloud.job_id:
                    interrupt(session, family="drama3_visuals", job_id=cloud.job_id)

            def draw_cloud():
                try:
                    if run.stop_requested:
                        return
                    video_runs.produce(cloud, owner, name, session, body, cloud_settings=settings)
                    cloud.status = "Ready."
                except Exception:
                    cloud.status = "Stopped."
                    raise
                finally:
                    cloud.done.set()

            run.stop_cloud = cancel_cloud
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="soundstage-cloud") as pool:
                future = pool.submit(copy_context().run, draw_cloud)

                def join_cloud():
                    run.stage, run.status, run.job_id = "illustrate", "Speech ready", None
                    # Defer a cloud failure until the successful speech is saved.
                    future.exception()
                    return cloud.source_result

                try:
                    audio_steps(run, before_publish=join_cloud)
                finally:
                    cancel_cloud()
                    run.stop_cloud = None
                    run.revision += cloud.revision
                    run.cloud = None
                if run.error or stopped(run):
                    return
                future.result()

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
        batches.start(
            owner,
            names,
            session_of(request),
            writer,
            illustrate=body.get("illustrate"),
            strategy=body.get("strategy"),
        )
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
        if not (gpu or supports_local_assist("dub_tools")):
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
            run.request_stop()
            if run.job_id is None:
                if run.cloud:
                    message = "Stopping Auto and cloud illustrations."
                elif run.auto:
                    message = "Auto stops when the writer answers."
                elif run.task == "music" or run.stage == "music":
                    message = "Music generation stops when the writer answers."
                else:
                    message = "The run is still starting. Try again in a moment."
            else:
                message = interrupt(session_of(request), family=run.family or "drama3", job_id=run.job_id)
        return {"message": message, "run": run_payload(owner, name)}

    install_production_tool_routes(
        app,
        api=api,
        store=store,
        video_export=video_export,
        runtime_config=_resolved_runtime,
        project=project,
    )

    avatar_runs = install_soundstage_avatar_routes(
        app,
        api=api,
        store=store,
        video_export=video_export,
        library=library,
        free_gpu=free_gpu,
        takes_dir=takes_dir,
        project=project,
        payload=payload,
        resolved_runtime=_resolved_runtime,
        mix_version=_mix_version,
        media_cache=_media_cache,
    )

    def _is_soundstage_busy(project_id: str) -> str | None:
        with runs.lock:
            if any(item.storyboard_id == project_id and item.finished_at is None for item in runs.items.values()):
                return "Wait for speaking to finish before clearing history takes."
        if video_runs is not None:
            with video_runs.lock:
                if any(
                    item.storyboard_id == project_id and item.finished_at is None for item in video_runs.items.values()
                ):
                    return "Wait for illustration rendering to finish before clearing history takes."
        if cast_jobs is not None:
            with cast_jobs.runs.lock:
                if any(
                    item.storyboard_id == project_id and item.finished_at is None for item in cast_jobs.runs.items.values()
                ):
                    return "Wait for voice and sound generation to finish before clearing history takes."
        with avatar_runs.lock:
            if any(item.storyboard_id == project_id and item.finished_at is None for item in avatar_runs.items.values()):
                return "Wait for avatar generation to finish before clearing history takes."
        with batches.lock:
            active_states = (WAITING, *batches.working)
            if any(
                queue.finished_at is None
                and any(item.key == project_id and item.state in active_states for item in queue.items)
                for queue in batches.queues.values()
            ):
                return "Wait for the queued batch production to finish before clearing history takes."
        return None

    register_project_busy_check(app, "soundstage", _is_soundstage_busy)
