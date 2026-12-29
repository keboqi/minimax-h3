"""The Storyboard page and its JSON API, outside Gradio.

The browser holds the whole storyboard, so moving between scenes asks the server for
nothing. Edits save one field in the background. A GPU run takes the same job path as
every other generation, in a thread here, and the page polls it, so progress needs no
long-lived connection and a run outlives the page that started it.
"""

from __future__ import annotations

from h3_app.llm import gemini as _llm_gemini

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
import uuid

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response

from h3_app import storyboard as sb, take_review
from h3_app.catalog import (
    AUDIO_EXTENSIONS, DEFAULT_GEMINI_PROMPT_MODEL, GEMINI_PROMPT_MODELS, IMAGE_EXTENSIONS,
    OPENAI_PROMPT_MODELS, RESOLUTION_TIERS, VIDEO_EXTENSIONS,
)
from h3_app.errors import H3Error
from h3_app.jobs import JOBS
from h3_app.project_transfer import build_clear_takes_outcome
from h3_app.provenance import read_snapshot
from h3_app.take_cleanup import register_project_busy_check
from h3_gpu import CPU_ONLY_MESSAGE, has_full_studio, is_cpu_only, local_gpu_summary, runtime_capabilities, supports_local_gpu
from h3_app.storyboard import clip, subtitles
from h3_app.storyboard.model import MAX_TAKES_PER_RUN, OVERLAP_FRAMES

from ..job_admission import execute_accepted
from ..page_fields import global_llm_summary, spool_upload
from ..page_routes import (
    IMMUTABLE_MEDIA_CACHE, REVALIDATE_MEDIA_CACHE, conditional_response,
    file_response, file_version, install_static_page, interrupt_active_run,
    owner_of, session_of,
)
# Compatibility exports for existing callers.
from ..page_runs import Run as Run, Runs as Runs, guarded as guarded
from .auto import WAITING, AutoRenders
from .handlers import (
    GENERATE_REMAINING, GENERATE_SCENE, GENERATE_SUBTITLES, GENERATE_WITH_H3_SETTINGS, RETRY_SCENE,
    SWITCH_AND_REGENERATE, StoryboardHandlers,
)
from .payload import board_payload, file_url, referenced_paths, translation_track_url

STATIC = Path(__file__).with_name("page")
STATIC_TYPES = {"posters.js": "application/javascript", "panels.js": "application/javascript", "app.js": "application/javascript", "app.css": "text/css"}
SCENE_FIELDS = ("title", "prompt", "seconds", "link", "overlap", "seed", "takes_per_run", "cast",
                "silent_acting", "silent_acting_strength",
                "video_in", "video_out", "fit")
INTEGER_FIELDS = ("seconds", "overlap", "seed", "takes_per_run")
LIBRARY_KINDS = {"image": "Image", "video": "Video", "audio": "Audio"}
MEDIA_FIELD_KINDS = {
    "first_image": "image",
    "last_image": "image",
    "ref_images": "image",
    "ref_videos": "video",
    "ref_audios": "audio",
}
STILLS = ("first", "last")
UPLOAD_TYPES = {"first_image": IMAGE_EXTENSIONS, "last_image": IMAGE_EXTENSIONS, "ref_images": IMAGE_EXTENSIONS,
                "ref_videos": VIDEO_EXTENSIONS, "ref_audios": AUDIO_EXTENSIONS}
SINGLE_FIELDS = ("first_image", "last_image")
THUMB_WIDTH = 480

def _image_thumbnail(path: Path, root: Path) -> Path | None:
    """A small cached JPEG of a picture, or None when it can't be read as one."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    stat = path.stat()
    key = hashlib.sha256(f"{path}:{stat.st_mtime_ns}:{stat.st_size}".encode()).hexdigest()[:24]
    thumbnail = root / f"storyboard_{key}.jpg"
    if thumbnail.is_file():
        return thumbnail
    root.mkdir(parents=True, exist_ok=True)
    partial = thumbnail.with_suffix(f".{uuid.uuid4().hex}.tmp.jpg")
    try:
        with Image.open(path) as image:
            upright = ImageOps.exif_transpose(image)
            upright.thumbnail((THUMB_WIDTH, THUMB_WIDTH))
            upright.convert("RGB").save(partial, "JPEG", quality=82)
        partial.replace(thumbnail)
    except (Image.DecompressionBombError, OSError, UnidentifiedImageError, ValueError):
        partial.unlink(missing_ok=True)
        return None
    return thumbnail


def _still(video: Path, which: str, start: float, end: float, root: Path) -> Path:
    """A cached JPEG of the first or last frame of a clip's range, for the Fit preview."""
    stat = video.stat()
    key = hashlib.sha256(f"{video}:{stat.st_mtime_ns}:{which}:{start:.3f}:{end:.3f}".encode()).hexdigest()[:24]
    still = root / f"storyboard_still_{key}.jpg"
    if not still.is_file():
        root.mkdir(parents=True, exist_ok=True)
        # The last frame starts a frame before Out; seeking to Out itself finds nothing.
        seconds = start if which == "first" else max(start, end - 1.5 / sb.model.FPS)
        clip.still(video, seconds, still)
    return still


def _last_frame_still(video: Path, root: Path) -> Path:
    """A cached JPEG of the final decoded frame of a video, for continuity previews."""
    stat = video.stat()
    key = hashlib.sha256(f"{video}:{stat.st_mtime_ns}:{stat.st_size}:last".encode()).hexdigest()[:24]
    still = root / f"storyboard_last_{key}.jpg"
    if not still.is_file():
        root.mkdir(parents=True, exist_ok=True)
        clip.still(video, None, still)
    return still


def install_storyboard_page(app: FastAPI, handlers: StoryboardHandlers, *, gpu: bool, interrupt=None,
                            remake=None, h3_pages=None) -> None:
    # One run per storyboard across ALL browser owners (storyboards are shared workspace docs):
    # the page shows one, and a join/delete must not race an active generation from another tab.
    def active_board_run(storyboard_id: str) -> Run | None:
        return next(
            (item for item in list(runs.items.values())
             if item.storyboard_id == storyboard_id and item.finished_at is None),
            None,
        )

    def latest_board_run(owner: str, storyboard_id: str) -> Run | None:
        active = active_board_run(storyboard_id)
        if active is not None:
            return active
        return runs.latest(owner, storyboard_id)

    runs = Runs(blocked=lambda run: (
        "Wait for this storyboard's current run to finish."
        if active_board_run(run.storyboard_id) is not None else None))
    # The Jobs tab retries a storyboard job through this.
    JOBS.register_callback("storyboard", handlers.run_job)
    api = "/storyboard/api"

    def payload(owner, storyboard_id, *, board=None):
        loaded = handlers.service.load(owner, storyboard_id) if board is None else board
        data = board_payload(storyboard_id, loaded, runtime=handlers.service.runtime())
        data["run"] = run_payload(owner, storyboard_id)
        return data

    def run_payload(owner, storyboard_id):
        run = latest_board_run(owner, storyboard_id)
        if run is None:
            return None
        public = run.public(
            handlers.running_scene.get(storyboard_id) if run.kind in ("generate", "prepare", "subtitles") else None
        )
        if run.finished_at is None and storyboard_id in handlers.stop_after_current:
            public["stop_after_current"] = True
        return public

    def start_generation(owner, storyboard_id, action, session, scene_id=None, selection=None) -> Run:
        def work(run):
            # Accepted here, once this is the storyboard's only run: a refused run leaves no job.
            job = JOBS.accept(owner, "storyboard", [action, storyboard_id, scene_id, selection],
                              callback=handlers.run_job, output_indices=(1,), key=uuid.uuid4().hex)
            run.job_id = job.id
            try:
                for status, changed in execute_accepted(job.id, session):
                    run.status = status
                    if changed:
                        run.revision += 1
            finally:
                handlers.running_scene.pop(storyboard_id, None)
                handlers.stop_after_current.discard(storyboard_id)

        return runs.start(Run(owner, storyboard_id, "subtitles" if action == GENERATE_SUBTITLES else "generate"), work)

    def start_join(owner, storyboard_id, include, export, *, burn_subtitles=False,
                   translation=None, subtitle_options=None) -> Run:
        def work(run):
            run.status = "Exporting to Media…" if export else "Joining the takes…"
            if export:
                def report(status):
                    run.status = status

                options = {"translation": translation, "report": report} if translation is not None else {}
                if subtitle_options is not None:
                    options["subtitle_options"] = subtitle_options
                path = handlers.export(owner, storyboard_id, include, burn_subtitles=burn_subtitles, **options)
                run.message = f"Exported {path.name} to Media and saved a version."
            else:
                path = handlers.play_all(owner, storyboard_id, include)
                run.result_url = file_url(storyboard_id, str(path), v=path.stat().st_mtime_ns)
                track = path.with_suffix(".vtt")
                if track.is_file():
                    run.subtitles_url = file_url(storyboard_id, str(track), v=track.stat().st_mtime_ns)
                run.message = "Full video ready. Continuing scenes drop their repeated opening; fresh starts cut."
            run.status = "Done."

        return runs.start(Run(owner, storyboard_id, "export" if export else "join"), work)

    def start_auto_export(owner, storyboard_id, *, burn_subtitles=False, export_translation=False, translation_model=""):
        if burn_subtitles or export_translation:
            board = handlers.service.load(owner, storyboard_id)
            has_subs = any(
                subtitles.take_lines(board["takes"][scene["in_use"]])
                for scene in board["scenes"]
                if scene.get("in_use") and scene["in_use"] in board["takes"]
            )
            burn = bool(burn_subtitles and has_subs)
            translation = None
            if export_translation and has_subs:
                lang = board.get("subtitle_language") or subtitles.TARGET_LANGUAGES[0]
                model = translation_model if translation_model in subtitles.TRANSLATION_MODELS else subtitles.DEFAULT_TRANSLATION_MODEL
                translation = subtitles.Translation(lang, model)
            return start_join(owner, storyboard_id, False, True, burn_subtitles=burn, translation=translation)
        return start_join(owner, storyboard_id, False, True)

    autos = AutoRenders(
        lambda: handlers.service,
        start_generation=lambda owner, storyboard_id, session: start_generation(
            owner, storyboard_id, GENERATE_REMAINING, session),
        # Every scene is current by then, so nothing out of date is joined.
        start_export=start_auto_export,
        interrupt=(None if interrupt is None else
                   lambda session, run: interrupt(session, family="storyboard", job_id=run.job_id)),
        store=getattr(handlers.service, "store", None),
        retry_scene=lambda owner, storyboard_id, scene_id, take_id, session: start_generation(
            owner, storyboard_id, RETRY_SCENE, session, scene_id=scene_id, selection=take_id),
    )

    auto_payload = autos.payload

    def board_busy_reason(
        storyboard_id: str,
        *,
        run_message: str,
        auto_message: str | None = None,
        include_waiting: bool = False,
    ) -> str | None:
        if active_board_run(storyboard_id) is not None:
            return run_message
        if auto_message is not None:
            states = (WAITING, *autos.working) if include_waiting else autos.working
            if any(
                q.finished_at is None
                and any(item.key == storyboard_id and item.state in states for item in q.items)
                for q in autos.queues.values()
            ):
                return auto_message
        return None

    def _is_storyboard_busy(project_id: str) -> str | None:
        return board_busy_reason(
            project_id,
            run_message="Wait for this storyboard's run to finish before clearing history takes.",
            auto_message="Auto render is currently working on this storyboard. Wait for it to finish.",
        )

    register_project_busy_check(app, "storyboard", _is_storyboard_busy)

    install_static_page(app, "/storyboard", STATIC, STATIC_TYPES)

    def start_prepare(owner, storyboard_id, scene_id) -> Run:
        """Fit a scene from Media and cut its ending: ffmpeg on the CPU, so the Workshop can too."""
        def work(run):
            run.status = "Preparing the video…"
            handlers.running_scene[storyboard_id] = scene_id
            try:
                for status in handlers.prepare_scene(owner, storyboard_id, scene_id):
                    run.status = status
                run.message = run.status
            finally:
                handlers.running_scene.pop(storyboard_id, None)
            run.status = "Done."

        return runs.start(Run(owner, storyboard_id, "prepare"), work)

    @app.get(f"{api}/boot", include_in_schema=False)
    @guarded
    def boot(request: Request):
        owner = owner_of(request)
        return {
            "gpu": gpu and not is_cpu_only() and has_full_studio(),
            "local_gpu": local_gpu_summary(),
            "subtitles_gpu": (gpu and not is_cpu_only() and has_full_studio()) or supports_local_gpu("dub_tools"),
            "capabilities": runtime_capabilities(),
            "boards": [{"id": row["id"], "name": row["name"], "generated": bool(row["generated"])}
                       for row in handlers.service.list(owner)],
            "seconds": [sb.SCENE_SECONDS[0], sb.SCENE_SECONDS[-1]],
            "tail_frames": sb.TAIL_FRAMES,
            "overlaps": list(OVERLAP_FRAMES), "max_takes": MAX_TAKES_PER_RUN,
            "library": handlers.library is not None, "remake": remake is not None,
            "h3_edit": h3_pages is not None and gpu and not is_cpu_only(),
            "auto": auto_payload(owner),
            "enhance": handlers.services.enhance_prompt is not None,
            "writer": {"gemini_models": list(GEMINI_PROMPT_MODELS), "gemini_default": DEFAULT_GEMINI_PROMPT_MODEL,
                       "openai_models": list(OPENAI_PROMPT_MODELS)},
            "global_llm": global_llm_summary(owner),
            "subtitle_languages": subtitles.TARGET_LANGUAGES,
            "subtitle_models": subtitles.TRANSLATION_MODELS,
            "subtitle_translators": list(subtitles.TRANSLATORS),
            "resolutions": [
                {"tier": tier, "label": label, "width": width, "height": height}
                for tier, presets in RESOLUTION_TIERS.items()
                for label, (width, height) in presets.items()
            ],
        }

    @app.get(f"{api}/capabilities", include_in_schema=False)
    @guarded
    def storyboard_capabilities(request: Request):
        """Authoritative Storyboard schema & limits so skills never hardcode drifting catalogs."""
        owner_of(request)
        return {
            "gpu": gpu and not is_cpu_only(),
            "local_gpu": local_gpu_summary(),
            "features": {"auto_resume": True, "local_subtitles_gpu": supports_local_gpu("dub_tools")},
            "seconds": [sb.SCENE_SECONDS[0], sb.SCENE_SECONDS[-1]],
            "tail_frames": sb.TAIL_FRAMES,
            "max_takes": MAX_TAKES_PER_RUN,
        }

    # Storyboards -----------------------------------------------------------
    @app.post(f"{api}/rewrite", include_in_schema=False)
    def rewrite(request: Request, body: dict = Body(...)):
        owner_of(request)
        writer = body.get("writer") or {}
        try:
            story = handlers.rewrite_story(
                body.get("story", ""), body.get("connect", sb.FLOW), int(body.get("seconds", 10)),
                int(body.get("count", 5)),
                {"backend": writer.get("prompt_writer_backend") or "global",
                 "gemini_prompt_model": writer.get("gemini_prompt_model", DEFAULT_GEMINI_PROMPT_MODEL),
                 "gemini_api_key": writer.get("gemini_api_key", ""),
                 "openai_api_key": writer.get("openai_api_key", ""),
                 "openai_model": writer.get("openai_model") or OPENAI_PROMPT_MODELS[0],
                 "openai_base_url": writer.get("openai_base_url", "")},
            )
        except Exception as exc:  # The writer calls out to hosted services and can fail any way.
            return JSONResponse({"error": f"Story unchanged. {exc}"}, status_code=400)
        return {"story": story}

    @app.get(f"{api}/soundstage-projects", include_in_schema=False)
    @guarded
    def list_soundstage_projects(request: Request):
        owner_of(request)
        store = getattr(handlers.service, "store", None)
        if store is None or not hasattr(store, "soundstage_projects"):
            return {"projects": []}
        return {
            "projects": [
                {"name": name, "has_result": bool(has_result)}
                for name, has_result in store.soundstage_projects()
            ]
        }

    @app.post(f"{api}/boards", include_in_schema=False)
    @guarded
    def create(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        storyboard_id = handlers.create(owner, str(body.get("name") or ""), body.get("story", ""),
                                        body.get("connect", sb.FLOW), int(body.get("seconds", 10)))
        return payload(owner, storyboard_id)

    @app.post(f"{api}/boards/from-soundstage", include_in_schema=False)
    @guarded
    def create_from_soundstage(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        project = str(body.get("project") or "").strip()
        if not project:
            raise H3Error("Choose a Soundstage project first.")
        usual_seconds = int(body.get("seconds", 8))
        storyboard_id = handlers.create_from_soundstage(owner, project, usual_seconds=usual_seconds)
        return payload(owner, storyboard_id)

    @app.get(f"{api}/boards/{{storyboard_id}}", include_in_schema=False)
    @guarded
    def read(storyboard_id: str, request: Request):
        return payload(owner_of(request), storyboard_id)

    @app.get(f"{api}/boards/{{storyboard_id}}/storage", include_in_schema=False)
    @guarded
    def board_storage(storyboard_id: str, request: Request):
        board = handlers.service.load(owner_of(request), storyboard_id)
        return handlers.service.disk_usage(board)

    @app.patch(f"{api}/boards/{{storyboard_id}}", include_in_schema=False)
    @guarded
    def rename(storyboard_id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        board = handlers.service.rename(owner, storyboard_id, body.get("name", ""))
        return payload(owner, storyboard_id, board=board)

    @app.put(f"{api}/boards/{{storyboard_id}}/subtitle-settings", include_in_schema=False)
    @guarded
    def subtitle_settings(storyboard_id: str, request: Request, body: dict = Body(...)):
        enabled = body.get("auto_subtitles")
        language = body.get("subtitle_language")
        options = body.get("subtitle_options")
        has_any = any(k in body for k in ("auto_subtitles", "subtitle_language", "subtitle_options"))
        if ("auto_subtitles" in body or not has_any) and not isinstance(enabled, bool):
            raise H3Error("Choose whether subtitles should be generated automatically.")
        if "subtitle_language" in body and language not in subtitles.TARGET_LANGUAGES:
            raise H3Error("Choose a subtitle translation language.")
        owner = owner_of(request)
        board = handlers.service.set_subtitle_settings(
            owner,
            storyboard_id,
            auto_subtitles=enabled if "auto_subtitles" in body else None,
            subtitle_language=language if "subtitle_language" in body else None,
            subtitle_options=options if "subtitle_options" in body else None,
        )
        return payload(owner, storyboard_id, board=board)

    @app.put(f"{api}/boards/{{storyboard_id}}/score-settings", include_in_schema=False)
    @guarded
    def score_settings(storyboard_id: str, request: Request, body: dict = Body(...)):
        enabled = body.get("auto_score")
        if not isinstance(enabled, bool):
            raise H3Error("Choose whether takes should be scored automatically.")
        owner = owner_of(request)
        board = handlers.service.set_score_settings(owner, storyboard_id, auto_score=enabled)
        return payload(owner, storyboard_id, board=board)

    @app.delete(f"{api}/boards/{{storyboard_id}}", include_in_schema=False)
    @guarded
    def delete(storyboard_id: str, request: Request):
        owner = owner_of(request)
        reason = board_busy_reason(
            storyboard_id,
            run_message="Wait for this storyboard's run to finish before deleting it.",
            auto_message="Auto render still has this storyboard queued. Stop auto render first.",
            include_waiting=True,
        )
        if reason:
            raise H3Error(reason)
        handlers.service.delete(owner, storyboard_id)
        return {"deleted": True}

    @app.post(f"{api}/boards/{{storyboard_id}}/duplicate", include_in_schema=False)
    @guarded
    def duplicate(storyboard_id: str, request: Request):
        owner = owner_of(request)
        return payload(owner, handlers.service.branch(owner, storyboard_id))

    @app.post(f"{api}/boards/{{storyboard_id}}/clear-history-takes", include_in_schema=False)
    @guarded
    def clear_history_takes(storyboard_id: str, request: Request):
        owner = owner_of(request)
        reason = _is_storyboard_busy(storyboard_id)
        if reason:
            raise H3Error(reason)
        stats = handlers.service.clear_history_takes(owner, storyboard_id)
        outcome = build_clear_takes_outcome("storyboard", storyboard_id, stats)
        return {**payload(owner, storyboard_id, board=stats["board"]), "outcome": outcome, "message": outcome["message"]}

    @app.post(f"{api}/boards/{{storyboard_id}}/h3-backend", include_in_schema=False)
    @guarded
    def set_board_h3_backend(storyboard_id: str, request: Request, body: dict = Body(...)):
        from h3_app.tela_sidecar import set_h3_backend_mode

        owner = owner_of(request)
        set_h3_backend_mode(str((body or {}).get("mode") or ""), runtime=handlers.service.runtime())
        return payload(owner, storyboard_id)

    @app.post(f"{api}/boards/{{storyboard_id}}/profile", include_in_schema=False)
    @guarded
    def apply_profile(storyboard_id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        board = handlers.apply_profile(
            owner,
            storyboard_id,
            skip_resolution=bool((body or {}).get("skip_resolution", False)),
        )
        return payload(owner, storyboard_id, board=board)

    @app.put(f"{api}/boards/{{storyboard_id}}/resolution", include_in_schema=False)
    @guarded
    def set_resolution(storyboard_id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        require_idle(owner, storyboard_id, "changing the storyboard resolution")
        board = handlers.service.set_resolution(
            owner,
            storyboard_id,
            body.get("width"),
            body.get("height"),
        )
        return payload(owner, storyboard_id, board=board)

    # Scenes ----------------------------------------------------------------
    @app.patch(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}", include_in_schema=False)
    @guarded
    def edit_scene(storyboard_id: str, scene_id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        fields = {name: body[name] for name in SCENE_FIELDS if name in body}
        for name in INTEGER_FIELDS:
            if name in fields:
                fields[name] = int(fields[name])
        for name in ("video_in", "video_out"):
            if fields.get(name) is not None:
                fields[name] = float(fields[name])
        if "silent_acting" in fields:
            fields["silent_acting"] = bool(fields["silent_acting"])
        if "silent_acting_strength" in fields and fields["silent_acting_strength"] is not None:
            fields["silent_acting_strength"] = round(float(fields["silent_acting_strength"]), 2)
        if "title" in fields:
            fields["title"] = str(fields["title"]).strip()[:120]
        if "mode" in body:
            fields["mode"] = body["mode"]
        board = handlers.service.update_scene(owner, storyboard_id, scene_id, **fields) if fields else None
        return payload(owner, storyboard_id, board=board)

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes", include_in_schema=False)
    @guarded
    def add_scene(storyboard_id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        if body.get("kind") == sb.MEDIA:
            board, scene_id = handlers.service.add_media_scene(owner, storyboard_id, after=body.get("after"))
        else:
            board, scene_id = handlers.service.add_scene(owner, storyboard_id, after=body.get("after"))
        return {**payload(owner, storyboard_id, board=board), "scene_id": scene_id}

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/duplicate", include_in_schema=False)
    @guarded
    def duplicate_scene(storyboard_id: str, scene_id: str, request: Request):
        owner = owner_of(request)
        board, copy_id = handlers.service.duplicate_scene(owner, storyboard_id, scene_id)
        return {**payload(owner, storyboard_id, board=board), "scene_id": copy_id}

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/move", include_in_schema=False)
    @guarded
    def move_scene(storyboard_id: str, scene_id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        board = handlers.service.move_scene(owner, storyboard_id, scene_id, int(body.get("offset", 0)))
        return payload(owner, storyboard_id, board=board)

    @app.delete(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}", include_in_schema=False)
    @guarded
    def delete_scene(storyboard_id: str, scene_id: str, request: Request):
        owner = owner_of(request)
        board = handlers.service.delete_scene(owner, storyboard_id, scene_id)
        return payload(owner, storyboard_id, board=board)

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/enhance", include_in_schema=False)
    def enhance(storyboard_id: str, scene_id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        try:
            status = handlers.enhance(owner, storyboard_id, scene_id, body.get("writer"))
        except Exception as exc:  # The writer calls out to hosted services and can fail any way.
            return JSONResponse({"error": str(exc)}, status_code=400)
        return {**payload(owner, storyboard_id), "message": status}

    # Media -----------------------------------------------------------------
    def spool(files: list[UploadFile], directory: str, allowed) -> list[str]:
        """Saved uploads under unique names: a stored file with the same name is another file."""
        return [str(spool_upload(upload, directory, allowed)) for upload in files]

    def library_source(path: str, kind: str = "Image") -> str:
        if handlers.library is None:
            raise H3Error("The media library isn't available here.")
        handlers.library.validate_path(path, kind)
        if not Path(path).is_file():
            raise H3Error(f"This {kind.lower()} is unavailable. Refresh the library and choose another.")
        return path

    def project_source(owner: str, storyboard_id: str, path: str, allowed_extensions, kind: str = "Image") -> str:
        if not path:
            raise H3Error(f"Choose a {kind.lower()} first.")
        board = handlers.service.load(owner, storyboard_id)
        candidate = Path(path)
        if (
            path not in referenced_paths(board)
            or candidate.suffix.lower() not in allowed_extensions
            or not candidate.is_file()
        ):
            raise H3Error(f"This {kind.lower()} is no longer available in this storyboard.")
        return path

    def resolve_source(
        owner: str,
        storyboard_id: str,
        source: str,
        scope: str,
        allowed_extensions,
        kind: str = "Image",
    ) -> str:
        normalized = (scope or "global").strip().lower()
        if normalized == "project":
            return project_source(owner, storyboard_id, source, allowed_extensions, kind)
        if normalized == "global":
            return library_source(source, kind)
        raise H3Error("Choose from the Project Media Library or Global Media Library.")

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/motion-guide", include_in_schema=False)
    @guarded
    def attach_guide(storyboard_id: str, scene_id: str, request: Request, file: UploadFile = File(...),
                     slot: int = Form(...), expected_path: str = Form(""), prompt: str | None = Form(None),
                     expected_prompt: str = Form("")):
        owner = owner_of(request)
        # Browsers serialize multipart text fields with CRLF.
        expected_prompt = expected_prompt.replace("\r\n", "\n")
        if prompt is not None:
            prompt = prompt.replace("\r\n", "\n")
        with TemporaryDirectory(prefix="h3-guide-") as directory:
            added = spool([file], directory, VIDEO_EXTENSIONS)
            handlers.service.set_scene_media(
                owner, storyboard_id, scene_id, "ref_videos", added, guide_slot=slot,
                expected_path=expected_path, guide_prompt=prompt, expected_prompt=expected_prompt,
            )
        return payload(owner, storyboard_id)

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/media/{{field_name}}", include_in_schema=False)
    @guarded
    def upload_media(storyboard_id: str, scene_id: str, field_name: str, request: Request,
                     files: list[UploadFile] = File(...)):
        owner = owner_of(request)
        if field_name not in UPLOAD_TYPES:
            raise H3Error(f"Unknown scene media {field_name!r}.")
        with TemporaryDirectory(prefix="h3-storyboard-") as directory:
            board = handlers.service.mutate_scene_media(
                owner, storyboard_id, scene_id, field_name,
                add=spool(files, directory, UPLOAD_TYPES[field_name]),
                single=field_name in SINGLE_FIELDS,
            )
        return payload(owner, storyboard_id, board=board)

    @app.put(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/media/{{field_name}}", include_in_schema=False)
    @guarded
    def library_media(storyboard_id: str, scene_id: str, field_name: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        if field_name not in UPLOAD_TYPES:
            raise H3Error(f"Unknown scene media {field_name!r}.")
        kind = LIBRARY_KINDS[MEDIA_FIELD_KINDS[field_name]]
        source = resolve_source(
            owner,
            storyboard_id,
            str(body.get("source") or ""),
            str(body.get("scope") or "global"),
            UPLOAD_TYPES[field_name],
            kind,
        )
        board = handlers.service.mutate_scene_media(
            owner, storyboard_id, scene_id, field_name,
            add=[source], single=field_name in SINGLE_FIELDS,
        )
        return payload(owner, storyboard_id, board=board)

    @app.delete(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/media/{{field_name}}", include_in_schema=False)
    @guarded
    def remove_media(storyboard_id: str, scene_id: str, field_name: str, path: str, request: Request):
        owner = owner_of(request)
        board = handlers.service.mutate_scene_media(
            owner, storyboard_id, scene_id, field_name,
            remove=path, single=field_name in SINGLE_FIELDS,
        )
        return payload(owner, storyboard_id, board=board)

    # A scene from Media ----------------------------------------------------
    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/video", include_in_schema=False)
    @guarded
    def upload_video(storyboard_id: str, scene_id: str, request: Request, file: UploadFile = File(...)):
        owner = owner_of(request)
        with TemporaryDirectory(prefix="h3-storyboard-") as directory:
            board = handlers.service.set_scene_video(
                owner, storyboard_id, scene_id, spool([file], directory, VIDEO_EXTENSIONS)[0],
            )
        return payload(owner, storyboard_id, board=board)

    @app.put(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/video", include_in_schema=False)
    @guarded
    def library_video(storyboard_id: str, scene_id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        source = resolve_source(
            owner,
            storyboard_id,
            str(body.get("source") or ""),
            str(body.get("scope") or "global"),
            VIDEO_EXTENSIONS,
            "Video",
        )
        board = handlers.service.set_scene_video(owner, storyboard_id, scene_id, source)
        return payload(owner, storyboard_id, board=board)

    @app.get(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/still", include_in_schema=False)
    def scene_still(storyboard_id: str, scene_id: str, request: Request, which: str = "first",
                    start: float = 0.0, end: float = 0.0):
        """The Fit preview's frame; the page draws it stretched or cropped, so Fit needs no request."""
        try:
            board = handlers.service.load(owner_of(request), storyboard_id)
            video = board["scenes"][handlers.service.scene_index(board, scene_id)].get("video")
        except (H3Error, ValueError) as exc:
            raise HTTPException(status_code=404, detail="File not found") from exc
        if which not in STILLS or not video or not Path(video).is_file() or not 0 <= start < end:
            raise HTTPException(status_code=404, detail="File not found")
        try:
            still = _still(Path(video), which, start, end, handlers.service.runtime().gallery_thumbnails_dir)
        except H3Error as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        video_matched = request.query_params.get("video") == Path(video).name
        return file_response(
            still,
            request=request,
            media_type="image/jpeg",
            immutable=video_matched,
            cache="private, max-age=86400",
        )

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/match-shape", include_in_schema=False)
    @guarded
    def match_shape(storyboard_id: str, scene_id: str, request: Request):
        owner = owner_of(request)
        board = handlers.service.match_video_shape(owner, storyboard_id, scene_id)
        return payload(owner, storyboard_id, board=board)

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/match-resolution", include_in_schema=False)
    @guarded
    def match_resolution(storyboard_id: str, scene_id: str, request: Request):
        owner = owner_of(request)
        require_idle(owner, storyboard_id, "changing the storyboard resolution")
        board = handlers.service.match_video_resolution(owner, storyboard_id, scene_id)
        return payload(owner, storyboard_id, board=board)

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/prepare", include_in_schema=False)
    @guarded
    def prepare(storyboard_id: str, scene_id: str, request: Request):
        owner = owner_of(request)
        board = handlers.service.load(owner, storyboard_id)
        index = handlers.service.scene_index(board, scene_id)
        if not sb.is_media(board["scenes"][index]):
            raise H3Error("Only a scene from Media is prepared.")
        sb.check_scene(board, index)
        start_prepare(owner, storyboard_id, scene_id)
        return {"run": run_payload(owner, storyboard_id)}

    @app.get(f"{api}/library", include_in_schema=False)
    @guarded
    def library(request: Request, query: str = "", limit: int = 24, kind: str = "image"):
        owner_of(request)
        if handlers.library is None:
            raise H3Error("The media library isn't available here.")
        if kind not in LIBRARY_KINDS:
            raise H3Error("The library lists images, videos or audio.")
        mode = LIBRARY_KINDS[kind]
        limit = max(1, min(limit, 240))
        index = handlers.library.index
        page = handlers.library.refresh_page(mode, limit, paths=index.inventory(mode, query, limit=limit))
        version = index.versions.get(mode, 0)
        return {
            "total": page.total, "more": page.next_cursor is not None,
            "items": [{"path": str(path), "caption": caption,
                       "thumb": f"/media-previews/{Path(thumb).name}?v={file_version(thumb) or version}"}
                      for path, (thumb, caption) in zip(page.paths, page.items)],
        }

    @app.get(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/thumb-previous-ending", include_in_schema=False)
    def previous_scene_ending(storyboard_id: str, scene_id: str, request: Request):
        """Cached final frame of the preceding scene's active take, for continuity previews."""
        try:
            board = handlers.service.load(owner_of(request), storyboard_id)
            index = handlers.service.scene_index(board, scene_id)
        except (H3Error, ValueError) as exc:
            raise HTTPException(status_code=404, detail="File not found") from exc
        if index <= 0:
            raise HTTPException(status_code=404, detail="File not found")
        prev_scene = board["scenes"][index - 1]
        prev_take = sb.active_take(board, prev_scene)
        video = prev_take.get("video") if isinstance(prev_take, dict) else None
        if not video or not Path(video).is_file():
            raise HTTPException(status_code=404, detail="File not found")
        try:
            still = _last_frame_still(Path(video), handlers.service.runtime().gallery_thumbnails_dir)
        except H3Error as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        prev_take_id = prev_scene.get("in_use")
        take_matched = bool(prev_take_id) and request.query_params.get("take") == prev_take_id
        return file_response(
            still,
            request=request,
            media_type="image/jpeg",
            immutable=take_matched,
            cache="private, max-age=86400",
        )

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/use-previous-frame", include_in_schema=False)
    @guarded
    def use_previous_frame(storyboard_id: str, scene_id: str, request: Request):
        """Switch a scene to Start fresh (First / last frame) using the preceding scene's final frame."""
        owner = owner_of(request)
        board = handlers.service.load(owner, storyboard_id)
        index = handlers.service.scene_index(board, scene_id)
        if index <= 0 or sb.is_media(board["scenes"][index]):
            raise H3Error("Only a generated scene after another scene can use the previous ending frame.")
        prev_take = sb.active_take(board, board["scenes"][index - 1])
        video = prev_take.get("video") if isinstance(prev_take, dict) else None
        if not video or not Path(video).is_file():
            raise H3Error(f"Scene {index} has no take video yet.")
        with TemporaryDirectory(prefix="h3-storyboard-prevframe-") as directory:
            extracted = Path(directory) / f"scene_{index}_end.jpg"
            clip.still(Path(video), None, extracted, width=max(sb.canvas(board["profile"])[0], 1280))
            updated = handlers.service.use_previous_frame_image(owner, storyboard_id, scene_id, str(extracted))
        return payload(owner, storyboard_id, board=updated)

    # Cast ------------------------------------------------------------------
    @app.post(f"{api}/boards/{{storyboard_id}}/cast", include_in_schema=False)
    @guarded
    def add_cast(storyboard_id: str, request: Request, name: str = Form(...),
                 file: UploadFile | None = File(default=None), source: str = Form(default=""),
                 scope: str = Form(default="global")):
        owner = owner_of(request)
        if source:
            resolved = resolve_source(owner, storyboard_id, source, scope, IMAGE_EXTENSIONS, "Image")
            board = handlers.service.add_cast(owner, storyboard_id, name, resolved)
        elif file is not None:
            with TemporaryDirectory(prefix="h3-storyboard-") as directory:
                board = handlers.service.add_cast(owner, storyboard_id, name, spool([file], directory, IMAGE_EXTENSIONS)[0])
        else:
            raise H3Error("Choose a picture first.")
        return payload(owner, storyboard_id, board=board)

    @app.patch(f"{api}/boards/{{storyboard_id}}/cast/{{name:path}}", include_in_schema=False)
    @guarded
    def update_cast(storyboard_id: str, name: str, request: Request, new_name: str | None = Form(default=None),
                    file: UploadFile | None = File(default=None), source: str = Form(default=""),
                    scope: str = Form(default="global")):
        owner = owner_of(request)
        if source:
            resolved = resolve_source(owner, storyboard_id, source, scope, IMAGE_EXTENSIONS, "Image")
            board = handlers.service.update_cast(owner, storyboard_id, name, new_name=new_name, image=resolved)
        elif file is not None:
            with TemporaryDirectory(prefix="h3-storyboard-") as directory:
                board = handlers.service.update_cast(
                    owner, storyboard_id, name, new_name=new_name,
                    image=spool([file], directory, IMAGE_EXTENSIONS)[0],
                )
        elif new_name is not None:
            board = handlers.service.update_cast(owner, storyboard_id, name, new_name=new_name)
        else:
            raise H3Error("Provide a new name or a replacement picture.")
        return payload(owner, storyboard_id, board=board)

    @app.delete(f"{api}/boards/{{storyboard_id}}/cast/{{name:path}}", include_in_schema=False)
    @guarded
    def remove_cast(storyboard_id: str, name: str, request: Request):
        owner = owner_of(request)
        board = handlers.service.remove_cast(owner, storyboard_id, name)
        return payload(owner, storyboard_id, board=board)

    # Takes and versions ----------------------------------------------------
    def require_idle(owner, storyboard_id, action):
        reason = board_busy_reason(
            storyboard_id, run_message=f"Wait for the current run to finish before {action}.",
        )
        if reason:
            raise H3Error(reason)

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/takes", include_in_schema=False)
    @guarded
    def upload_take(storyboard_id: str, scene_id: str, request: Request,
                    file: UploadFile = File(...), fit: str = Form(default=sb.RESIZE)):
        owner = owner_of(request)
        require_idle(owner, storyboard_id, "adding a take")
        with TemporaryDirectory(prefix="h3-storyboard-") as directory:
            spooled = spool([file], directory, VIDEO_EXTENSIONS)[0]
            board, take_id = handlers.service.add_manual_take(
                owner, storyboard_id, scene_id, spooled,
                source_kind="upload", source_name=file.filename or "video.mp4", fit=fit,
            )
        return {**payload(owner, storyboard_id, board=board), "take_id": take_id}

    @app.put(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/takes", include_in_schema=False)
    @guarded
    def library_take(storyboard_id: str, scene_id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        require_idle(owner, storyboard_id, "adding a take")
        source = resolve_source(
            owner,
            storyboard_id,
            str(body.get("source") or ""),
            str(body.get("scope") or "global"),
            VIDEO_EXTENSIONS,
            "Video",
        )
        fit = str(body.get("fit") or sb.RESIZE)
        board, take_id = handlers.service.add_manual_take(
            owner, storyboard_id, scene_id, source,
            source_kind="library", source_name=Path(source).name, fit=fit,
        )
        return {**payload(owner, storyboard_id, board=board), "take_id": take_id}

    @app.patch(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/takes/{{take_id}}", include_in_schema=False)
    @guarded
    def edit_take(storyboard_id: str, scene_id: str, take_id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        require_idle(owner, storyboard_id, "changing a take")
        trim_overlap = body.get("trim_overlap")
        if not isinstance(trim_overlap, bool):
            raise H3Error("Choose whether to skip the opening overlap.")
        board = handlers.service.set_take_overlap(owner, storyboard_id, scene_id, take_id, trim_overlap)
        return payload(owner, storyboard_id, board=board)

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/takes/{{take_id}}/mark-current",
              include_in_schema=False)
    @guarded
    def mark_take_current(storyboard_id: str, scene_id: str, take_id: str, request: Request):
        owner = owner_of(request)
        require_idle(owner, storyboard_id, "marking a take up to date")
        board = handlers.service.mark_take_current(owner, storyboard_id, scene_id, take_id)
        return payload(owner, storyboard_id, board=board)

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/approve", include_in_schema=False)
    @guarded
    def approve_take(storyboard_id: str, scene_id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        take_id = body.get("take_id")
        if take_id is not None and not isinstance(take_id, str):
            raise H3Error("take_id must be a take identifier or null.")
        board = handlers.service.set_approved_take(owner, storyboard_id, scene_id, take_id)
        return payload(owner, storyboard_id, board=board)

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/use-take", include_in_schema=False)
    @guarded
    def use_take(storyboard_id: str, scene_id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        question = handlers.use_take(owner, storyboard_id, scene_id, body.get("take_id"),
                                     confirmed=bool(body.get("confirmed")))
        return {**payload(owner, storyboard_id), "question": question}

    @app.delete(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/takes/{{take_id}}", include_in_schema=False)
    @guarded
    def delete_take(storyboard_id: str, scene_id: str, take_id: str, request: Request):
        owner = owner_of(request)
        # A running scene may be reading this take's latent, and a join its video.
        require_idle(owner, storyboard_id, "deleting a take")
        board = handlers.service.delete_take(owner, storyboard_id, scene_id, take_id)
        return payload(owner, storyboard_id, board=board)

    def editable_take(owner, storyboard_id, scene_id, take_id):
        board = handlers.service.load(owner, storyboard_id)
        index = handlers.service.scene_index(board, scene_id)
        scene = board["scenes"][index]
        if sb.is_media(scene):
            raise H3Error("A scene from Media is already a video clip.")
        if take_id not in scene.get("takes", ()):
            raise H3Error("That take belongs to another scene.")
        take = (board.get("takes") or {}).get(take_id)
        video = take.get("video") if take else None
        if not video or not Path(video).is_file():
            raise H3Error("This take's video isn't available on disk.")
        return board, index, scene, take

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/takes/{{take_id}}/send-to-remake",
              include_in_schema=False)
    @guarded
    def send_take_to_remake(
        storyboard_id: str,
        scene_id: str,
        take_id: str,
        request: Request,
        body: dict[str, Any] | None = Body(default=None),
    ):
        if remake is None:
            raise H3Error("Remake isn't available here.")
        owner = owner_of(request)
        board, index, scene, take = editable_take(owner, storyboard_id, scene_id, take_id)
        number = scene["takes"].index(take_id) + 1
        label = f"{board.get('name') or 'Storyboard'} - Scene {index + 1} Take {number}"
        mode = str((body or {}).get("mode") or "").strip() or None
        if mode:
            remake(owner, str(take["video"]), label, mode=mode)
        else:
            remake(owner, str(take["video"]), label)
        return {"ok": True, "url": "/remake/"}

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/send-to-avatar",
              include_in_schema=False)
    @guarded
    def send_scene_to_avatar(storyboard_id: str, scene_id: str, request: Request):
        from h3_app import vidu_s3

        owner = owner_of(request)
        board = handlers.service.load(owner, storyboard_id)
        index = handlers.service.scene_index(board, scene_id)
        scene = board["scenes"][index]
        media = sb.scene_media(scene)
        portrait_candidates = [
            *(image for _, image in sb.model.selected_cast(board, scene)),
            media["first_image"],
            media["last_image"],
            *media["ref_images"],
        ]
        portrait = next((str(c) for c in portrait_candidates if c and Path(c).is_file()), None)
        audio = next((str(c) for c in media["ref_audios"] if c and Path(c).is_file()), None)
        label = f"{board.get('name') or 'Storyboard'} - Scene {index + 1}"
        vidu_s3.receive_handoff(
            owner,
            audio=audio,
            portrait=portrait,
            label=label,
            source_kind="storyboard",
            direction_brief=str(scene.get("prompt") or "").strip(),
            return_storyboard={"storyboard_id": storyboard_id, "scene_id": scene_id},
        )
        return {"ok": True, "url": "/avatar/"}

    if h3_pages is not None:
        @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/takes/{{take_id}}/edit-in-h3",
                  include_in_schema=False)
        @guarded
        def edit_take_in_h3(storyboard_id: str, scene_id: str, take_id: str, request: Request):
            if not gpu or is_cpu_only():
                raise H3Error(CPU_ONLY_MESSAGE)
            owner = owner_of(request)
            board, _, scene, take = editable_take(owner, storyboard_id, scene_id, take_id)
            h3_pages.start_storyboard_edit(
                owner, storyboard_id, scene_id, take["video"], size=sb.canvas(board["profile"]),
                duration=take.get("duration") or (take.get("inputs") or {}).get("seconds") or scene["seconds"],
                prefix_frames=int(take.get("prefix_frames") or 0),
                latent_upscale=bool(board["profile"].get("latent_upscale")),
            )
            return {"url": "/h3/"}

        @app.get(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/h3-edits", include_in_schema=False)
        @guarded
        def list_h3_edits(storyboard_id: str, scene_id: str, request: Request):
            owner = owner_of(request)
            board = handlers.service.load(owner, storyboard_id)
            index = handlers.service.scene_index(board, scene_id)
            if sb.is_media(board["scenes"][index]):
                raise H3Error("A scene from Media uses its Video input instead of extra takes.")
            results = h3_pages.storyboard_edit_results(owner, storyboard_id, scene_id)
            return {"videos": [{key: result[key] for key in ("id", "name", "url")} for result in results]}

        @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/h3-edits", include_in_schema=False)
        @guarded
        def add_h3_edit(storyboard_id: str, scene_id: str, request: Request, body: dict = Body(...)):
            owner = owner_of(request)
            require_idle(owner, storyboard_id, "adding a take")
            result = next((item for item in h3_pages.storyboard_edit_results(owner, storyboard_id, scene_id)
                           if item["id"] == body.get("result_id")), None)
            if result is None:
                raise H3Error("This H3 result isn't available for this scene. Reopen H3 edits to refresh the list.")
            board, take_id = handlers.service.add_manual_take(
                owner, storyboard_id, scene_id, result["path"], source_kind="h3_edit", source_name=result["name"],
                edit_result_id=result["id"], edit_prefix_frames=result["prefix_frames"],
            )
            return {**payload(owner, storyboard_id, board=board), "take_id": take_id}

    @app.get(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/takes/{{take_id}}/generation-settings",
             include_in_schema=False)
    @guarded
    def take_generation_settings(storyboard_id: str, scene_id: str, take_id: str, request: Request):
        board = handlers.service.load(owner_of(request), storyboard_id)
        scene = board["scenes"][handlers.service.scene_index(board, scene_id)]
        if take_id not in scene["takes"] or take_id not in board["takes"]:
            raise HTTPException(404, "Take not found in this scene.")
        snapshot = read_snapshot(board["takes"][take_id].get("video")) or {}
        settings = snapshot.get("settings")
        # Encode on the server so large integer seeds retain their exact digits.
        return {"settings": json.dumps(settings, ensure_ascii=False, indent=2)
                if isinstance(settings, dict) and settings else None}

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/takes/{{take_id}}/review", include_in_schema=False)
    @guarded
    def review_take(storyboard_id: str, scene_id: str, take_id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        writer = body.get("writer") if isinstance(body.get("writer"), dict) else {}
        reviewed = handlers.review_take(
            owner,
            storyboard_id,
            scene_id,
            take_id,
            advice=str(body.get("advice") or ""),
            model=str(body.get("model") or writer.get("gemini_prompt_model") or ""),
            gemini_api_key=str(body.get("gemini_api_key") or writer.get("gemini_api_key") or ""),
        )
        return {**payload(owner, storyboard_id), "llm_review": reviewed}

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/takes/{{take_id}}/score", include_in_schema=False)
    @guarded
    def score_take(storyboard_id: str, scene_id: str, take_id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        writer = body.get("writer") if isinstance(body.get("writer"), dict) else {}
        scored = handlers.score_take(
            owner,
            storyboard_id,
            scene_id,
            take_id,
            advice=str(body.get("advice") or ""),
            gemini_api_key=str(body.get("gemini_api_key") or writer.get("gemini_api_key") or ""),
        )
        return {**payload(owner, storyboard_id), "review": scored}

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/score-takes", include_in_schema=False)
    @guarded
    def score_scene_takes(storyboard_id: str, scene_id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        writer = body.get("writer") if isinstance(body.get("writer"), dict) else {}
        gemini_api_key = str(body.get("gemini_api_key") or writer.get("gemini_api_key") or "")
        result = handlers.score_scene_takes(owner, storyboard_id, scene_id, gemini_api_key=gemini_api_key)
        return {**payload(owner, storyboard_id), **result}

    @app.post(f"{api}/boards/{{storyboard_id}}/score-takes", include_in_schema=False)
    @guarded
    def score_board_takes(storyboard_id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        writer = body.get("writer") if isinstance(body.get("writer"), dict) else {}
        gemini_api_key = str(body.get("gemini_api_key") or writer.get("gemini_api_key") or "")
        result = handlers.score_board_in_use_takes(owner, storyboard_id, gemini_api_key=gemini_api_key)
        return {**payload(owner, storyboard_id), **result}

    @app.post(f"{api}/boards/{{storyboard_id}}/scenes/{{scene_id}}/rank-takes", include_in_schema=False)
    @guarded
    def rank_scene_takes(storyboard_id: str, scene_id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        board = handlers.service.load(owner, storyboard_id)
        index = handlers.service.scene_index(board, scene_id)
        scene = board["scenes"][index]
        if sb.is_media(scene):
            raise H3Error("Ranking applies to generated scenes, not Video from Media scenes.")
        requested_ids = body.get("take_ids") or list(scene.get("takes") or ())
        scene_take_set = set(scene.get("takes") or ())
        takes_map = board.get("takes") or {}
        valid_ids: list[str] = []
        valid_paths: list[Path] = []
        seen_ids: set[str] = set()
        for tid in requested_ids:
            stid = str(tid or "").strip()
            if not stid or stid in seen_ids or stid not in scene_take_set:
                continue
            video = (takes_map.get(stid) or {}).get("video")
            if video and Path(video).is_file():
                seen_ids.add(stid)
                valid_ids.append(stid)
                valid_paths.append(Path(video))
        if not valid_ids:
            raise H3Error("Generate or add at least one valid take in this scene to rank.")
        take_input, _ = take_review.storyboard_take_input(
            board, index, valid_ids[0], cast_dir=handlers.service.cast_dir(storyboard_id),
        )
        writer = body.get("writer") if isinstance(body.get("writer"), dict) else {}
        gemini_api_key = str(body.get("gemini_api_key") or writer.get("gemini_api_key") or "")
        with _llm_gemini.owner_context(owner):
            ranked = take_review.rank_takes_comparative(
                valid_paths,
                prompt=str(scene.get("prompt") or take_input.prompt or ""),
                references=list(take_input.references)[:4],
                api_key=gemini_api_key,
            )
        win_idx = int(ranked.get("winner_index") or 0)
        winner_tid = valid_ids[max(0, min(len(valid_ids) - 1, win_idx))]
        return {"ranking": {**ranked, "winner_take_id": winner_tid, "take_ids": valid_ids}}

    @app.post(f"{api}/boards/{{storyboard_id}}/audit-continuity", include_in_schema=False)
    @guarded
    def audit_continuity(storyboard_id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        board = handlers.service.load(owner, storyboard_id)
        takes_map = board.get("takes") or {}
        shot_entries: list[tuple[str, int, Path]] = []
        context_lines: list[str] = [f"Storyboard: {board.get('name') or storyboard_id}"]
        for idx, scene in enumerate(board.get("scenes") or ()):
            tid = scene.get("in_use")
            video = (takes_map.get(tid) or {}).get("video") if tid else None
            if video and Path(video).is_file():
                shot_entries.append((str(scene.get("id") or ""), idx + 1, Path(video)))
                title = str(scene.get("title") or "").strip()
                prompt = " ".join(str(scene.get("prompt") or "").split())[:140]
                context_lines.append(f"Shot {len(shot_entries)} (Scene {idx + 1}" + (f" - {title}" if title else "") + f"): {prompt}")
        writer = body.get("writer") if isinstance(body.get("writer"), dict) else {}
        gemini_api_key = str(body.get("gemini_api_key") or writer.get("gemini_api_key") or "")
        with _llm_gemini.owner_context(owner):
            audit = take_review.audit_storyboard_continuity(
                [p for _, _, p in shot_entries],
                scene_context="\n".join(context_lines),
                api_key=gemini_api_key,
            )
        pairs = list(audit.get("pairs") or [])
        for idx, pair in enumerate(pairs):
            if idx + 1 < len(shot_entries):
                pair["from_scene_id"] = shot_entries[idx][0]
                pair["to_scene_id"] = shot_entries[idx + 1][0]
        return {"continuity": audit}

    @app.post(f"{api}/boards/{{storyboard_id}}/versions", include_in_schema=False)
    @guarded
    def save_version(storyboard_id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        board, _ = handlers.service.save_version(owner, storyboard_id, body.get("label", ""))
        return payload(owner, storyboard_id, board=board)

    @app.post(f"{api}/boards/{{storyboard_id}}/versions/{{version_id}}/branch", include_in_schema=False)
    @guarded
    def branch(storyboard_id: str, version_id: str, request: Request):
        owner = owner_of(request)
        return payload(owner, handlers.service.branch(owner, storyboard_id, version_id))

    @app.post(f"{api}/boards/{{storyboard_id}}/versions/{{version_id}}/restore", include_in_schema=False)
    @guarded
    def restore_version(storyboard_id: str, version_id: str, request: Request):
        owner = owner_of(request)
        require_idle(owner, storyboard_id, "restoring a version")
        board = handlers.service.restore_version(owner, storyboard_id, version_id)
        return payload(owner, storyboard_id, board=board)

    @app.delete(f"{api}/boards/{{storyboard_id}}/versions/{{version_id}}", include_in_schema=False)
    @guarded
    def delete_version(storyboard_id: str, version_id: str, request: Request):
        owner = owner_of(request)
        require_idle(owner, storyboard_id, "deleting a version")
        board = handlers.service.delete_version(owner, storyboard_id, version_id)
        return payload(owner, storyboard_id, board=board)

    # Files -----------------------------------------------------------------
    def owned_file(request: Request, storyboard_id, path) -> Path:
        try:
            board = handlers.service.load(owner_of(request), storyboard_id)
            preview = handlers.service.preview_path(storyboard_id)
            allowed = referenced_paths(board) | {str(preview), str(preview.with_suffix(".vtt"))}
        except (H3Error, ValueError) as exc:
            raise HTTPException(status_code=404, detail="File not found") from exc
        file = Path(path)
        if path not in allowed or not file.is_file():
            raise HTTPException(status_code=404, detail="File not found")
        return file

    @app.get(f"{api}/boards/{{storyboard_id}}/file", include_in_schema=False)
    def storyboard_file(storyboard_id: str, path: str, request: Request):
        file = owned_file(request, storyboard_id, path)
        return file_response(
            file,
            request=request,
            media_type="text/vtt" if file.suffix == ".vtt" else None,
            version=file_version(file),
            unversioned_cache="private, max-age=3600",
        )

    @app.get(f"{api}/boards/{{storyboard_id}}/takes/{{take_id}}/subtitles.vtt", include_in_schema=False)
    def take_subtitles(storyboard_id: str, take_id: str, request: Request, translation: str = ""):
        try:
            board = handlers.service.load(owner_of(request), storyboard_id)
            take = board["takes"][take_id]
        except (H3Error, ValueError, KeyError) as exc:
            raise HTTPException(status_code=404, detail="Take not found") from exc
        lines = subtitles.take_lines(take)
        expected = str(take.get("subtitle_revision", 0))
        if translation:
            cached = subtitles.cached_translation(take, translation, lines)
            lines = subtitles.with_translation(lines, cached)
            expected = f"{expected}-{subtitles.translation_revision(cached)}" if cached else ""
        requested = request.query_params.get("v", "")
        cache = IMMUTABLE_MEDIA_CACHE if (expected and requested == expected) else REVALIDATE_MEDIA_CACHE
        return conditional_response(
            request,
            subtitles.subtitle_text(lines, web=True),
            media_type="text/vtt",
            cache_control=cache,
        )

    @app.get(f"{api}/boards/{{storyboard_id}}/takes/{{take_id}}/subtitles.json", include_in_schema=False)
    @guarded
    def read_take_subtitles(storyboard_id: str, take_id: str, request: Request, translation: str = ""):
        board = handlers.service.load(owner_of(request), storyboard_id)
        take = board["takes"].get(take_id)
        if take is None:
            raise H3Error("That take is no longer available in this storyboard.")
        lines = subtitles.take_lines(take)
        cached = subtitles.cached_translation(take, translation, lines) if translation and lines else None
        cues = [
            {
                "index": idx,
                "start": round(float(line["start"]), 3),
                "end": round(float(line["end"]), 3),
                "speaker": str(line.get("speaker") or ""),
                "text": line["text"],
                "translation": cached[idx] if cached and idx < len(cached) else "",
                "words": [
                    {"text": str(w.get("text", "")), "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3)}
                    for w in (line.get("words") or ())
                    if isinstance(w, dict) and "start" in w and "end" in w
                ],
            }
            for idx, line in enumerate(lines)
        ]
        return {
            "take_id": take_id,
            "source": subtitles.subtitle_source(take),
            "language": translation,
            "cues": cues,
            "error": take.get("subtitle_error"),
        }

    @app.put(f"{api}/boards/{{storyboard_id}}/takes/{{take_id}}/subtitles", include_in_schema=False)
    @guarded
    def save_take_subtitles(storyboard_id: str, take_id: str, request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        require_idle(owner, storyboard_id, "editing subtitles")
        cues = body.get("cues")
        language = str(body.get("language") or "").strip() or None
        if language is not None and language not in subtitles.TARGET_LANGUAGES:
            raise H3Error("Choose a valid subtitle translation language.")
        board = handlers.service.edit_take_subtitles(owner, storyboard_id, take_id, cues, language=language)
        return payload(owner, storyboard_id, board=board)

    @app.post(f"{api}/boards/{{storyboard_id}}/takes/{{take_id}}/subtitles/refine", include_in_schema=False)
    @guarded
    def refine_take_subtitles(storyboard_id: str, take_id: str, request: Request, body: dict = Body(default={})):
        from h3_app.subtitle_refiner import refine_subtitles

        owner = owner_of(request)
        require_idle(owner, storyboard_id, "refining subtitles")
        board = handlers.service.load(owner, storyboard_id)
        take = next(
            (t for scene in board.get("scenes", ()) for t in scene.get("takes", ()) if t.get("id") == take_id),
            None,
        )
        if take is None:
            raise H3Error("That take was not found.")
        language = str(body.get("language") or "").strip() or None
        if language is not None and language not in subtitles.TARGET_LANGUAGES:
            raise H3Error("Choose a valid subtitle translation language.")
        lines = subtitles.take_lines(take)
        translated = subtitles.cached_translation(take, language, lines) if language else None
        if translated is not None:
            lines = subtitles.with_translation(lines, translated)
        res = refine_subtitles(
            lines,
            target=str(body.get("target") or ("translation" if translated else "original")),
            preset=str(body.get("preset") or "natural"),
            instruction=str(body.get("instruction") or ""),
            target_language=language or "",
            allow_split=body.get("allow_split") if "allow_split" in body else None,
            backend=str(body.get("backend") or "llm"),
            model=str(body.get("model") or ""),
            gemini_api_key=str(body.get("gemini_api_key") or ""),
        )
        cues_payload = [
            {
                "start": float(ln["start"]),
                "end": float(ln["end"]),
                "speaker": str(ln.get("speaker") or ""),
                "text": str(ln.get("text") or ""),
                "translation": str(ln.get("translation") or ""),
                "words": ln.get("words") if isinstance(ln.get("words"), list) else [],
            }
            for ln in res.lines
        ]
        updated = handlers.service.edit_take_subtitles(owner, storyboard_id, take_id, cues_payload, language=language)
        return {
            **payload(owner, storyboard_id, board=updated),
            "refine_result": {
                "model": res.model,
                "target": res.target,
                "preset": res.preset,
                "changed_count": res.changed_count,
                "split_count": res.split_count,
            },
        }

    @app.delete(f"{api}/boards/{{storyboard_id}}/takes/{{take_id}}/subtitles", include_in_schema=False)
    @guarded
    def reset_take_subtitles(storyboard_id: str, take_id: str, request: Request):
        owner = owner_of(request)
        require_idle(owner, storyboard_id, "resetting subtitles")
        board = handlers.service.reset_take_subtitles(owner, storyboard_id, take_id)
        return payload(owner, storyboard_id, board=board)

    @app.get(f"{api}/boards/{{storyboard_id}}/subtitles.json", include_in_schema=False)
    @guarded
    def board_subtitles_json(storyboard_id: str, request: Request, translation: str = ""):
        board = handlers.service.load(owner_of(request), storyboard_id)
        captions = handlers.service.board_captions(board, translation_language=translation)
        cues = [
            {
                "index": idx,
                "start": round(float(line["start"]), 3),
                "end": round(float(line["end"]), 3),
                "speaker": str(line.get("speaker") or ""),
                "text": line["text"],
                "translation": str(line.get("translation") or ""),
                "words": [
                    {"text": str(w.get("text", "")), "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3)}
                    for w in (line.get("words") or ())
                    if isinstance(w, dict) and "start" in w and "end" in w
                ],
            }
            for idx, line in enumerate(captions)
        ]
        return {"cues": cues, "language": translation}

    @app.get(f"{api}/boards/{{storyboard_id}}/subtitles.{{ext}}", include_in_schema=False)
    def board_subtitles_download(storyboard_id: str, ext: str, request: Request,
                                 translation: str = "", layout: str = "bilingual",
                                 size: int = 100, karaoke: bool = True, backdrop: bool = True):
        if ext not in ("vtt", "srt", "ass"):
            raise HTTPException(status_code=404, detail="Unsupported subtitle format")
        if layout not in subtitles.SUBTITLE_LAYOUTS:
            layout = "bilingual"
        try:
            board = handlers.service.load(owner_of(request), storyboard_id)
        except (H3Error, ValueError, KeyError) as exc:
            raise HTTPException(status_code=404, detail="Storyboard not found") from exc
        captions = handlers.service.board_captions(board, translation_language=translation)
        if ext == "ass":
            width, height = sb.canvas(board["profile"])
            opts = subtitles.SubtitleExportOptions.from_request({
                "layout": layout, "size": size, "karaoke": karaoke, "backdrop": backdrop,
            })
            text = subtitles.render_ass(captions, width=width, height=height, options=opts)
            media_type = "text/plain; charset=utf-8"
        else:
            text = subtitles.subtitle_text(captions, web=(ext == "vtt"), layout=layout)
            media_type = "text/vtt" if ext == "vtt" else "application/x-subrip"
        stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in board["name"])[:60] or "storyboard"
        return Response(
            text,
            media_type=media_type,
            headers={
                "Cache-Control": "private, no-cache",
                "Content-Disposition": f'attachment; filename="{stem}.{ext}"',
            },
        )

    @app.post(f"{api}/boards/{{storyboard_id}}/subtitle-translations", include_in_schema=False)
    @guarded
    def translate_subtitles(storyboard_id: str, request: Request, body: dict = Body(...)):
        translation = subtitles.Translation.from_request(
            body, gpu_available=(gpu and not is_cpu_only()) or supports_local_gpu("dub_tools")
        )
        force = body.get("force", False)
        if not isinstance(force, bool):
            raise H3Error("Choose whether to regenerate the subtitle translation.")
        take_ids = body.get("take_ids")
        if not isinstance(take_ids, list) or not take_ids or any(not isinstance(item, str) for item in take_ids):
            raise H3Error("Choose takes with subtitles to translate.")
        owner = owner_of(request)
        service = handlers.service
        board = service.load(owner, storyboard_id)
        if any(take_id not in board["takes"] for take_id in take_ids):
            raise H3Error("A take is no longer available in this storyboard.")
        takes = [board["takes"][take_id] for take_id in dict.fromkeys(take_ids)]
        with _llm_gemini.owner_context(owner):
            translated = service.translate_subtitles(
                owner, storyboard_id, takes, translation, force=force,
                free_gpu=getattr(handlers.services, "free_gpu", None),
            )
        return {"tracks": {take_id: translation_track_url(storyboard_id, board["takes"][take_id], translation.language, texts)
                           for take_id, texts in translated.items()}}

    @app.get(f"{api}/boards/{{storyboard_id}}/thumb", include_in_schema=False)
    def storyboard_thumb(storyboard_id: str, path: str, request: Request):
        file = owned_file(request, storyboard_id, path)
        thumbnail = _image_thumbnail(file, handlers.service.runtime().gallery_thumbnails_dir)
        target = thumbnail or file
        return file_response(
            target,
            request=request,
            version=file_version(file),
            accepted_versions=(file_version(target),),
            unversioned_cache="private, max-age=86400",
        )

    # Long work -------------------------------------------------------------
    @app.get(f"{api}/boards/{{storyboard_id}}/run", include_in_schema=False)
    @guarded
    def read_run(storyboard_id: str, request: Request):
        return {"run": run_payload(owner_of(request), storyboard_id)}

    @app.post(f"{api}/boards/{{storyboard_id}}/generate", include_in_schema=False)
    @guarded
    def generate(storyboard_id: str, request: Request, body: dict = Body(...)):
        if is_cpu_only():
            raise H3Error(CPU_ONLY_MESSAGE)
        if not gpu:
            raise H3Error("Scenes are generated on the GPU endpoint.")
        owner = owner_of(request)
        action = body.get("action")
        if action not in (GENERATE_SCENE, GENERATE_WITH_H3_SETTINGS, GENERATE_REMAINING, SWITCH_AND_REGENERATE):
            raise H3Error("Unknown generation request.")
        board = handlers.service.load(owner, storyboard_id)
        scene_id = body.get("scene_id")
        selection = body.get("take_id")
        if action in (GENERATE_SCENE, GENERATE_WITH_H3_SETTINGS):
            index = handlers.service.scene_index(board, scene_id)
            sb.check_scene(board, index)
            if action == GENERATE_WITH_H3_SETTINGS:
                if sb.is_media(board["scenes"][index]):
                    raise H3Error("Choose a generated scene to use MiniMax H3 settings.")
                selection = handlers.current_h3_profile(owner)
        start_generation(owner, storyboard_id, action, session_of(request), scene_id, selection)
        return {"run": run_payload(owner, storyboard_id)}

    @app.post(f"{api}/boards/{{storyboard_id}}/subtitles", include_in_schema=False)
    @guarded
    def generate_subtitles(storyboard_id: str, request: Request, body: dict = Body(default={})):
        if not ((gpu and not is_cpu_only()) or supports_local_gpu("dub_tools")):
            if is_cpu_only():
                raise H3Error(CPU_ONLY_MESSAGE)
            raise H3Error("Audio subtitles are generated on the GPU endpoint.")
        owner = owner_of(request)
        board = handlers.service.load(owner, storyboard_id)
        force = bool(body.get("force", False)) if isinstance(body, dict) else False
        scene_id = body.get("scene_id") if isinstance(body, dict) else None
        take_id = body.get("take_id") if isinstance(body, dict) else None
        if scene_id is not None or take_id is not None:
            handlers.resolve_subtitle_targets(board, scene_id=scene_id, take_id=take_id)
        selection = {"force": force, "take_id": take_id} if take_id else force
        start_generation(owner, storyboard_id, GENERATE_SUBTITLES, session_of(request), scene_id, selection)
        return {"run": run_payload(owner, storyboard_id)}

    @app.post(f"{api}/boards/{{storyboard_id}}/interrupt", include_in_schema=False)
    @guarded
    def stop(storyboard_id: str, request: Request):
        owner = owner_of(request)
        run = active_board_run(storyboard_id)
        active = run if run is not None and run.kind in ("generate", "subtitles") else None
        # One owner can run several storyboards; only this one stops.
        message = interrupt_active_run(
            request, active, "storyboard", interrupt, idle="This storyboard isn't generating."
        )
        return {"message": message, "run": run_payload(owner, storyboard_id)}

    @app.post(f"{api}/boards/{{storyboard_id}}/stop-after-scene", include_in_schema=False)
    @guarded
    def stop_after_scene(storyboard_id: str, request: Request):
        owner = owner_of(request)
        run = active_board_run(storyboard_id)
        if run is None or run.kind != "generate":
            return {"message": "This storyboard isn't generating.", "run": run_payload(owner, storyboard_id)}
        handlers.request_stop_after_current(storyboard_id)
        return {
            "message": "Stopping after the current scene finishes.",
            "run": run_payload(owner, storyboard_id),
        }

    @app.post(f"{api}/boards/{{storyboard_id}}/join", include_in_schema=False)
    @guarded
    def join(storyboard_id: str, request: Request, body: dict = Body(default={})):
        owner = owner_of(request)
        include = bool(body.get("include_outdated", True))
        export = bool(body.get("export"))
        burn_subtitles = body.get("burn_subtitles", False)
        if not isinstance(burn_subtitles, bool):
            raise H3Error("Choose whether to burn subtitles into the export.")
        translation = (
            subtitles.Translation.from_request(
                body.get("translation"),
                gpu_available=(gpu and not is_cpu_only()) or supports_local_gpu("dub_tools"),
            )
            if export else None
        )
        subtitle_options = (
            subtitles.SubtitleExportOptions.from_request(body.get("subtitle_options"))
            if export and body.get("subtitle_options") is not None else None
        )
        start_join(
            owner, storyboard_id, include, export,
            burn_subtitles=burn_subtitles, translation=translation, subtitle_options=subtitle_options,
        )
        return {"run": run_payload(owner, storyboard_id)}

    # Auto render -----------------------------------------------------------
    @app.get(f"{api}/auto", include_in_schema=False)
    @guarded
    def read_auto(request: Request, boards: bool = True):
        """The queue, and with ``boards`` what each storyboard has left to render."""
        owner = owner_of(request)
        if not boards:
            return {"auto": auto_payload(owner)}
        summaries = []
        for board_id, board_name, board in handlers.service.list_with_payloads(owner):
            try:
                readiness = sb.model.scene_readiness(board)
            except (H3Error, ValueError, KeyError):
                continue
            summaries.append({"id": board_id, "name": board_name, "scenes": len(readiness),
                              "pending": len(readiness) - readiness.count(sb.DONE),
                              "runnable": readiness.count(sb.model.READY) + readiness.count(sb.model.WAITING),
                              "needs_input": [i for i, status in enumerate(readiness, 1) if status == sb.model.NEEDS_INPUT]})
        return {"auto": auto_payload(owner), "boards": summaries}

    @app.post(f"{api}/auto", include_in_schema=False)
    @guarded
    def start_auto(request: Request, body: dict = Body(...)):
        if is_cpu_only():
            raise H3Error(CPU_ONLY_MESSAGE)
        if not gpu:
            raise H3Error("Scenes are generated on the GPU endpoint.")
        owner = owner_of(request)
        ids = body.get("ids")
        if not isinstance(ids, list):
            raise H3Error("Select at least one storyboard to render.")
        autos.start(
            owner, ids, session_of(request),
            burn_subtitles=bool(body.get("burn_subtitles", False)),
            export_translation=bool(body.get("export_translation", False)),
            translation_model=str(body.get("translation_model") or ""),
            qc_retry=bool(body.get("qc_retry", False)),
        )
        return {"auto": auto_payload(owner)}

    @app.post(f"{api}/auto/stop", include_in_schema=False)
    @guarded
    def stop_auto(request: Request):
        owner = owner_of(request)
        message = autos.stop(owner, session_of(request))
        return {"message": message, "auto": auto_payload(owner)}

    @app.post(f"{api}/auto/resume", include_in_schema=False)
    @guarded
    def resume_auto(request: Request):
        if is_cpu_only():
            raise H3Error(CPU_ONLY_MESSAGE)
        if not gpu:
            raise H3Error("Scenes are generated on the GPU endpoint.")
        owner = owner_of(request)
        autos.resume(owner, session_of(request))
        return {"auto": auto_payload(owner)}
