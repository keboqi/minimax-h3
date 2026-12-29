"""The Dubbing standalone page (`/dubbing/`) and its JSON REST API."""

from __future__ import annotations

from h3_app.llm import gemini as _llm_gemini

from dataclasses import dataclass, field
import json
from pathlib import Path
import shutil
from threading import RLock
import time
from typing import Any, Callable
import uuid

from fastapi import Body, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import Response

from h3_app.audio import speakers as voice_library
from h3_app.audio.pcm import encode_wav
from h3_app.catalog import DEFAULT_GEMINI_PROMPT_MODEL, GEMINI_PROMPT_MODELS
from h3_app.dubbing import (
    diarization,
    gemini_transcribe,
    mai_transcribe,
    moss,
    nemotron,
    pipeline,
    projects,
    review_checks,
    segments as segment_tools,
    session as sessions,
    shares,
)
from h3_app.errors import H3Error
from h3_gpu import runtime_capabilities, supports_local_assist

from ..job_bindings import owned_generation
from ..page_fields import global_llm_summary
from ..page_routes import (
    IMMUTABLE_MEDIA_CACHE,
    REVALIDATE_MEDIA_CACHE,
    SKIP,
    PageRun,
    conditional_response,
    file_response,
    file_version,
    found,
    install_static_page,
    not_found,
    owner_of,
    run_job,
    session_of,
    value,
)
from ..page_runs import Runs, guarded
from ..player_fullscreen import PLAYER_FULLSCREEN_CSS
from . import presenters
from .handlers import DubbingHandlers, _clean_origin
from .page_lipsync import install_lipsync_routes
from .page_payloads import (
    ANALYZE,
    API,
    AUTO,
    BUSY,
    DEFAULT_SEPARATOR,
    DUB,
    EXPORT,
    FAMILIES,
    LINES,
    LIP_SYNC,
    LIP_SYNC_DETECT,
    PROJECT_KEYS,
    ROUTE,
    SOURCE_KEY,
    STATIC,
    STATIC_TYPES,
    STUDIO_ONLY,
    TIMINGS,
    TRANSCRIPTIONS,
    UPLOAD_DAYS,
    UPLOAD_SUFFIXES,
    WORDS,
    DubRun,
    _error,
    _plain,
    _status,
    lines_payload,
    plan_steps,
    readiness_payload,
    result_payload,
    source_info,
)
from .page_runs import install_dub_run_routes
from .player import PLAYER_JS, player_html
from .share import share_path


@dataclass
class DubPageContext:
    handlers: DubbingHandlers
    gpu: bool
    lip_sync_available: bool
    interrupt: Any
    h3_values: Callable[[str], Any] | None
    admission_lock: RLock
    runs: dict[str, Runs] = field(default_factory=dict)
    batches: Any = None
    active_runs: Callable[[str], list] | None = None
    lip_sync_busy: Callable[[Any], bool] | None = None
    runtime: Callable[[], Any] | None = None
    checked_source: Callable[[Any], str | None] | None = None
    load: Callable[[Any], sessions.Session] | None = None
    payload: Callable[..., dict] | None = None
    start: Callable[..., dict] | None = None
    reader: Callable[..., Callable] | None = None
    latest_result: Callable[[str], Any] | None = None


def install_dubbing_page(
    app: FastAPI,
    handlers: DubbingHandlers,
    *,
    gpu: bool = True,
    interrupt=None,
    h3_values: Callable[[str], Any] | None = None,
) -> None:
    """Serve the page at ``/dubbing/`` and its API under ``/dubbing/api``."""
    admission_lock = RLock()
    lip_sync_available = bool(gpu and handlers.services.generation_services is not None)
    ctx = DubPageContext(
        handlers=handlers,
        gpu=gpu,
        lip_sync_available=lip_sync_available,
        interrupt=interrupt,
        h3_values=h3_values,
        admission_lock=admission_lock,
    )

    def active_runs(owner):
        return [item for collection in runs.values() for item in collection.items.values()
                if item.owner == owner and item.finished_at is None]

    def lip_sync_busy(video):
        # The plan and rendered output belong to the dub, including when reopened in another session.
        return any(item.finished_at is None and item.dub_video == video
                   for kind in (LIP_SYNC_DETECT, LIP_SYNC) for item in runs[kind].items.values())

    def blocked(run):
        if run.kind in (LIP_SYNC, LIP_SYNC_DETECT) and lip_sync_busy(run.dub_video):
            return "Wait for the current lip-sync operation to finish."
        if run.kind == AUTO:
            if any(item.kind != AUTO for item in active_runs(run.owner)):
                return "Wait for the current dubbing action before starting Auto mode."
        elif runs[AUTO].active(run.owner, SOURCE_KEY):
            return "Auto mode is running. Stop it before starting another action."
        if not run.batch and ctx.batches is not None and ctx.batches.active(run.owner):
            return "A batch is running. Stop it before starting another action."

    runs = {kind: Runs(busy=message, lock=admission_lock, blocked=blocked) for kind, message in BUSY.items()}

    def runtime():
        return handlers._runtime()

    def uploads() -> Path:
        folder = sessions.sessions_dir(runtime()).parent / "dubbing-uploads"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def prune_uploads() -> None:
        """Uploads are copied into a session or project when used; ones untouched for 14 days go."""
        cutoff = time.time() - UPLOAD_DAYS * 86400
        for entry in uploads().iterdir():
            try:
                if entry.is_dir() and entry.stat().st_mtime < cutoff:
                    shutil.rmtree(entry, ignore_errors=True)
            except OSError:
                continue

    def media() -> list[dict]:
        found = []
        for mode in ("Video", "Audio"):
            try:
                paths = handlers.services.list_media(mode)
            except Exception:
                paths = []
            for path in paths[:200]:
                resolved = Path(path).resolve()
                try:
                    file_size = resolved.stat().st_size
                except OSError:
                    file_size = None
                found.append({
                    "label": f"{mode} · {resolved.name}",
                    "path": str(resolved),
                    "name": resolved.name,
                    "kind": mode,
                    "size": file_size,
                })
        return found

    _EXCLUDED_MEDIA_DIRS = frozenset({
        ".processing", ".virtual-hosts", ".remake", ".gallery_thumbnails",
        ".gallery-thumbnails", ".h3-workspace", ".dub-player", ".storyboard",
        ".soundstage", ".layer-staging",
    })

    def _is_managed_media_file(chosen: Path) -> bool:
        if chosen.suffix.lower() not in UPLOAD_SUFFIXES:
            return False
        rt = runtime()
        thumb_root = getattr(rt, "gallery_thumbnails_dir", None)
        resolved_thumb = thumb_root.resolve() if thumb_root is not None else None
        for attr in ("output_dir", "outputs_dir"):
            root = getattr(rt, attr, None)
            if root is None:
                continue
            try:
                resolved_root = Path(root).resolve()
            except OSError:
                continue
            if not chosen.is_relative_to(resolved_root):
                continue
            if resolved_thumb is not None and chosen.is_relative_to(resolved_thumb):
                return False
            rel_parts = chosen.relative_to(resolved_root).parts[:-1]
            if any(part in _EXCLUDED_MEDIA_DIRS for part in rel_parts):
                return False
            return True
        return False

    def _in_listed_media(chosen: Path) -> bool:
        target = str(chosen)
        for mode in ("Video", "Audio"):
            try:
                paths = handlers.services.list_media(mode)
            except Exception:
                continue
            for path in paths[:200]:
                try:
                    if str(Path(path).resolve()) == target:
                        return True
                except OSError:
                    continue
        return False

    def checked_source(path) -> str | None:
        """A source the page may use: an upload, a Media file or a session's own copy; never any other path."""
        if not path:
            return None
        chosen = Path(str(path)).resolve()
        allowed = (uploads().resolve(), sessions.sessions_dir(runtime()).resolve())
        if chosen.is_file() and (
            any(chosen.is_relative_to(root) for root in allowed)
            or _is_managed_media_file(chosen)
            or _in_listed_media(chosen)
        ):
            return str(chosen)
        raise H3Error("Pick the source again: that file is no longer available.")

    def load(session_id) -> sessions.Session:
        if not session_id:
            raise H3Error("Analyze a source first.")
        return sessions.load(runtime(), str(session_id))

    def origin(request: Request) -> str:
        host = request.headers.get("x-forwarded-host") or request.headers.get("host")
        return _clean_origin(request.headers.get("x-forwarded-proto"), host, request.url.scheme)

    def share_url(request: Request, session: sessions.Session) -> str | None:
        output = session.data.get("last_output")
        token = shares.find(runtime(), output) if output and not gpu else None
        return origin(request) + share_path(token) if token else None

    def payload(request: Request, session: sessions.Session, *, include_player: bool = True) -> dict:
        voice_choices = handlers._voice_choices()
        speakers = None
        if pipeline.speaker_settings_available(session):
            cards = presenters.speakers_value(session, voice_choices, plain_text=True)
            speakers = {"cards": cards["speakers"], "voices": cards["voices"]}
        data = session.data
        source = source_info(session.path("source"))
        if source and data.get("name"):
            # A session keeps its copy as "source.<ext>"; show the name it was analyzed under.
            source["name"] = str(data["name"]) + Path(source["name"]).suffix
        board, readiness = presenters.board_and_readiness(session, plain_text=True)
        return {"id": session.id, "name": data.get("name") or "", "target_language": data.get("target_language") or "",
                "source_language": data.get("source_language") or "", "spoken": pipeline.spoken_language(session),
                "same": pipeline.same_language(session), "rewrite": bool(data.get("rewrite")),
                "rewrite_style": data.get("rewrite_style") or "", "pipeline": data.get("pipeline") or "",
                "voice_default": pipeline.default_voice_mode(
                    data.get("pipeline"),
                    diarized=pipeline.session_has_diarization(session),
                ),
                "voice_modes": [mode for mode in pipeline.VOICE_MODES
                                if mode != pipeline.VOICE_OVERLAP or pipeline.overlap_references_available(session)],
                "voices": [[str(label), str(key)] for label, key in voice_choices if key],
                "source": source, "board": board,
                "speakers": speakers, "readiness": readiness,
                "result": result_payload(session, include_player=include_player),
                "share": share_url(request, session), "label": pipeline.dub_label(session)}

    def session_answer(request: Request, session_id, *, include_player: bool = True,
                       loaded: sessions.Session | None = None, **extra) -> dict:
        session = loaded if loaded is not None else load(session_id)
        return {"session": payload(request, session, include_player=include_player), **extra}

    # The page --------------------------------------------------------------
    @app.get(f"{ROUTE}/player.js", include_in_schema=False)
    def player_script():
        """The result player's script, shared with the share page, as a module the page calls."""
        return Response("export function bindPlayers(element) {\n" + PLAYER_JS + "\n}\n",
                        media_type="application/javascript", headers={"Cache-Control": "no-cache"})

    @app.get(f"{ROUTE}/app.css", include_in_schema=False)
    def dubbing_styles():
        return Response((STATIC / "app.css").read_text(encoding="utf-8") + PLAYER_FULLSCREEN_CSS,
                        media_type="text/css", headers={"Cache-Control": "no-cache"})

    install_static_page(app, ROUTE, STATIC, STATIC_TYPES)

    def _gemini_transcribe_status(owner: str) -> dict[str, Any]:
        with _llm_gemini.owner_context(owner):
            return gemini_transcribe.tier_status()

    @app.get(f"{API}/boot", include_in_schema=False)
    @guarded
    def boot(request: Request):
        owner = owner_of(request)
        caps = runtime_capabilities()
        local_tools = bool(gpu or supports_local_assist("dub_tools"))
        local_cohere = bool(gpu or supports_local_assist("cohere_transcribe"))
        local_diar = bool(gpu or supports_local_assist("diarization"))
        local_moss = bool(gpu or supports_local_assist("moss_asr"))
        local_nemotron = bool((gpu or supports_local_assist("nemotron_asr")) and nemotron.supported())

        def pipeline_enabled(key: str) -> bool:
            if key in pipeline.CLOUD_PIPELINES:
                return True
            if key == pipeline.PIPELINE_LOCAL:
                return local_tools
            if key == pipeline.PIPELINE_COHERE:
                return local_cohere
            if key == pipeline.PIPELINE_MOSS:
                return local_moss
            if key == pipeline.PIPELINE_NEMOTRON:
                return local_nemotron
            return bool(gpu)

        return {
            "gpu": gpu, "same": pipeline.SAME_LANGUAGE, "lip_sync": lip_sync_available,
            "local_tools": local_tools, "diarization": local_diar, "cohere": local_cohere, "moss": local_moss, "align": local_tools,
            "capabilities": caps,
            "reload_volume": getattr(request.app.state, "dubbing_volume_reload", False),
            "source_languages": list(pipeline.SOURCE_LANGUAGES), "target_languages": list(pipeline.TARGET_LANGUAGES),
            "styles": list(pipeline.TRANSLATION_STYLES), "default_style": pipeline.DEFAULT_STYLE,
            "rewrite_styles": list(pipeline.REWRITE_STYLES), "default_rewrite_style": pipeline.DEFAULT_REWRITE_STYLE,
            "pipelines": [{"key": key, "label": label, "desc": desc, "cloud": key in pipeline.CLOUD_PIPELINES}
                          for key, label, desc in TRANSCRIPTIONS
                          if pipeline_enabled(key)],
            "default_pipeline": pipeline.DEFAULT_TRANSCRIPTION if pipeline_enabled(pipeline.DEFAULT_TRANSCRIPTION) else None,
            "moss_pipeline": pipeline.PIPELINE_MOSS,
            "cohere_pipeline": pipeline.PIPELINE_COHERE,
            "diarization_pipelines": [pipeline.PIPELINE_LOCAL, pipeline.PIPELINE_COHERE],
            "diarization_backends": [
                {"key": diarization.BACKEND_NEMOTRON, "label": "Nemotron 3 Diarization (open · up to 8 speakers)"},
            ],
            "default_diarization_backend": diarization.DEFAULT_BACKEND,
            "voice_groups": voice_library.list_groups(runtime()),
            "cohere_transcript_modes": [
                {"key": "verbatim", "label": "Verbatim (keeps fillers & repetitions)"},
                {"key": "clean", "label": "Clean (removes fillers)"},
            ],
            "default_cohere_transcript_mode": "verbatim",
            "mai_pipeline": pipeline.PIPELINE_MAI,
            "mai_configured": mai_transcribe.available(),
            "gemini_transcribe_pipeline": pipeline.PIPELINE_GEMINI_TRANSCRIBE,
            "gemini_transcribe": _gemini_transcribe_status(owner),
            "moss_backends": [{"key": key, "label": moss.BACKEND_LABELS[key]}
                              for key in moss.backends()],
            "moss_models": [{"key": key, "label": model.label} for key, model in moss.MODELS.items()],
            "default_moss_model": moss.DEFAULT_MODEL,
            "translators": [{"key": pipeline.TRANSLATOR_HYMT, "label": "Hy-MT2 1.8B"},
                            {"key": pipeline.TRANSLATOR_GEMINI, "label": "Global LLM (System)"}],
            "separators": list(pipeline.SEPARATOR_MODELS), "default_separator": DEFAULT_SEPARATOR,
            "gemini_models": list(GEMINI_PROMPT_MODELS), "default_gemini_model": DEFAULT_GEMINI_PROMPT_MODEL,
            "global_llm": global_llm_summary(owner),
            "voice_modes": list(pipeline.VOICE_MODES), "presets": list(pipeline.VOICE_PRESETS),
            "tts_engines": [
                {"key": "drama3", "label": "Drama 3"},
                {"key": "s2_pro", "label": "S2 Pro"},
                {"key": "zonos3_small", "label": "ZONOS3-Small"},
            ],
            "default_tts_engine": pipeline.DEFAULT_TTS_ENGINE,
            "enhance_targets": [
                {"key": "drama3", "label": "Drama 3 / ZONOS3-Small"},
            ],
            "default_enhance_target": "drama3",
            "timings": [{"key": key, "label": label, "desc": desc} for key, label, desc in TIMINGS],
            "projects": projects.names(runtime()), "project_keys": PROJECT_KEYS,
        }

    # Sources ---------------------------------------------------------------
    @app.get(f"{API}/media", include_in_schema=False)
    @guarded
    def list_media(request: Request):
        owner_of(request)
        return {"media": media()}

    @app.get(f"{API}/recent", include_in_schema=False)
    @guarded
    def recent(request: Request):
        owner_of(request)
        return {"sessions": [{**item, "name": _plain(item["name"]), "detail": _plain(item["detail"]),
                              "when": _plain(item["when"])}
                             for item in presenters.recent_value(runtime())["sessions"]]}

    @app.post(f"{API}/upload", include_in_schema=False)
    @guarded
    def upload(request: Request, file: UploadFile = File(...)):
        owner_of(request)
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in UPLOAD_SUFFIXES:
            raise H3Error(f"{file.filename} isn't a video or audio file.")
        prune_uploads()
        folder = uploads() / uuid.uuid4().hex
        folder.mkdir()
        path = folder / Path(file.filename).name
        with path.open("wb") as handle:
            shutil.copyfileobj(file.file, handle)
        return {"source": source_info(path)}

    @app.get(f"{API}/source", include_in_schema=False)
    @guarded
    def source_details(path: str, request: Request):
        owner_of(request)
        return {"source": source_info(checked_source(path))}

    # Projects and sessions -------------------------------------------------
    @app.get(f"{API}/projects", include_in_schema=False)
    @guarded
    def project_names(request: Request):
        owner_of(request)
        return {"projects": projects.names(runtime())}

    @app.post(f"{API}/project/load", include_in_schema=False)
    @guarded
    def load_project(request: Request, body: dict = Body(...)):
        owner_of(request)
        name = str(body.get("name") or "")
        data, session = projects.load(runtime(), name)
        return {"project": {"name": name, "session": session.id}, "settings": data["settings"],
                "session": payload(request, session, include_player=body.get("include_player") is not False)}

    @app.post(f"{API}/project/save", include_in_schema=False)
    @guarded
    def save_project(request: Request, body: dict = Body(...)):
        owner_of(request)
        name = str(body.get("name") or "").strip()
        settings = {key: value for key, value in (body.get("settings") or {}).items() if key in PROJECT_KEYS}
        session = projects.save(runtime(), name, body.get("session") or None,
                                checked_source(body.get("source")), settings,
                                expected_session=body.get("expected_session"))
        return {"project": {"name": name, "session": session.id}, "projects": projects.names(runtime()),
                "settings": settings,
                "session": payload(request, session)}

    @app.patch(f"{API}/project/settings", include_in_schema=False)
    @guarded
    def save_project_settings(request: Request, body: dict = Body(...)):
        owner_of(request)
        name = str(body.get("name") or "").strip()
        settings = {key: value for key, value in (body.get("settings") or {}).items() if key in PROJECT_KEYS}
        project, saved = projects.save_settings(runtime(), name, settings,
                                                expected_session=body.get("expected_session"))
        return {"project": project, "settings": saved}

    @app.post(f"{API}/project/rename", include_in_schema=False)
    @guarded
    def rename_project(request: Request, body: dict = Body(...)):
        owner_of(request)
        old_name = str(body.get("old_name") or "").strip()
        new_name = projects.rename(runtime(), old_name, str(body.get("name") or "").strip())
        data, session = projects.load(runtime(), new_name)
        return {"project": {"name": new_name, "session": session.id}, "projects": projects.names(runtime()),
                "settings": data["settings"]}

    @app.post(f"{API}/project/delete", include_in_schema=False)
    @guarded
    def delete_project(request: Request, body: dict = Body(...)):
        owner_of(request)
        name = str(body.get("name") or "").strip()
        projects.delete(runtime(), name)
        return {"projects": projects.names(runtime())}

    @app.get(f"{API}/session", include_in_schema=False)
    @guarded
    def read_session(id: str, request: Request, include_player: bool = True):
        owner_of(request)
        return session_answer(request, id, include_player=include_player)

    # Lines -----------------------------------------------------------------
    def edited(request, session_id, answer, *, status_index, board_index=0):
        status = _status(answer[status_index])
        problem = _error(status)
        if problem:
            raise H3Error(problem)
        board = value(answer[board_index])
        focus = board.get("focus") if isinstance(board, dict) else None
        return session_answer(request, session_id, include_player=False, focus=focus, status=status)

    def edited_fast(
        request: Request,
        session: sessions.Session | None,
        focus: int | None,
        status: str,
        meta: dict,
        *,
        lite: bool = False,
        allow_single: bool = False,
        extra: dict | None = None,
    ) -> dict:
        problem = _error(status)
        if problem:
            raise H3Error(problem)
        if session is None:
            raise H3Error(status or "Analyze a source first.")
        tail = extra or {}
        if not lite:
            return session_answer(request, session.id, include_player=False, loaded=session,
                                  focus=focus, status=status, **tail)
        new_speakers = meta.get("new_speakers") or []
        prev_speakers = meta.get("prev_speakers") or []
        speakers_changed = bool(meta.get("speaker_changed")) or new_speakers != prev_speakers
        if (
            allow_single
            and focus is not None
            and meta.get("old_index") == focus
            and len(session.segments) == meta.get("prev_count")
            and not speakers_changed
        ):
            item = presenters.single_line_item(session, focus, speaker_order=new_speakers)
            duration = float(session.data.get("duration") or 0.0)
            max_end = max([duration] + [line["end"] for line in session.segments])
            return {
                "lite": True,
                "patch": "line",
                "index": focus,
                "focus": focus,
                "rev": presenters.lines_revision(session.segments),
                "duration": max_end,
                "line": item,
                "status": status,
                **tail,
            }
        board, readiness = presenters.board_and_readiness(session, plain_text=True)
        resp: dict[str, Any] = {
            "lite": True,
            "patch": "board",
            "focus": focus,
            "board": board,
            "readiness": readiness,
            "status": status,
            **tail,
        }
        if speakers_changed and pipeline.speaker_settings_available(session):
            cards = presenters.speakers_value(session, handlers._voice_choices(), plain_text=True)
            resp["speakers"] = {"cards": cards["speakers"], "voices": cards["voices"]}
        return resp

    @app.patch(f"{API}/line", include_in_schema=False)
    @guarded
    def save_line(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id, key = body.get("session"), body.get("key") or {}
        board = {"session": session_id, "focus": key.get("index")}
        extra_kwargs: dict[str, Any] = {}
        if "voice" in body:
            extra_kwargs["voice"] = body.get("voice")
        session, focus, status, meta = handlers.save_focused(
            session_id, key, board, body.get("start"), body.get("end"),
            body.get("speaker"), body.get("original"), body.get("translation"),
            bool(body.get("dub", True)),
            drama3_text=body.get("drama3_text"),
            _fast=True,
            **extra_kwargs,
        )
        return edited_fast(request, session, focus, status, meta,
                           lite=bool(body.get("lite")), allow_single=True)

    @app.post(f"{API}/line/voice-upload", include_in_schema=False)
    @guarded
    def upload_line_voice(
        request: Request,
        file: UploadFile = File(...),
        session: str = Form(...),
        key: str = Form(...),
        transcript: str = Form(""),
        lite: str = Form("true"),
    ):
        owner_of(request)
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in segment_tools.LINE_VOICE_AUDIO_SUFFIXES:
            raise H3Error("Upload a WAV, FLAC, MP3, OGG, M4A, AAC, Opus or WebM audio clip.")
        try:
            parsed_key = json.loads(key)
        except ValueError as exc:
            raise H3Error("Invalid line reference.") from exc
        if not isinstance(parsed_key, dict):
            raise H3Error("Invalid line reference.")
        loaded = load(session)
        voice_dir = loaded.root / segment_tools.LINE_VOICE_DIR
        voice_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{uuid.uuid4().hex[:16]}{suffix}"
        target = voice_dir / filename
        max_bytes = 50 * 1024 * 1024
        written = 0
        try:
            with target.open("wb") as handle:
                while True:
                    chunk = file.file.read(1 << 20)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise H3Error("Voice clip exceeds the 50 MB limit.")
                    handle.write(chunk)
            if written == 0:
                raise H3Error("The uploaded audio clip is empty.")
            rel = f"{segment_tools.LINE_VOICE_DIR}/{filename}"
            display_name = Path(file.filename or filename).name
            voice_spec = {
                "kind": "upload",
                "file": rel,
                "name": display_name,
                "transcript": str(transcript or "").strip(),
            }
            updated, focus, status, meta = handlers.set_line_voice(session, parsed_key, voice_spec, _fast=True)
            return edited_fast(
                request, updated, focus, status, meta,
                lite=str(lite).strip().lower() not in {"", "0", "false", "no"},
                allow_single=True,
            )
        except Exception:
            target.unlink(missing_ok=True)
            raise

    @app.post(f"{API}/line/dub", include_in_schema=False)
    @guarded
    def switch_dub(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id, line = body.get("session"), body.get("line")
        board = {"session": session_id, "rev": body.get("rev"), "focus": line, "changed": {"line": line, "dub": bool(body.get("dub"))}}
        session, focus, status, meta = handlers.toggle_dub(session_id, board, _fast=True)
        return edited_fast(request, session, focus, status, meta,
                           lite=bool(body.get("lite")), allow_single=True)

    @app.post(f"{API}/line/add", include_in_schema=False)
    @guarded
    def add_line(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id = body.get("session")
        board = {"session": session_id, "rev": body.get("rev"), "focus": body.get("focus")}
        custom = body.get("line") if isinstance(body.get("line"), dict) else None
        session, focus, status, meta = handlers.add_line(session_id, board, _fast=True, custom=custom)
        return edited_fast(request, session, focus, status, meta, lite=bool(body.get("lite")))

    @app.post(f"{API}/line/delete", include_in_schema=False)
    @guarded
    def delete_line(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id = body.get("session")
        board = {"session": session_id, "rev": body.get("rev"), "focus": body.get("focus")}
        session, focus, status, meta = handlers.delete_line(session_id, board, _fast=True)
        return edited_fast(request, session, focus, status, meta, lite=bool(body.get("lite")))

    @app.post(f"{API}/line/merge", include_in_schema=False)
    @guarded
    def merge_lines(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id = body.get("session")
        picked = body.get("picked") or []
        board = {"session": session_id, "rev": body.get("rev"), "focus": min(picked) if picked and all(isinstance(n, int) for n in picked)
                 else None}
        session, focus, status, meta = handlers.merge_lines(
            session_id, board, picked, relabel=bool(body.get("relabel", False)), _fast=True,
        )
        return edited_fast(request, session, focus, status, meta, lite=bool(body.get("lite")))

    @app.post(f"{API}/line/merge-groups", include_in_schema=False)
    @guarded
    def merge_groups(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id = body.get("session")
        groups = body.get("groups") or []
        board = {"session": session_id, "rev": body.get("rev"), "focus": None}
        session, focus, status, meta = handlers.merge_groups(
            session_id, board, groups, relabel=bool(body.get("relabel")), _fast=True,
        )
        return edited_fast(request, session, focus, status, meta, lite=bool(body.get("lite")))

    @app.post(f"{API}/line/split", include_in_schema=False)
    @guarded
    def split_line_route(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id = body.get("session")
        board = {"session": session_id, "rev": body.get("rev"), "focus": body.get("focus")}
        t_split = body.get("translation_split")
        o_split = body.get("original_split")
        session, focus, status, meta = handlers.split_line(
            session_id, board,
            translation_split=t_split if isinstance(t_split, int) and not isinstance(t_split, bool) else None,
            original_split=o_split if isinstance(o_split, int) and not isinstance(o_split, bool) else None,
            _fast=True,
        )
        return edited_fast(request, session, focus, status, meta, lite=bool(body.get("lite")))

    @app.post(f"{API}/lines/restore", include_in_schema=False)
    @guarded
    def restore_lines_route(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id = body.get("session")
        board = {"session": session_id, "rev": body.get("rev"), "focus": body.get("focus")}
        session, focus, status, meta = handlers.restore_lines(session_id, board, body.get("segments") or [], _fast=True)
        return edited_fast(request, session, focus, status, meta, lite=bool(body.get("lite")))

    @app.post(f"{API}/lines/assign-speaker", include_in_schema=False)
    @guarded
    def assign_speaker_route(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id = body.get("session")
        picked = body.get("picked") or []
        board = {"session": session_id, "rev": body.get("rev"), "focus": body.get("focus")}
        session, focus, status, meta = handlers.assign_speaker_lines(
            session_id, board, picked, body.get("speaker"), _fast=True,
        )
        return edited_fast(request, session, focus, status, meta, lite=bool(body.get("lite")))

    @app.post(f"{API}/speaker/rename", include_in_schema=False)
    @guarded
    def rename_speaker_route(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id = body.get("session")
        board = {"session": session_id, "rev": body.get("rev"), "focus": body.get("focus")}
        session, focus, status, meta = handlers.rename_speaker_global(
            session_id, board, str(body.get("from_speaker") or ""), str(body.get("to_speaker") or ""), _fast=True,
        )
        return edited_fast(request, session, focus, status, meta, lite=bool(body.get("lite")))

    @app.post(f"{API}/lines/replace", include_in_schema=False)
    @guarded
    def replace_lines_route(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id = body.get("session")
        board = {"session": session_id, "rev": body.get("rev"), "focus": body.get("focus")}
        picked = body.get("picked") if body.get("picked_only") else None
        session, focus, status, meta = handlers.replace_in_lines(
            session_id,
            board,
            str(body.get("find") or ""),
            str(body.get("replace") if body.get("replace") is not None else ""),
            field=str(body.get("field") or "translation"),
            case_sensitive=bool(body.get("case_sensitive", False)),
            picked=picked,
            _fast=True,
        )
        return edited_fast(request, session, focus, status, meta, lite=bool(body.get("lite")))

    @app.get(f"{API}/lines/export", include_in_schema=False)
    @guarded
    def export_lines_route(session: str, request: Request, format: str = "srt_translation"):
        import re as _re

        owner_of(request)
        loaded = load(session)
        if not loaded.segments:
            raise H3Error("No lines to export yet.")
        stem = _re.sub(r"[^\w\-]+", "_", str(loaded.data.get("name") or "dub_lines")).strip("_")[:60] or "dub_lines"
        fmt = str(format or "srt_translation").strip().lower()
        if fmt == "csv":
            content = segment_tools.to_csv_text(loaded.segments)
            filename = f"{stem}.csv"
            media_type = "text/csv; charset=utf-8"
        elif fmt == "srt_source":
            content = segment_tools.to_srt(loaded.segments, "source")
            filename = f"{stem}.original.srt"
            media_type = "application/x-subrip; charset=utf-8"
        elif fmt == "srt_bilingual":
            content = segment_tools.to_bilingual_srt(loaded.segments)
            filename = f"{stem}.bilingual.srt"
            media_type = "application/x-subrip; charset=utf-8"
        else:
            content = segment_tools.to_srt(loaded.segments, "translation") or segment_tools.to_srt(loaded.segments, "source")
            filename = f"{stem}.translated.srt"
            media_type = "application/x-subrip; charset=utf-8"
        return Response(
            content.encode("utf-8"),
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "Cache-Control": "no-store",
            },
        )

    @app.post(f"{API}/lines/import", include_in_schema=False)
    @guarded
    def import_lines_route(
        request: Request,
        file: UploadFile = File(...),
        session: str = Form(""),
        source: str = Form(""),
        mode: str = Form("replace"),
        target_field: str = Form("auto"),
        target_language: str = Form("English"),
        source_language: str = Form("Auto-detect"),
        separate: str = Form("true"),
        separator_model: str = Form(DEFAULT_SEPARATOR),
        rev: str = Form(""),
        lite: str = Form("true"),
    ):
        owner_of(request)
        raw_bytes = file.file.read(10 * 1024 * 1024 + 1)
        if len(raw_bytes) > 10 * 1024 * 1024:
            raise H3Error("Subtitle file exceeds the 10 MB limit.")
        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw_bytes.decode("latin-1")
        effective_field = "translation" if mode == "translations" and target_field == "auto" else target_field
        try:
            imported = segment_tools.parse_subtitle_file(file.filename or "subtitles.srt", text, target_field=effective_field)
        except ValueError as exc:
            raise H3Error(str(exc)) from exc

        if mode == "new_session" or (not session.strip() and source.strip()):
            valid_source = checked_source(source)
            if not valid_source:
                raise H3Error("Choose a video or audio file first, then import subtitles.")
            created = pipeline.import_subtitles_session(
                valid_source,
                imported,
                target_language=target_language,
                source_language=source_language,
                separate=str(separate).strip().lower() not in {"", "0", "false", "no"},
                separator_model=separator_model or DEFAULT_SEPARATOR,
                runtime=runtime(),
            )
            return session_answer(
                request,
                created.id,
                include_player=False,
                loaded=created,
                status=f"Imported {len(created.segments)} line(s) from {Path(file.filename or 'subtitles').name}.",
            )

        board = {"session": session, "rev": rev or None, "focus": 0}
        updated, focus, status, meta = handlers.apply_imported_lines(
            session, board, imported, mode=mode, _fast=True,
        )
        return edited_fast(
            request,
            updated,
            focus,
            status,
            meta,
            lite=str(lite).strip().lower() not in {"", "0", "false", "no"},
        )

    @app.post(f"{API}/combine-suggestions", include_in_schema=False)
    @guarded
    def combine_suggestions(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id = str(body.get("session") or "")
        load(session_id)
        groups, by_context, status = review_checks.detect_combine(
            session_id, runtime=runtime(), context=bool(body.get("context", True)),
            api_key=str(body.get("api_key") or ""))
        return {"groups": groups, "context": by_context, "status": status}

    @app.post(f"{API}/check-translations", include_in_schema=False)
    @guarded
    def check_translations(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        session_id = str(body.get("session") or "")
        picked = [n for n in body.get("picked") or [] if isinstance(n, int) and not isinstance(n, bool)]
        with _llm_gemini.owner_context(owner):
            _session, status = review_checks.check_translations(session_id, picked or None, runtime=runtime(),
                                                                api_key=str(body.get("api_key") or ""))
        return session_answer(request, session_id, status=status)

    @app.post(f"{API}/check-non-speech", include_in_schema=False)
    @guarded
    def check_non_speech(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        session_id = str(body.get("session") or "")
        sess = load(session_id)
        with _llm_gemini.owner_context(owner):
            flagged = review_checks.detect_non_speech_lines(
                sess.segments,
                api_key=str(body.get("api_key") or ""),
            )
        return {"flagged": flagged, "count": len(flagged)}

    @app.post(f"{API}/check-drama3-cues", include_in_schema=False)
    @guarded
    def check_drama3_cues(request: Request, body: dict = Body(...)):
        owner = owner_of(request)
        session_id = str(body.get("session") or "")
        sess = load(session_id)
        with _llm_gemini.owner_context(owner):
            issues = review_checks.audit_drama3_cues(
                sess.segments,
                api_key=str(body.get("api_key") or ""),
            )
        return {"issues": issues, "count": len(issues)}

    @app.put(f"{API}/lines", include_in_schema=False)
    @guarded
    def save_table(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id = body.get("session")
        rows = body.get("rows") or []
        session, note, unfinished, meta = handlers.save_lines(session_id, rows, _fast=True)
        problem = _error(note)
        if problem:
            raise H3Error(problem)
        if session is None:
            raise H3Error(note or "Analyze a source first.")
        if body.get("lite"):
            return edited_fast(request, session, None, _plain(note.lstrip(" ·")), meta,
                               lite=True, extra={"unfinished": unfinished})
        status = _plain(handlers.summary(session) + note)
        return session_answer(request, session_id, include_player=False, loaded=session,
                              status=status, unfinished=unfinished)

    @app.post(f"{API}/speaker", include_in_schema=False)
    @guarded
    def save_speaker(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id, index = body.get("session"), body.get("index")
        if not isinstance(index, int) or index < 0:
            raise H3Error("Pick a speaker.")
        entries = [{} for _ in range(index)] + [{"voice": body.get("voice") or "",
                                                 "volume": body.get("volume", 100)}]
        problem = _error(handlers.save_speaker(session_id, {"changed": index, "speakers": entries}))
        if problem:
            raise H3Error(problem)
        return session_answer(request, session_id)

    @app.post(f"{API}/speaker/reference", include_in_schema=False)
    @guarded
    def save_speaker_reference(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id = str(body.get("session") or "")
        loaded = load(session_id)
        names = pipeline.session_speakers(loaded)
        spk_raw = body.get("speaker")
        if isinstance(spk_raw, int) and not isinstance(spk_raw, bool) and 0 <= spk_raw < len(names):
            spk = names[spk_raw]
        else:
            spk = str(spk_raw or "").strip()
        if not spk or spk not in names:
            raise H3Error("Pick a valid speaker in this session.")
        if not pipeline.speaker_settings_available(loaded):
            loaded.data["pipeline"] = pipeline.PIPELINE_MANUAL
            loaded.save()
        kwargs: dict[str, Any] = {}
        if "ref_line" in body:
            ref_val = body.get("ref_line")
            kwargs["ref_line"] = None if ref_val is None or ref_val == "" else int(ref_val)
            if kwargs["ref_line"] is not None:
                kwargs["upload"] = None
        if body.get("clear_upload"):
            kwargs["upload"] = None
        updated = pipeline.set_speaker(runtime(), session_id, spk, **kwargs)
        return session_answer(request, session_id, include_player=False, loaded=updated)

    @app.post(f"{API}/speaker/voice-upload", include_in_schema=False)
    @guarded
    def upload_speaker_voice(
        request: Request,
        file: UploadFile = File(...),
        session: str = Form(...),
        speaker: str = Form(...),
        transcript: str = Form(""),
    ):
        owner_of(request)
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in segment_tools.LINE_VOICE_AUDIO_SUFFIXES:
            raise H3Error("Upload a WAV, FLAC, MP3, OGG, M4A, AAC, Opus or WebM audio clip.")
        loaded = load(session)
        names = pipeline.session_speakers(loaded)
        if speaker.isdigit() and 0 <= int(speaker) < len(names) and speaker not in names:
            spk = names[int(speaker)]
        else:
            spk = speaker.strip()
        if spk not in names:
            raise H3Error("Choose one of this session's speakers.")
        if not pipeline.speaker_settings_available(loaded):
            loaded.data["pipeline"] = pipeline.PIPELINE_MANUAL
            loaded.save()
        voice_dir = loaded.root / segment_tools.LINE_VOICE_DIR
        voice_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{uuid.uuid4().hex[:16]}{suffix}"
        target = voice_dir / filename
        max_bytes = 50 * 1024 * 1024
        written = 0
        try:
            with target.open("wb") as handle:
                while True:
                    chunk = file.file.read(1 << 20)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise H3Error("Voice clip exceeds the 50 MB limit.")
                    handle.write(chunk)
            if written == 0:
                raise H3Error("The uploaded audio clip is empty.")
            voice_spec = {
                "kind": "upload",
                "file": f"{segment_tools.LINE_VOICE_DIR}/{filename}",
                "name": Path(file.filename or filename).name,
                "transcript": str(transcript or "").strip(),
            }
            updated = pipeline.set_speaker(
                runtime(), session, spk, voice="", ref_line=None, upload=voice_spec,
            )
            return session_answer(request, session, include_player=False, loaded=updated)
        except Exception:
            target.unlink(missing_ok=True)
            raise

    @app.get(f"{API}/original", include_in_schema=False)
    def original_audio(session: str, line: int, request: Request, pad: float = 0.0):
        import hashlib

        with found():
            owner_of(request)
            loaded = load(session)
            idx = int(line)
            if not 0 <= idx < len(loaded.segments):
                raise not_found()
            seg = loaded.segments[idx]
            pad_s = round(max(0.0, min(5.0, float(pad or 0.0))), 3)
            duration = float(loaded.data.get("duration") or 0.0)
            actual_start = round(max(0.0, float(seg.get("start") or 0.0) - pad_s), 3)
            actual_end = float(seg.get("end") or 0.0) + pad_s
            if duration > 0:
                actual_end = min(duration, max(actual_end, actual_start + 0.05))
            actual_end = round(actual_end, 3)
            src_ver = file_version(loaded.path("source"))
            span_ver = f"{src_ver}:{seg.get('start')}:{seg.get('end')}:{pad_s}"
            etag = f'"{hashlib.sha256(f"dub-orig:{session}:{span_ver}".encode()).hexdigest()[:24]}"'
            provided = (request.query_params.get("v") or "").strip()
            cache_hdr = (
                IMMUTABLE_MEDIA_CACHE
                if (pad_s == 0.0 and provided and provided in {f"{src_ver}:{seg.get('start')}:{seg.get('end')}", f"{seg.get('start')}-{seg.get('end')}"})
                else "private, max-age=3600"
            )
            clip = pipeline.original_line(session, idx, runtime=runtime(), pad=pad_s)
        resp = conditional_response(
            request,
            encode_wav(clip.samples, clip.rate),
            media_type="audio/wav",
            etag=etag,
            cache=cache_hdr,
        )
        resp.headers["X-Clip-Start"] = str(actual_start)
        resp.headers["X-Clip-End"] = str(actual_end)
        return resp

    from functools import lru_cache as _lru_cache

    @_lru_cache(maxsize=256)
    def _cached_waveform_peaks(audio_path: str, mtime_ns: int, start_s: float, end_s: float, bins: int) -> list[float]:
        import numpy as _np

        del mtime_ns
        samples = pipeline.read_slice(Path(audio_path), start_s, end_s)
        if samples.size == 0 or bins <= 0:
            return [0.0] * max(1, bins)
        abs_samples = _np.abs(samples)
        peak_global = float(_np.percentile(abs_samples, 99.2)) if abs_samples.size > 32 else float(_np.max(abs_samples))
        norm = max(0.02, peak_global)
        edges = _np.linspace(0, abs_samples.size, bins + 1, dtype=_np.int64)
        peaks: list[float] = []
        for b in range(bins):
            lo, hi = int(edges[b]), int(edges[b + 1])
            if hi <= lo:
                val = float(abs_samples[min(lo, abs_samples.size - 1)])
            else:
                val = float(_np.max(abs_samples[lo:hi]))
            peaks.append(round(min(1.0, val / norm), 3))
        return peaks

    @app.get(f"{API}/waveform", include_in_schema=False)
    @guarded
    def session_waveform(session: str, request: Request, start: float = 0.0, end: float = 0.0, bins: int = 320):
        owner_of(request)
        loaded = load(session)
        audio = loaded.speech_audio
        if audio is None or not audio.is_file():
            return {"peaks": [], "start": 0.0, "end": 0.0, "source": "none"}
        duration = float(loaded.data.get("duration") or 0.0)
        if duration <= 0.0:
            from h3_app.media_tools import probe_audio_seconds
            duration = float(probe_audio_seconds(audio) or 0.0)
        w_start = round(max(0.0, float(start or 0.0)), 3)
        w_end = round(float(end) if (end and end > w_start) else max(w_start + 0.5, duration), 3)
        if duration > 0:
            w_end = round(min(duration, max(w_start + 0.1, w_end)), 3)
        n_bins = max(32, min(960, int(bins or 320)))
        try:
            mtime_ns = audio.stat().st_mtime_ns
        except OSError:
            mtime_ns = 0
        peaks = _cached_waveform_peaks(str(audio), mtime_ns, w_start, w_end, n_bins)
        return {
            "peaks": peaks,
            "start": w_start,
            "end": w_end,
            "duration": duration,
            "source": "vocals" if loaded.path("vocals") == audio else "audio",
        }

    @app.get(f"{API}/source-media", include_in_schema=False)
    def source_media(request: Request, session: str = "", path: str = ""):
        with found():
            owner_of(request)
            if session:
                loaded = load(session)
                target = loaded.path("source")
                if target is None or not target.is_file():
                    raise not_found()
                resolved = str(target)
            else:
                resolved = checked_source(path)
                if not resolved:
                    raise not_found()
        return file_response(
            resolved,
            request=request,
            version=file_version(resolved),
            unversioned_cache="private, max-age=3600",
        )

    @app.get(f"{API}/line-take", include_in_schema=False)
    def dub_take_audio(session: str, line: int, id: str, request: Request):
        from h3_app.dubbing import auditions

        with found():
            owner_of(request)
            _, path = auditions.find(load(session), line, id, runtime())
            return file_response(str(path), request=request, version=id)

    @app.post(f"{API}/line-take", include_in_schema=False)
    @guarded
    def choose_dub_take(request: Request, body: dict = Body(...)):
        from h3_app.dubbing import auditions

        owner = owner_of(request)
        line = body.get("line")
        if type(line) is not int:
            raise H3Error("Choose a line first.")
        with admission_lock:
            session = load(body.get("session"))
            if runs[AUTO].active(owner, SOURCE_KEY) or any(runs[k].active(owner, session.id) for k in (DUB, LINES)):
                raise H3Error("Wait for the active dubbing job before switching takes.")
            sessions.modify(session, lambda latest: auditions.select(latest, line, str(body.get("id") or ""), runtime()))
        return session_answer(request, session.id, loaded=session)

    @app.get(f"{API}/line-voice", include_in_schema=False)
    def line_voice_sample(session: str, line: int, request: Request):
        with found():
            owner_of(request)
            rt = runtime()
            loaded = load(session)
            idx = int(line)
            if not 0 <= idx < len(loaded.segments):
                raise not_found()
            voice = loaded.segments[idx].get("voice")
            if not isinstance(voice, dict):
                raise not_found()
            kind = voice.get("kind")
            if kind == "library":
                key = str(voice.get("key") or "").strip()
                if not key:
                    raise not_found()
                from h3_app.audio.speakers import load_speaker

                preset = load_speaker(key, rt)
                return file_response(
                    str(preset.audio),
                    request=request,
                    version=file_version(preset.audio),
                    unversioned_cache=REVALIDATE_MEDIA_CACHE,
                )
            if kind == "upload":
                rel = str(voice.get("file") or "").strip()
                allowed_root = (loaded.root / segment_tools.LINE_VOICE_DIR).resolve()
                target = (loaded.root / rel).resolve() if rel else None
                if target is None or not target.is_relative_to(allowed_root) or not target.is_file():
                    raise not_found()
                return file_response(
                    str(target),
                    request=request,
                    version=file_version(target),
                    unversioned_cache="private, max-age=3600",
                )
            raise not_found()

    @app.get(f"{API}/speaker-sample", include_in_schema=False)
    def speaker_sample(session: str, speaker: int, request: Request, voice: str = ""):
        import hashlib

        with found():
            owner_of(request)
            rt = runtime()
            loaded = load(session)
            names = pipeline.session_speakers(loaded)
            if not 0 <= int(speaker) < len(names):
                raise not_found()
            spk_name = names[int(speaker)]
            spk_entry = pipeline.speaker_settings(loaded).get(spk_name, {})
            chosen_voice = str(voice or "").strip()
            if not chosen_voice:
                chosen_voice = spk_entry.get("voice", "")
            if chosen_voice:
                from h3_app.soundstage.speakers import load_speaker

                preset = load_speaker(chosen_voice, rt)
                return file_response(
                    str(preset.audio),
                    request=request,
                    version=file_version(preset.audio),
                    unversioned_cache=REVALIDATE_MEDIA_CACHE,
                )
            upload_spec = spk_entry.get("upload") if isinstance(spk_entry.get("upload"), dict) else None
            if upload_spec and upload_spec.get("kind") == "upload":
                rel = str(upload_spec.get("file") or "").strip()
                allowed_root = (loaded.root / segment_tools.LINE_VOICE_DIR).resolve()
                target = (loaded.root / rel).resolve() if rel else None
                if target is not None and target.is_relative_to(allowed_root) and target.is_file():
                    return file_response(
                        str(target),
                        request=request,
                        version=file_version(target),
                        unversioned_cache="private, max-age=3600",
                    )
            pinned_idx = spk_entry.get("ref_line")
            if isinstance(pinned_idx, int) and not isinstance(pinned_idx, bool) and 0 <= pinned_idx < len(loaded.segments):
                best_idx = pinned_idx
            else:
                best_idx = pipeline.speaker_reference(
                    loaded.segments,
                    spk_name,
                    clean=pipeline.clean_lines(loaded.segments, pipeline.speaker_activity(loaded)),
                )
            if best_idx is None:
                raise not_found()
            src_ver = file_version(loaded.path("source"))
            seg = loaded.segments[best_idx]
            sig_basis = f"dub-spk:{session}:{speaker}:{best_idx}:{src_ver}:{seg.get('start')}:{seg.get('end')}"
            etag = f'"{hashlib.sha256(sig_basis.encode()).hexdigest()[:24]}"'
            provided = (request.query_params.get("v") or "").strip()
            cache_hdr = IMMUTABLE_MEDIA_CACHE if (provided and src_ver and provided == src_ver) else "private, max-age=3600"
            clip = pipeline.original_line(session, best_idx, runtime=rt)
        return conditional_response(
            request,
            encode_wav(clip.samples, clip.rate),
            media_type="audio/wav",
            etag=etag,
            cache=cache_hdr,
        )

    # By hand in a chat model ------------------------------------------------
    def gradio_errors(call: Callable):
        try:
            return call()
        except H3Error:
            raise
        except Exception as exc:  # gr.Error carries the message to show.
            if type(exc).__name__ == "Error":
                raise H3Error(str(getattr(exc, "message", exc))) from exc
            raise

    @app.post(f"{API}/source-prompt", include_in_schema=False)
    @guarded
    def source_prompt(request: Request, body: dict = Body(...)):
        owner_of(request)
        prompt = gradio_errors(lambda: handlers.source_prompt(
            body.get("target_language"), bool(body.get("translate", True)), body.get("notes"),
            body.get("style") or pipeline.DEFAULT_STYLE, bool(body.get("shorten_lines", False)),
            bool(body.get("readings", False)), bool(body.get("drama3_tags", True))))
        return {"prompt": prompt}

    @app.post(f"{API}/lines-prompt", include_in_schema=False)
    @guarded
    def lines_prompt(request: Request, body: dict = Body(...)):
        owner_of(request)
        prompt, record, status = gradio_errors(lambda: handlers.lines_prompt(
            body.get("session"), {"picked": body.get("picked") or []}, body.get("target_language"),
            body.get("notes"), body.get("style") or pipeline.DEFAULT_STYLE, bool(body.get("shorten_lines", False)),
            bool(body.get("readings", False)), str(body.get("mode") or "translate"),
            bool(body.get("drama3_tags", False))))
        return {"prompt": prompt, "request": record, "status": status}

    @app.post(f"{API}/lines-reply", include_in_schema=False)
    @guarded
    def lines_reply(request: Request, body: dict = Body(...)):
        owner_of(request)
        session_id = body.get("session")
        answer = handlers.apply_lines_reply(session_id, body.get("request"), body.get("reply"),
                                            {"session": session_id})
        return edited(request, session_id, answer, status_index=2)

    @app.post(f"{API}/plan", include_in_schema=False)
    @guarded
    def plan(request: Request, body: dict = Body(...)):
        owner_of(request)
        return {"steps": plan_steps(handlers, body)}

    @app.post(f"{API}/voice-identities/clear", include_in_schema=False)
    @guarded
    def clear_voice_identities(request: Request, body: dict = Body(default={})):
        owner_of(request)
        scope = diarization.normalize_scope(body.get("scope"))
        cleared = diarization.clear_identity_bank(runtime(), scope)
        return {
            "scope": scope,
            "cleared": cleared,
            "message": f"Cleared persistent voice identity bank '{scope}'." if cleared
            else f"No saved voices in identity bank '{scope}'.",
        }

    ctx.runs = runs
    ctx.active_runs = active_runs
    ctx.lip_sync_busy = lip_sync_busy
    ctx.runtime = runtime
    ctx.checked_source = checked_source
    ctx.load = load
    ctx.payload = payload

    install_dub_run_routes(app, ctx)
    install_lipsync_routes(app, ctx)


__all__ = [
    "API",
    "DubPageContext",
    "DubRun",
    "ROUTE",
    "install_dubbing_page",
    "lines_payload",
    "owned_generation",
    "plan_steps",
    "player_html",
    "readiness_payload",
    "result_payload",
    "run_job",
    "source_info",
]
