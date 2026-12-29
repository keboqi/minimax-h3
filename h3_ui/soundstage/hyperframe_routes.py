"""FastAPI routes for HyperFrame compositions, Media Library video picker, and optional shot video slots."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
from shutil import copyfile
from typing import Any, Callable
from urllib.parse import quote
import uuid

from fastapi import Body, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse

from h3_app.soundstage.projects import PublicationGuard, stage_unapplied_output
from h3_app.soundstage.results import planning_audio
from h3_app.errors import H3Error
from h3_app.prompt_writers.common import write_prompt
from h3_app.soundstage.hyperframes import (
    DEFAULT_MOTION_TEMPLATE,
    HYPERFRAME_TEMPLATES,
    extract_html_document,
    hyperframe_ai_prompt,
    hyperframe_prompt_path,
    normalize_hyperframe,
    normalize_mode,
    normalize_video_slot,
    read_hyperframe_manifest,
    render_hyperframe_template,
    resolve_hyperframe_html,
    save_hyperframe_bundle,
    validate_hyperframe_html,
    video_slot_is_planned,
    video_slot_is_ready,
)
from h3_app.soundstage.visual_plan import edit_shot
from ..job_bindings import owned_generation
from ..page_runs import guarded
from .page_common import PageRun, file_response, found, not_found, run_job, writer_service
from .page_store import editing, project_lock
from .project_visuals import save_project_plan
from . import visuals

VIDEO_EXTENSIONS = frozenset({".mp4", ".webm", ".mov", ".m4v"})
VIDEO_MIME = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
}
VIDEO_SLOT_RUN = "video_slot"
HYPERFRAME_RUN = "hyperframe"
SLOT_VIDEO_UPLOAD_CHUNK_BYTES = 256 * 1024
SLOT_VIDEO_UPLOAD_MAX_BYTES = 250 * 1024 * 1024


def hyperframe_url(
    name: str,
    shot_id: str,
    *,
    revision: int = 1,
    content_hash: str = "",
    authoring: bool = False,
) -> str:
    ver = f"{revision}-{content_hash}" if content_hash else str(revision)
    auth = "&authoring=1" if authoring else ""
    return (
        f"/soundstage/api/video/hyperframe?name={quote(name)}"
        f"&shot_id={quote(shot_id)}&v={quote(ver)}{auth}"
    )


def shot_video_url(name: str, media_file: str, origin: str = "project") -> str:
    return (
        f"/soundstage/api/video/clip?name={quote(name)}"
        f"&file={quote(media_file)}&origin={quote(origin or 'project')}"
    )


def resolve_shot_video_path(
    media_file: str,
    origin: str,
    *,
    stills_folder: Path,
    output_dir: Path,
) -> Path | None:
    """Resolve an attached shot video file safely within the project's videos dir or Media output_dir."""
    raw = str(media_file or "").strip()
    if not raw or ".." in Path(raw).parts:
        return None
    if origin == "media":
        base = Path(output_dir).resolve()
        candidate = (base / raw).resolve()
    else:
        base = (Path(stills_folder) / "videos").resolve()
        candidate = (base / Path(raw).name).resolve()
    if not candidate.is_relative_to(base):
        return None
    if candidate.suffix.lower() not in VIDEO_EXTENSIONS or not candidate.is_file():
        return None
    return candidate


def list_media_videos(output_dir: Path, *, query: str = "", limit: int = 80) -> list[dict[str, Any]]:
    """List video clips available in Media (``output_dir``) newest-first."""
    root = Path(output_dir).resolve()
    if not root.is_dir():
        return []
    needle = query.strip().casefold()
    found_files: list[tuple[float, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "soundstage_takes"]
        for fname in filenames:
            ext = Path(fname).suffix.lower()
            if ext not in VIDEO_EXTENSIONS:
                continue
            path = Path(dirpath) / fname
            rel = path.relative_to(root).as_posix()
            if needle and needle not in rel.casefold():
                continue
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            found_files.append((mtime, path))
    found_files.sort(key=lambda item: item[0], reverse=True)
    items = []
    for mtime, path in found_files[:max(1, min(limit, 200))]:
        rel = path.relative_to(root).as_posix()
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        items.append({
            "name": path.name,
            "rel_path": rel,
            "size": size,
            "mtime": mtime,
            "ext": path.suffix.lower().lstrip("."),
        })
    return items


def _find_shot_in_plan(plan: dict, shot_id: str | None = None, index: int | None = None) -> tuple[int, dict]:
    rows = (plan or {}).get("shots") or []
    if index is not None and isinstance(index, int) and 0 <= index < len(rows):
        return index, rows[index]
    if shot_id:
        for idx, row in enumerate(rows):
            rid = row.get("id") or f"shot_{idx + 1}"
            if rid == shot_id:
                return idx, row
    raise H3Error("That shot is not in the current shot plan. Reload the page and try again.")


def _slot_target_resolution(settings: dict[str, Any], rect: dict[str, Any] | None) -> tuple[int, int]:
    """Compute a 32px-aligned MiniMax H3 target resolution matching the shot's video slot and canvas."""
    from h3_app.policy import validate_resolution
    from h3_app.soundstage.visuals import video_size_for

    canvas_w, canvas_h = video_size_for(settings.get("orientation"), settings.get("export_resolution"))
    r = rect if isinstance(rect, dict) else {}
    w_pct = max(5.0, min(100.0, float(r.get("w") or 100.0)))
    h_pct = max(5.0, min(100.0, float(r.get("h") or 100.0)))
    raw_w = canvas_w * (w_pct / 100.0)
    raw_h = canvas_h * (h_pct / 100.0)
    min_short = min(768.0, float(min(canvas_w, canvas_h)))
    short_side = min(raw_w, raw_h)
    if short_side < min_short:
        scale = min_short / max(1.0, short_side)
        raw_w *= scale
        raw_h *= scale
    max_pixels = float(canvas_w * canvas_h)
    if raw_w * raw_h > max_pixels:
        scale = (max_pixels / (raw_w * raw_h)) ** 0.5
        raw_w *= scale
        raw_h *= scale
    return validate_resolution(raw_w, raw_h)


def _h3_slot_request_and_context(
    owner: str,
    export,
    *,
    prompt: str,
    duration: float,
    width: int,
    height: int,
):
    """Build `(H3Request, run_context)` from the owner's current MiniMax H3 settings."""
    from h3_app.generation.requests import H3Request
    from h3_app.settings import H3_MIN_DURATION_SECONDS, H3_SINGLE_WINDOW_MAX_SECONDS
    from h3_app.storyboard import request_defaults as storyboard_defaults

    deps_defaults = getattr(export.deps, "h3_defaults", None)
    values = dict(deps_defaults() if callable(deps_defaults) else storyboard_defaults())
    if not values:
        values = dict(storyboard_defaults())
    live_h3 = getattr(export, "h3_settings", None)
    if callable(live_h3):
        try:
            current = live_h3(owner)
            if isinstance(current, dict):
                values.update(current)
        except Exception:
            pass
    elif isinstance(getattr(export, "settings", None), dict):
        captured = export.settings.get(owner) or {}
        for key, val in captured.items():
            if isinstance(key, str) and key.startswith("h3__"):
                values[key.removeprefix("h3__")] = val
    clip_dur = round(
        max(float(H3_MIN_DURATION_SECONDS), min(float(H3_SINGLE_WINDOW_MAX_SECONDS), float(duration))),
        2,
    )
    values.update(
        mode="Text to video",
        prompt=prompt,
        first_image=None,
        last_image=None,
        duration=clip_dur,
        width=int(width),
        height=int(height),
        seed=-1,
        result_format="Video",
        **{f"ref_image_{i}": None for i in range(1, 10)},
        **{f"ref_video_{i}": None for i in range(1, 4)},
        **{f"ref_audio_{i}": None for i in range(1, 4)},
        **{f"fl2va_audio_{i}": None for i in range(1, 4)},
    )
    run_context: dict[str, Any] = {}
    if values.get("preset"):
        run_context["preset"] = values["preset"]
    return H3Request.from_values(values), run_context, values


def _h3_slot_request(
    owner: str,
    export,
    *,
    prompt: str,
    duration: float,
    width: int,
    height: int,
):
    """Build an H3Request from the owner's current MiniMax H3 settings, overriding only target size/duration/prompt."""
    req, _ctx, _vals = _h3_slot_request_and_context(
        owner,
        export,
        prompt=prompt,
        duration=duration,
        width=width,
        height=height,
    )
    return req


def soundstage_h3_routing_payload(owner: str, export) -> dict[str, Any]:
    """Return live MiniMax H3 execution backend routing & capabilities for Soundstage video slots."""
    from h3_app.tela_sidecar import (
        H3_BACKEND_CHOICES,
        TELA_CAPABILITIES,
        describe_h3_backend_routing,
        get_h3_backend_mode,
    )

    runtime_fn = getattr(getattr(export, "deps", None), "runtime_config", None)
    runtime = runtime_fn() if callable(runtime_fn) else None
    try:
        req, _ctx, vals = _h3_slot_request_and_context(
            owner,
            export,
            prompt="Soundstage video slot preview",
            duration=5.0,
            width=1376,
            height=768,
        )
        info = describe_h3_backend_routing(req, runtime, requested_values=vals)
    except Exception:
        info = {
            "mode": get_h3_backend_mode(runtime),
            "active_backend": "comfyui",
            "blocked": False,
            "tela_available": False,
            "headline": "ComfyUI",
            "reason": "Inspecting current MiniMax H3 settings…",
            "adaptations": [],
            "capabilities": {k: list(v) for k, v in TELA_CAPABILITIES.items()},
        }
    return {
        **info,
        "choices": [{"label": label, "value": val} for label, val in H3_BACKEND_CHOICES],
    }


def _compose_slot_video_prompt(
    v_slot: dict[str, Any],
    row: dict[str, Any],
    settings: dict[str, Any],
    target_idx: int,
    *,
    enhance_prompt: bool,
    owner: str,
    export,
    body: dict[str, Any],
    runtime,
    duration: float,
    width: int,
    height: int,
) -> str:
    """Build a shot video prompt, optionally folding in project image style and enhancing via H3's prompt writer."""
    base = str(v_slot.get("description") or row.get("beat") or row.get("prompt") or "").strip()
    if not base:
        base = f"B-roll clip for shot {target_idx + 1}"
    match_style = True if v_slot.get("match_style") is None else bool(v_slot.get("match_style"))
    style_text = str(settings.get("style") or "").strip() if match_style else ""
    if style_text and style_text.casefold() not in base.casefold():
        if enhance_prompt:
            prompt = f"{base}\n\nVisual style (match the project's illustrated frames): {style_text}"
        else:
            sep = "" if base.endswith((".", "!", "?")) else "."
            prompt = f"{base}{sep} Visual style: {style_text}"
    else:
        prompt = base

    if not enhance_prompt:
        return prompt

    from h3_app.prompt_writers.h3 import enhance_h3_prompt
    from h3_ui.h3.page import writer_defaults

    writer_cfg = dict(writer_defaults())
    live_writer = getattr(export, "h3_writer", None)
    if callable(live_writer):
        try:
            saved_writer = live_writer(owner)
            if isinstance(saved_writer, dict):
                writer_cfg.update({k: v for k, v in saved_writer.items() if v not in (None, "")})
        except Exception:
            pass
    model, temp_key, backend, oai_key, oai_model, oai_base = writer_service(body)
    if backend:
        writer_cfg["prompt_writer_backend"] = backend
    if model:
        writer_cfg["gemini_prompt_model"] = model
    if temp_key:
        writer_cfg["gemini_api_key"] = temp_key
    if oai_key:
        writer_cfg["openai_api_key"] = oai_key
    if oai_model:
        writer_cfg["openai_model"] = oai_model
    if oai_base:
        writer_cfg["openai_base_url"] = oai_base

    enhanced, status = enhance_h3_prompt(
        prompt=prompt,
        backend=writer_cfg["prompt_writer_backend"],
        local_base_model=writer_cfg["local_prompt_base_model"],
        local_max_new_tokens=int(writer_cfg["local_prompt_max_tokens"]),
        local_temperature=float(writer_cfg["local_prompt_temperature"]),
        local_top_p=float(writer_cfg["local_prompt_top_p"]),
        local_greedy=bool(writer_cfg["local_prompt_greedy"]),
        local_seed=int(writer_cfg["local_prompt_seed"]),
        gemini_model=writer_cfg["gemini_prompt_model"],
        gemini_api_key=writer_cfg["gemini_api_key"],
        openai_api_key=writer_cfg["openai_api_key"],
        mode="Text to video",
        first_image=None,
        last_image=None,
        **{f"ref_image_{i}": None for i in range(1, 10)},
        **{f"ref_video_{i}": None for i in range(1, 4)},
        **{f"ref_audio_{i}": None for i in range(1, 4)},
        duration=float(duration),
        width=int(width),
        height=int(height),
        openai_model=writer_cfg["openai_model"],
        openai_base_url=writer_cfg["openai_base_url"] or None,
        runtime=runtime,
    )
    if str(status or "").lower().startswith("prompt enhancement failed") or not str(enhanced or "").strip():
        raise H3Error(f"Shot {target_idx + 1} video prompt enhancement failed: {status or 'empty reply'}")
    return str(enhanced).strip()


def _shot_duration(saved: dict, mix_settings: dict, settings: dict, index: int) -> float:
    if mix_settings.get("untimed"):
        return 6.0
    duration = float(mix_settings.get("duration") or 0)
    if duration <= 0:
        return 4.0
    try:
        shots = visuals.plan_shots_for(saved, duration, settings["style"], settings["orientation"])
        if 0 <= index < len(shots):
            return max(0.4, round(shots[index].frames / visuals.FPS, 3))
    except H3Error:
        pass
    return 4.0


def install_hyperframe_routes(
    app: FastAPI,
    export,
    *,
    api: str,
    store,
    owner_of,
    session_of,
    payload: Callable[[str, str], dict],
    project: Callable[[str], tuple[dict, str | None]],
    read_mix: Callable,
    mix_of: Callable[..., tuple[dict, Path, dict, dict]],
    runs,
    check_available: Callable[..., None],
    has_gpu: Callable[[], bool],
    edit_plan: Callable,
) -> None:
    """Install HyperFrame authoring/serving routes and optional shot video routes."""

    @app.get(f"{api}/video/hyperframe", include_in_schema=False)
    def serve_hyperframe(
        name: str,
        shot_id: str,
        request: Request,
        rev: int | None = None,
        authoring: bool = False,
    ):
        """Serve the executable offline HyperFrame HTML for a shot."""
        with found():
            owner_of(request)
            audio, mix_settings, settings, saved = read_mix(name)
        if not saved:
            raise not_found()
        try:
            index, row = _find_shot_in_plan(saved["plan"], shot_id=shot_id)
        except H3Error:
            raise not_found()
        root = export.deps.runtime_config().output_dir
        folder = visuals.stills_dir(audio, root)
        dur = _shot_duration(saved, mix_settings, settings, index)
        mode = normalize_mode(row.get("mode"))
        hf = normalize_hyperframe(
            row.get("hyperframe"),
            mode=mode if mode != "image" else "motion",
            beat=str(row.get("beat") or ""),
            prompt=str(row.get("prompt") or ""),
        )
        video = normalize_video_slot(row.get("video"), shot_duration=dur)
        video_url = ""
        if video_slot_is_ready(video):
            resolved = resolve_shot_video_path(
                video["media_file"],
                video.get("origin") or "project",
                stills_folder=folder,
                output_dir=root,
            )
            if resolved is not None:
                video_url = shot_video_url(name, video["media_file"], video.get("origin") or "project")
        html_doc, _manifest = resolve_hyperframe_html(
            shot_id,
            hf,
            stills_folder=folder,
            duration=dur,
            video=video,
            video_url=video_url,
            authoring=authoring,
            revision=rev,
        )
        return HTMLResponse(
            content=html_doc,
            headers={"Cache-Control": "private, no-store"},
        )

    @app.get(f"{api}/video/hyperframe/source", include_in_schema=False)
    @guarded
    def read_hyperframe_source(name: str, shot_id: str, request: Request, rev: int | None = None):
        """Return the editable HTML source, manifest revisions, and validation info for Motion Studio."""
        owner_of(request)
        audio, mix_settings, settings, saved = read_mix(name)
        if not saved:
            raise H3Error("Plan shots first.")
        index, row = _find_shot_in_plan(saved["plan"], shot_id=shot_id)
        root = export.deps.runtime_config().output_dir
        folder = visuals.stills_dir(audio, root)
        dur = _shot_duration(saved, mix_settings, settings, index)
        mode = normalize_mode(row.get("mode"))
        hf = normalize_hyperframe(
            row.get("hyperframe"),
            mode=mode if mode != "image" else "motion",
            beat=str(row.get("beat") or ""),
            prompt=str(row.get("prompt") or ""),
        )
        video = normalize_video_slot(row.get("video"), shot_duration=dur)
        html_doc, manifest = resolve_hyperframe_html(
            shot_id,
            hf,
            stills_folder=folder,
            duration=dur,
            video=video,
            video_url="",
            authoring=False,
            revision=rev,
        )
        check = validate_hyperframe_html(html_doc)
        return {
            "shot_id": shot_id,
            "index": index,
            "html": html_doc,
            "hyperframe": hf,
            "revisions": manifest.get("revisions") or [],
            "active_revision": manifest.get("active_revision") or hf["revision"],
            "warnings": check["warnings"],
        }

    @app.post(f"{api}/project/video/hyperframe/save", include_in_schema=False)
    @guarded
    def save_hyperframe_source(name: str, request: Request, body: dict = Body(...)):
        """Save custom HTML edits or restore an earlier immutable revision for a shot."""
        owner = owner_of(request)
        with runs.lock:
            check_available(owner, name)
            _, audio, mix_settings, settings = mix_of(name, strict=True)
            saved = visuals.read_plan(audio, settings["limit"])
            if saved is None:
                raise H3Error("Plan shots first.")
            index, row = _find_shot_in_plan(
                saved["plan"],
                shot_id=body.get("shot_id"),
                index=body.get("index"),
            )
            shot_id = row.get("id") or f"shot_{index + 1}"
            root = export.deps.runtime_config().output_dir
            folder = visuals.stills_dir(audio, root)
            cur_mode = normalize_mode(row.get("mode"))
            target_mode = cur_mode if cur_mode in ("motion", "hybrid") else "motion"

            if body.get("reset_template"):
                tpl_id = str(body.get("template_id") or DEFAULT_MOTION_TEMPLATE)
                if tpl_id not in HYPERFRAME_TEMPLATES:
                    tpl_id = DEFAULT_MOTION_TEMPLATE
                hf_patch = {
                    "template_id": tpl_id,
                    "custom": False,
                    "content_hash": "",
                    "params": body.get("params") if isinstance(body.get("params"), dict) else HYPERFRAME_TEMPLATES[tpl_id]["default_params"],
                }
                plan = edit_shot(saved["plan"], index, mode=target_mode, hyperframe=hf_patch)
                save_project_plan(store, name, audio, saved["style"], saved["limit"], plan, runtime=export.deps.runtime_config)
                return {**payload(owner, name), "message": f"Applied template {HYPERFRAME_TEMPLATES[tpl_id]['name']}."}

            if body.get("restore_revision") is not None:
                rev_num = int(body["restore_revision"])
                manifest = read_hyperframe_manifest(folder, shot_id)
                match = next((r for r in (manifest.get("revisions") or []) if r.get("revision") == rev_num), None)
                if not match:
                    raise H3Error(f"Revision {rev_num} was not found for this shot.")
                plan = edit_shot(
                    saved["plan"],
                    index,
                    mode=target_mode,
                    hyperframe={"revision": rev_num, "custom": True, "content_hash": match.get("content_hash", "")},
                )
                save_project_plan(store, name, audio, saved["style"], saved["limit"], plan, runtime=export.deps.runtime_config)
                return {**payload(owner, name), "message": f"Restored HyperFrame revision v{rev_num}."}

            html_source = str(body.get("html") or "")
            bundle = save_hyperframe_bundle(folder, shot_id, html_source, meta={"origin": "manual"})
            hf_patch = {
                "revision": bundle["revision"],
                "content_hash": bundle["content_hash"],
                "custom": True,
            }
            if isinstance(body.get("brief"), str):
                hf_patch["brief"] = body["brief"].strip()
            plan = edit_shot(saved["plan"], index, mode=target_mode, hyperframe=hf_patch)
            save_project_plan(store, name, audio, saved["style"], saved["limit"], plan, runtime=export.deps.runtime_config)
            return {
                **payload(owner, name),
                "revision": bundle["revision"],
                "warnings": bundle["warnings"],
                "message": f"Saved HyperFrame revision v{bundle['revision']}.",
            }

    @app.post(f"{api}/project/video/hyperframe/generate", include_in_schema=False)
    @guarded
    def generate_hyperframe(name: str, request: Request, body: dict = Body(...)):
        """AI-direct (generate or revise) a shot's HyperFrame composition using the global writer LLM."""
        owner = owner_of(request)
        with runs.lock:
            check_available(owner, name)
            _, audio, mix_settings, settings = mix_of(name, strict=True)
            saved = visuals.read_plan(audio, settings["limit"])
            if saved is None:
                raise H3Error("Plan shots first.")
            index, row = _find_shot_in_plan(
                saved["plan"],
                shot_id=body.get("shot_id"),
                index=body.get("index"),
            )
            shot_id = row.get("id") or f"shot_{index + 1}"
            root = export.deps.runtime_config().output_dir
            folder = visuals.stills_dir(audio, root)
            dur = _shot_duration(saved, mix_settings, settings, index)
            cur_mode = normalize_mode(row.get("mode"))
            target_mode = normalize_mode(body.get("mode")) if body.get("mode") else (cur_mode if cur_mode != "image" else "motion")
            hf = normalize_hyperframe(
                row.get("hyperframe"),
                mode=target_mode,
                beat=str(row.get("beat") or ""),
                prompt=str(row.get("prompt") or ""),
            )
            brief = str(body.get("brief") or hf.get("brief") or row.get("beat") or "").strip()
            if not brief:
                raise H3Error("Describe the motion graphic or animation change first.")
            video = normalize_video_slot(row.get("video"), shot_duration=dur)
            existing_html = None
            if body.get("revise"):
                existing_html, _ = resolve_hyperframe_html(
                    shot_id, hf, stills_folder=folder, duration=dur, video=video, video_url="", authoring=False,
                )
            shot_speech: list[dict[str, Any]] = []
            try:
                from h3_app.drama3.serving.planner import spoken_text
                from h3_app.soundstage.visual_timing import shot_speech_cues

                total_dur = float(mix_settings.get("duration") or 0)
                if total_dur > 0:
                    compiled = visuals.plan_shots_for(saved, total_dur, settings["style"], settings["orientation"])
                    if 0 <= index < len(compiled):
                        shot_start = compiled[index].first / visuals.FPS
                        shot_end = (compiled[index].first + compiled[index].frames) / visuals.FPS
                        for cue in shot_speech_cues(mix_settings):
                            if cue["start"] < shot_end and shot_start < cue["end"]:
                                shot_speech.append({
                                    "speaker": cue.get("speaker", ""),
                                    "text": spoken_text(cue.get("text", "")),
                                    "start_s": round(max(0.0, cue["start"] - shot_start), 2),
                                    "end_s": round(min(shot_end - shot_start, cue["end"] - shot_start), 2),
                                })
            except Exception:
                shot_speech = []
            runtime = export.deps.runtime_config()
            system_path = hyperframe_prompt_path(runtime)
            prompt_text = hyperframe_ai_prompt(
                shot_id=shot_id,
                beat=str(row.get("beat") or ""),
                brief=brief,
                duration=dur,
                alpha=(target_mode == "hybrid" or bool(hf.get("alpha"))),
                video=video,
                existing_html=existing_html,
                orientation=str(settings.get("orientation") or "landscape"),
                story_profile=str(settings.get("story_profile") or ""),
                speech=shot_speech or None,
            )
            writer = writer_service(body)
            model, temp_key, backend, oai_key, oai_model, oai_base = writer
            alpha_flag = target_mode == "hybrid" or bool(hf.get("alpha"))
            start_data = store.soundstage_project(name)[0]
            guard = PublicationGuard.capture(start_data, shot_row=row, shot_id=shot_id)

            def work(run: PageRun):
                if run.stop_requested:
                    return
                reply, status = write_prompt(
                    prompt=prompt_text,
                    request_text=prompt_text,
                    model=model,
                    temporary_api_key=temp_key,
                    backend=backend,
                    openai_api_key=oai_key,
                    openai_model=oai_model,
                    openai_base_url=oai_base,
                    target="Sound Stage HyperFrame",
                    system_path=system_path,
                    media_values=[],
                    context="",
                    temperature=0.35,
                    json_output=False,
                )
                if run.stop_requested:
                    return
                if status.startswith("Prompt enhancement failed"):
                    raise H3Error(status)
                candidate_html = extract_html_document(reply)
                with project_lock(name):
                    if run.stop_requested:
                        return
                    latest_saved = visuals.read_plan(audio, settings["limit"]) or saved
                    bundle = save_hyperframe_bundle(folder, shot_id, candidate_html, meta={"origin": "ai", "brief": brief})
                    hf_patch = {
                        "brief": brief,
                        "revision": bundle["revision"],
                        "content_hash": bundle["content_hash"],
                        "custom": True,
                        "alpha": alpha_flag,
                    }
                    ok, cur_index, reason = guard.can_publish_shot(latest_saved["plan"], fallback_index=index)
                    if not ok or cur_index is None:
                        with editing(store, name, bump=None) as cur_data:
                            stage_unapplied_output(cur_data, shot_id, "hyperframe", {"mode": target_mode, "hyperframe": hf_patch})
                        run.message = (
                            f"Shot changed while generating HyperFrame; saved v{bundle['revision']} as a staged candidate."
                        )
                        run.status = run.message
                        run.revision += 1
                        return
                    plan = edit_shot(latest_saved["plan"], cur_index, mode=target_mode, hyperframe=hf_patch)
                    save_project_plan(
                        store,
                        name,
                        audio,
                        latest_saved["style"],
                        latest_saved["limit"],
                        plan,
                        runtime=export.deps.runtime_config,
                    )
                run.message = f"Generated HyperFrame v{bundle['revision']} for Shot {cur_index + 1}."
                run.status = run.message
                run.revision += 1

            run = PageRun(owner, name, HYPERFRAME_RUN)
            run.status = f"Directing HyperFrame for Shot {index + 1}…"
            runs.start(run, work)
        return {"video_run": run.public(None)}

    @app.get(f"{api}/video/media-library", include_in_schema=False)
    @guarded
    def media_library_videos(name: str, request: Request, q: str = "", limit: int = 80):
        """List video clips from Media so users can attach an existing video to a shot slot."""
        owner_of(request)
        root = export.deps.runtime_config().output_dir
        items = list_media_videos(root, query=q, limit=limit)
        for item in items:
            item["url"] = shot_video_url(name, item["rel_path"], "media")
        return {"items": items}

    @app.get(f"{api}/video/clip", include_in_schema=False)
    def serve_shot_video(name: str, file: str, request: Request, origin: str = "project"):
        """Stream an attached project video clip or Media Library preview clip with Range support."""
        with found():
            owner_of(request)
            _, result = project(name)
            audio = Path(result) if result else planning_audio(name, export.deps.runtime_config().output_dir)
        root = export.deps.runtime_config().output_dir
        folder = visuals.stills_dir(audio, root)
        resolved = resolve_shot_video_path(file, origin, stills_folder=folder, output_dir=root)
        if resolved is None:
            raise not_found()
        media_type = VIDEO_MIME.get(resolved.suffix.lower(), "video/mp4")
        return file_response(resolved, request=request, media_type=media_type, immutable=(origin == "project"))

    @app.post(f"{api}/project/video/slot-video/upload", include_in_schema=False)
    @guarded
    async def upload_slot_video(
        name: str,
        request: Request,
        index: int = Form(...),
        file: UploadFile = File(...),
    ):
        """Upload a local video file and attach it to a shot's optional video slot."""
        owner = owner_of(request)
        filename = Path(file.filename or "clip.mp4").name
        ext = Path(filename).suffix.lower()
        if ext not in VIDEO_EXTENSIONS:
            raise H3Error("Upload an MP4, WebM, or MOV video file.")
        _, result = project(name)
        root = export.deps.runtime_config().output_dir
        initial_audio = Path(result) if result else planning_audio(name, root)
        staging_dir = visuals.stills_dir(initial_audio, root) / "videos"
        staging_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = staging_dir / f".upload-{uuid.uuid4().hex}{ext}.part"
        total_bytes = 0
        try:
            with tmp_path.open("wb") as out:
                while True:
                    chunk = await file.read(SLOT_VIDEO_UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > SLOT_VIDEO_UPLOAD_MAX_BYTES:
                        raise H3Error(
                            f"Uploaded video exceeds the {SLOT_VIDEO_UPLOAD_MAX_BYTES // (1024 * 1024)} MB limit."
                        )
                    out.write(chunk)
            if total_bytes <= 0:
                raise H3Error("The uploaded video file is empty.")
            with runs.lock:
                check_available(owner, name)
            with project_lock(name):
                _, audio, _mix_settings, settings = mix_of(name, strict=True)
                saved = visuals.read_plan(audio, settings["limit"])
                if saved is None:
                    raise H3Error("Plan shots first.")
                idx, row = _find_shot_in_plan(saved["plan"], index=index)
                shot_id = row.get("id") or f"shot_{idx + 1}"
                videos_dir = visuals.stills_dir(audio, root) / "videos"
                videos_dir.mkdir(parents=True, exist_ok=True)
                safe_id = re.sub(r"[^A-Za-z0-9_-]+", "-", shot_id).strip("-") or f"shot-{idx + 1}"
                stored_name = f"{safe_id}-{uuid.uuid4().hex[:8]}{ext}"
                os.replace(tmp_path, videos_dir / stored_name)
                plan = edit_shot(
                    saved["plan"],
                    idx,
                    video={
                        "enabled": True,
                        "state": "ready",
                        "source": "upload",
                        "media_file": stored_name,
                        "origin": "project",
                    },
                )
                save_project_plan(store, name, audio, saved["style"], saved["limit"], plan, runtime=export.deps.runtime_config)
            return {**payload(owner, name), "message": f"Attached {filename} to Shot {idx + 1}."}
        finally:
            await file.close()
            tmp_path.unlink(missing_ok=True)

    @app.post(f"{api}/project/video/h3-backend", include_in_schema=False)
    @guarded
    def set_soundstage_h3_backend(name: str, request: Request, body: dict = Body(default={})):
        """Switch the shared MiniMax H3 execution backend (`auto`, `tela`, or `comfyui`) from Soundstage."""
        from h3_app.tela_sidecar import H3_BACKEND_CHOICES, set_h3_backend_mode

        owner = owner_of(request)
        runtime_fn = getattr(getattr(export, "deps", None), "runtime_config", None)
        runtime = runtime_fn() if callable(runtime_fn) else None
        chosen = set_h3_backend_mode(str((body or {}).get("mode") or ""), runtime=runtime)
        label = dict((v, lbl) for lbl, v in H3_BACKEND_CHOICES).get(chosen, chosen)
        return {**payload(owner, name), "message": f"MiniMax H3 video backend set to {label}."}

    @app.post(f"{api}/project/video/slot-video/generate", include_in_schema=False)
    @guarded
    def generate_slot_video(name: str, request: Request, body: dict = Body(default={})):
        """Generate a single shot's optional video clip or auto-generate all planned video slots."""
        owner = owner_of(request)
        if not has_gpu():
            raise H3Error(
                "Video generation needs the GPU in Studio. You can still Select from Media or Upload a clip, "
                "or leave the slot planned (it will hide cleanly in playback and export)."
            )
        get_services = getattr(export.deps, "generation_services", None)
        services = get_services() if callable(get_services) else None
        if services is None:
            raise H3Error(
                "No local video generator service is configured here. Select a clip from Media or Upload one."
            )
        routing_preview = soundstage_h3_routing_payload(owner, export)
        if routing_preview.get("blocked"):
            raise H3Error(str(routing_preview.get("reason") or "Selected settings are incompatible with Tela-only mode."))
        which = str(body.get("which") or "").strip().lower()
        all_planned = bool(body.get("all_planned")) or which == "missing"
        all_enabled = bool(body.get("all_enabled")) or which == "all"
        only = body.get("only")
        single_index = body.get("index")
        with runs.lock:
            check_available(owner, name)
            _, audio, mix_settings, settings = mix_of(name, strict=True)
            saved = visuals.read_plan(audio, settings["limit"])
            if saved is None:
                raise H3Error("Plan shots first.")
            rows = saved["plan"].get("shots") or []
            if all_enabled:
                targets = [
                    i for i, r in enumerate(rows)
                    if isinstance(r.get("video"), dict) and r["video"].get("enabled")
                ]
                if not targets:
                    raise H3Error("Enable at least one shot video slot before generating videos.")
            elif all_planned:
                targets = [i for i, r in enumerate(rows) if video_slot_is_planned(r.get("video"))]
                if not targets:
                    raise H3Error("Every enabled video slot already has a clip attached.")
            elif isinstance(only, list) and only:
                targets = [_find_shot_in_plan(saved["plan"], index=int(item))[0] for item in only]
            else:
                idx, _row = _find_shot_in_plan(saved["plan"], index=single_index)
                targets = [idx]
            from .production_tools import unlocked
            targets = unlocked(rows, project(name)[0], targets, body.get("shot_ids"))
            if not targets:
                raise H3Error("The selected video slots are protected. Unlock them before generating.")
            enhance_prompt = (
                bool(body["enhance_prompt"])
                if "enhance_prompt" in body and body["enhance_prompt"] is not None
                else bool(settings.get("enhance_video_prompt"))
            )
            runtime = export.deps.runtime_config()
            session = session_of(request)
            folder = visuals.stills_dir(audio, runtime.output_dir)
            videos_dir = folder / "videos"
            videos_dir.mkdir(parents=True, exist_ok=True)

            def work(run: PageRun):
                from h3_app.generation import h3 as h3_generation

                done = 0
                for pos, target_idx in enumerate(targets, 1):
                    if run.stop_requested:
                        return
                    cur_saved = visuals.read_plan(audio, settings["limit"]) or saved
                    cur_rows = cur_saved["plan"].get("shots") or []
                    if target_idx >= len(cur_rows):
                        continue
                    row = cur_rows[target_idx]
                    shot_id = row.get("id") or f"shot_{target_idx + 1}"
                    clip_guard = PublicationGuard.capture(store.soundstage_project(name)[0], shot_row=row, shot_id=shot_id)
                    dur = _shot_duration(cur_saved, mix_settings, settings, target_idx)
                    v_slot = normalize_video_slot(row.get("video"), shot_duration=dur) or {}
                    win = v_slot.get("window") or {}
                    clip_dur = float((win.get("end") or dur) - (win.get("start") or 0.0))
                    width, height = _slot_target_resolution(settings, v_slot.get("rect"))
                    if enhance_prompt:
                        run.status = f"Enhancing video prompt {pos}/{len(targets)} · Shot {target_idx + 1}…"
                    prompt = _compose_slot_video_prompt(
                        v_slot,
                        row,
                        settings,
                        target_idx,
                        enhance_prompt=enhance_prompt,
                        owner=owner,
                        export=export,
                        body=body,
                        runtime=runtime,
                        duration=clip_dur,
                        width=width,
                        height=height,
                    )
                    if run.stop_requested:
                        return
                    from h3_app.tela_sidecar import describe_h3_backend_routing

                    req, run_ctx, req_vals = _h3_slot_request_and_context(
                        owner,
                        export,
                        prompt=prompt,
                        duration=clip_dur,
                        width=width,
                        height=height,
                    )
                    slot_routing = describe_h3_backend_routing(req, runtime, requested_values=req_vals)
                    slot_backend = str(slot_routing.get("active_backend") or "comfyui")
                    backend_tag = "Tela" if slot_backend == "tela" else "ComfyUI"
                    run.status = f"Generating video {pos}/{len(targets)} · Shot {target_idx + 1} ({width}×{height} · {backend_tag})…"
                    output_path = None
                    last_status = ""

                    def generate_clip(_batch_count=1, *, _req=req, _ctx=run_ctx):
                        yield from h3_generation.generate(_req, services, runtime, run_context=_ctx)

                    callback = owned_generation(generate_clip, "h3", input_names=("batch_count",))
                    try:
                        for update in run_job(run, owner, session, "h3", [1], callback):
                            if run.stop_requested:
                                return
                            if update.status:
                                last_status = str(update.status)
                                run.status = f"Video {pos}/{len(targets)} (Shot {target_idx + 1}) · {last_status.splitlines()[0]}"
                            raw_out = getattr(update, "output", None)
                            if isinstance(raw_out, list) and raw_out:
                                raw_out = raw_out[0]
                            elif isinstance(raw_out, dict):
                                raw_out = raw_out.get("value") or raw_out.get("path")
                            if raw_out:
                                output_path = Path(str(raw_out))
                    finally:
                        run.job_id = None
                    if run.stop_requested:
                        return
                    if not output_path or not output_path.is_file():
                        detail = f": {last_status.splitlines()[0]}" if last_status else ""
                        raise H3Error(f"Video generation did not produce a clip for Shot {target_idx + 1}{detail}")
                    safe_id = re.sub(r"[^A-Za-z0-9_-]+", "-", shot_id).strip("-") or f"shot-{target_idx + 1}"
                    stored_name = f"{safe_id}-{uuid.uuid4().hex[:8]}{output_path.suffix.lower() or '.mp4'}"
                    copyfile(output_path, videos_dir / stored_name)
                    with project_lock(name):
                        latest_saved = visuals.read_plan(audio, settings["limit"]) or cur_saved
                        video_patch = {
                            "enabled": True,
                            "state": "ready",
                            "source": "generate",
                            "backend": slot_backend,
                            "media_file": stored_name,
                            "origin": "project",
                        }
                        ok, cur_idx, _reason = clip_guard.can_publish_shot(latest_saved["plan"], fallback_index=target_idx)
                        if not ok or cur_idx is None:
                            with editing(store, name, bump=None) as cur_data:
                                stage_unapplied_output(cur_data, shot_id, "video", video_patch)
                            run.message = f"Shot {target_idx + 1} changed while generating video; saved clip as staged candidate."
                            run.revision += 1
                            continue
                        new_plan = edit_shot(
                            latest_saved["plan"],
                            cur_idx,
                            video=video_patch,
                        )
                        save_project_plan(store, name, audio, latest_saved["style"], latest_saved["limit"], new_plan, runtime=export.deps.runtime_config)
                    done += 1
                    run.revision += 1
                run.status = f"Generated {done} video clip{'s' if done != 1 else ''}."

            run = PageRun(owner, name, VIDEO_SLOT_RUN)
            run.status = f"Preparing to generate {len(targets)} video clip{'s' if len(targets) != 1 else ''}…"
            runs.start(run, work)
        return {"video_run": run.public(None)}
