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
    model3d_slot_is_planned,
    model3d_slot_is_ready,
    normalize_hyperframe,
    normalize_mode,
    normalize_model3d_slot,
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
MODEL3D_EXTENSIONS = frozenset({".glb"})
IMAGE_SOURCE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
VIDEO_MIME = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
}
VIDEO_SLOT_RUN = "video_slot"
MODEL3D_SLOT_RUN = "model3d_slot"
HYPERFRAME_RUN = "hyperframe"
SLOT_VIDEO_UPLOAD_CHUNK_BYTES = 256 * 1024
SLOT_VIDEO_UPLOAD_MAX_BYTES = 250 * 1024 * 1024
SLOT_MODEL3D_UPLOAD_MAX_BYTES = 150 * 1024 * 1024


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


def shot_model3d_url(name: str, media_file: str, origin: str = "project") -> str:
    return (
        f"/soundstage/api/video/model3d?name={quote(name)}"
        f"&file={quote(media_file)}&origin={quote(origin or 'project')}"
    )


def shot_model3d_concept_url(name: str, media_file: str) -> str:
    return f"/soundstage/api/video/model3d-concept?name={quote(name)}&file={quote(media_file)}"


def resolve_shot_model3d_concept_path(media_file: str, *, stills_folder: Path) -> Path | None:
    """Resolve a generated clean-background 3D concept image inside ``stills_folder/models3d``."""
    raw = str(media_file or "").strip()
    if not raw or ".." in Path(raw).parts:
        return None
    base = (Path(stills_folder) / "models3d").resolve()
    candidate = (base / Path(raw).name).resolve()
    if not candidate.is_relative_to(base):
        return None
    if candidate.suffix.lower() not in IMAGE_SOURCE_EXTENSIONS or not candidate.is_file():
        return None
    return candidate


def resolve_model3d_image_engine(
    slot: dict[str, Any] | None,
    settings: dict[str, Any],
    engines: list[tuple[str, str]],
    *,
    requested: str = "",
) -> tuple[str, str]:
    """Resolve the image generation engine for text-to-3D.

    Priority: explicit request override -> per-shot ``model3d.image_engine`` ->
    project ``video_model3d_engine`` -> project ``video_engine`` (draw shots default).
    Returns ``(engine_id, engine_label)``.
    """
    label_by_id = {engine_id: label for label, engine_id in (engines or ())}
    for raw in (
        requested,
        (slot or {}).get("image_engine") if isinstance(slot, dict) else "",
        settings.get("model3d_engine"),
        settings.get("engine"),
    ):
        cand = str(raw or "").strip()
        if not cand:
            continue
        if not label_by_id or cand in label_by_id:
            return cand, label_by_id.get(cand, cand)
        if cand == str(requested or "").strip():
            raise H3Error(f"Unknown 3D image generation model: {cand}")
    if engines:
        first_label, first_id = engines[0]
        return first_id, first_label
    raise H3Error("No image generation model is available to create the 3D concept image.")


def compose_model3d_concept_prompt(
    slot: dict[str, Any] | None,
    row: dict[str, Any],
    settings: dict[str, Any],
    target_idx: int,
    *,
    prompt_override: str = "",
    image_engine: str = "",
) -> str:
    """Turn a 3D object text prompt into a clean-background or transparent isolated reference prompt."""
    base = str(
        prompt_override
        or (slot.get("description") if isinstance(slot, dict) else "")
        or row.get("beat")
        or row.get("prompt")
        or ""
    ).strip()
    if not base:
        base = f"Hero 3D prop object for shot {target_idx + 1}"
    if str(image_engine or "").strip() == "nano_banana":
        clean_frame = (
            f"Single isolated 3D subject reference of {base}. "
            "Centered full-subject view at a slight three-quarter angle, entire subject completely visible "
            "with generous margin around all edges, isolated on a true empty transparent background "
            "(do not paint any checkerboard pattern, grid, ground shadow, or backdrop), even soft diffused "
            "studio lighting, sharp crisp silhouette, no background scenery, no extra props, no text, "
            "labels or watermarks."
        )
    else:
        clean_frame = (
            f"Single isolated 3D object reference of {base}. "
            "Centered full-object view at a slight three-quarter angle, entire object completely visible "
            "with generous margin around all edges, resting on a completely clean solid uniform neutral "
            "light-grey studio background, even soft diffused studio lighting, sharp crisp silhouette, "
            "no checkerboard pattern, no grid, no background scenery, no extra props, no people holding it, "
            "no text, labels or watermarks."
        )
    match_style = True if not isinstance(slot, dict) or slot.get("match_style") is None else bool(slot.get("match_style"))
    style_text = str(settings.get("style") or "").strip() if match_style else ""
    if style_text and style_text.casefold() not in base.casefold():
        bg_note = "pure transparent background" if str(image_engine or "").strip() == "nano_banana" else "clean uniform neutral studio background"
        return f"{clean_frame}\nRendering style (keep the {bg_note}): {style_text}"
    return clean_frame


def _prepare_model3d_image_options(export, owner: str, engine: str) -> dict[str, Any]:
    """Build single-image 1:1 square options for the chosen image engine on clean/transparent studio output."""
    from h3_app.hosted_image import HOSTED_IMAGE_PROVIDERS, is_nano_banana_3

    controller = export.controller
    captured = dict(zip(controller.fields, export.values(owner), strict=True))
    captured.update(
        qwen__batch_count=1,
        qwen__batch_edit_inputs=False,
        moss_image__layout="",
        flux3__layout="",
        qwen__output_resolution_1k=None,
        qwen__output_resolution_2k=None,
        gpt_image__batch_count=1,
        ideogram46__batch_count=1,
        **{f"{name}__batch_count": 1 for name in HOSTED_IMAGE_PROVIDERS},
    )
    visuals._size(engine, captured, visuals.PORTRAIT_SIZE, visuals.PORTRAIT_SIZE)
    if engine == "nano_banana":
        captured["nano_banana__task"] = "standard"
        nb_model = str(captured.get("nano_banana__model") or "")
        captured["nano_banana__background"] = "transparent" if (not nb_model or is_nano_banana_3(nb_model)) else "auto"
    return captured


def _resolve_shot_media_path(
    media_file: str,
    origin: str,
    *,
    subdir: str,
    extensions: frozenset[str],
    stills_folder: Path,
    output_dir: Path,
) -> Path | None:
    raw = str(media_file or "").strip()
    if not raw or ".." in Path(raw).parts:
        return None
    if origin == "media":
        base = Path(output_dir).resolve()
        candidate = (base / raw).resolve()
    else:
        base = (Path(stills_folder) / subdir).resolve()
        candidate = (base / Path(raw).name).resolve()
    if not candidate.is_relative_to(base):
        return None
    if candidate.suffix.lower() not in extensions or not candidate.is_file():
        return None
    return candidate


def resolve_shot_model3d_path(
    media_file: str,
    origin: str,
    *,
    stills_folder: Path,
    output_dir: Path,
) -> Path | None:
    """Resolve an attached shot 3D GLB file safely within the project's models3d dir or Media output_dir."""
    return _resolve_shot_media_path(
        media_file, origin, subdir="models3d", extensions=MODEL3D_EXTENSIONS,
        stills_folder=stills_folder, output_dir=output_dir,
    )


def _walk_media_files(output_dir: Path, extensions: frozenset[str], *, query: str = "", limit: int = 80) -> list[dict[str, Any]]:
    root = Path(output_dir).resolve()
    if not root.is_dir():
        return []
    needle = query.strip().casefold()
    found_files: list[tuple[float, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames
            if not d.startswith(".") and d not in ("soundstage_takes", "ming_layer_staging")
        ]
        for fname in filenames:
            ext = Path(fname).suffix.lower()
            if ext not in extensions:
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


def list_media_models3d(output_dir: Path, *, query: str = "", limit: int = 80) -> list[dict[str, Any]]:
    """List 3D GLB assets available in Media (``output_dir``) newest-first."""
    return _walk_media_files(output_dir, MODEL3D_EXTENSIONS, query=query, limit=limit)


def list_media_images(output_dir: Path, *, query: str = "", limit: int = 80) -> list[dict[str, Any]]:
    """List raster images in Media (``output_dir``) newest-first for image-to-3D generation."""
    return _walk_media_files(output_dir, IMAGE_SOURCE_EXTENSIONS, query=query, limit=limit)


def resolve_shot_video_path(
    media_file: str,
    origin: str,
    *,
    stills_folder: Path,
    output_dir: Path,
) -> Path | None:
    """Resolve an attached shot video file safely within the project's videos dir or Media output_dir."""
    return _resolve_shot_media_path(
        media_file, origin, subdir="videos", extensions=VIDEO_EXTENSIONS,
        stills_folder=stills_folder, output_dir=output_dir,
    )


def list_media_videos(output_dir: Path, *, query: str = "", limit: int = 80) -> list[dict[str, Any]]:
    """List video clips available in Media (``output_dir``) newest-first."""
    return _walk_media_files(output_dir, VIDEO_EXTENSIONS, query=query, limit=limit)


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
        model3d = normalize_model3d_slot(row.get("model3d"), shot_duration=dur)
        model3d_url = ""
        if model3d_slot_is_ready(model3d):
            resolved_m3d = resolve_shot_model3d_path(
                model3d["media_file"],
                model3d.get("origin") or "project",
                stills_folder=folder,
                output_dir=root,
            )
            if resolved_m3d is not None:
                model3d_url = shot_model3d_url(name, model3d["media_file"], model3d.get("origin") or "project")
        html_doc, _manifest = resolve_hyperframe_html(
            shot_id,
            hf,
            stills_folder=folder,
            duration=dur,
            video=video,
            video_url=video_url,
            model3d=model3d,
            model3d_url=model3d_url,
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
        model3d = normalize_model3d_slot(row.get("model3d"), shot_duration=dur)
        html_doc, manifest = resolve_hyperframe_html(
            shot_id,
            hf,
            stills_folder=folder,
            duration=dur,
            video=video,
            video_url="",
            model3d=model3d,
            model3d_url="",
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
            model3d = normalize_model3d_slot(row.get("model3d"), shot_duration=dur)
            existing_html = None
            if body.get("revise"):
                existing_html, _ = resolve_hyperframe_html(
                    shot_id, hf, stills_folder=folder, duration=dur, video=video, video_url="", model3d=model3d, model3d_url="", authoring=False,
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
                model3d=model3d,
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

    # -- Optional 3D Object (.glb) slot routes (mirrors optional video slot) --
    @app.get(f"{api}/video/media-models3d", include_in_schema=False)
    @guarded
    def media_library_models3d(name: str, request: Request, q: str = "", limit: int = 80):
        """List 3D .glb objects from Media so users can attach one directly into a shot/HyperFrame."""
        owner_of(request)
        root = export.deps.runtime_config().output_dir
        items = list_media_models3d(root, query=q, limit=limit)
        for item in items:
            item["url"] = shot_model3d_url(name, item["rel_path"], "media")
        return {"items": items}

    @app.get(f"{api}/video/media-images", include_in_schema=False)
    @guarded
    def media_library_images(name: str, request: Request, q: str = "", limit: int = 80):
        """List raster images from Media so users can convert an existing image into a 3D object for a shot."""
        owner_of(request)
        root = export.deps.runtime_config().output_dir
        items = list_media_images(root, query=q, limit=limit)
        for item in items:
            item["url"] = f"/soundstage/api/video/media-image?name={quote(name)}&file={quote(item['rel_path'])}"
        return {"items": items}

    @app.get(f"{api}/video/media-image", include_in_schema=False)
    def serve_media_image(name: str, file: str, request: Request):
        with found():
            owner_of(request)
        raw = str(file or "").strip()
        if not raw or ".." in Path(raw).parts:
            raise not_found()
        root = Path(export.deps.runtime_config().output_dir).resolve()
        candidate = (root / raw).resolve()
        if not candidate.is_relative_to(root) or candidate.suffix.lower() not in IMAGE_SOURCE_EXTENSIONS or not candidate.is_file():
            raise not_found()
        return file_response(candidate, request=request)

    @app.get(f"{api}/video/model3d", include_in_schema=False)
    def serve_shot_model3d(name: str, file: str, request: Request, origin: str = "project"):
        """Serve an attached project 3D GLB file or Media Library 3D GLB file."""
        with found():
            owner_of(request)
            _, result = project(name)
            audio = Path(result) if result else planning_audio(name, export.deps.runtime_config().output_dir)
        root = export.deps.runtime_config().output_dir
        folder = visuals.stills_dir(audio, root)
        resolved = resolve_shot_model3d_path(file, origin, stills_folder=folder, output_dir=root)
        if resolved is None:
            raise not_found()
        return file_response(
            resolved,
            request=request,
            media_type="model/gltf-binary",
            immutable=(origin == "project"),
        )

    @app.get(f"{api}/video/model3d-concept", include_in_schema=False)
    def serve_shot_model3d_concept(name: str, file: str, request: Request):
        """Serve a shot's generated clean-background 3D concept image preview."""
        with found():
            owner_of(request)
            _, result = project(name)
            audio = Path(result) if result else planning_audio(name, export.deps.runtime_config().output_dir)
        root = export.deps.runtime_config().output_dir
        folder = visuals.stills_dir(audio, root)
        resolved = resolve_shot_model3d_concept_path(file, stills_folder=folder)
        if resolved is None:
            raise not_found()
        return file_response(resolved, request=request, immutable=True)

    @app.post(f"{api}/project/video/slot-model3d/upload", include_in_schema=False)
    @guarded
    async def upload_slot_model3d(
        name: str,
        request: Request,
        index: int = Form(...),
        file: UploadFile = File(...),
    ):
        """Upload a local .glb file and attach it to a shot's optional 3D object slot."""
        owner = owner_of(request)
        filename = Path(file.filename or "object.glb").name
        ext = Path(filename).suffix.lower()
        if ext not in MODEL3D_EXTENSIONS:
            raise H3Error("Upload a binary glTF 2.0 (.glb) 3D model file.")
        _, result = project(name)
        root = export.deps.runtime_config().output_dir
        initial_audio = Path(result) if result else planning_audio(name, root)
        staging_dir = visuals.stills_dir(initial_audio, root) / "models3d"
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
                    if total_bytes > SLOT_MODEL3D_UPLOAD_MAX_BYTES:
                        raise H3Error(
                            f"Uploaded 3D file exceeds the {SLOT_MODEL3D_UPLOAD_MAX_BYTES // (1024 * 1024)} MB limit."
                        )
                    out.write(chunk)
            if total_bytes < 20:
                raise H3Error("The uploaded .glb file is empty or invalid.")
            with tmp_path.open("rb") as fh:
                if fh.read(4) != b"glTF":
                    raise H3Error("Invalid binary glTF (.glb) header.")
            with runs.lock:
                check_available(owner, name)
            with project_lock(name):
                _, audio, _mix_settings, settings = mix_of(name, strict=True)
                saved = visuals.read_plan(audio, settings["limit"])
                if saved is None:
                    raise H3Error("Plan shots first.")
                idx, row = _find_shot_in_plan(saved["plan"], index=index)
                shot_id = row.get("id") or f"shot_{idx + 1}"
                models_dir = visuals.stills_dir(audio, root) / "models3d"
                models_dir.mkdir(parents=True, exist_ok=True)
                safe_id = re.sub(r"[^A-Za-z0-9_-]+", "-", shot_id).strip("-") or f"shot-{idx + 1}"
                stored_name = f"{safe_id}-{uuid.uuid4().hex[:8]}.glb"
                os.replace(tmp_path, models_dir / stored_name)
                plan = edit_shot(
                    saved["plan"],
                    idx,
                    model3d={
                        "enabled": True,
                        "state": "ready",
                        "source": "upload",
                        "media_file": stored_name,
                        "origin": "project",
                    },
                )
                save_project_plan(store, name, audio, saved["style"], saved["limit"], plan, runtime=export.deps.runtime_config)
            return {**payload(owner, name), "message": f"Attached 3D model {filename} to Shot {idx + 1}."}
        finally:
            await file.close()
            tmp_path.unlink(missing_ok=True)

    def _resolve_model3d_source_image(
        source_kind: str,
        *,
        m_slot: dict[str, Any],
        row: dict[str, Any],
        idx: int,
        media_rel: str,
        audio: Path,
        root: Path,
        folder: Path,
    ) -> tuple[Path, dict[str, Any] | None]:
        """Resolve an existing `concept`, `media_image`, or `shot_still` image for 3D generation/prep."""
        if source_kind == "concept":
            c_path = resolve_shot_model3d_concept_path(m_slot.get("concept_image") or "", stills_folder=folder)
            if c_path is None:
                raise H3Error("Generate a concept image first (Step 1) before building 3D or converting to RGBA.")
            return c_path, None
        if source_kind == "media_image":
            rel = str(media_rel or "").strip()
            if not rel or ".." in Path(rel).parts:
                raise H3Error("Choose an image from Media Library first.")
            cand = (root / rel).resolve()
            if not cand.is_relative_to(root) or cand.suffix.lower() not in IMAGE_SOURCE_EXTENSIONS or not cand.is_file():
                raise H3Error("The chosen Media image could not be found.")
            return cand, None
        if source_kind == "shot_still":
            record = visuals.read_stills(audio, root)
            shot_id = row.get("id") or f"shot_{idx + 1}"
            matched = None
            if record:
                matched = next((item for item in (record.get("shots") or []) if item.get("shot_id") == shot_id), None)
                if matched is None and 0 <= idx < len(record.get("shots") or []):
                    matched = record["shots"][idx]
            if not matched or not matched.get("image"):
                raise H3Error(
                    f"Shot {idx + 1} has no illustrated still yet. Generate from text, draw the shot first, or pick an image from Media Library."
                )
            cand = (folder / str(matched["image"])).resolve()
            if not cand.is_file():
                raise H3Error(f"Shot {idx + 1}'s still image is missing on disk.")
            return cand, matched
        raise H3Error("Choose a valid 3D source (concept, shot_still, or media_image).")

    def _run_model3d_concept_image(
        run: PageRun,
        *,
        owner: str,
        session,
        idx: int,
        row: dict[str, Any],
        m_slot: dict[str, Any],
        settings: dict[str, Any],
        img_engine: str,
        img_engine_label: str,
        prompt_override: str,
        models_dir: Path,
        safe_id: str,
        token: str,
        status_prefix: str,
    ) -> tuple[Path | None, str]:
        """Generate a clean/transparent concept image and copy it into `models_dir`."""
        concept_prompt = compose_model3d_concept_prompt(
            m_slot, row, settings, idx, prompt_override=prompt_override, image_engine=img_engine,
        )
        img_options = _prepare_model3d_image_options(export, owner, img_engine)
        run.status = f"{status_prefix} · Generating clean concept image with {img_engine_label}…"
        run.revision += 1
        generated_path: list[Path | None] = [None]

        def run_img():
            last_msg = "No image returned."
            for img_result, img_msg in export.controller.generate(
                img_engine, "Text to image", concept_prompt, [], img_options
            ):
                if run.stop_requested:
                    return
                msg_text = str(img_msg or "")
                if msg_text.startswith("Error:"):
                    raise H3Error(f"3D concept image failed ({img_engine_label}): {msg_text}")
                if msg_text:
                    last_msg = msg_text
                    run.status = f"{status_prefix} ({img_engine_label}) · {msg_text.splitlines()[0]}"
                    run.revision += 1
                if img_result:
                    picked_out = img_result[0] if isinstance(img_result, list) else img_result
                    if picked_out:
                        generated_path[0] = Path(str(picked_out))
                yield run.status
            if generated_path[0] is None or not generated_path[0].is_file():
                raise H3Error(f"3D concept image failed ({img_engine_label}): {last_msg}")

        cb = owned_generation(run_img, "drama3_visuals")
        try:
            for _ in run_job(run, owner, session, "drama3_visuals", [], cb):
                if run.stop_requested:
                    return None, ""
        finally:
            run.job_id = None
        if run.stop_requested or generated_path[0] is None:
            return None, ""
        raw_concept = generated_path[0]
        concept_ext = raw_concept.suffix.lower() if raw_concept.suffix.lower() in IMAGE_SOURCE_EXTENSIONS else ".png"
        concept_name = f"{safe_id}-{token}-concept{concept_ext}"
        concept_copy = models_dir / concept_name
        copyfile(raw_concept, concept_copy)
        return concept_copy, concept_name

    @app.post(f"{api}/project/video/slot-model3d/generate", include_in_schema=False)
    @guarded
    def generate_slot_model3d(name: str, request: Request, body: dict = Body(default={})):
        """Generate a 3D GLB object via Kandinsky3D (`text`, `concept`, `shot_still`, or `media_image`)."""
        from h3_app import kandinsky3d

        owner = owner_of(request)
        if not has_gpu():
            raise H3Error(
                "3D generation needs the GPU in Studio. You can still Select a .glb from Media or Upload one, "
                "or leave the slot planned (it will hide cleanly in playback and export)."
            )
        which = str(body.get("which") or "").strip().lower()
        all_planned = bool(body.get("all_planned")) or which == "missing"
        all_enabled = bool(body.get("all_enabled")) or which == "all"
        only = body.get("only")
        with runs.lock:
            check_available(owner, name)
            _, audio, mix_settings, settings = mix_of(name, strict=True)
            saved = visuals.read_plan(audio, settings["limit"])
            if saved is None:
                raise H3Error("Plan shots first.")
            rows = saved["plan"].get("shots") or []
            if all_enabled:
                targets = [i for i, r in enumerate(rows) if isinstance(r.get("model3d"), dict) and r["model3d"].get("enabled")]
                if not targets:
                    raise H3Error("Enable at least one shot 3D object slot before generating 3D objects.")
            elif all_planned:
                targets = [i for i, r in enumerate(rows) if model3d_slot_is_planned(r.get("model3d"))]
                if not targets:
                    raise H3Error("Every enabled 3D object slot already has a .glb attached.")
            elif isinstance(only, list) and only:
                targets = [_find_shot_in_plan(saved["plan"], index=int(item))[0] for item in only]
            else:
                targets = [_find_shot_in_plan(saved["plan"], shot_id=body.get("shot_id"), index=body.get("index"))[0]]
            from .production_tools import unlocked
            targets = unlocked(rows, project(name)[0], targets, body.get("shot_ids"))
            if not targets:
                raise H3Error("The selected 3D object slots are protected. Unlock them before generating.")

            runtime = export.deps.runtime_config()
            root = Path(runtime.output_dir).resolve()
            folder = visuals.stills_dir(audio, root)
            source_kind = str(body.get("source_kind") or "text").strip().lower()
            if source_kind not in ("text", "concept", "shot_still", "media_image"):
                raise H3Error("Choose a valid 3D generation source (text, concept, shot_still, or media_image).")
            k3d_opts = kandinsky3d.parse_kandinsky3d_options(body, strict=False)
            explicit_face_budget = body.get("face_preset") not in (None, "") or body.get("max_faces") not in (None, "")
            with_texture_override = body.get("with_texture")
            face_preset = k3d_opts["face_preset"]
            max_faces = k3d_opts["max_faces"]
            bg_mode = k3d_opts["background_mode"]
            sam31_prompt_override = k3d_opts["sam31_prompt"]
            bg_tolerance = k3d_opts["bg_tolerance"]
            seed = int(body.get("seed") if body.get("seed") not in (None, "") else -1)
            region_id = str(body.get("region_id") or "").strip()
            requested_engine = str(body.get("image_engine") or "").strip()
            prompt_override = str(body.get("prompt") or body.get("description") or "").strip()
            match_style_override = body.get("match_style")
            media_rel = str(body.get("media_image") or "").strip()

            # Validate upfront before claiming background run
            first_idx = targets[0]
            first_row = rows[first_idx]
            first_slot = normalize_model3d_slot(first_row.get("model3d")) or {}
            if source_kind == "text":
                if not hasattr(export.controller, "generate") or not callable(export.controller.generate):
                    raise H3Error(
                        "Text-to-3D image generation isn't configured here. Select a .glb from Media, upload one, "
                        "or convert an existing image."
                    )
                resolve_model3d_image_engine(first_slot, settings, export.engines, requested=requested_engine)
            else:
                _resolve_model3d_source_image(
                    source_kind, m_slot=first_slot, row=first_row, idx=first_idx,
                    media_rel=media_rel, audio=audio, root=root, folder=folder,
                )

            session = session_of(request)
            models_dir = folder / "models3d"
            models_dir.mkdir(parents=True, exist_ok=True)

            def work(run: PageRun):
                from h3_app.hosted_image import API_IMAGE_ENGINES
                from h3_app.provenance import write_snapshot
                from h3_models import resolve_hf_token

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
                    dur = _shot_duration(cur_saved, mix_settings, settings, target_idx)
                    m_slot = normalize_model3d_slot(row.get("model3d"), shot_duration=dur) or {}
                    if match_style_override is not None:
                        m_slot = {**m_slot, "match_style": bool(match_style_override)}
                    with_texture = (
                        bool(with_texture_override)
                        if with_texture_override is not None
                        else bool(m_slot.get("with_texture", True))
                    )
                    if explicit_face_budget:
                        slot_face_preset, slot_max_faces = face_preset, max_faces
                    elif m_slot.get("face_preset") or m_slot.get("max_faces"):
                        slot_face_preset, slot_max_faces = kandinsky3d.resolve_face_preset(
                            m_slot.get("face_preset"),
                            m_slot.get("max_faces"),
                            strict=False,
                        )
                    else:
                        slot_face_preset, slot_max_faces = face_preset, max_faces
                    guard = PublicationGuard.capture(store.soundstage_project(name)[0], shot_row=row, shot_id=shot_id)
                    safe_id = re.sub(r"[^A-Za-z0-9_-]+", "-", shot_id).strip("-") or f"shot-{target_idx + 1}"
                    token = uuid.uuid4().hex[:8]
                    step_prefix = f"3D {pos}/{len(targets)} · Shot {target_idx + 1}"

                    mask_path: Path | None = None
                    concept_name = ""
                    used_img_engine = ""
                    need_offload = False

                    if source_kind == "text":
                        img_engine, img_engine_label = resolve_model3d_image_engine(
                            m_slot, settings, export.engines, requested=requested_engine,
                        )
                        used_img_engine = img_engine
                        source_image, concept_name = _run_model3d_concept_image(
                            run, owner=owner, session=session, idx=target_idx, row=row, m_slot=m_slot,
                            settings=settings, img_engine=img_engine, img_engine_label=img_engine_label,
                            prompt_override=prompt_override if len(targets) == 1 else "",
                            models_dir=models_dir, safe_id=safe_id, token=token, status_prefix=f"{step_prefix} (1/2)",
                        )
                        if source_image is None:
                            return
                        need_offload = img_engine not in API_IMAGE_ENGINES
                    else:
                        source_image, matched_still = _resolve_model3d_source_image(
                            source_kind, m_slot=m_slot, row=row, idx=target_idx,
                            media_rel=media_rel, audio=audio, root=root, folder=folder,
                        )
                        if source_kind == "concept":
                            concept_name = source_image.name
                        elif source_kind == "shot_still" and region_id and matched_still:
                            from . import effects_pass

                            reg_file = folder / "masks" / f"{Path(matched_still['image']).stem}_{region_id}.png"
                            if reg_file.is_file():
                                mask_path = reg_file
                            else:
                                try:
                                    inv = effects_pass.inventory(
                                        audio, root, [{"index": target_idx, "shot_id": shot_id, "image_file": matched_still["image"], "beat": row.get("beat", "")}],
                                        [], project(name)[0], read_only=True,
                                    )
                                    for entry in inv:
                                        for reg in entry.get("regions") or []:
                                            if str(reg.get("id") or "") == region_id:
                                                mname = str(reg.get("mask_file") or reg.get("file") or "")
                                                if mname and (folder / "masks" / mname).is_file():
                                                    mask_path = folder / "masks" / mname
                                                    break
                                except Exception:
                                    pass

                    if run.stop_requested:
                        return
                    source_label = source_image.name
                    stored_name = f"{safe_id}-{token}.glb"
                    target_glb = models_dir / stored_name
                    reply_holder: dict[str, Any] = {}
                    stage_tag = "(2/2) · " if source_kind == "text" else ""

                    def run_k3d():
                        def on_progress(msg: str):
                            run.status = f"{step_prefix} {stage_tag}{msg}"
                            run.revision += 1

                        free_gpu_cb = getattr(export.deps, "free_gpu", None)
                        if free_gpu_cb is None and need_offload:
                            try:
                                from h3_ui import application as _app_mod

                                free_gpu_cb = getattr(_app_mod, "free_comfy_vram", None)
                            except Exception:
                                free_gpu_cb = None

                        reply_holder["reply"] = kandinsky3d.image_to_3d(
                            input_path=source_image,
                            output_path=target_glb,
                            with_texture=with_texture,
                            max_faces=slot_max_faces,
                            face_preset=slot_face_preset,
                            renderer=k3d_opts["renderer"],
                            mask_path=mask_path,
                            remove_background=(bg_mode == "rmbg"),
                            background_mode=bg_mode,
                            sam31_prompt=sam31_prompt_override,
                            bg_tolerance=bg_tolerance,
                            seed=seed,
                            render_preview=True,
                            keep_geometry=False,
                            force_offload=need_offload,
                            free_gpu=free_gpu_cb,
                            runtime=runtime,
                            hf_token=resolve_hf_token(),
                            report=on_progress,
                        )
                        yield f"Generated 3D model for Shot {target_idx + 1}"

                    callback = owned_generation(run_k3d, "drama3_visuals")
                    try:
                        for _ in run_job(run, owner, session, "drama3_visuals", [], callback):
                            if run.stop_requested:
                                return
                    finally:
                        run.job_id = None
                    if not target_glb.is_file():
                        raise H3Error(f"3D generation did not produce a GLB for Shot {target_idx + 1}.")

                    # Also publish a managed copy into Media Library so the user can view/interact/reuse it everywhere.
                    media_dir = (root / "h3" / "kandinsky3d").resolve()
                    media_dir.mkdir(parents=True, exist_ok=True)
                    media_copy = media_dir / f"kandinsky3d_{safe_id}_{token}.glb"
                    copyfile(target_glb, media_copy)
                    reply = reply_holder.get("reply") or {}
                    kandinsky3d.write_preview_sidecar(media_copy, reply.get("preview_png_base64"))
                    try:
                        write_snapshot(media_copy, {
                            "family": "Kandinsky3D",
                            "source_asset_ids": [uuid.uuid5(uuid.NAMESPACE_URL, source_image.resolve().as_uri()).hex],
                            "settings": {
                                "source": source_label,
                                "project": name,
                                "shot_id": shot_id,
                                "source_kind": source_kind,
                                **({"image_engine": used_img_engine} if used_img_engine else {}),
                                "with_texture": with_texture,
                                "face_preset": slot_face_preset,
                                "max_faces": slot_max_faces,
                                **{k: reply[k] for k in ("renderer", "uv_method") if reply.get(k)},
                                "background_mode": bg_mode,
                                "vertices": int(reply.get("vertices") or 0),
                                "faces": int(reply.get("faces") or 0),
                            },
                        })
                    except Exception:
                        pass

                    with project_lock(name):
                        latest_saved = visuals.read_plan(audio, settings["limit"]) or cur_saved
                        m3d_patch: dict[str, Any] = {
                            "enabled": True,
                            "state": "ready",
                            "source": "shot_still" if source_kind == "shot_still" else "generate",
                            "media_file": stored_name,
                            "origin": "project",
                            "source_image": source_label,
                            "with_texture": with_texture,
                            "face_preset": slot_face_preset,
                            "max_faces": slot_max_faces,
                        }
                        if concept_name:
                            m3d_patch["concept_image"] = concept_name
                        if requested_engine:
                            m3d_patch["image_engine"] = requested_engine
                        if prompt_override and len(targets) == 1:
                            m3d_patch["description"] = prompt_override
                        if match_style_override is not None:
                            m3d_patch["match_style"] = bool(match_style_override)
                        ok, cur_idx, _reason = guard.can_publish_shot(latest_saved["plan"], fallback_index=target_idx)
                        if not ok or cur_idx is None:
                            with editing(store, name, bump=None) as cur_data:
                                stage_unapplied_output(cur_data, shot_id, "model3d", m3d_patch)
                            run.message = f"Shot {target_idx + 1} changed while generating 3D model; saved as staged candidate."
                            run.revision += 1
                            continue
                        new_plan = edit_shot(latest_saved["plan"], cur_idx, model3d=m3d_patch)
                        save_project_plan(store, name, audio, latest_saved["style"], latest_saved["limit"], new_plan, runtime=export.deps.runtime_config)
                    done += 1
                    run.revision += 1
                run.message = f"Generated {done} 3D object{'s' if done != 1 else ''} (also saved to Media)."
                run.status = run.message
                run.revision += 1

            run = PageRun(owner, name, MODEL3D_SLOT_RUN)
            run.status = (
                f"Preparing to generate {len(targets)} 3D object{'s' if len(targets) != 1 else ''}…"
                if len(targets) > 1
                else f"Generating 3D object for Shot {targets[0] + 1}…"
            )
            runs.start(run, work)
        return {"video_run": run.public(None)}

    @app.post(f"{api}/project/video/slot-model3d/concept", include_in_schema=False)
    @guarded
    def generate_slot_model3d_concept(name: str, request: Request, body: dict = Body(default={})):
        """Step 1 of guided Text-to-3D: generate and inspect the clean concept image before running Kandinsky3D."""
        from h3_app.hosted_image import API_IMAGE_ENGINES

        owner = owner_of(request)
        with runs.lock:
            check_available(owner, name)
            _, audio, mix_settings, settings = mix_of(name, strict=True)
            saved = visuals.read_plan(audio, settings["limit"])
            if saved is None:
                raise H3Error("Plan shots first.")
            idx, row = _find_shot_in_plan(saved["plan"], shot_id=body.get("shot_id"), index=body.get("index"))
            if not hasattr(export.controller, "generate") or not callable(export.controller.generate):
                raise H3Error("Image generation isn't configured here.")
            dur = _shot_duration(saved, mix_settings, settings, idx)
            m_slot = normalize_model3d_slot(row.get("model3d"), shot_duration=dur) or {}
            requested_engine = str(body.get("image_engine") or "").strip()
            img_engine, img_engine_label = resolve_model3d_image_engine(
                m_slot, settings, export.engines, requested=requested_engine,
            )
            if not has_gpu() and img_engine not in API_IMAGE_ENGINES:
                raise H3Error(
                    f"Generating a concept image with {img_engine_label} needs the GPU in Studio. "
                    "Switch to an API image model (e.g. Nano Banana / GPT Image) or select an existing image."
                )
            prompt_override = str(body.get("prompt") or body.get("description") or "").strip()
            match_style_override = body.get("match_style")
            if match_style_override is not None:
                m_slot = {**m_slot, "match_style": bool(match_style_override)}
            runtime = export.deps.runtime_config()
            models_dir = visuals.stills_dir(audio, Path(runtime.output_dir).resolve()) / "models3d"
            models_dir.mkdir(parents=True, exist_ok=True)
            shot_id = row.get("id") or f"shot_{idx + 1}"
            safe_id = re.sub(r"[^A-Za-z0-9_-]+", "-", shot_id).strip("-") or f"shot-{idx + 1}"
            session = session_of(request)
            guard = PublicationGuard.capture(store.soundstage_project(name)[0], shot_row=row, shot_id=shot_id)

            def work(run: PageRun):
                from h3_app import kandinsky3d

                concept_copy, concept_name = _run_model3d_concept_image(
                    run, owner=owner, session=session, idx=idx, row=row, m_slot=m_slot,
                    settings=settings, img_engine=img_engine, img_engine_label=img_engine_label,
                    prompt_override=prompt_override, models_dir=models_dir, safe_id=safe_id,
                    token=uuid.uuid4().hex[:8], status_prefix=f"Shot {idx + 1}",
                )
                if concept_copy is None:
                    return
                info = kandinsky3d.inspect_conditioning_source(concept_copy)
                with project_lock(name):
                    latest_saved = visuals.read_plan(audio, settings["limit"]) or saved
                    m3d_patch: dict[str, Any] = {"enabled": True, "concept_image": concept_name}
                    if requested_engine:
                        m3d_patch["image_engine"] = requested_engine
                    if prompt_override:
                        m3d_patch["description"] = prompt_override
                    if match_style_override is not None:
                        m3d_patch["match_style"] = bool(match_style_override)
                    ok, cur_idx, _reason = guard.can_publish_shot(latest_saved["plan"], fallback_index=idx)
                    if ok and cur_idx is not None:
                        new_plan = edit_shot(latest_saved["plan"], cur_idx, model3d=m3d_patch)
                        save_project_plan(store, name, audio, latest_saved["style"], latest_saved["limit"], new_plan, runtime=export.deps.runtime_config)
                run.message = f"Concept image ready for Shot {idx + 1}: {info['summary']}"
                run.status = run.message
                run.revision += 1

            run = PageRun(owner, name, MODEL3D_SLOT_RUN)
            run.status = f"Generating 3D concept image for Shot {idx + 1} with {img_engine_label}…"
            runs.start(run, work)
        return {"video_run": run.public(None)}

    @app.post(f"{api}/project/video/slot-model3d/prepare", include_in_schema=False)
    @guarded
    def prepare_slot_model3d_cutout(name: str, request: Request, body: dict = Body(default={})):
        """Inspect, preview, or convert a shot's 3D source image into a clean transparent RGBA PNG."""
        import base64
        from h3_app import kandinsky3d

        owner = owner_of(request)
        _, audio, mix_settings, settings = mix_of(name, strict=True)
        saved = visuals.read_plan(audio, settings["limit"])
        if saved is None:
            raise H3Error("Plan shots first.")
        idx, row = _find_shot_in_plan(saved["plan"], shot_id=body.get("shot_id"), index=body.get("index"))
        runtime = export.deps.runtime_config()
        root = Path(runtime.output_dir).resolve()
        folder = visuals.stills_dir(audio, root)
        dur = _shot_duration(saved, mix_settings, settings, idx)
        m_slot = normalize_model3d_slot(row.get("model3d"), shot_duration=dur) or {}
        source_kind = str(body.get("source_kind") or "concept").strip().lower()
        source_image, _ = _resolve_model3d_source_image(
            source_kind, m_slot=m_slot, row=row, idx=idx,
            media_rel=str(body.get("media_image") or ""), audio=audio, root=root, folder=folder,
        )
        if bool(body.get("inspect_only")):
            return kandinsky3d.inspect_conditioning_source(source_image)

        opts = kandinsky3d.parse_kandinsky3d_options(body, strict=False)
        res = kandinsky3d.preview_conditioning_cutout(
            input_path=source_image,
            background_mode=opts["background_mode"],
            sam31_prompt=opts["sam31_prompt"],
            bg_tolerance=opts["bg_tolerance"],
            runtime=runtime,
        )
        rgba_bytes = res["rgba_png_bytes"]
        out: dict[str, Any] = {
            "method_used": res["method_used"],
            "fg_coverage": res["fg_coverage"],
            "warning": res["warning"],
            "preview_data_url": "data:image/png;base64," + base64.b64encode(rgba_bytes).decode("ascii"),
        }
        if bool(body.get("apply_to_concept")):
            shot_id = row.get("id") or f"shot_{idx + 1}"
            safe_id = re.sub(r"[^A-Za-z0-9_-]+", "-", shot_id).strip("-") or f"shot-{idx + 1}"
            models_dir = folder / "models3d"
            models_dir.mkdir(parents=True, exist_ok=True)
            rgba_name = f"{safe_id}-{uuid.uuid4().hex[:8]}-concept.png"
            (models_dir / rgba_name).write_bytes(rgba_bytes)
            with project_lock(name):
                latest_saved = visuals.read_plan(audio, settings["limit"]) or saved
                new_plan = edit_shot(latest_saved["plan"], idx, model3d={"enabled": True, "concept_image": rgba_name})
                save_project_plan(store, name, audio, latest_saved["style"], latest_saved["limit"], new_plan, runtime=export.deps.runtime_config)
            out.update(payload(owner, name))
            out["message"] = (
                f"Converted Shot {idx + 1} concept image to clean transparent RGBA "
                f"({res['method_used']}, {int(round(res['fg_coverage'] * 100))}% foreground)."
            )
        return out
