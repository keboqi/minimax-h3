"""Presentation fields for the Media inspector."""

import json
from pathlib import Path
import time
from typing import Any

from h3_app.jobs import JOBS
from h3_app.layered_images import layer_project_path, read_layer_project


def _format_bytes(size: int | float | None) -> str:
    if size is None or size < 0:
        return ""
    if size >= 1 << 30:
        return f"{size / (1 << 30):.1f} GB"
    if size >= 1 << 20:
        return f"{size / (1 << 20):.1f} MB"
    return f"{max(1, round(size / 1024))} KB"


def structured_metadata(
    file: Path,
    mode: str,
    snapshot: dict[str, Any] | None,
    metadata: dict[str, Any] | None,
    *,
    layered: bool = False,
) -> tuple[str, list[dict[str, str]], dict[str, Any]]:
    snap = snapshot if isinstance(snapshot, dict) else {}
    nested = snap.get("settings") if isinstance(snap.get("settings"), dict) else {}
    meta = metadata if isinstance(metadata, dict) else {}
    media_meta = meta.get("_media") if isinstance(meta.get("_media"), dict) else {}

    def lookup(*keys: str) -> Any:
        for source in (snap, nested, meta, media_meta):
            for key in keys:
                value = source.get(key)
                if value not in (None, "", [], {}):
                    return value
        return None

    prompt = ""
    for key in ("prompt", "scene_prompt", "ltx25_prompt", "lyrics", "script", "caption"):
        raw = snap.get(key) if key in snap else nested.get(key)
        if isinstance(raw, str) and raw.strip():
            text = raw.strip()
            if key == "ltx25_prompt" and text.startswith("{"):
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, dict):
                        text = str(parsed.get("plan") or "").strip()
                except ValueError:
                    pass
            if text:
                prompt = text
                break

    try:
        stat = file.stat()
        size_str = _format_bytes(stat.st_size)
        created_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(stat.st_mtime))
    except OSError:
        size_str, created_str = "", ""

    engine = str(lookup("family") or mode)
    parameters: list[dict[str, str]] = []

    def add_param(label: str, value: Any) -> None:
        if value in (None, "", [], {}):
            return
        text = str(value).strip()
        if text:
            parameters.append({"label": label, "value": text})

    add_param("Engine", lookup("family"))
    add_param("Method", lookup("method", "option"))
    add_param("Model", lookup("model", "model_variant", "seedvr2_model", "ltx25_model", "checkpoint"))

    resolution = lookup("resolution", "upscale_resolution", "size")
    width, height = lookup("width"), lookup("height")
    if not resolution and width and height:
        resolution = f"{width} × {height}"
    add_param("Resolution", resolution)

    fps = lookup("fps", "frame_rate")
    frames = lookup("num_frames", "frames", "length")
    duration = lookup("duration", "seconds")
    timing_parts = []
    if duration is not None:
        timing_parts.append(f"{duration}s" if isinstance(duration, (int, float)) else str(duration))
    if frames is not None:
        timing_parts.append(f"{frames} frames")
    if fps is not None:
        timing_parts.append(f"{fps} fps")
    if timing_parts:
        add_param("Timing", " · ".join(timing_parts))

    steps = lookup("steps", "num_inference_steps")
    cfg = lookup("cfg", "guidance", "guidance_scale")
    if steps is not None or cfg is not None:
        step_parts = []
        if steps is not None:
            step_parts.append(f"{steps} steps")
        if cfg is not None:
            step_parts.append(f"CFG {cfg}")
        add_param("Sampling", " · ".join(step_parts))

    add_param("Creativity", lookup("creativity"))
    add_param("Temperature", lookup("temperature"))
    add_param("Language", lookup("target_lang", "target_language", "language"))
    if layered:
        try:
            proj_info = read_layer_project(layer_project_path(file.resolve()))
            add_param("Layers", f"{len(proj_info.get('layers') or ())} editable plates")
            if not resolution and proj_info.get("width") and proj_info.get("height"):
                add_param("Dimensions", f"{proj_info['width']} × {proj_info['height']} px")
        except Exception:
            add_param("Layers", "Editable stack")

    add_param("Seed", lookup("seed"))
    add_param("File size", size_str)

    protected = False
    try:
        protected = bool(JOBS.references_path(str(file)))
    except Exception:
        protected = False

    summary = {
        "engine": engine,
        "created": created_str,
        "file_size": size_str,
        "protected": protected,
    }
    return prompt, parameters, summary
