"""Remake in Create: edit an existing video with Viggle Remake on the MiniMax H3 settings.

The tab is a page of its own in a frame (:mod:`h3_ui.remake_page`). This module holds what the page
calls, plus a hidden Gradio bridge for what still lives in Gradio: the ``generate_remake`` API, the
H3 settings, and passing pictures to and from Media and the Image task.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import gradio as gr

from h3_app.capabilities import engines_for_task
from h3_app.catalog import DEFAULT_GEMINI_PROMPT_MODEL, DEFAULT_OPENAI_PROMPT_MODEL, QWEN_IMAGE21_DEFAULTS
from h3_app.errors import H3Error
from h3_app.generation.requests import QwenImage21Request
from h3_app.generation.results import GenerationUpdate
from h3_app.jobs import CURRENT_JOB
from h3_app.media_tools import probe_video_metadata
from h3_app.progress import no_progress
from h3_app.project_transfer import build_clear_takes_outcome
from h3_app.prompt_writers.remake import enhance_remake_prompt
from h3_app.prompt_writers.vidu_s3 import (
    enhance_vidu_s3_editing_prompt,
    enhance_vidu_s3_editing_timeline,
)
from h3_app.provenance import read_snapshot, snapshot_path, write_snapshot
from h3_app.vidu_s3 import (
    ATTRIBUTION_TEXT as VIDU_S3_ATTRIBUTION,
    DEFAULT_RESOLUTION as VIDU_S3_DEFAULT_RESOLUTION,
    DEFAULT_VARIANT as VIDU_S3_DEFAULT_VARIANT,
    EDITING_SECTIONS as VIDU_S3_EDITING_SECTIONS,
    LICENSE_SUMMARY as VIDU_S3_LICENSE_SUMMARY,
    MAX_EDITING_REFERENCES as VIDU_S3_MAX_REFERENCES,
    RESOLUTION_PRESETS as VIDU_S3_RESOLUTION_PRESETS,
    TASK_EDITING as VIDU_S3_TASK_EDITING,
    clear_draft_cache as clear_vidu_s3_draft_cache,
    draft_cache_stats as vidu_s3_draft_cache_stats,
    drafts_dir as vidu_s3_drafts_dir,
    missing_editing_sections as missing_vidu_s3_editing_sections,
    normalize_editing_timeline as normalize_vidu_s3_editing_timeline,
    normalize_resolution as normalize_vidu_s3_resolution,
    normalize_variant as normalize_vidu_s3_variant,
    refine_editing as refine_vidu_s3_editing_worker,
    remove_draft_artifacts as remove_vidu_s3_draft_artifacts,
    run_editing as run_vidu_s3_editing,
    vram_guidance as vidu_s3_vram_guidance,
)
from h3_app.remake import (
    AUTO_SHORT_EDGE, DEFAULT_SHORT_EDGE, EDIT, FPS, MAX_PICTURES, MIN_FRAMES, RECOMMENDED_MAX_FRAMES,
    REMAKE_CONTEXT_WINDOW_FRAMES, SHORT_EDGES, SINGLE_WINDOW_MAX_FRAMES, SWAP,
    RenderSize, check_pins, frames_for_seconds, missing_sections, output_size, remake_context_window_plan, render_size,
)
from h3_app.remake.align import align_image, comparison, load_image, measure_drift
from h3_app.remake.media import extract_frame, filmstrip, frame_seconds, has_untouched_source, splice_into_source, trim_source
from h3_app.remake.project import (
    CHANGED, FOLDER as REMAKE_FOLDER, RENDERED, STATE_NAMES, Selection, mark_chain, resize_project as apply_project_resize,
    window_inputs, window_takes, with_selection,
)
from h3_app.remake.runner import CONTINUE_REQUEST, RunOptions, WindowRunner
from h3_app.remake.windows import DEFAULT_WINDOW_FRAMES, needs_windows, render_frames, selection_frames
from h3_app.staging import file_content_sha256
from h3_app.storyboard import PROFILE_FIELDS
from h3_models import is_baked_turbo_profile

from ..image_library import build_image_input
from ..job_admission import family_busy, require_owner
from .controls import QUIET, bind_generation, generation_actions
from .feature import EngineDeps, EngineFeature

SLOTS = range(1, MAX_PICTURES + 1)
VIDU_S3 = "Vidu S3"
VALID_MODES = (SWAP, EDIT, VIDU_S3)
FINISHING_CONTROLS = {
    "postprocess": "generation_postprocess",
    "upscale_force_offload": "generation_force_offload",
    "upscale_resolution": "generation_upscale_resolution",
    "seedvr2_model": "generation_seedvr2_model",
    "ltx25_model": "ltx25_model",
}
DOCUMENTED_PROFILE = "Original"
READY = "Ready to generate."
RUN_BUTTON = "remake-generate"
# The engines that can repaint a frame. Qwen comes first, as the default: it edits frames best.
EDIT_MODELS = tuple(sorted((engine for engine in engines_for_task("Image") if engine.id in ("h3", "qwen", "gpt_image")),
                           key=lambda engine: engine.id != "qwen"))
EDIT_BRIDGE = "remake-edit-bridge-{}"
H3_MODE = "h3-conditioning-mode"
SETTINGS_BRIDGE = "remake-settings-bridge"
FRAME = ('<iframe class="h3-remake-frame" src="/remake/" title="Remake" '
         'allow="fullscreen" scrolling="no"></iframe>')

# Gradio has copied a scratch file into its own cache long before this.
SCRATCH_LIFETIME = 3600
# Uploads and extracted frames of selections that never became a project.
UPLOAD_LIFETIME = 7 * 24 * 3600
SWEEP_INTERVAL = 300
_LAST_SWEEP: dict[Path, float] = {}


def _maybe_sweep(directory: Path, lifetime: float, *, recursive: bool = False) -> None:
    now = time.monotonic()
    if now - _LAST_SWEEP.get(directory, 0.0) < SWEEP_INTERVAL:
        return
    _LAST_SWEEP[directory] = now
    cutoff = time.time() - lifetime
    entries = directory.rglob("*") if recursive else directory.iterdir()
    for path in entries:
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            pass  # Another request got there first, or the file is open on Windows.


def quick_edit_request(prompt: str, picture: str) -> QwenImage21Request:
    """Qwen Image 2.1's Fast preset editing ``picture`` at its own size."""
    defaults = QWEN_IMAGE21_DEFAULTS
    return QwenImage21Request(
        mode="Image edit", model_choice=defaults["model"], text_encoder_choice=defaults["text_encoder"], prompt=prompt,
        negative_prompt="", reference_images=(picture,), width=defaults["width"], height=defaults["height"],
        reference_resolution=defaults["reference_resolution"], match_input_size=True, seed=defaults["seed"],
        steps=defaults["steps"], cfg=defaults["cfg"], sampler_name=defaults["sampler"],
        scheduler=defaults["scheduler"], cache_device=defaults["cache_device"], cache_dtype=defaults["cache_dtype"],
        attention_backend=defaults["attention_backend"], accelerator=defaults["accelerator"],
        turbo_variant=defaults["turbo_variant"],
    )


def open_engine_js(task: str, engine: str, h3_mode: str | None = None) -> str:
    """Browser code that opens ``engine`` under ``task``, as clicking them in the top bar does.

    ``h3_mode`` is then clicked too: as with a person's click, the mode's own inputs appear.
    """
    choose_mode = f"""
  const mode = (tries) => {{
    const label = [...document.querySelectorAll("#{H3_MODE} label")]
      .find((item) => item.textContent.trim() === {h3_mode!r});
    if (label?.offsetParent) {{
      const input = label.querySelector("input");
      if (!input.checked) input.click();
    }} else if (tries > 0) setTimeout(() => mode(tries - 1), 100);
  }};
  mode(50);""" if h3_mode else ""
    return f"""() => {{
  const pick = (selector, text) => [...document.querySelectorAll(selector)]
    .find((label) => label.textContent.trim() === text)?.querySelector("input")?.click();
  pick(".h3-task-picker label", {task!r});
  // The task's engines arrive from the server, so an engine that isn't the default needs waiting for.
  const engine = (tries) => {{
    const label = [...document.querySelectorAll(".h3-engine-bar label")]
      .find((item) => item.textContent.trim() === {engine!r});
    if (label) label.querySelector("input")?.click();
    else if (tries > 0) setTimeout(() => engine(tries - 1), 100);
  }};
  requestAnimationFrame(() => requestAnimationFrame(() => engine({50 if engine else 0})));{choose_mode}
}}"""


@dataclass(frozen=True)
class RemakeView:
    """The hidden bridge: nothing here is seen; the page in the frame is the tab."""

    generation_inputs: list
    pictures: list[gr.Image]
    output: gr.Video
    run: gr.Button
    stop: gr.Button
    status: gr.Textbox
    edit_bridges: dict[str, gr.Button]
    settings_bridge: gr.Button


def _scratch_path(suffix: str) -> Path:
    """A new temporary path; old scratch files are swept periodically."""
    directory = Path(tempfile.gettempdir()) / "h3-remake"
    directory.mkdir(parents=True, exist_ok=True)
    _maybe_sweep(directory, SCRATCH_LIFETIME, recursive=False)
    return directory / f"{uuid.uuid4().hex}{suffix}"


@lru_cache(maxsize=256)
def _sha256_cached(path: Path, _size: int, _modified: int, _changed: int) -> str:
    return file_content_sha256(path)


def _cached_file_sha256(path: Path) -> str:
    try:
        stat = path.stat()
    except OSError:
        return file_content_sha256(path)
    return _sha256_cached(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=128)
def _probe_source(path: Path, _size: int, _modified: int, _changed: int):
    return probe_video_metadata(path)


def _source_metadata(path: Path):
    try:
        stat = path.stat()
    except OSError:
        return probe_video_metadata(path)
    return _probe_source(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _render_size(video, short_edge) -> RenderSize:
    metadata = _source_metadata(Path(video))
    return render_size(short_edge, metadata.width, metadata.height)


def selected_frames(start, end) -> int:
    return frames_for_seconds(float(end or 0) - float(start or 0))


def clock(frames: int) -> str:
    return f"{frames // (60 * FPS):02d}:{frames / FPS % 60:04.1f}"



def selection_text(start, end, max_window: int = SINGLE_WINDOW_MAX_FRAMES) -> str:
    if needs_windows(start, end, max_window):
        seconds = selection_frames(start, end) / FPS
        extra = " · sequential context windows" if int(max_window) > SINGLE_WINDOW_MAX_FRAMES else ""
        return (f"**{seconds:.2f} s** · longer than one window, so this renders in windows of up to "
                f"{int(max_window) / FPS:.1f} s{extra}")
    try:
        frames = render_frames(start, end, max_window)
    except H3Error:
        return f"Select at least {MIN_FRAMES / FPS:.2f} seconds."
    text = f"**{frames / FPS:.2f} s** · {frames} frames at {FPS} fps · frames come in steps of 17"
    if frames > SINGLE_WINDOW_MAX_FRAMES:
        text += " · sequential context windows (4 + 2 joint)"
    elif frames > RECOMMENDED_MAX_FRAMES:
        text += f" · Viggle recommends {RECOMMENDED_MAX_FRAMES} or fewer"
    return text


def filled_slots(pictures: Iterable[Any], pins: Iterable[Any]) -> tuple[list[Any], list[Any]]:
    """The filled pictures, in slot order, with their pins: tags follow this order."""
    kept = [(picture, pin) for picture, pin in zip(pictures, pins) if picture]
    return [picture for picture, _ in kept], [pin for _, pin in kept]


def resolved_pins(pin_frames: bool, pins: Iterable[Any]) -> tuple[int, ...]:
    return tuple(int(pin) for pin in pins) if pin_frames and all(pin is not None for pin in pins) else ()


def unedited_slot(pictures: Iterable[Any], originals: Mapping[str, str] | None) -> int | None:
    """The first slot still holding the frame exactly as it was extracted."""
    for slot, picture in zip(SLOTS, pictures):
        original = (originals or {}).get(str(slot))
        if picture and original and _cached_file_sha256(Path(picture)) == original:
            return slot
    return None


def readiness_message(video, start, end, prompt, pin_frames, originals, pictures, pins, *, long=False, window=0,
                      smart=True, request="", window_frames=None, auto_prompts=True, mode=SWAP,
                      vidu_segments=None) -> str:
    """Why Generate is unavailable, or a note beginning with :data:`READY`."""
    if not video:
        return "Add a source video to start."
    if mode == VIDU_S3:
        span = float(end or 0) - float(start or 0)
        if span < 0.4:
            return "Select at least 0.5 seconds of video to edit with Vidu S3."
        if vidu_segments:
            try:
                normalized = normalize_vidu_s3_editing_timeline(vidu_segments, span)
            except ValueError as exc:
                return str(exc)
            incomplete = [
                str(idx + 1)
                for idx, seg in enumerate(normalized)
                if missing_vidu_s3_editing_sections(seg["prompt"])
            ]
            if incomplete:
                return (
                    f"{READY} Tip: segment(s) {', '.join(incomplete)} are missing Vidu S3's six-section # headings."
                )
            return READY
        filled, _ = filled_slots(pictures, pins)
        if len(filled) > VIDU_S3_MAX_REFERENCES:
            return f"Vidu S3-Editing accepts at most {VIDU_S3_MAX_REFERENCES} reference images (remove extra slots)."
        if not str(prompt or "").strip():
            return "Rewrite your edit request, or write a Vidu S3 six-section prompt."
        if missing_vidu_s3_editing_sections(prompt):
            return f"{READY} Tip: use Vidu S3's six-section # headings for the most reliable edits."
        return READY
    try:
        frames = window_frames or selected_frames(start, end)
    except H3Error as exc:
        return str(exc)
    filled, filled_pins = filled_slots(pictures, pins)
    # Smart windows after the first start from the frame carried to them.
    carried = long and smart and int(window or 0) > 0
    if not filled and not carried:
        return "Extract a frame, then edit it to show the change."
    slot = unedited_slot(pictures, originals)
    if slot is not None:
        return f"Edit Picture {slot}, or remove it."
    if pin_frames:
        if any(pin is None for pin in filled_pins):
            return "Give every picture a frame number, or turn pinning off."
        if any(not 0 <= int(pin) < frames for pin in filled_pins):
            return f"Pins must be frames from 0 to {frames - 1} of the selection."
    if not str(prompt or "").strip():
        if long and int(window or 0) > 0 and not auto_prompts:
            return f"{READY} This window reuses window 1's prompt."
        if long and smart and str(request or "").strip():
            return f"{READY} Smart writes each window's prompt from your edit request."
        if long and smart and int(window or 0) > 0:
            return f"{READY} Smart writes this window's prompt from the one before it."
        return "Rewrite your request, then accept the six-section prompt."
    if missing_sections(prompt):
        return f"{READY} This prompt isn't in the six-section format, which Remake hasn't been tested with."
    return READY


def next_run_details(captured: Mapping[str, Any], mode, video, start, end, short_edge, picture_count, pin_frames,
                     max_window: int = 345, keep_rest: bool = False, *, vidu_variant: str = VIDU_S3_DEFAULT_VARIANT,
                     vidu_resolution: str = VIDU_S3_DEFAULT_RESOLUTION, vidu_seed: int = 42,
                     vidu_segments=None, vidu_draft: bool = False) -> dict[str, Any]:
    """What the page's Next run line shows."""
    if mode == VIDU_S3:
        variant = normalize_vidu_s3_variant(vidu_variant)
        resolution = normalize_vidu_s3_resolution(vidu_resolution)
        guidance = {item.variant: item for item in vidu_s3_vram_guidance(VIDU_S3_TASK_EDITING)}[variant]
        span = max(0.0, float(end or 0) - float(start or 0))
        duration = f"{span:.2f} s" if span > 0 else "Full clip"
        seg_list = [s for s in (vidu_segments or []) if isinstance(s, Mapping)]
        if seg_list:
            unique_refs = {
                str(p)
                for seg in seg_list
                for p in (seg.get("references") or ())
                if p
            }
            ref_summary = (
                f"{len(seg_list)} timed segment{'' if len(seg_list) == 1 else 's'} · "
                f"{len(unique_refs)} unique ref{'' if len(unique_refs) == 1 else 's'} (0–2 per segment)"
            )
        else:
            refs = min(int(picture_count or 0), VIDU_S3_MAX_REFERENCES)
            ref_summary = f"{refs} reference image{'' if refs == 1 else 's'} ({'IV2V' if refs else 'TV2V'})"
        reused = False
        if video and keep_rest and span > 0:
            try:
                metadata = _source_metadata(Path(video))
                frames = max(1, round(span * FPS))
                if any(has_untouched_source(metadata.duration, start, frames)):
                    reused = True
                    duration = f"{span:.2f} s edited → {metadata.duration:.2f} s full"
            except H3Error:
                pass
        context = [
            VIDU_S3_ATTRIBUTION,
            ref_summary,
            "fast 1× draft (saves latent for 2× HD refine)" if vidu_draft else (
                "continuous single-pass edit (re-prefills on segment cues)" if len(seg_list) > 1
                else "continuous single-pass edit (no window cuts)"
            ),
            "source audio kept",
            f"seed {int(vidu_seed)}",
        ]
        if reused:
            context.append("rest of source reused")
        out_label = f"{resolution} 1× draft · {duration}" if vidu_draft else f"{resolution} backbone → 2× HD · {duration}"
        return {
            "profile": f"Vidu S3-Editing {guidance.label}",
            "output": out_label,
            "sampling": f"Single-GPU staged · {guidance.gemm_backend.upper()}" + (" · Draft" if vidu_draft else ""),
            "context": context,
            "notes": [guidance.note, VIDU_S3_LICENSE_SUMMARY],
        }
    profile = str(captured.get("model_profile") or "Current selection")
    upscale = bool(captured.get("latent_upscale")) if int(short_edge) else False
    size = "Set by the source"
    duration = "Set by the selection"
    windowed = needs_windows(start, end, max_window)
    reused = False
    remade_frames = 0
    try:
        remade_frames = render_frames(start, end, max_window)
        duration = f"{remade_frames / FPS:.2f} s"
        if video:
            metadata = _source_metadata(Path(video))
            sampled = render_size(short_edge, metadata.width, metadata.height)
            upscale = sampled.upscale(upscale)
            size = "{} × {}".format(*output_size(sampled.width, sampled.height, upscale))
            if keep_rest and any(has_untouched_source(metadata.duration, start, remade_frames)):
                reused = True
                duration = f"{remade_frames / FPS:.2f} s remade → {metadata.duration:.2f} s full"
    except H3Error:
        pass
    long_window_frames = int(max_window) if windowed else remade_frames
    context_windows = remake_context_window_plan(long_window_frames, latent_upscale=upscale)
    context = [f"Remake {mode} LoRA", f"{picture_count} edited frame{'' if picture_count == 1 else 's'}",
               "frames pinned" if pin_frames else "not pinned", "source audio kept"]
    if context_windows is not None:
        context.append("sequential context windows")
    if windowed:
        context.append("rendered in windows")
    if reused:
        context.append("rest of source reused")
    notes = []
    if is_baked_turbo_profile(profile):
        notes.append(
            f"Unsupported base model: {profile} has Turbo built in and cannot run Viggle Remake. "
            "Switch Base model in MiniMax H3 to Original, Speed, Quality, or Singularity."
        )
    elif profile != DOCUMENTED_PROFILE:
        notes.append(f"Untested pairing: {profile} isn't the stock FL2VA base Remake documents.")
    if upscale:
        notes.append("Untested: latent upscale refines with the Remake LoRA, which Viggle doesn't document.")
    if context_windows is not None:
        notes.append(
            f"Experimental: windows over {SINGLE_WINDOW_MAX_FRAMES / FPS:.1f} s use sequential context windows "
            f"({context_windows['sequential_steps']} sequential + {context_windows['joint_steps']} joint steps, "
            f"{REMAKE_CONTEXT_WINDOW_FRAMES}f / {context_windows['context_overlap']}f overlap) and disable "
            "sampling cache acceleration."
        )
    return {"profile": profile, "output": f"{size} · {duration}", "sampling": "6 steps · Euler",
            "context": context, "notes": notes}


def readiness_step(video, message: str) -> str | None:
    """The step of the page's checklist that ``message`` is about, or None when it's ready."""
    if message.startswith(READY):
        return None
    if not video or message.startswith("Select"):
        return "source"
    return "prompt" if (message.startswith("Rewrite") or "prompt" in message.lower()) else "frames"


def window_payload(window: Mapping[str, Any]) -> dict[str, Any]:
    kind = "continues" if window["continues"] else "new shot" if window["index"] else "start"
    return {
        "index": window["index"], "own": window["own"], "render": window["render"], "hold": window.get("hold", 0),
        "kind": kind, "state": window["state"], "state_name": STATE_NAMES[window["state"]],
        "pictures": window["pictures"], "pins": window["pins"], "prompt": window["prompt"],
        "originals": window.get("originals", []),
        "before": window.get("before", []),
        "prompt_auto": window["prompt_auto"], "take": window["take"], "takes": window_takes(window),
        "carried": window["carried"],
        "carried_pin": window["carried_pin"], "use_carried": window["use_carried"],
    }


def project_payload(project: Mapping[str, Any]) -> dict[str, Any]:
    windows = project["windows"]
    done = sum(window["state"] in RENDERED for window in windows)
    cuts = sum(1 for window in windows[1:] if not window["continues"])
    keep_rest = bool(project.get("keep_rest", False))
    combined = project.get("combined") or {}
    current = (
        combined.get("takes") == [window["take"] for window in windows]
        and bool(combined.get("keep_rest", False)) == keep_rest
    )
    return {
        "key": project["key"], "name": project.get("name") or Path(project["source"]).stem,
        "source": project["source"], "start": project["start"], "frames": project["frames"],
        "width": project.get("width"), "height": project.get("height"),
        "latent_upscale": project.get("latent_upscale"),
        "selection": project.get("selection"), "windows": [window_payload(window) for window in windows],
        "summary": f"{len(windows)} windows · {cuts} at cuts, {len(windows) - 1 - cuts} continuing · "
                   f"{done} of {len(windows)} rendered",
        "rendered": done, "output": combined.get("output") if current else None,
        "output_spliced": bool(combined.get("spliced", False)) if current else False,
        "mode": project.get("mode") or SWAP, "request": project.get("request") or "",
        "smart": project.get("smart", True), "pinned": project.get("pinned", True),
        "auto_prompts": project.get("auto_prompts", True), "keep_rest": keep_rest,
        "vidu_segments": project.get("vidu_segments") or [],
        "vidu_variant": project.get("vidu_variant") or VIDU_S3_DEFAULT_VARIANT,
        "vidu_resolution": project.get("vidu_resolution") or VIDU_S3_DEFAULT_RESOLUTION,
        "vidu_seed": int(project.get("vidu_seed") if project.get("vidu_seed") is not None else 42),
        "vidu_draft": bool(project.get("vidu_draft", False)),
    }


class RemakeHandlers:
    """What the page calls; the parameter names of ``generate_remake`` are the public API's."""

    def __init__(self, deps: EngineDeps):
        self.deps = deps
        self.settings: dict[str, dict[str, Any]] = {}
        # Temporary writer keys stay in memory: job values are saved, so they can't carry them.
        self.writer_keys: dict[str, dict[str, Any]] = {}
        # Pictures on their way between the page and Gradio.
        self.inbox: dict[str, dict[int, str]] = {}
        self.outgoing: dict[str, str] = {}
        # Source clips handed over from another page (such as Storyboard) waiting for Remake to collect.
        self.incoming_source: dict[str, dict[str, Any]] = {}
        # Files outside this owner's Remake folder that the page may show, such as joined videos.
        self.granted: dict[str, set[str]] = {}
        # The Media library, set once Media is built.
        self.library = None

    def captured(self, owner) -> dict[str, Any]:
        return self.settings.get(owner, {})

    def set_writer_keys(self, owner, gemini_key, openai_key, openai_url):
        self.writer_keys[owner] = {"gemini": gemini_key, "openai": openai_key, "url": openai_url}

    @property
    def runner(self) -> WindowRunner:
        return WindowRunner(self.deps.runtime_config, self.deps.stage_file, self.deps.h3_take, self.deps.h3_defaults)

    # Files -----------------------------------------------------------------
    def _owner_root(self, owner) -> Path:
        return self.runner.projects.folder(owner, "x").parent

    def _upload_folder(self, owner) -> Path:
        folder = self._owner_root(owner) / "uploads"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def upload_path(self, owner, suffix: str) -> Path:
        """A new path for a picture or frame of this owner; week-old ones are cleared periodically."""
        folder = self._upload_folder(owner)
        _maybe_sweep(folder, UPLOAD_LIFETIME, recursive=True)
        return folder / f"{uuid.uuid4().hex}{suffix}"

    @staticmethod
    def is_spliced_output(output: str | Path | None) -> bool:
        snap = read_snapshot(output)
        return bool(isinstance(snap, dict) and isinstance(snap.get("remake"), dict) and snap["remake"].get("reused_rest"))

    @staticmethod
    def vidu_draft_info(output: str | Path | None) -> dict[str, Any] | None:
        snap = read_snapshot(output)
        remake = snap.get("remake") if isinstance(snap, dict) else None
        if not isinstance(remake, dict) or not remake.get("draft"):
            return None
        latent = remake.get("draft_latent")
        if not latent or not Path(str(latent)).is_file():
            return None
        return {"video": str(output), "draft_latent": str(latent), "resolution": remake.get("resolution"), "variant": remake.get("variant")}

    def grant(self, owner, path) -> str:
        self.granted.setdefault(owner, set()).add(str(path))
        return str(path)

    def _is_project_file(self, path: Path) -> bool:
        """True when ``path`` sits inside any saved Remake project folder."""
        resolved = path.resolve()
        root = self.runner.projects.root.resolve()
        try:
            relative = resolved.relative_to(root)
        except ValueError:
            return False
        if len(relative.parts) < 3 or relative.parts[1] == "uploads":
            return False
        project_dir = root / relative.parts[0] / relative.parts[1]
        return (project_dir / "project.json").is_file()

    def may_read(self, owner, path) -> bool:
        if str(path) in self.granted.get(owner, ()):
            return True
        target = Path(path)
        root = self._owner_root(owner).resolve()
        if root in target.resolve().parents:
            return True
        return self._is_project_file(target)

    def require_readable(self, owner, *paths) -> None:
        """Refuse paths the browser sent that aren't this owner's; empty ones mean nothing is set."""
        if not all(self.may_read(owner, path) for path in paths if path):
            raise H3Error("That file isn't available to you.")

    @staticmethod
    def frame_preview(video, base, frame) -> Path:
        """One frame for a source the browser can't play; scrubbing writes many, so they're scratch."""
        return extract_frame(video, frame_seconds(base, frame), _scratch_path(".png"))

    def frame_preview_cached(self, owner, video, base, frame) -> Path:
        """Cached fallback frame preview keyed by video stat, base time, and frame index."""
        folder = self._upload_folder(owner) / "frames"
        folder.mkdir(exist_ok=True)
        stat = Path(video).stat()
        key = hashlib.sha256(f"{video}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:16]
        target = folder / f"{key}_{float(base):.4f}_{int(frame)}.png"
        return target if target.is_file() else extract_frame(video, frame_seconds(base, frame), target)

    def source_from_library(self, owner, source: str) -> dict[str, Any]:
        """Adopt a Media library video as Remake's active source."""
        if self.library is None:
            raise H3Error("The media library isn't available here.")
        self.library.validate_path(source, "Video")
        if not Path(source).is_file():
            raise H3Error("This video is unavailable. Refresh the library and choose another.")
        return self.adopt_source(owner, source)

    def send_to_image(self, owner, path, engine) -> None:
        """Leave a copy where Gradio will take it, for the bridge button the page presses next."""
        self.require_readable(owner, path)
        if engine not in {model.id for model in EDIT_MODELS}:
            raise H3Error("Pick an edit model.")
        target = _scratch_path(Path(path).suffix or ".png")
        shutil.copy2(path, target)
        self.outgoing[owner] = str(target)

    def adopt_picture(self, owner, path) -> str:
        """Keep a copy of a picture from outside, since the original may be a Gradio temp file."""
        source = Path(path)
        target = self.upload_path(owner, source.suffix.lower() or ".png")
        shutil.copy2(source, target)
        return str(target)

    # Source ----------------------------------------------------------------
    def add_source(self, owner, path, name) -> dict[str, Any]:
        """Keep an uploaded video by its content hash under its own name, and describe it."""
        sha = file_content_sha256(Path(path))
        stem = re.sub(r"[^\w. -]", "_", Path(str(name)).stem).strip(" .") or "source"
        target = self._upload_folder(owner) / sha[:24] / f"{stem}{Path(path).suffix.lower()}"
        if not target.exists():
            target.parent.mkdir(exist_ok=True)
            shutil.move(str(path), target)
        target.touch()
        return self.source_payload(target, sha)

    def adopt_source(self, owner, path, name=None) -> dict[str, Any]:
        """Copy an existing workspace video (such as a Storyboard take) into Remake without moving it."""
        source = Path(path)
        sha = file_content_sha256(source)
        raw_name = str(name or source.stem)
        stem = re.sub(r"[^\w. -]", "_", Path(raw_name).stem if "." in raw_name else raw_name).strip(" .") or "source"
        suffix = source.suffix.lower() or ".mp4"
        target = self._upload_folder(owner) / sha[:24] / f"{stem}{suffix}"
        if not target.exists():
            target.parent.mkdir(exist_ok=True)
            partial = target.with_name(f"{target.name}.{uuid.uuid4().hex}.partial")
            shutil.copy2(source, partial)
            partial.replace(target)
        target.touch()
        return self.source_payload(target, sha, name=raw_name.strip() or target.stem)

    def receive_source(self, owner, path, name=None, *, mode: str | None = None) -> dict[str, Any]:
        """Accept a video from another page so Remake opens it as its active source."""
        payload = self.adopt_source(owner, path, name)
        if mode in VALID_MODES:
            payload = {**payload, "mode": mode}
        self.incoming_source[owner] = payload
        return payload

    def pop_incoming_source(self, owner) -> dict[str, Any] | None:
        return self.incoming_source.pop(owner, None)

    @staticmethod
    def source_payload(video, sha=None, name=None) -> dict[str, Any]:
        path = Path(video)
        metadata = _source_metadata(path)
        return {
            "path": str(path), "sha": sha or file_content_sha256(path), "name": name or path.stem,
            "width": metadata.width, "height": metadata.height, "has_audio": bool(metadata.has_audio),
            "info": f"{metadata.width}×{metadata.height} · {metadata.fps:.2f} fps · {metadata.duration:.2f} s",
            "audio_note": ("Source audio found. It stays in the result and guides mouth movement."
                           if metadata.has_audio else "No audio in this source, so the result stays silent."),
            "duration": metadata.duration,
            # Viggle's workflows use this length, so a new source starts on it.
            "end": round(min(metadata.duration, DEFAULT_WINDOW_FRAMES / FPS), 2),
        }

    def strip(self, owner, video, start, seconds) -> Path:
        """A filmstrip of the selection, kept while it is in use."""
        folder = self._upload_folder(owner) / "strips"
        folder.mkdir(exist_ok=True)
        stat = Path(video).stat()
        key = hashlib.sha256(f"{video}:{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:16]
        target = folder / f"{key}_{float(start):.3f}_{float(seconds):.3f}.jpg"
        return target if target.is_file() else filmstrip(video, float(start), float(seconds), target)

    def selection_state(self, owner, selection: Selection) -> dict[str, Any]:
        """The selection's line, and its saved windows if it was split before."""
        long = needs_windows(selection.start, selection.end, selection.max_window)
        project = self.runner.saved(owner, selection)
        try:
            frames = render_frames(selection.start, selection.end, selection.max_window)
        except H3Error:
            frames = None  # The editor still describes selections below the minimum.
        return {"text": selection_text(selection.start, selection.end, selection.max_window), "long": long, "frames": frames,
                "project": project_payload(project) if project is not None else None}

    # Projects --------------------------------------------------------------
    def project_rows(self, owner) -> list[dict[str, Any]]:
        """Every saved Remake, newest first."""
        rows = []
        for project in self.runner.projects.list(owner):
            windows = project["windows"]
            done = sum(window["state"] in RENDERED for window in windows)
            rows.append({
                "key": project["key"], "name": project.get("name") or Path(project["source"]).stem,
                "meta": f"{project['frames'] / FPS:.1f} s · {done} of {len(windows)} windows · "
                        + time.strftime("%Y-%m-%d %H:%M", time.localtime(project["updated"])),
                "thumb": next((window["pictures"][0] for window in windows if window["pictures"]), None),
                "states": [window["state"] for window in windows],
            })
        return rows

    def _named_project(self, owner, key):
        # A key from a request body, unlike a route segment, could hold a path.
        named = isinstance(key, str) and key != ".." and Path(key).name == key
        project = self.runner.projects.load(owner, key) if named else None
        if project is None:
            raise H3Error("Pick a project first.")
        return project

    def load_project(self, owner, key) -> dict[str, Any]:
        """Reopen a project from its own copy of the source, so nothing needs uploading."""
        project = with_selection(self.runner.projects, self._named_project(owner, key))
        if not Path(project["source"]).is_file():
            raise H3Error("This project's copy of the source is gone.")
        chosen = project["selection"]
        data = project_payload(project)
        if data.get("output"):
            self.grant(owner, data["output"])
        data["long"] = needs_windows(chosen["start"], chosen["end"], chosen["max_window"])
        data["source_info"] = self.source_payload(project["source"], chosen["sha"], data["name"])
        data["note"] = ("It keeps its crossfades. Upload the source again for seamless windows."
                        if chosen["mix"] else "")
        return data

    def project_data(self, owner, key) -> dict[str, Any]:
        return project_payload(self._named_project(owner, key))

    def rename_project(self, owner, key, name) -> None:
        name = str(name or "").strip()
        if not name:
            raise H3Error("Enter a name.")
        self.runner.projects.edit(self._named_project(owner, key), lambda current: current.update(name=name))

    def delete_project(self, owner, key) -> None:
        if family_busy(owner, "remake"):
            raise H3Error("Wait for the current Remake to finish.")
        self.runner.projects.delete(self._named_project(owner, key))

    def clear_project_history_takes(self, owner, key) -> dict[str, Any]:
        if family_busy(owner, "remake"):
            raise H3Error("Wait for the current Remake to finish.")
        project = self._named_project(owner, key)
        stats = self.runner.projects.clear_history_takes(project)
        return build_clear_takes_outcome("remake", project["key"], stats)

    # Windows ---------------------------------------------------------------
    def _project(self, owner, selection):
        project = self.runner.saved(owner, selection)
        if project is None:
            raise H3Error("Split the selection into windows first.")
        return project

    def split(self, owner, selection, video) -> dict[str, Any]:
        if not video:
            raise H3Error("Add a source video first.")
        return project_payload(self.runner.plan(owner, video, selection))

    def resize_project(self, owner, key, short_edge) -> dict[str, Any]:
        """Change a saved project's render resolution in-place without dropping its windows."""
        project = self._named_project(owner, key)
        short_edge = int(short_edge)
        size = _render_size(project["source"], short_edge)
        updated = self.runner.projects.edit(
            project,
            lambda current: apply_project_resize(
                current,
                short_edge=short_edge,
                width=size.width,
                height=size.height,
                latent_upscale=size.latent_upscale,
            ),
        )
        return project_payload(updated)

    def save_project(self, owner, selection, video, index, prompt, use_carried, pictures, pins, options):
        """Keep preparation for any selection so Studio can reopen it.

        ``project`` in ``options`` names an open project for autosave, which only
        ever updates it; without one, the selection's project is created if needed.
        """
        if options.get("mode", SWAP) not in VALID_MODES:
            raise H3Error("Remake type must be Swap, Edit, or Vidu S3.")
        if not video:
            raise H3Error("Add a source video first.")
        save_order = options.get("save_order")
        if save_order is not None and not (
            isinstance(save_order, list) and len(save_order) == 2
            and isinstance(save_order[0], str) and 0 < len(save_order[0]) <= 64
            and type(save_order[1]) is int and save_order[1] > 0
        ):
            raise H3Error("Invalid editor save order.")
        runner = self.runner
        key = options.get("project")
        project = self._named_project(owner, key) if key else runner.plan(owner, video, selection)
        if not 0 <= index < len(project["windows"]):
            raise H3Error("That window is no longer part of this project.")
        before_map = options.get("before")
        save_opts: dict[str, Any] = {
            "mode": options.get("mode", SWAP),
            "request": str(options.get("request") or ""),
            "smart": bool(options.get("smart", True)),
            "pinned": bool(options.get("pinned", True)),
            "auto_prompts": bool(options.get("auto_prompts", True)),
            "keep_rest": bool(options.get("keep_rest", False)),
        }
        if options.get("vidu_variant"):
            save_opts["vidu_variant"] = str(options["vidu_variant"])
        if options.get("vidu_resolution"):
            save_opts["vidu_resolution"] = str(options["vidu_resolution"])
        if options.get("vidu_seed") is not None:
            save_opts["vidu_seed"] = int(options["vidu_seed"])
        if "vidu_draft" in options:
            save_opts["vidu_draft"] = bool(options.get("vidu_draft", False))
        project = runner.store_editor(
            project, index, prompt, use_carried, pictures, pins,
            options=save_opts,
            originals=options.get("originals") or {},
            before=before_map if isinstance(before_map, Mapping) else None,
            save_order=save_order,
            vidu_segments=options.get("vidu_segments") if isinstance(options.get("vidu_segments"), list) else None,
        )
        return project_payload(project)

    def save_window(self, owner, selection, index, prompt, use_carried, pictures, pins) -> dict[str, Any]:
        """Keep a window's edits, as the page does before it leaves that window."""
        return project_payload(self.runner.store_editor(self._project(owner, selection), index, prompt, use_carried,
                                                        pictures, pins))

    def copy_carried(self, owner, selection, index) -> dict[str, Any]:
        """The carried frame and where it belongs, to edit it like any other."""
        window = self._project(owner, selection)["windows"][int(index)]
        if not window["carried"]:
            raise H3Error("This window has no carried frame yet. Generate the window before it.")
        # Under held frames it is the last of them; repainted, it still belongs at that moment.
        pin = window["hold"] - 1 if window.get("hold") else window["carried_pin"]
        return {"path": window["carried"], "pin": pin}

    def mark_window(self, owner, selection, index, prompt, use_carried, pictures, pins, *,
                    chain: bool = False, project_key: str | None = None) -> dict[str, Any]:
        """Queue a window (and optionally its continuing chain) for the next run, keeping its edits."""
        runner = self.runner
        base_project = self._named_project(owner, project_key) if project_key else self._project(owner, selection)
        project = runner.store_editor(base_project, index, prompt, use_carried, pictures, pins)
        if chain:
            project = runner.projects.edit(project, lambda current: mark_chain(current, int(index)))
        else:
            project = runner.projects.edit(project, lambda current: current["windows"][int(index)].update(state=CHANGED))
        return project_payload(project)

    def select_window_take(self, owner, selection, index, take, *, project_key: str | None = None) -> dict[str, Any]:
        """Switch a window's active take to one of its saved history takes."""
        base_project = self._named_project(owner, project_key) if project_key else self._project(owner, selection)
        updated = self.runner.select_take(base_project, int(index), str(take or ""))
        return project_payload(updated)

    def combine(self, owner, selection, *, keep_rest=None) -> dict[str, Any]:
        project = self._project(owner, selection)
        runner = self.runner
        if keep_rest is not None:
            project = runner.projects.edit(project, lambda current: current.update(keep_rest=bool(keep_rest)))
        output = self.grant(owner, runner.combine(project))
        updated = runner.projects.load(owner, project["key"]) or project
        spliced = bool((updated.get("combined") or {}).get("spliced", False))
        return {"output": output, "status": runner.combined_status(updated), "spliced": spliced}

    # Frames ----------------------------------------------------------------
    def extract(self, owner, video, base, frame) -> dict[str, Any]:
        """The frame at ``frame``, with what tells an untouched copy from an edit."""
        if not video:
            raise H3Error("Add a source video first.")
        path = extract_frame(video, frame_seconds(base, frame), self.upload_path(owner, ".png"))
        return {"path": str(path), "pin": int(frame), "original": file_content_sha256(path)}

    # Alignment -------------------------------------------------------------
    @staticmethod
    def _picture_images(video, base, picture, pin):
        """The source frame a picture is pinned to, and the picture."""
        if not video or not picture or pin is None:
            raise H3Error("Pick a picture with a frame number from your source.")
        frame = extract_frame(video, frame_seconds(base, pin), _scratch_path(".png"))
        return load_image(frame), load_image(picture)

    def check_alignment(self, owner, video, base, picture, pin, view_name="Overlay") -> dict[str, Any]:
        source, edited = self._picture_images(video, base, picture, pin)
        drift = measure_drift(source, edited)
        preview = self.upload_path(owner, ".png")
        comparison(source, edited, difference=view_name == "Difference").save(preview)
        if not drift.plausible(*source.size):
            return {"preview": str(preview), "state": "unknown",
                    "note": "Can't measure this one. Too little of the frame is unchanged to compare, "
                            "so judge it from the comparison."}
        if drift.visible:
            return {"preview": str(preview), "state": "shifted",
                    "note": f"Shifted. Move {drift.dx:+d} px across, {drift.dy:+d} px down, zoom {drift.zoom:.0%}. "
                            "Align it before pinning, because a pin holds this composition at that frame. "
                            "Alignment can't fix a changed pose."}
        return {"preview": str(preview), "state": "lined_up",
                "note": "Lined up with the source. No global shift or zoom found. Alignment can't fix a changed pose."}

    def apply_alignment(self, owner, video, base, picture, pin) -> str:
        """Measure the picture now, so a choice changed after a check can't misplace it."""
        source, edited = self._picture_images(video, base, picture, pin)
        drift = measure_drift(source, edited)
        if not drift.plausible(*source.size):
            raise H3Error("Too little of this frame is unchanged to align it.")
        aligned = self.upload_path(owner, ".png")
        align_image(source, edited, drift).save(aligned)
        return str(aligned)

    # Prompt ----------------------------------------------------------------
    def rewrite_prompt(self, owner, selection, index, request, mode, video, pin_frames, pictures, pins, writer, *,
                       smart=False, use_carried=True, vidu_segments=None, vidu_segment_index=None,
                       prompt_mode: str = "auto", feedback: str = "", partial_regen: bool = False):
        """The writer's suggestion for the open window or active Vidu S3 segment.

        A later window is written as a run writes it: with the pictures it renders with and the prompt before it.
        """
        pictures, pins = filled_slots(pictures, pins)
        if not video:
            return "", "Add a source video first."
        if mode == VIDU_S3:
            start = max(0.0, float(selection.start or 0.0))
            metadata = _source_metadata(Path(video))
            end = float(selection.end or metadata.duration)
            span = max(0.5, min(metadata.duration, end) - start)
            clip_start = start
            clip_span = span
            if vidu_segments and vidu_segment_index is not None:
                seg_idx = int(vidu_segment_index)
                if not 0 <= seg_idx < len(vidu_segments):
                    return "", "Selected edit segment does not exist."
                seg = vidu_segments[seg_idx]
                seg_range = seg.get("time_range") or [seg.get("start", 0.0), seg.get("end", span)]
                seg_s = max(0.0, float(seg_range[0]))
                seg_e = max(seg_s + 0.5, min(span, float(seg_range[1])))
                # Focus the VLM video preview on the active segment window (+0.5 s padding) so it sees exact frames.
                pad_s = max(0.0, seg_s - 0.5)
                pad_e = min(span, seg_e + 0.5)
                clip_start = start + pad_s
                clip_span = max(0.5, pad_e - pad_s)
            frames = max(1, round(clip_span * FPS))
            clip = _scratch_path(".mp4")
            try:
                trim_source(video, clip, start=clip_start, frames=frames, width=metadata.width, height=metadata.height)
            except H3Error as exc:
                return "", f"Prompt enhancement failed: {exc}"
            try:
                if vidu_segments and vidu_segment_index is not None:
                    seg_idx = int(vidu_segment_index)
                    seg = vidu_segments[seg_idx]
                    seg_refs = [p for p in (seg.get("references") or ()) if p][:VIDU_S3_MAX_REFERENCES]
                    seg_req = str(seg.get("request") or request or "").strip() or (
                        "Apply the visual edit from the attached references cleanly."
                        if seg_refs
                        else "Apply the requested visual edit smoothly while preserving subject identity and motion."
                    )
                    seg_range = seg.get("time_range") or [seg.get("start", 0.0), seg.get("end", span)]
                    prev_prompt = str(vidu_segments[seg_idx - 1].get("prompt") or "") if seg_idx > 0 else ""
                    prev_refs = [p for p in (vidu_segments[seg_idx - 1].get("references") or ()) if p] if seg_idx > 0 else []
                    next_prompt = str(vidu_segments[seg_idx + 1].get("prompt") or "") if seg_idx + 1 < len(vidu_segments) else ""
                    cur_prompt = str(seg.get("prompt") or "").strip()
                    seg_fb = str(feedback or seg.get("feedback") or "").strip()
                    suggestion, status = enhance_vidu_s3_editing_prompt(
                        seg_req,
                        str(clip),
                        seg_refs,
                        duration=span,
                        width=metadata.width,
                        height=metadata.height,
                        time_range=seg_range,
                        segment_index=seg_idx + 1,
                        segment_total=len(vidu_segments),
                        previous_prompt=prev_prompt,
                        current_prompt=cur_prompt,
                        next_prompt=next_prompt,
                        previous_references=prev_refs,
                        mode=prompt_mode,
                        feedback=seg_fb,
                        partial_regen=partial_regen or (len(vidu_segments) > 1),
                        model=writer.get("model") or DEFAULT_GEMINI_PROMPT_MODEL,
                        temporary_api_key=writer.get("gemini_key") or "",
                        backend=writer.get("backend") or "global",
                        openai_api_key=writer.get("openai_key") or "",
                        openai_model=writer.get("openai_model") or DEFAULT_OPENAI_PROMPT_MODEL,
                        openai_base_url=writer.get("openai_url"),
                        runtime=self.deps.runtime_config(),
                    )
                else:
                    suggestion, status = enhance_vidu_s3_editing_prompt(
                        str(request or "").strip() or "Apply the visual edit from the attached references cleanly.",
                        str(clip),
                        pictures[:VIDU_S3_MAX_REFERENCES],
                        duration=span,
                        width=metadata.width,
                        height=metadata.height,
                        mode=prompt_mode,
                        feedback=str(feedback or "").strip(),
                        partial_regen=partial_regen,
                        model=writer.get("model") or DEFAULT_GEMINI_PROMPT_MODEL,
                        temporary_api_key=writer.get("gemini_key") or "",
                        backend=writer.get("backend") or "global",
                        openai_api_key=writer.get("openai_key") or "",
                        openai_model=writer.get("openai_model") or DEFAULT_OPENAI_PROMPT_MODEL,
                        openai_base_url=writer.get("openai_url"),
                        runtime=self.deps.runtime_config(),
                    )
            finally:
                clip.unlink(missing_ok=True)
            return ("" if "failed" in status.lower() else suggestion), status

        project = self.runner.saved(owner, selection)
        index = int(index or 0)
        previous, carried = "", None
        if project is not None and index:
            window = {**project["windows"][index], "pictures": list(pictures), "pins": list(pins),
                      "use_carried": bool(use_carried)}
            pictures, pins = window_inputs(project, index, window=window, pinned=bool(pin_frames), smart=bool(smart))
            previous = project["windows"][index - 1]["prompt"]
            request = str(request or "").strip() or (CONTINUE_REQUEST if previous.strip() else "")
            carried = pictures.index(window["carried"]) + 1 if window["carried"] in pictures else None
        else:
            pins = resolved_pins(pin_frames, pins)
        if not pictures:
            return "", "Add at least one edited frame first."
        try:
            if project is not None:
                first, last = project["windows"][index]["render"]
                start, frames = project["start"] + first / FPS, last - first
            else:
                start, frames = float(selection.start or 0), min(selected_frames(selection.start, selection.end),
                                                                 int(selection.max_window))
            size = _render_size(video, selection.short_edge)
            width, height = size.width, size.height
            clip = _scratch_path(".mp4")
            trim_source(video, clip, start=start, frames=frames, width=width, height=height)
        except H3Error as exc:
            return "", f"Prompt enhancement failed: {exc}"
        try:
            suggestion, status = enhance_remake_prompt(
                request, mode, str(clip), pictures, pins, frames, width, height,
                writer.get("model") or DEFAULT_GEMINI_PROMPT_MODEL, writer.get("gemini_key") or "",
                writer.get("backend") or "global", writer.get("openai_key") or "",
                writer.get("openai_model") or DEFAULT_OPENAI_PROMPT_MODEL, writer.get("openai_url"),
                runtime=self.deps.runtime_config(),
                previous_prompt=previous, carried_picture=carried,
            )
        finally:
            clip.unlink(missing_ok=True)
        # A failed writer hands the request back; it isn't a prompt to accept.
        return ("" if "failed" in status else suggestion), status

    def rewrite_vidu_s3_timeline(
        self,
        owner,
        selection,
        video,
        vidu_segments,
        writer,
        *,
        target_indices=None,
        prompt_mode: str = "auto",
        feedback: str = "",
        partial_regen: bool = False,
    ):
        """Generate, rewrite, or refine 6-section Vidu S3-Editing prompts for all or selected timed segments."""
        if not video:
            return [], "Add a source video first."
        if not vidu_segments:
            return [], "Add at least one edit segment first."
        start = max(0.0, float(selection.start or 0.0))
        metadata = _source_metadata(Path(video))
        end = float(selection.end or metadata.duration)
        span = max(0.5, min(metadata.duration, end) - start)
        frames = max(1, round(span * FPS))
        clip = _scratch_path(".mp4")
        try:
            trim_source(video, clip, start=start, frames=frames, width=metadata.width, height=metadata.height)
        except H3Error as exc:
            return [], f"Prompt enhancement failed: {exc}"
        try:
            return enhance_vidu_s3_editing_timeline(
                vidu_segments,
                str(clip),
                duration=span,
                width=metadata.width,
                height=metadata.height,
                target_indices=target_indices,
                mode=prompt_mode,
                feedback=feedback,
                partial_regen=partial_regen,
                model=writer.get("model") or DEFAULT_GEMINI_PROMPT_MODEL,
                temporary_api_key=writer.get("gemini_key") or "",
                backend=writer.get("backend") or "global",
                openai_api_key=writer.get("openai_key") or "",
                openai_model=writer.get("openai_model") or DEFAULT_OPENAI_PROMPT_MODEL,
                openai_base_url=writer.get("openai_url"),
                runtime=self.deps.runtime_config(),
            )
        finally:
            clip.unlink(missing_ok=True)

    # Quick edit ------------------------------------------------------------
    def quick_edit(self, picture, prompt, engine="qwen", progress=no_progress):
        """Repaint a frame with Qwen or GPT Image. Yields (image, status)."""
        if not picture or not str(prompt or "").strip():
            raise H3Error("Write what to change in the frame.")
        if engine == "gpt_image":
            from PIL import Image
            from h3_app.generation.gpt_image import GptImageRequest, generate_gpt_image
            with Image.open(picture) as image:
                width, height = (1088, 1920) if image.height > image.width else (1920, 1088)
            updates = generate_gpt_image(GptImageRequest(
                prompt=prompt, reference_images=(str(picture),), width=width, height=height),
                self.deps.runtime_config(), progress=progress)
        elif engine == "qwen":
            staged = self.deps.stage_file(str(picture), "qwen_image21_references", reuse=True)
            updates = self.deps.qwen_take(quick_edit_request(prompt, staged), progress)
        else:
            raise H3Error("Choose Qwen or GPT Image for quick edits.")
        result = None
        for update in updates:
            status = str(update.status).split("\n\n")[0]
            if status.startswith("Error:"):
                raise H3Error(status.removeprefix("Error:").strip())
            output = next(iter(update.output), None) if isinstance(update.output, list) else update.output
            result = output or result
            yield None, status
        if result is None:
            raise H3Error("The edit finished without an image.")
        yield result, "Frame edited."

    # Generation ------------------------------------------------------------
    def generate_remake(self, mode, source_video, start, end, short_edge, prompt, pin_frames,
                        picture_1, picture_2, picture_3, picture_4, pin_1, pin_2, pin_3, pin_4,
                        max_window=DEFAULT_WINDOW_FRAMES, edit_request="", smart=True, mix=0,
                        window_index=0, use_carried=True, writer_model=DEFAULT_GEMINI_PROMPT_MODEL,
                        writer_backend="Gemini", openai_model=DEFAULT_OPENAI_PROMPT_MODEL, source_sha="",
                        auto_prompts=True, keep_rest=False, progress=gr.Progress(track_tqdm=False)):
        slots = (picture_1, picture_2, picture_3, picture_4), (pin_1, pin_2, pin_3, pin_4)
        pictures, pins = filled_slots(*slots)
        if mode not in (SWAP, EDIT):
            raise H3Error("Remake type must be Swap or Edit.")
        if not source_video:
            raise H3Error("Add a source video.")
        job = CURRENT_JOB.get()
        owner = job.owner if job is not None else "local"
        sha = source_sha or file_content_sha256(Path(source_video))
        selection = Selection(sha, start, end, short_edge, mix, max_window)
        runner = self.runner
        if needs_windows(start, end, max_window) or runner.saved(owner, selection) is not None:
            yield None, "Scanning the source for cuts"
            project = runner.plan(owner, source_video, selection)
            project = runner.store_editor(project, window_index, prompt, use_carried, *slots, options=dict(
                mode=mode, request=str(edit_request or ""), smart=bool(smart), pinned=bool(pin_frames),
                auto_prompts=bool(auto_prompts), keep_rest=bool(keep_rest),
            ))
            yield from runner.run(project, RunOptions(
                mode, bool(pin_frames), bool(smart), str(edit_request or ""), writer_model, writer_backend,
                openai_model, self.writer_keys.get(owner, {}), self.captured(owner), bool(auto_prompts),
            ), progress)
            return
        if not pictures:
            raise H3Error("Add at least one edited frame.")
        frames = render_frames(start, end, max_window)
        pinned = resolved_pins(pin_frames, pins)
        if pin_frames and not pinned:
            raise H3Error("Give every picture a frame number, or turn pinning off.")
        check_pins(pinned, len(pictures), frames)
        metadata = _source_metadata(Path(source_video))
        size = render_size(short_edge, metadata.width, metadata.height)
        width, height = size.width, size.height
        splice_needed = bool(keep_rest) and any(has_untouched_source(metadata.duration, start, frames))
        trim_start = round(float(start or 0) * FPS) / FPS if splice_needed else float(start or 0)

        yield None, "Trimming the source to the selection"
        captured = self.captured(owner) if job is not None else {}
        clip = _scratch_path(".mp4")
        try:
            trim_source(source_video, clip, start=trim_start, frames=frames, width=width, height=height)
            staged = self.deps.stage_file(str(clip), "remake_sources", reuse=True)
        finally:
            clip.unlink(missing_ok=True)
        splice_tag = f"s_{uuid.uuid4().hex[:10]}" if splice_needed else None
        updates = runner.render_take(
            mode=mode, source=staged, pictures=pictures, pins=pinned, frames=frames, prompt=prompt,
            size=size, settings=captured, disable_postprocess=int(short_edge) == AUTO_SHORT_EDGE,
            output_prefix=f"{REMAKE_FOLDER}/_splice/{splice_tag}" if splice_tag else None, progress=progress,
        )
        if not splice_needed:
            yield from updates
            return
        raw_take = None
        last_status = "done"
        for update in updates:
            status = str(update.status)
            if status.startswith("Error:"):
                yield update
                return
            raw_take = update.output or raw_take
            last_status = status
            yield GenerationUpdate(None, update.status)
        if raw_take is None:
            raise H3Error("Remake finished without a video.")
        yield GenerationUpdate(None, "Reusing untouched parts of the source video")
        output = Path(self.deps.runtime_config().output_dir) / "h3" / f"remake_{int(time.time())}_{uuid.uuid4().hex[:8]}.mp4"
        output.parent.mkdir(parents=True, exist_ok=True)
        splice_into_source(
            source_video, raw_take, start=trim_start, frames=frames,
            output=output, has_audio=bool(metadata.has_audio),
        )
        raw_path = Path(raw_take)
        raw_snap = read_snapshot(raw_path)
        write_snapshot(output, {
            **(raw_snap or {}),
            "family": "Remake",
            "remake": {
                **((raw_snap or {}).get("remake") or {}),
                "reused_rest": True,
                "window_start": trim_start,
                "window_frames": frames,
            },
        })
        raw_path.unlink(missing_ok=True)
        snapshot_path(raw_path).unlink(missing_ok=True)
        splice_dir = raw_path.parent
        if splice_dir.name == "_splice" and splice_tag:
            for extra in splice_dir.glob(f"{splice_tag}*"):
                if extra.is_file():
                    extra.unlink(missing_ok=True)
        yield GenerationUpdate(str(output), f"{last_status} · reused untouched source")

    def generate_vidu_s3_editing(
        self,
        source_video,
        start,
        end,
        prompt,
        reference_1=None,
        reference_2=None,
        variant=VIDU_S3_DEFAULT_VARIANT,
        resolution=VIDU_S3_DEFAULT_RESOLUTION,
        seed=42,
        keep_rest=False,
        edit_timeline=None,
        draft=False,
        patch_draft_video=None,
        patch_segment_index=None,
        progress=gr.Progress(track_tqdm=False),
    ):
        """Run local single-GPU Vidu S3-Editing on the selected range with single or timed segments (0–2 refs each)."""
        if not source_video:
            raise H3Error("Add a source video.")
        resolved_variant = normalize_vidu_s3_variant(variant)
        resolved_resolution = normalize_vidu_s3_resolution(resolution)
        resolved_seed = int(seed if seed is not None else 42)
        is_draft = bool(draft)
        refs = [str(p) for p in (reference_1, reference_2) if p][:VIDU_S3_MAX_REFERENCES]

        metadata = _source_metadata(Path(source_video))
        start_s = max(0.0, float(start or 0.0))
        end_s = float(end) if end is not None and float(end) > start_s else float(metadata.duration)
        end_s = min(float(metadata.duration), end_s)
        span_s = end_s - start_s
        if span_s < 0.4:
            raise H3Error("Select at least 0.5 seconds of video to edit with Vidu S3.")

        parsed_timeline = None
        if edit_timeline:
            raw_tl = json.loads(edit_timeline) if isinstance(edit_timeline, str) else edit_timeline
            try:
                parsed_timeline = normalize_vidu_s3_editing_timeline(raw_tl, span_s, fallback_references=refs)
            except ValueError as exc:
                raise H3Error(str(exc)) from exc
        prompt_text = str(prompt or (parsed_timeline[0]["prompt"] if parsed_timeline else "")).strip()
        if not prompt_text and not parsed_timeline:
            raise H3Error("Write or generate a Vidu S3 editing prompt first.")

        patch_latent_path: Path | None = None
        patch_seg_idx: int | None = None
        if patch_draft_video and patch_segment_index is not None:
            info = self.vidu_draft_info(patch_draft_video)
            if not info:
                raise H3Error("No cached draft latent found for in-place segment regeneration. Generate a Draft first.")
            patch_latent_path = Path(info["draft_latent"])
            patch_seg_idx = int(patch_segment_index)

        frames = max(9, round(span_s * FPS))
        splice_needed = bool(keep_rest) and any(has_untouched_source(metadata.duration, start_s, frames))
        trim_start = round(start_s * FPS) / FPS if splice_needed else start_s

        runtime = self.deps.runtime_config()
        if is_draft:
            clear_vidu_s3_draft_cache(runtime.output_dir, max_age_seconds=7 * 86400)
        out_dir = Path(runtime.output_dir) / "h3"
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix_tag = "_draft" if is_draft else ""
        final_output = out_dir / f"vidu_s3_edit{suffix_tag}_{int(time.time())}_{uuid.uuid4().hex[:8]}.mp4"
        raw_output = _scratch_path(".mp4") if splice_needed else final_output
        draft_latent_file = (
            vidu_s3_drafts_dir(runtime.output_dir) / f"{final_output.stem}.pt"
            if is_draft
            else None
        )

        clip = _scratch_path(".mp4")
        yield None, "Preparing source clip for Vidu S3-Editing…"
        try:
            full_clip = start_s <= 0.05 and end_s >= float(metadata.duration) - 0.05
            source_for_vidu = Path(source_video)
            if not full_clip:
                trim_source(source_video, clip, start=trim_start, frames=frames,
                            width=metadata.width, height=metadata.height)
                source_for_vidu = clip

            gen = self.deps.generation_services() if callable(getattr(self.deps, "generation_services", None)) else None
            hf_tok_attr = getattr(gen, "hf_token", None)
            hf_token = hf_tok_attr() if callable(hf_tok_attr) else hf_tok_attr
            free_gpu = getattr(gen, "free_gpu", None) or (lambda: None)

            status_messages: list[str] = []

            def report_progress(msg: str) -> None:
                status_messages.append(msg)
                if callable(progress):
                    try:
                        progress(0.5, desc=msg)
                    except Exception:
                        pass

            seg_count = len(parsed_timeline) if parsed_timeline else 1
            seg_label = (
                f" · Seg {patch_seg_idx + 1}/{seg_count} patched"
                if patch_seg_idx is not None
                else (f" · {seg_count} segments" if seg_count > 1 else "")
            )
            draft_tag = " · Draft 1×" if is_draft else ""
            yield None, f"Running Vidu S3-Editing ({resolved_variant.title()} · {resolved_resolution}{seg_label}{draft_tag})…"
            reply = run_vidu_s3_editing(
                video_path=source_for_vidu,
                output_path=raw_output,
                prompt=prompt_text,
                reference_images=refs,
                edit_timeline=parsed_timeline,
                variant=resolved_variant,
                resolution=resolved_resolution,
                seed=resolved_seed,
                keep_audio=bool(metadata.has_audio),
                draft=is_draft,
                draft_latent_path=draft_latent_file,
                patch_draft_latent_path=patch_latent_path,
                patch_segment_index=patch_seg_idx,
                runtime=runtime,
                free_gpu=free_gpu,
                hf_token=str(hf_token) if hf_token else None,
                report=report_progress,
            )

            if splice_needed:
                yield None, "Splicing Vidu S3 edit into untouched source video…"
                splice_into_source(
                    source_video, raw_output, start=trim_start, frames=frames,
                    output=final_output, has_audio=bool(metadata.has_audio),
                )
                raw_output.unlink(missing_ok=True)
        finally:
            clip.unlink(missing_ok=True)

        # Auto-remove superseded draft latent when patching in place so disk doesn't accumulate stale .pt files.
        if patch_latent_path is not None and draft_latent_file is not None and patch_latent_path != draft_latent_file:
            remove_vidu_s3_draft_artifacts(runtime.output_dir, draft_latent=patch_latent_path)

        unique_refs = (
            {p for seg in parsed_timeline for p in (seg.get("references") or ()) if p}
            if parsed_timeline
            else set(refs)
        )
        write_snapshot(final_output, {
            "family": "Remake",
            "engine": "Vidu S3-Editing",
            "attribution": VIDU_S3_ATTRIBUTION,
            "remake": {
                "mode": VIDU_S3,
                "variant": resolved_variant,
                "resolution": resolved_resolution,
                "seed": resolved_seed,
                "draft": is_draft,
                "draft_latent": str(reply.get("draft_latent") or draft_latent_file) if is_draft else None,
                "source_video": str(source_video),
                "keep_audio": bool(metadata.has_audio),
                "segment_count": seg_count,
                "reference_count": len(unique_refs),
                "reused_rest": splice_needed,
                "window_start": trim_start,
                "window_frames": frames,
                "width": reply.get("width"),
                "height": reply.get("height"),
                "fps": reply.get("fps", FPS),
            },
        })
        label = f"Vidu S3-Editing ({resolved_variant.title()}{seg_label}{draft_tag}) finished · {VIDU_S3_ATTRIBUTION}"
        if is_draft:
            label += " · latent cached (click Refine to 2× HD)"
        elif splice_needed:
            label += " · reused untouched source"
        yield str(final_output), label

    def refine_vidu_s3_editing(self, draft_video_path, auto_clean: bool = True, progress=gr.Progress(track_tqdm=False)):
        """Run Stage 4 (2× HD Refiner) on a previously cached Vidu S3-Editing draft latent bundle."""
        if not draft_video_path:
            raise H3Error("Generate a Vidu S3 draft first before refining.")
        snap = read_snapshot(draft_video_path)
        remake_meta = snap.get("remake") if isinstance(snap, dict) else None
        if not isinstance(remake_meta, dict) or not remake_meta.get("draft_latent"):
            raise H3Error("This result has no cached draft latent to refine.")
        latent_path = Path(str(remake_meta["draft_latent"]))
        if not latent_path.is_file():
            raise H3Error("The cached draft latent file was removed. Re-run Draft to regenerate it.")
        source_video = str(remake_meta.get("source_video") or "")
        keep_audio = bool(remake_meta.get("keep_audio", True))
        splice_needed = bool(remake_meta.get("reused_rest", False)) and bool(source_video and Path(source_video).is_file())
        trim_start = float(remake_meta.get("window_start") or 0.0)
        frames = int(remake_meta.get("window_frames") or 0)
        variant = normalize_vidu_s3_variant(remake_meta.get("variant"))
        resolution = normalize_vidu_s3_resolution(remake_meta.get("resolution"))
        seed = int(remake_meta.get("seed") if remake_meta.get("seed") is not None else 42)

        runtime = self.deps.runtime_config()
        out_dir = Path(runtime.output_dir) / "h3"
        out_dir.mkdir(parents=True, exist_ok=True)
        final_output = out_dir / f"vidu_s3_edit_refined_{int(time.time())}_{uuid.uuid4().hex[:8]}.mp4"
        raw_output = _scratch_path(".mp4") if splice_needed else final_output

        gen = self.deps.generation_services() if callable(getattr(self.deps, "generation_services", None)) else None
        hf_tok_attr = getattr(gen, "hf_token", None)
        hf_token = hf_tok_attr() if callable(hf_tok_attr) else hf_tok_attr
        free_gpu = getattr(gen, "free_gpu", None) or (lambda: None)

        def report_progress(msg: str) -> None:
            if callable(progress):
                try:
                    progress(0.5, desc=msg)
                except Exception:
                    pass

        yield None, "Refining cached Vidu S3-Editing draft to 2× HD (skipping Backbone)…"
        reply = refine_vidu_s3_editing_worker(
            draft_latent_path=latent_path,
            video_path=source_video or draft_video_path,
            output_path=raw_output,
            keep_audio=keep_audio,
            audio_start=trim_start,
            seed=seed,
            variant=variant,
            runtime=runtime,
            free_gpu=free_gpu,
            hf_token=str(hf_token) if hf_token else None,
            report=report_progress,
        )
        if splice_needed and frames > 0:
            yield None, "Splicing refined 2× HD edit into untouched source video…"
            splice_into_source(
                source_video, raw_output, start=trim_start, frames=frames,
                output=final_output, has_audio=keep_audio,
            )
            raw_output.unlink(missing_ok=True)

        write_snapshot(final_output, {
            "family": "Remake",
            "engine": "Vidu S3-Editing",
            "attribution": VIDU_S3_ATTRIBUTION,
            "remake": {
                **remake_meta,
                "draft": False,
                "draft_latent": None,
                "refined_from": str(latent_path),
                "width": reply.get("width"),
                "height": reply.get("height"),
                "fps": reply.get("fps", FPS),
            },
        })
        if auto_clean:
            remove_vidu_s3_draft_artifacts(runtime.output_dir, draft_latent=latent_path)
        label = f"Vidu S3-Editing refined to 2× HD ({resolution}) · {VIDU_S3_ATTRIBUTION}"
        if auto_clean:
            label += " · draft cache cleared"
        if splice_needed:
            label += " · reused untouched source"
        yield str(final_output), label



def build_remake_view(root) -> RemakeView:
    """The frame, and the bridge beside it. It is hidden by CSS, not ``visible=False``, so that
    picture changes fire, the bridge buttons exist in the DOM and the API stays registered."""
    with root:
        gr.HTML(FRAME)
        with gr.Column(elem_classes=["h3-remake-bridge"]):
            mode = gr.Radio([SWAP, EDIT], value=SWAP, label="Remake type")
            source_video = gr.Video(label="Source video", sources=["upload"])
            start = gr.Number(value=0, minimum=0, label="Start (s)")
            end = gr.Number(value=0, minimum=0, label="End (s)")
            pictures = [build_image_input(type="filepath", label=f"Picture {slot}") for slot in SLOTS]
            pins = [gr.Number(value=None, precision=0, label=f"Picture {slot} frame") for slot in SLOTS]
            pin_frames = gr.Checkbox(value=True, label="Pin every picture to its frame")
            request = gr.Textbox(label="Edit request")
            prompt = gr.Textbox(label="Remake prompt")
            short_edge = gr.Dropdown([("Auto", AUTO_SHORT_EDGE), *((str(edge), edge) for edge in SHORT_EDGES)],
                                     value=DEFAULT_SHORT_EDGE, label="Short edge")
            max_window = gr.Number(value=DEFAULT_WINDOW_FRAMES, precision=0, label="Longest window")
            smart = gr.Checkbox(value=True, label="Smart")
            auto_prompts = gr.Checkbox(value=True, label="Write a prompt for each window")
            mix = gr.Number(value=0, precision=0, label="Mix")
            window_index = gr.Number(value=0, precision=0, label="Window")
            use_carried = gr.Checkbox(value=True, label="Use the carried frame")
            writer_model = gr.Textbox(value=DEFAULT_GEMINI_PROMPT_MODEL, label="Writer model")
            writer_backend = gr.Textbox(value="Gemini", label="Writer service")
            openai_model = gr.Textbox(value=DEFAULT_OPENAI_PROMPT_MODEL, label="OpenAI model")
            source_sha = gr.Textbox(value="", label="Source hash")
            keep_rest = gr.Checkbox(value=False, label="Reuse rest of video")
            output = gr.Video(label="Generated remake", interactive=False)
            output.h3_metadata_root = gr.Column()
            run, stop, status = generation_actions("Generate remake", elem_id=RUN_BUTTON)
            edit_bridges = {model.id: gr.Button(f"Edit in {model.label}", elem_id=EDIT_BRIDGE.format(model.id))
                            for model in EDIT_MODELS}
            settings_bridge = gr.Button("Open MiniMax H3 settings", elem_id=SETTINGS_BRIDGE)
    # Positional API used by generate_remake and saved job retries.
    inputs = [
        mode, source_video, start, end, short_edge, prompt, pin_frames, *pictures, *pins,
        max_window, request, smart, mix, window_index, use_carried, writer_model, writer_backend,
        openai_model, source_sha, auto_prompts, keep_rest,
    ]
    return RemakeView(inputs, pictures, output, run, stop, status, edit_bridges, settings_bridge)


def _receiver(handlers: RemakeHandlers, slot: int):
    """Keep a picture set from Media until the page's next pulse collects it."""
    def received(path, request: gr.Request):
        if path:
            owner = require_owner(request)
            handlers.inbox.setdefault(owner, {})[slot] = handlers.adopt_picture(owner, path)

    return received


def media_targets(handlers: RemakeHandlers) -> dict[str, Callable[[str, str], str]]:
    """Media's Set as for each picture slot, delivered straight to the page's inbox.

    Going through the hidden Gradio picture would miss a picture sent again to the same slot.
    """
    def target(slot: int):
        def deliver(owner: str, selected: str) -> str:
            handlers.inbox.setdefault(owner, {})[slot] = handlers.adopt_picture(owner, selected)
            return f"Set image as Remake · Picture {slot}. Open Remake to use it."

        return deliver

    return {f"Remake · Picture {slot}": target(slot) for slot in SLOTS}


def bind_remake(view: RemakeView, deps: EngineDeps) -> RemakeHandlers:
    handlers = RemakeHandlers(deps)

    for slot, picture in zip(SLOTS, view.pictures):
        picture.change(_receiver(handlers, slot), inputs=picture, outputs=None, **QUIET)
    view.settings_bridge.click(None, js=open_engine_js("Video", "MiniMax H3"), queue=False, api_name=False)
    bind_generation(view, "remake", handlers.generate_remake, deps.interrupt, view.generation_inputs)
    return handlers


@dataclass(frozen=True)
class EditTarget:
    """Where an edit model takes the frame: its input, and the mode that shows that input.

    ``h3_mode`` is clicked in the browser; ``mode`` is a control set to ``mode_value``.
    """

    picture: Any = None
    multiple: bool = True
    h3_mode: str | None = None
    mode: Any = None
    mode_value: str | None = None
    # ``receive(owner, path)`` takes the frame for a page outside Gradio, in place of ``picture``.
    receive: Any = None


def _bind_edit_bridge(button, target: EditTarget, label: str, handlers: RemakeHandlers) -> None:
    def outgoing(request: gr.Request):
        path = handlers.outgoing.pop(require_owner(request), None)
        if not path:
            return gr.update()
        return [path] if target.multiple else path

    if target.receive is not None:
        def hand_over(request: gr.Request):
            owner = require_owner(request)
            path = handlers.outgoing.pop(owner, None)
            if path:
                target.receive(owner, path)

        step = button.click(hand_over, outputs=None, queue=False, api_name=False, show_progress="hidden")
        step.then(None, js=open_engine_js("Image", ""), queue=False, api_name=False)
        return
    step = button.click(outgoing, outputs=target.picture, queue=False, api_name=False, show_progress="hidden")
    if target.mode is not None:
        step = step.then(lambda: target.mode_value, outputs=target.mode, queue=False, api_name=False,
                         show_progress="hidden")
    step.then(None, js=open_engine_js("Image", label, target.h3_mode), queue=False, api_name=False)


def bind_h3_settings(view: RemakeView, handlers: RemakeHandlers, h3_values: Mapping[str, Any], triggers,
                     edit_targets: Mapping[str, EditTarget] | None = None) -> None:
    """Follow the MiniMax H3 selection, and hand frames to ``edit_targets`` for editing.

    Settings are read on ``triggers``. Changing them means opening MiniMax H3 and coming back,
    which fires the task change.
    """
    names = [name for name in PROFILE_FIELDS if name in h3_values]
    finishing = {name: control for name, control in FINISHING_CONTROLS.items() if control in h3_values}
    controls = [h3_values[name] for name in names] + [h3_values[control] for control in finishing.values()]

    def capture(request: gr.Request, *values):
        handlers.settings[require_owner(request)] = dict(zip([*names, *finishing], values, strict=True))

    if triggers:
        gr.on(triggers=list(triggers), fn=capture, inputs=controls, outputs=None,
              queue=False, api_name=False, show_progress="hidden")
    for model in EDIT_MODELS:
        if model.id in (edit_targets or {}):
            _bind_edit_bridge(view.edit_bridges[model.id], edit_targets[model.id], model.label, handlers)


FEATURE = EngineFeature("remake", lambda root, deps: build_remake_view(root), bind_remake, library_label="Remake",
                        settings=lambda view: {}, library_inputs=lambda view: tuple(view.pictures))
