"""Rendering a long selection window by window, and joining the takes."""

from __future__ import annotations

import json
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from h3_app.errors import H3Error
from h3_app.generation.results import GenerationUpdate
from h3_app.media_tools import probe_video_metadata
from h3_app.prompt_writers.remake import enhance_remake_prompt
from h3_app.provenance import read_snapshot, snapshot_path, write_snapshot

from .media import (
    detect_cuts, extract_frame, frame_seconds, has_untouched_source, held_clip, join_windows, splice_into_source,
    trim_source,
)
from .model import FPS, RemakeGraph, RenderSize, check_pins, render_size, request_overrides
from .project import (
    DONE, FAILED, OPTION_DEFAULTS, RENDERED, Projects, Selection, carry_position, fingerprint, record_take, save_editor,
    save_options, select_take as select_window_take, store_picture,
    window_inputs,
)
from .windows import plan_windows, render_frames


@dataclass(frozen=True)
class RunOptions:
    mode: str
    pinned: bool
    smart: bool
    request: str
    writer_model: str
    writer_backend: str
    openai_model: str
    # In memory only: never part of a job's saved values.
    writer_keys: Mapping[str, Any] = field(default_factory=dict)
    h3_settings: Mapping[str, Any] = field(default_factory=dict)
    # Off: later windows reuse window 1's prompt instead of getting their own.
    auto_prompts: bool = True
    # Off: run Gemini Decision window QC after each rendered window when keyed.
    auto_qc: bool = False


# With no edit request, a later window is written from the prompt before it.
CONTINUE_REQUEST = "Continue the same edit through this window."


def _scratch_clip() -> Path:
    return Path(tempfile.gettempdir()) / f"h3-remake-{uuid.uuid4().hex}.mp4"


def _drop_extras(take: Path, name: str) -> None:
    """Remove what a render left beside its take, such as the clip before face refine."""
    keep = {take.name, snapshot_path(take).name}
    for path in take.parent.glob(f"{name}*"):
        if path.name not in keep and path.is_file():
            path.unlink(missing_ok=True)


def active_pins(pins: Sequence[int | None]) -> tuple[int | None, ...]:
    return tuple(pins) if any(pin is not None for pin in pins) else ()


def _accept_editor_save(data: dict, order: list | None) -> bool:
    """Keep a late autosave from overwriting a newer unload save from the same page."""
    if order is None:
        return True
    previous = data.get("editor_save_order")
    if previous and previous[0] == order[0] and previous[1] >= order[1]:
        return False
    data["editor_save_order"] = order
    return True


@dataclass(frozen=True)
class WindowRunner:
    runtime: Callable[[], Any]
    stage_file: Callable[..., str]
    take: Callable[..., Iterator[GenerationUpdate]]
    defaults: Callable[[], dict]

    @property
    def projects(self) -> Projects:
        return Projects(self.runtime().output_dir)

    def saved(self, owner: str, selection: Selection) -> dict[str, Any] | None:
        return self.projects.load(owner, selection.key) if selection.sha else None

    def _cached_cuts(self, sha: str | None, video: str, start: float, total: int) -> list[int]:
        """Cache FFmpeg scene-cut detection by (source_sha, start, frames) so re-planning max_window is instant."""
        if not sha:
            return detect_cuts(video, start, total / FPS)
        cache_dir = self.projects.root / "_cuts"
        cache_file = cache_dir / f"{fingerprint(sha, round(float(start), 4), int(total))}.json"
        if cache_file.is_file():
            try:
                cached = json.loads(cache_file.read_text("utf-8"))
                if isinstance(cached, list) and all(isinstance(item, int) for item in cached):
                    return cached
            except (OSError, ValueError, TypeError):
                pass
        cuts = detect_cuts(video, start, total / FPS)
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            partial = cache_file.with_suffix(f".{uuid.uuid4().hex}.tmp")
            partial.write_text(json.dumps(cuts), "utf-8")
            partial.replace(cache_file)
        except OSError:
            pass
        return cuts

    def plan(self, owner: str, video: str, selection: Selection) -> dict[str, Any]:
        """This selection's project, resumed if it was split before."""
        saved = self.saved(owner, selection)
        if saved is not None:
            return saved
        start = float(selection.start or 0)
        total = render_frames(start, selection.end, selection.max_window)
        metadata = probe_video_metadata(Path(video))
        if total > int(metadata.duration * FPS) + 1:
            raise H3Error("The selection runs past the end of the source.")
        size = render_size(selection.short_edge, metadata.width, metadata.height)
        plans = plan_windows(total, self._cached_cuts(selection.sha, video, start, total), max_frames=selection.max_window)
        data = {"start": start, "frames": total, "width": size.width, "height": size.height,
                "latent_upscale": size.latent_upscale, "mix": 0,
                "has_audio": bool(metadata.has_audio), "name": Path(video).stem, "selection": selection._asdict()}
        return self.projects.create(owner, selection.key, video, data, plans)

    def store_editor(self, project, index, prompt, use_carried, pictures, pins, *,
                     options=None, originals=None, before=None, save_order=None,
                     vidu_segments=None) -> dict[str, Any]:
        """Save the editor's filled slots (and optional Vidu S3 timed segments) to a project."""
        kept = [(slot, path, pin) for slot, (path, pin) in enumerate(zip(pictures, pins), 1) if path]
        stored = [store_picture(project, path) for _slot, path, _pin in kept]
        stored_before: list[dict[str, Any] | None] | None = None
        if before is not None:
            stored_before = []
            for slot, _path, _pin in kept:
                entry = before.get(str(slot)) if isinstance(before, Mapping) else None
                if isinstance(entry, Mapping) and entry.get("path") and Path(str(entry["path"])).is_file():
                    stored_before.append({
                        "path": store_picture(project, entry["path"]),
                        "untouched": bool(entry.get("untouched")),
                    })
                else:
                    stored_before.append(None)

        stored_vidu_segments: list[dict[str, Any]] | None = None
        if vidu_segments is not None:
            stored_vidu_segments = []
            for seg in vidu_segments:
                if not isinstance(seg, Mapping):
                    continue
                tr = seg.get("time_range")
                if isinstance(tr, (list, tuple)) and len(tr) == 2:
                    start_v, end_v = float(tr[0]), float(tr[1])
                else:
                    start_v, end_v = float(seg.get("start") or 0.0), float(seg.get("end") or 0.0)
                seg_refs: list[str] = []
                for ref in (seg.get("references") or ()):
                    if ref and Path(str(ref)).is_file():
                        seg_refs.append(store_picture(project, str(ref)))
                stored_vidu_segments.append({
                    "time_range": [round(start_v, 3), round(end_v, 3)],
                    "request": str(seg.get("request") or ""),
                    "prompt": str(seg.get("prompt") or ""),
                    "references": seg_refs[:2],
                })

        def update(current):
            window = current["windows"][int(index)]
            if _accept_editor_save(window, save_order):
                save_editor(window, stored, [None if pin is None else int(pin) for _slot, _path, pin in kept],
                            prompt, use_carried)
                if originals is not None:
                    window["originals"] = [originals.get(str(slot)) for slot, _path, _pin in kept]
                if stored_before is not None:
                    window["before"] = stored_before
            if options is not None and _accept_editor_save(current, save_order):
                save_options(current, options)
            if stored_vidu_segments is not None:
                current["vidu_segments"] = stored_vidu_segments

        return self.projects.edit(project, update)

    def select_take(self, project: dict[str, Any], index: int, take: str) -> dict[str, Any]:
        """Switch a window's active take and refresh the next window's carried frame."""
        project = self.projects.edit(project, lambda current: select_window_take(current, int(index), take))
        if int(index) + 1 < len(project["windows"]):
            project = self._carry(project, int(index) + 1)
        return project

    def run(self, project: dict[str, Any], options: RunOptions, progress) -> Iterator[tuple[str | None, str]]:
        """Render every window that needs it, in order, then join them. Finished windows are kept."""
        owner = project["owner"]
        for index in [window["index"] for window in project["windows"] if window["state"] not in RENDERED]:
            yield from self._render(project, index, options, progress)
            project = self.projects.load(owner, project["key"])
        if all(window["take"] for window in project["windows"]):
            yield None, "Joining the windows"
            output = self.combine(project)
            project = self.projects.load(owner, project["key"]) or project
            yield output, self.combined_status(project)
        else:
            yield None, "Some windows still need a frame or an earlier window before they can be combined."

    def _carry(self, project: dict[str, Any], index: int) -> dict[str, Any]:
        """Refresh the frame a window takes from the take before it."""
        if not index or not project["windows"][index - 1]["take"]:
            return project
        frame, pin = carry_position(project, index)
        path = Path(project["folder"]) / "pictures" / f"carried_{index + 1:02d}.png"
        extract_frame(project["windows"][index - 1]["take"], frame_seconds(0, frame), path)
        return self.projects.edit(project, lambda current: current["windows"][index].update(
            carried=str(path), carried_pin=pin,
        ))

    def _render(self, project, index, options: RunOptions, progress):
        windows = project["windows"]
        label = f"Window {index + 1} of {len(windows)}"
        project = self._carry(project, index)
        pictures, pins = window_inputs(project, index, pinned=options.pinned, smart=options.smart)
        if not pictures:
            yield None, f"{label} needs a frame. Skipped."
            return
        window = project["windows"][index]

        def inputs_match(current, prompt):
            saved = current["windows"][index]
            return (saved["prompt"] == prompt
                    and all(current.get(key) == project.get(key) for key in ("width", "height", "latent_upscale"))
                    and all(current.get(key, default) == getattr(options, key)
                            for key, default in OPTION_DEFAULTS.items())
                    and all(saved[key] == window[key] for key in ("pictures", "pins", "use_carried"))
                    and window_inputs(current, index, pinned=options.pinned, smart=options.smart) == (pictures, pins))

        hold = window.get("hold", 0)
        if hold and not project["windows"][index - 1]["take"]:
            yield None, f"{label} continues window {index}, which needs generating first. Skipped."
            return
        first, last = window["render"]
        frames = last - first
        pinned = active_pins(pins)
        check_pins(pinned, len(pictures), frames)
        clip = _scratch_clip()
        try:
            yield None, f"{label}: trimming the source"
            trim_source(project["source"], clip, start=project["start"] + first / FPS, frames=frames,
                        width=project["width"], height=project["height"])
            text = window["prompt"]
            shared = project["windows"][0]["prompt"]
            if index and not options.auto_prompts and shared.strip() and (window["prompt_auto"] or not text.strip()):
                text = shared
            elif window["prompt_auto"] or not text.strip():
                yield None, f"{label}: writing the prompt"
                text = self._write_prompt(project, index, str(clip), pictures, pins, options)
            if text != window["prompt"]:
                def save_prompt(current):
                    if inputs_match(current, window["prompt"]):
                        current["windows"][index].update(prompt=text, prompt_auto=True, prompt_pictures=len(pictures))

                self.projects.edit(project, save_prompt)
            staged = self.stage_file(str(clip), "remake_sources", reuse=True)
            held = self._stage_held(project, index) if hold else None
        finally:
            clip.unlink(missing_ok=True)
        size = RenderSize(project["width"], project["height"], project.get("latent_upscale"))
        prefix = Path(project["folder"]).relative_to(Path(self.runtime().output_dir)).as_posix()
        name = f"w{index + 1:02d}_{uuid.uuid4().hex[:8]}"
        take = None
        for update in self.render_take(
            mode=options.mode, source=staged, pictures=pictures, pins=pinned, frames=frames, prompt=text,
            size=size, settings=options.h3_settings, disable_postprocess=True,
            output_prefix=f"{prefix}/{name}", held_frames=held, progress=progress,
        ):
            if str(update.status).startswith("Error:"):
                self.projects.edit(project, lambda current: current["windows"][index].update(state=FAILED))
                raise H3Error(f"{label}: " + str(update.status).removeprefix("Error:").strip().split("\n\n")[0])
            take = update.output or take
            yield None, f"{label}: {str(update.status).splitlines()[0]}"
        if take is None:
            raise H3Error(f"{label} finished without a video.")
        project = self.projects.edit(project, lambda current: record_take(
            current, index, str(take), current_inputs=inputs_match(current, text),
        ))
        _drop_extras(Path(take), name)
        if index + 1 < len(windows):
            self._carry(project, index + 1)
        qc_note = ""
        if getattr(options, "auto_qc", False):
            try:
                from . import decision as remake_decision

                win_data = project["windows"][index]
                staged_source = Path(self.runtime().input_dir) / staged if staged else None
                source_arg = staged_source if (staged_source is not None and staged_source.is_file()) else None
                gem_key = str((options.writer_keys or {}).get("gemini") or "")
                if getattr(options, "auto_qc_sync", False):
                    verdict = remake_decision.score_remake_window(
                        take,
                        source_clip=source_arg,
                        carried_frame=win_data.get("carried"),
                        pictures=pictures,
                        prompt=text,
                        mode=options.mode,
                        window_index=index,
                        api_key=gem_key,
                    )
                    if verdict and verdict.get("score") is not None:
                        qc_note = f" (QC {verdict['score']}/100)"
                elif remake_decision.schedule_remake_window_review(
                    take,
                    source_clip=source_arg,
                    carried_frame=win_data.get("carried"),
                    pictures=pictures,
                    prompt=text,
                    mode=options.mode,
                    window_index=index,
                    api_key=gem_key,
                ):
                    qc_note = " (QC queued)"
            except Exception:
                pass
        yield str(take), f"{label} done{qc_note}"

    def render_take(self, *, mode: str, source: str, pictures: Sequence[str], pins: tuple[int | None, ...],
                    frames: int, prompt: str, size: RenderSize, settings: Mapping[str, Any],
                    disable_postprocess: bool, progress, output_prefix: str | None = None,
                    held_frames: str | None = None) -> Iterator[GenerationUpdate]:
        """Submit a staged clip and its edited pictures to the H3 generator."""
        values = {**self.defaults(), **settings}
        values.update(request_overrides(
            prompt=prompt, first_picture=str(pictures[0]), width=size.width, height=size.height, frames=frames,
            latent_upscale=size.upscale(values.get("latent_upscale")),
        ))
        if disable_postprocess:
            values["postprocess"] = "None"
        graph = RemakeGraph(
            mode=mode, source_video=source, frames=frames, pins=pins, held_frames=held_frames,
            pictures=tuple(self.stage_file(str(path), "remake_pictures", reuse=True) for path in pictures),
            output_prefix=output_prefix,
        )
        return self.take(values, graph, progress)

    def _stage_held(self, project: dict[str, Any], index: int) -> str:
        """The frames of the previous render that this window starts on."""
        previous, window = project["windows"][index - 1], project["windows"][index]
        clip = _scratch_clip()
        try:
            held_clip(previous["take"], clip, first=window["render"][0] - previous["render"][0], frames=window["hold"])
            return self.stage_file(str(clip), "remake_sources", reuse=True)
        finally:
            clip.unlink(missing_ok=True)

    def _write_prompt(self, project, index, clip, pictures, pins, options: RunOptions) -> str:
        previous = project["windows"][index - 1]["prompt"] if index else ""
        request = options.request.strip() or (CONTINUE_REQUEST if previous.strip() else "")
        if not request:
            raise H3Error(f"Window {index + 1} needs a prompt, or an edit request for Smart to write one.")
        window = project["windows"][index]
        keys = options.writer_keys
        text, status = enhance_remake_prompt(
            request, options.mode, clip, pictures, pins, window["render"][1] - window["render"][0],
            project["width"], project["height"], options.writer_model, keys.get("gemini") or "",
            options.writer_backend, keys.get("openai") or "", options.openai_model, keys.get("url"),
            runtime=self.runtime(),
            previous_prompt=previous,
            carried_picture=pictures.index(window["carried"]) + 1 if window["carried"] in pictures else None,
        )
        if "failed" in status:
            raise H3Error(f"Window {index + 1}: {status}")
        return text

    def combine(self, project: dict[str, Any]) -> str:
        """Join the latest takes into a video in Media."""
        windows = project["windows"]
        missing = [window["index"] + 1 for window in windows if not window["take"]]
        if missing:
            raise H3Error("Generate these windows first: " + ", ".join(map(str, missing)) + ".")
        pieces = [{"path": window["take"], "first": window["own"][0] - window["render"][0],
                   "frames": window["own"][1] - window["own"][0], "continues": window["continues"],
                   "current": window["state"] == DONE}
                  for window in windows]
        output = Path(self.runtime().output_dir) / "h3" / f"remake_{project['key'][:8]}_{uuid.uuid4().hex[:8]}.mp4"
        output.parent.mkdir(parents=True, exist_ok=True)
        keep_rest = bool(project.get("keep_rest", False))
        splice_needed = keep_rest and any(
            has_untouched_source(probe_video_metadata(Path(project["source"])).duration,
                                 project["start"], project["frames"])
        )
        if splice_needed:
            joined = _scratch_clip()
            try:
                join_windows(pieces, project["source"], start=project["start"], frames=project["frames"],
                             mix=project["mix"], output=joined, has_audio=False)
                splice_into_source(
                    project["source"], joined, start=project["start"], frames=project["frames"],
                    output=output, has_audio=project["has_audio"],
                )
            finally:
                joined.unlink(missing_ok=True)
        else:
            join_windows(pieces, project["source"], start=project["start"], frames=project["frames"],
                         mix=project["mix"], output=output, has_audio=project["has_audio"])
        first_snap = read_snapshot(windows[0]["take"] if windows else None) or {}
        first_remake = first_snap.get("remake") if isinstance(first_snap.get("remake"), dict) else {}
        combined_snapshot: dict[str, Any] = {
            **({key: first_snap[key] for key in ("preset", "settings", "sampling_profile") if key in first_snap}),
            "family": "Remake",
            "prompt": windows[0].get("prompt") or "",
            "remake": {
                **first_remake,
                "project": project.get("name") or project["key"],
                "mode": project.get("mode") or first_remake.get("mode") or "Swap",
                "request": project.get("request") or "",
                "windows": len(windows),
                "frames": project["frames"],
                "mix": project["mix"],
                "window_prompts": [window.get("prompt") or "" for window in windows],
                **({"reused_rest": True, "window_start": project["start"]} if splice_needed else {}),
            },
        }
        write_snapshot(output, combined_snapshot)
        self.projects.edit(project, lambda current: current.update(combined={
            "output": str(output), "takes": [window["take"] for window in windows],
            "keep_rest": keep_rest, "spliced": splice_needed,
        }))
        try:
            from h3_app import media_review

            media_review.schedule(
                output,
                combined_snapshot["prompt"] or (project.get("request") or ""),
                references=[(f"Reference {i + 1}", p) for i, p in enumerate(windows[0].get("pictures") or ()) if p],
                context=f"Remake combine · {len(windows)} windows ({combined_snapshot['remake']['mode']})",
                detailed=True,
            )
        except Exception:
            pass
        return str(output)

    @staticmethod
    def combined_status(project: dict[str, Any]) -> str:
        stale = [window["index"] + 1 for window in project["windows"] if window["state"] != DONE]
        note = f" Windows {', '.join(map(str, stale))} follow changed windows or edits." if stale else ""
        windows = project["windows"]
        if (project.get("combined") or {}).get("spliced"):
            return f"Combined {len(windows)} window{'s' if len(windows) != 1 else ''} with untouched source.{note}"
        return f"Combined {len(windows)} windows.{note}"
